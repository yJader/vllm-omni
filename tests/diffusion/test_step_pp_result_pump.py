# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import queue
import threading
from types import SimpleNamespace

import pytest
from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

from vllm_omni.diffusion.data import AsyncDiffusionOutput, AsyncOutputKind, DiffusionParallelConfig
from vllm_omni.diffusion.executor.multiproc_executor import MultiprocDiffusionExecutor
from vllm_omni.diffusion.ipc import _RpcProgress, _WorkerExecutionFailed
from vllm_omni.diffusion.sched.interface import CachedRequestData, DiffusionSchedulerOutput
from vllm_omni.diffusion.worker.utils import BaseRunnerOutput, BatchRunnerOutput

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("step_execution", "pp_size", "n_local_reader", "expected_busy_loop_s"),
    [
        pytest.param(True, 2, 1, 0.0, id="step-pp"),
        pytest.param(True, 1, 1, 1.0, id="step-pp1"),
        pytest.param(False, 2, 1, 1.0, id="request-mode"),
        pytest.param(True, 2, 0, None, id="remote-result-reader"),
    ],
)
def test_result_queue_busy_loop(step_execution, pp_size, n_local_reader, expected_busy_loop_s):
    writer = MessageQueue(
        n_reader=1, n_local_reader=n_local_reader, max_chunk_bytes=1024, max_chunks=2, connect_ip="127.0.0.1"
    )
    executor = object.__new__(MultiprocDiffusionExecutor)
    executor.od_config = SimpleNamespace(
        step_execution=step_execution, parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size)
    )
    reader = executor._init_result_queue(writer.export_handle())
    condition = reader._spin_condition
    assert (condition.busy_loop_s if condition is not None else None) == expected_busy_loop_s


class _Queue:
    def __init__(self):
        self.queue: queue.Queue[object] = queue.Queue()

    def dequeue(self, timeout):
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError from exc

    def export_handle(self):
        return None


def _scheduled_step() -> DiffusionSchedulerOutput:
    return DiffusionSchedulerOutput(1, [], CachedRequestData(["q0"]), set(), 1, 0)


def test_step_pp_receives_both_events_then_control_reply(monkeypatch):
    writers = [MessageQueue(n_reader=1, n_local_reader=1, max_chunk_bytes=4096, max_chunks=4) for _ in range(4)]
    handles = [writer.export_handle() for writer in writers]
    expected = BatchRunnerOutput.from_list([])

    def enqueue(message, **kwargs):
        if isinstance(message, dict) and message.get("method") == "execute_stepwise":
            writers[0].enqueue(_RpcProgress(message["rpc_id"]))
        elif isinstance(message, dict) and message.get("method") == "synchronize_device":
            writers[0].enqueue(True)

    broadcast = SimpleNamespace(export_handle=lambda: None, enqueue=enqueue)
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_init_broadcast_queue", lambda *_: broadcast)
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_launch_workers", lambda *_: ([], handles))
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_start_worker_monitor", lambda _: None)
    executor = object.__new__(MultiprocDiffusionExecutor)
    executor.od_config = SimpleNamespace(
        num_gpus=4,
        step_execution=True,
        parallel_config=SimpleNamespace(pipeline_parallel_size=2, tensor_parallel_size=2),
    )
    executor._init_executor()
    pump_threads = executor._result_pump_threads
    try:
        events: queue.Queue[tuple[str, BaseRunnerOutput | None] | Exception] = queue.Queue()
        executor.register_step_callbacks(lambda batch_id, result: events.put((batch_id, result)), events.put)
        executor.submit_step("batch", _scheduled_step())
        assert events.get(timeout=2) == ("batch", None)
        assert events.empty()
        assert not executor._rpc_futures["batch"].done()
        writers[2].enqueue(AsyncDiffusionOutput(AsyncOutputKind.RPC_RESULT, rpc_id="batch", result=expected))
        assert events.get(timeout=2) == ("batch", expected)
        assert "batch" not in executor._rpc_futures
        assert executor.collective_rpc("synchronize_device", timeout=2) == [True]
    finally:
        executor.shutdown()
    assert all(not thread.is_alive() for thread in pump_threads)


@pytest.mark.parametrize("late_failure", [False, True])
def test_step_pp_executor_fails_pending_batches(monkeypatch, late_failure):
    queues = [_Queue(), _Queue()]

    broadcast = SimpleNamespace(export_handle=lambda: None, enqueue=lambda *args, **kwargs: None)
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_init_broadcast_queue", lambda *_: broadcast)
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_launch_workers", lambda *_: ([], [0, 1]))
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_init_result_queue", lambda _, index: queues[index])
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_start_worker_monitor", lambda _: None)
    executor = object.__new__(MultiprocDiffusionExecutor)
    executor.od_config = SimpleNamespace(
        num_gpus=2,
        step_execution=True,
        parallel_config=DiffusionParallelConfig(pipeline_parallel_size=2),
    )
    executor._init_executor()
    try:
        events: queue.Queue[tuple[str, BaseRunnerOutput | None] | Exception] = queue.Queue()
        fatal = threading.Event()
        executor.register_failure_callback(fatal.set)
        executor.register_step_callbacks(lambda batch_id, result: events.put((batch_id, result)), events.put)
        executor.submit_step("pending", _scheduled_step())
        if late_failure:
            executor.submit_step("first", _scheduled_step())
            result = BatchRunnerOutput.from_list([])
            queues[0].queue.put(AsyncDiffusionOutput(AsyncOutputKind.RPC_RESULT, rpc_id="first", result=result))
            assert events.get(timeout=2) == ("first", result)
            queues[1].queue.put(_WorkerExecutionFailed("first", "nonleader failed"))
            assert fatal.wait(2)
            reason = "nonleader failed"
            # A repeated failure and shutdown must not replace or repeat the cause.
            executor._fail_worker_execution("pending", "second failure")
            executor.shutdown()
        else:
            executor.shutdown()
            reason = "Executor shut down"
        error = events.get(timeout=2)
        assert isinstance(error, RuntimeError) and str(error) == reason
        assert events.empty()
        assert executor.is_dead
    finally:
        if not executor._closed:
            executor.shutdown()


def test_execute_step_waits_for_last_stage_reply_in_step_pp(monkeypatch):
    writers = [MessageQueue(n_reader=1, n_local_reader=1, max_chunk_bytes=4096, max_chunks=4) for _ in range(2)]
    handles = [writer.export_handle() for writer in writers]
    expected = BatchRunnerOutput.from_list([])
    commands: list[dict] = []
    pp0_replied = threading.Event()

    def enqueue(message, **kwargs):
        if isinstance(message, dict) and message.get("method") == "execute_stepwise":
            commands.append(message)
            if message["report_progress"]:
                writers[0].enqueue(_RpcProgress(message["rpc_id"]))
            pp0_replied.set()

    broadcast = SimpleNamespace(export_handle=lambda: None, enqueue=enqueue)
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_init_broadcast_queue", lambda *_: broadcast)
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_launch_workers", lambda *_: ([], handles))
    monkeypatch.setattr(MultiprocDiffusionExecutor, "_start_worker_monitor", lambda _: None)
    executor = object.__new__(MultiprocDiffusionExecutor)
    executor.od_config = SimpleNamespace(
        num_gpus=2,
        step_execution=True,
        parallel_config=DiffusionParallelConfig(pipeline_parallel_size=2),
    )
    executor._init_executor()
    result_box: list[object] = []
    error_box: list[BaseException] = []
    progress: queue.Queue[tuple[str, BaseRunnerOutput | None]] = queue.Queue()
    executor.register_step_callbacks(lambda batch_id, result: progress.put((batch_id, result)), lambda _: None)

    def run_execute_step():
        try:
            result_box.append(executor.execute_step(_scheduled_step()))
        except BaseException as exc:  # noqa: BLE001
            error_box.append(exc)

    try:
        worker = threading.Thread(target=run_execute_step, daemon=True)
        worker.start()
        assert pp0_replied.wait(2)
        worker.join(timeout=0.05)
        # PP0 replied, but execute_step must keep waiting for the last stage.
        assert worker.is_alive()

        writers[1].enqueue(
            AsyncDiffusionOutput(AsyncOutputKind.RPC_RESULT, rpc_id=commands[-1]["rpc_id"], result=expected)
        )
        worker.join(timeout=2)
        assert not worker.is_alive()
        assert not error_box
        assert result_box == [expected]

        # A trailing warmup reply must not reach the Engine, even after the waiter was cleared.
        writers[0].enqueue(_RpcProgress(commands[-1]["rpc_id"]))
        executor.submit_step("engine-step-1", _scheduled_step())
        assert progress.get(timeout=2) == ("engine-step-1", None)

        # Last-stage error must propagate out of execute_step.
        pp0_replied.clear()
        error_worker = threading.Thread(target=run_execute_step, daemon=True)
        error_worker.start()
        assert pp0_replied.wait(2)
        writers[1].enqueue(_WorkerExecutionFailed(commands[-1]["rpc_id"], "last stage decode OOM"))
        error_worker.join(timeout=2)
        assert not error_worker.is_alive()
        assert len(error_box) == 1 and "last stage decode OOM" in str(error_box[0])
    finally:
        executor.shutdown()


def test_execute_step_pp1_uses_sync_collective_rpc(monkeypatch):
    expected = BatchRunnerOutput.from_list([])
    rpc_calls: list[tuple[str, dict]] = []

    executor = object.__new__(MultiprocDiffusionExecutor)
    executor._closed = False
    executor._result_mq = object()
    executor._broadcast_mq = object()
    executor.od_config = SimpleNamespace(
        step_execution=True,
        parallel_config=DiffusionParallelConfig(pipeline_parallel_size=1),
    )

    def fake_collective_rpc(method, **kwargs):
        rpc_calls.append((method, kwargs))
        return expected

    monkeypatch.setattr(executor, "collective_rpc", fake_collective_rpc)
    monkeypatch.setattr(
        executor,
        "submit_step",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("PP=1 must not call submit_step")),
    )

    assert executor.execute_step(_scheduled_step()) is expected
    assert len(rpc_calls) == 1
    assert rpc_calls[0][0] == "execute_stepwise"
    assert rpc_calls[0][1]["unique_reply_rank"] == 0


@pytest.mark.parametrize(
    "tp,sp,cfg,dp,expected", [(0, 0, 0, 0, True), (1, 0, 0, 0, False), (0, 1, 0, 0, False), (0, 0, 1, 0, False)]
)
def test_stage_leader_emits_once_for_dp_rank_zero(monkeypatch, tp, sp, cfg, dp, expected):
    import vllm.distributed.parallel_state as vllm_parallel_state

    import vllm_omni.diffusion.distributed.parallel_state as parallel_state
    from vllm_omni.diffusion.worker.diffusion_worker import _is_stage_leader

    monkeypatch.setattr(vllm_parallel_state, "get_tensor_model_parallel_rank", lambda: tp)
    monkeypatch.setattr(parallel_state, "get_sequence_parallel_rank", lambda: sp)
    monkeypatch.setattr(parallel_state, "get_classifier_free_guidance_rank", lambda: cfg)
    monkeypatch.setattr(parallel_state, "get_data_parallel_rank", lambda: dp)
    assert _is_stage_leader() is expected


def test_last_stage_event_retains_local_runner_result(monkeypatch):
    import vllm.distributed.parallel_state as vllm_parallel_state

    import vllm_omni.diffusion.distributed.parallel_state as parallel_state
    from vllm_omni.diffusion.worker.diffusion_worker import WorkerProc

    monkeypatch.setattr(vllm_parallel_state, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_sequence_parallel_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_classifier_free_guidance_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_data_parallel_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_pipeline_parallel_rank", lambda: 1)
    monkeypatch.setattr(parallel_state, "get_pipeline_parallel_world_size", lambda: 2)
    result = BatchRunnerOutput.from_list([])
    worker = WorkerProc.__new__(WorkerProc)
    worker.gpu_id = 1
    worker._async_output_queue = None
    worker.result_mq = object()
    worker.worker = SimpleNamespace(execute_method=lambda *args, **kwargs: result)
    replies: list[AsyncDiffusionOutput] = []
    worker._enqueue_result = replies.append

    worker._execute_rpc(
        {
            "method": "execute_stepwise",
            "args": (_scheduled_step(),),
            "step_pp": True,
            "report_progress": False,
            "rpc_id": "batch",
        }
    )

    assert len(replies) == 1
    assert replies[0].rpc_id == "batch"
    assert replies[0].kind == AsyncOutputKind.RPC_RESULT
    assert replies[0].result is result
