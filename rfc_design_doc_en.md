# Feature Design Doc: Asynchronous Diffusion Step Pipeline Parallelism

## 1. Overview

This design introduces a **two-phase asynchronous execution and control-plane contract** to the vLLM-Omni diffusion runtime for multi-stage pipeline parallelism with `step_execution=True` (Step-PP).

Today, `StepScheduler` and `DiffusionEngine` wait for the final stage to finish compute, VAE decoding, and output packing before submitting another batch, leaving upstream stages idle. This design separates `pp0_done` from `step_done` so the first stage can take work sooner once it finishes its local layers and initiates activation sends, while preserving strict FIFO submission/retirement and existing synchronous KV reception contracts (including synchronous `PP×TP` Legacy KV broadcast on `pp_group` and synchronous paged KV drain progression). Asynchronous non-blocking KV reception and unified Dense/Paged KV control-plane refactoring are out of scope here and will be proposed in a separate RFC.

Combining the two-phase completion contract with per-batch compatibility checks and continuation priority resolves the dilemma conventional fixed-concurrency PP faces under mixed-resolution workloads. Because `pp0_done` triggers on-demand submission only when PP0 is genuinely free, `max_concurrent_batches` acts as an elastic buffering cap: the engine can submit a compatible `512×512` batch while a slower `1024×1024` batch is still running downstream to avoid PP0 bubbles, while continuation priority prevents blindly inflating active concurrency and per-request latency when many requests arrive at once.

The design builds on the existing pipeline, runtime, and output infrastructure. [Pipeline Parallel](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/pipeline_parallel.md) · [Diffusion Runtime](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/module/diffusion/diffusion_runtime.md) · [Async Diffusion Output](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/async_diffusion_output.md)

## 2. Scope & Objectives

### Goals

1. **Two-phase asynchronous Step-PP**
   - Let `MultiprocDiffusionExecutor` submit the next compatible batch once the entry-stage leader finishes its local layers and initiates the activation send. This applies when `step_execution=True`, `pipeline_parallel_size > 1`, and the model pipeline declares `supports_step_pipeline_parallel = True`.
   - Preserve FIFO submission and retirement, with at most one in-flight step per request. Configure capacity through `max_concurrent_batches`, which defaults to `pipeline_parallel_size`. Check sampling, MixFusion, and step compatibility within each batch.
   - Drain the FIFO for control-plane RPCs such as `pause_scheduler`, synchronous KV operations, and engine shutdown. Defer cancellation of requests in shared in-flight batches until retirement, when they become `FINISHED_ABORTED`.
   - Run non-distributed VAE decoding on the final stage in Step mode. Publish non-terminal results from a background thread after a device event. For non-streaming batches where all requests finish, use a side stream for device-to-host (D2H) copies and shared-memory (SHM) packing.
   - Support Qwen-Image, the HunyuanImage-3.0 DiT `gen_image` path (including PP×TP), and MixFusion with PP on CUDA and Ascend NPU.
2. **Preserve synchronous KV compatibility**
   - For synchronous Legacy KV under `PP×TP`, read shards on PP0 TP ranks, reach TP-group receive consensus, and broadcast synchronously on `pp_group`, skipping distribution when neither primary nor CFG companion KV is needed. Keep synchronous Native paged KV drain progression working cleanly under Step-PP.
3. **Correctness and quality**
   - Given the same seed, step count, and precision, paired latents and decoded images must agree with the corresponding single-batch or same-topology baseline within ordinary floating-point tolerance. BF16 outputs should show no structural differences.
   - Pass the full CPU regression suite with uncaught background thread exceptions treated as errors (`PytestUnhandledThreadExceptionWarning`). Cover normal completion, cancellation, pause/resume, and clean shutdown in hardware end-to-end acceptance.

### Non-Goals

- Asynchronous Step-PP with `RayDiffusionExecutor`. The two-phase futures and local `MessageQueue` result pump are designed for `MultiprocDiffusionExecutor`.
- HunyuanImage-3.0 pipeline parallelism outside `gen_image`, including the AR generation branch.
- Asynchronous non-blocking KV reception and unified Dense/Paged KV control-plane refactoring. Cross-stage asynchronous KV reception spans `omni_connectors`, multi-reader SHM ownership, and unifying the diverging Legacy dense and Native paged control-plane mechanisms, and will be designed and delivered under a separate RFC.

## 3. Design

### Architecture

- **Engine and scheduler (`DiffusionEngine`, `BaseScheduler`, `StepScheduler`)**
  - Replaces the blocking `execute_step()` call in `DiffusionEngine._busy_loop()` with `submit_step()` and an in-flight FIFO (`_pending_batches: deque[tuple[DiffusionSchedulerOutput, PipelineStepFutures]]`). Submission requires `pp0_done`, capacity under `max_concurrent_batches`, and an open submission gate. Retirement waits for `step_done` at the head of the queue.
  - With `step_pp_enabled=True`, `StepScheduler` excludes in-flight requests and checks sampling parameters, `mixfusion_info` (MixFusion chunk budget), and step compatibility within the candidate batch.
- **Executor and IPC (`DiffusionExecutor`, `MultiprocDiffusionExecutor`, `RpcReply`)**
  - `_start_result_pump()` starts `_result_pump()` threads (`_result_pump_threads`) as the sole consumers of `_result_mq` / `_result_mqs` for the multiprocess executor. Step-PP disables idle spinning with `busy_loop_s = 0.0` and wakes the coordinating thread on events.
  - Uses two RPC roles per step, `entry` for the entry-stage leader and `result` for the final-stage leader.
- **Worker and model runtime (`WorkerProc`, `DiffusionModelRunner`, `PipelineParallelMixin`)**
  - The entry-stage leader sends the `entry` reply to `result_mq` after PP0 finishes its forward pass, sends activations downstream, and posts its asynchronous receive for the returned latent. All ranks process subsequent broadcasts in FIFO order.
  - The final-stage leader runs its forward pass, the `step_scheduler` update, and `post_decode()` on terminal steps. Depending on the batch, it replies immediately, packs SHM on a background side stream, or defers the reply until a device event completes.
- **Distributed transport and synchronous KV compatibility (`GroupCoordinator`, `OmniKVTransferManager`)**
  - Adds non-blocking Gloo metadata sends and asynchronous fixed-shape latent tensor sends and receives. Records `torch.accelerator.current_stream(tensor.device)` for all non-CPU send tensors.
  - Adds synchronous `pp_group` Legacy KV broadcast after PP0 TP-group consensus under `PP×TP`, plus an early-return guard when no KV distribution is required.

#### Data Flow: Asynchronous Step-PP

This example shows a non-terminal denoising step on PP4 for batches A and B, which share no requests. Activations travel downstream and the final stage returns the updated latent to PP0 asynchronously. The engine can submit B after `pp0_done(A)` and retires A once `step_done(A)` is ready and A reaches the FIFO head.

`step_done` resolves when the final stage completes the step and its result is ready, including decoding and output packing for finished requests. PP0 waits for the latent receive before reading it in a later step or releasing the request state.

```mermaid
sequenceDiagram
    participant E as Engine
    participant X as Executor
    participant P0 as PP0 (entry stage)
    participant M as PP1 and PP2
    participant P3 as PP3 (final stage)
    participant W as Output thread
    E->>X: submit_step(A)
    X->>P0: Broadcast A to all stages
    P0->>M: Run local layers and send A's activations asynchronously
    par Entry stage admits the next batch
        P0->>P0: Post the receive for A's next latent
        P0-->>X: entry reply
        X-->>E: pp0_done(A)
        opt Ready requests, in-flight capacity, and submission open
            E->>X: submit_step(B)
            X->>P0: Broadcast B to all stages
            P0->>P0: Run B's local layers
        end
    and Downstream stages continue A
        M->>P3: Run each stage and forward A's activations
        P3->>P3: Finish the final forward pass and denoising update
        P3-->>P0: Return A's next latent asynchronously
        P3->>W: Submit the device event
        W-->>X: Send the result reply after the event completes
        X-->>E: step_done(A)
        E->>E: Retire A and update the scheduler when A reaches the FIFO head
    end
```

### API & Interface Changes

#### Interfaces and Contracts

| Component | Symbols | Contract |
| --- | --- | --- |
| Config and CLI | `OmniDiffusionConfig.max_concurrent_batches`, `_DiffusionConfigProjection.max_concurrent_batches`, `OmniEngineArgs.max_concurrent_batches`, `--max-concurrent-batches` | Accepts integers of at least 1, excluding booleans. `None` resolves to `parallel_config.pipeline_parallel_size`. |
| IPC | `RpcReply(rpc_id, result, error)` | Routes replies by role. Non-Request-mode packing puts all device tensors in SHM when a side stream is supplied, with a minimum one-byte segment for empty tensors. |
| Executor | `PipelineStepFutures(pp0_done, step_done)`, `DiffusionExecutor.supports_async_step_pp`, `DiffusionExecutor.submit_step()`, `MultiprocDiffusionExecutor.execute_step()` | `submit_step` registers `entry` and `result` RPC IDs. On error or `step_done` completion, it also settles an unresolved `pp0_done` so callers cannot wait indefinitely. The Step-PP result pump uses `busy_loop_s = 0.0`. |
| Engine and scheduler | `DiffusionEngine._pipeline_async_enabled`, `_resolve_pipeline_async_enabled()`, `_submit_pipeline_batch()`, `_drain_pending_batches()`, `StepScheduler.step_pp_enabled`, `BaseScheduler.max_num_resident_reqs` | Requires `STEP_BATCH`, `executor.supports_async_step_pp` (`MultiprocDiffusionExecutor`), `PP > 1`, and `supports_step_pipeline_parallel` on the class resolved via `resolve_pipeline_cls(od_config)`. Applies per-batch compatibility checks, FIFO retirement, and deferred cancellation. |
| Distributed transport | `GroupCoordinator.isend_tensor_dict(..., nonblocking_metadata=True)`, `_PendingSend`, `isend_tensor()`, `irecv_tensor()`, `PipelineParallelMixin.release_step_request()`, `supports_step_pipeline_parallel` | Records the current accelerator stream for non-CPU send tensors. The final stage performs non-distributed VAE decoding in Step mode. `feedback_required=False` skips the last latent return while preserving the drain of earlier sends. |
| Worker and runner | `WorkerProc` role routing and background output, device events for non-terminal replies, and terminal-step `AsyncLatents` handling | Errors fan out to both roles through `rpc_ids`. Streaming and mixed terminal/non-terminal batches keep synchronous output. The terminal step skips the final gather and scatter. |
| Models and MixFusion | `QwenImagePipeline.supports_step_pipeline_parallel = True`, `HunyuanImage3Pipeline.supports_step_pipeline_parallel = True`, `MixFusionRootHook`, `MixFusionDriver` | Qwen-Image guards `txt_norm` and `txt_in` with `is_pipeline_first_stage()`. Hunyuan PP covers `gen_image` and supports PP×TP. With `PP > 1`, MixFusion reduces failure flags within each stage's TP group. |

##### Mixed-Resolution Batch Scheduling and Continuation Priority

Unlike conventional PP, which relies only on `step_done` and maintains a fixed in-flight request/batch concurrency (typically equal to `pipeline_parallel_size`), asynchronous Step-PP adds `pp0_done` to decouple **when PP0 is genuinely free** from **the maximum in-flight buffering capacity (`max_concurrent_batches`)**. Under mixed-resolution workloads where per-step times vary widely across resolutions:

- Fixing concurrency to the PP stage count causes PP0 bubbles: a short batch finishes PP0 quickly and queues behind a slower batch downstream, filling all slots and blocking waiting requests even though PP0 is idle.
- Raising a fixed concurrency limit without `pp0_done` causes eager over-admission and higher latency: without knowing when PP0 actually becomes free, the engine fills all slots up front as requests arrive, pre-committing new requests into the FIFO before running requests retire and forcing all admitted requests to interleave step by step—inflating per-request completion latency and resident state memory even when fewer requests would saturate every stage.

With `pp0_done`, the engine schedules and submits one batch only when PP0 actually finishes its current batch and capacity remains under `max_concurrent_batches`, turning the cap into **elastic buffering headroom** for slow downstream batches. Deferring dispatch until `pp0_done` lets the scheduler use the latest FIFO retirements under **continuation priority**: it first selects running requests whose previous step has retired via `step_done`, and admits a compatible new request to fill PP0 only when no running request is ready to continue.

The PP2 simulation below (one request per batch, omitting communication and decoding; per-stage simulated step times: A=4, B/C=1, D=2) illustrates this behavior. With a cap of 2, B1 queues behind A1 on PP1 and occupies both slots, leaving PP0 idle from time 5 to 8. Raising the cap to 4 lets `pp0_done(B1)` and `pp0_done(C1)` pull in C1 (5 to 6) and D1 (6 to 8) on demand to fill the gap, and once A1 retires at time 8, `pp0_done(D1)` immediately prioritizes A2 for continuation, reducing total completion time from 25 to 20 units.

![Simulated PP2 timeline. An in-flight cap of 2 leaves PP0 idle from time 5 to 8. With a cap of 4, the first steps of C and D fill that interval.](figures/mixed-resolution-capacity.png)

A separate December 1 trace records local stage compute from a mixed-resolution Qwen-Image PP2 run with client concurrency 8 and `max_concurrent_batches=8`. The figure shows rank 0 (PP0) and rank 1 (PP1) on separate rows. Each block spans one CFG pass of a local denoising step. Darker and lighter tones distinguish CFG1 and CFG2 within each request color.

![Qwen-Image PP2 stage compute on rank 0 and rank 1. Each request uses a darker tone for CFG1 and a lighter tone for CFG2. Three windows show pipeline fill and steady q0–q2 overlap, then the first compute intervals of q3, q4, and q5.](figures/qwen-pp2-continuation-priority.png)

The windows cover 0–4.8 s, 16.3–17.8 s, and 20.2–21.3 s on the same time scale. The first window shows pipeline fill and steady q0–q2 overlap. The gray separators label the 11.5 s and 2.4 s omitted spans. Time zero is the first recorded worker step start. The q3, q4, and q5 markers sit at their first rank 0 compute intervals, which start at 16.581 s, 16.860 s, and 20.442 s.

The trace recorded 370 local stage-compute intervals per CFG pass on each rank. <!-- Trace 81626ccf4c661b64af3298a4380f914ebfe41313 -->

### Key Technical Decisions

1. **Use role-based `RpcReply` and two-phase `PipelineStepFutures` (`pp0_done` / `step_done`) rather than per-rank barriers or `step_done`-only fixed-concurrency dispatch.** Compared with collecting a reply from every stage or rank, the engine only needs entry-stage readiness (`pp0_done`) and final-stage completion of step updates and output packing (`step_done`), while FIFO broadcasts keep intermediate stages and TP ranks ordered with minimal communication (two role replies per step). Compared with conventional PP that omits `pp0_done` and relies solely on `step_done` with a fixed in-flight concurrency window, `pp0_done` is essential for mixed-resolution workloads: it lets the engine dispatch on demand only when PP0 is genuinely free and turns `max_concurrent_batches` into elastic buffering headroom—eliminating small-cap PP0 bubbles while pairing with continuation priority to avoid eager over-admission and latency inflation at larger caps.
2. **Submit and retire batches in strict FIFO order and defer cancellation for shared in-flight batches.** Stages execute the broadcasts in FIFO order. Out-of-order retirement can put scheduler step state out of sync with downstream activations. Immediate cancellation can release request state while ranks still hold it or its activations. Mark the request `FINISHED_ABORTED` at retirement and then release its resources.
3. **Check compatibility within each submitted batch.** A global check across all running requests would require matching resolution, MixFusion budget, and step phase across pipeline stages, serializing heterogeneous workloads. Per-batch checks preserve compatible shapes and operator fusion within the batch while allowing different batches in flight.
4. **Wait for non-terminal device events in the background and use side-stream SHM packing for fully terminal non-streaming batches.** An inline `synchronize()` would block the final-stage worker from starting the next broadcast batch. Inline pickle for device tensors below `_SHM_TENSOR_THRESHOLD` (1 MB) can also trigger a default-stream D2H synchronization. Route all device tensors through SHM when a side stream is available and reserve at least one byte for empty tensors.
5. **Keep synchronous KV contracts in Step-PP and defer asynchronous KV reception plus unified Dense/Paged KV abstractions to a separate RFC.** Legacy dense KV and Native paged KV differ substantially across scheduling, transport, and storage management. Bundling both asynchronous KV adaptations into the Step-PP RFC/PR would significantly inflate review complexity. Keeping Step-PP focused on two-phase execution—while fixing synchronous Legacy `PP×TP` broadcast, early-return guards, and synchronous paged KV drain progression—provides a self-contained boundary and lets asynchronous KV reception be designed cleanly behind a unified control-plane interface in its own RFC.

### Dependencies & Risks

- **Cross-platform stream lifetimes.** A CUDA-only stream guard would miss Ascend NPU send tensors and could allow storage reuse before a non-blocking send completes. This design records `torch.accelerator.current_stream(tensor.device)` for every non-CPU send tensor.
- **Device memory pressure.** Up to `max_num_seqs * max_concurrent_batches` requests can retain intermediate latents and activation state at once. Large DiTs and high-resolution workloads need peak-memory measurements to assess the default limit of `pipeline_parallel_size`.
- **Remaining validation and documentation work.** Process cleanup on unexpected PP1 exit (`SIGTERM` timeout and `SIGKILL` shutdown ordering), multi-device synchronous KV replay with real upstream KV, and user guide / compatibility matrix updates remain to be completed.

### Performance

#### Performance Trade-offs

- Pipeline parallelism (PP) transfers activations at stage boundaries and returns latents to PP0, avoiding the per-layer all-reduces of TP across the same devices. Filling the pipeline requires enough independent work, typically concurrency of at least `pipeline_parallel_size`. A single request cannot benefit from cross-request overlap.
- PP shards weights by layers, so per-device weight memory falls roughly in proportion to the number of balanced stages. This allows models that exceed one device's memory to run on the cluster. PP can be combined with in-stage TP (PP×TP).
- Keeping multiple batches in flight can raise device utilization and reduce tail queuing latency while increasing memory for resident activations and buffers.

#### Benchmark and Comparison Results

The December 1, 2026 rerun used Step-PP PR1 for PP and the branch merge base for the DP and TP baselines. <!-- PP 78a7d1a89, baselines 9b753874d --> Each topology used BF16, client concurrency 8, `max_num_seqs=1`, and one measured round of 16 requests after two warmup requests (two per DP2 replica). Seeds were `42 + request_index`. Throughput uses total round wall time. Timing includes VAE decoding and image postprocessing (`output_type="pil"`). Image validation and PNG writes run after timing ends.

- **Qwen-Image on 2× NVIDIA A100 80 GB PCIe (Dataset C mixed resolution: 4×512²/20 steps, 4×768²/20 steps, 7×1024²/25 steps, 1×1536²/35 steps)**

Timing ends when the controller receives the image-ready acknowledgement. DP2 routes requests round-robin across two independent replicas.

| Topology | PP batch cap | Throughput (req/s) | P50 (s) | P95 (s) | PP vs DP2 / TP2 (Throughput / P50 / P95) |
| --- | ---: | ---: | ---: | ---: | --- |
| **PP2** | 8 | 0.103936 | 68.158 | 108.896 | vs DP2 +15.29% / +85.87% / -19.50%, vs TP2 +22.48% / -24.38% / -4.50% |
| DP2 | — | 0.090152 | 36.669 | 135.276 | Baseline |
| TP2 | — | 0.084861 | 90.136 | 114.028 | Baseline |

- **Standalone HunyuanImage-3.0-Instruct DiT on 4× Ascend 910B1 (1024², 20 steps, guidance 0)**

BF16 weights exceed the 64 GiB HBM capacity of one Ascend 910B1 device, so TP4 serves as the four-device baseline. Timing covers engine submission through decoding and image postprocessing.

| Topology | PP batch cap | Throughput (req/s) | P50 (s) | P95 (s) | PP vs TP4 (Throughput / P50 / P95) |
| --- | ---: | ---: | ---: | ---: | --- |
| **PP4** | 4 | 0.244737 | 32.332 | 32.525 | +57.21% / -36.70% / -37.09% |
| **PP2×TP2** | 4 | 0.184397 | 40.295 | 49.940 | +18.45% / -21.11% / -3.41% |
| TP4 | — | 0.155678 | 51.076 | 51.704 | Baseline |

All six runs verified request seeds, image counts, and dimensions.

## 4. Correctness & Testing Plans

### Correctness Invariants

1. **Execution and retirement.** Each request has at most one in-flight step. A batch retires at `step_done` only at the head of the FIFO. Retirement restores capacity and makes the request eligible for scheduling again. Control RPCs that need a drain, synchronous KV operations, and engine shutdown first close submission and drain the entire FIFO.
2. **Cancellation and errors.** Aborting a request in a shared in-flight batch marks it for deferred cancellation. At FIFO retirement, the request becomes `FINISHED_ABORTED` and its normal output is discarded. A worker exception fails both the `entry` and `result` futures.
3. **Tensor and stream lifetimes.** `post_decode()` and `release_step_request()` drain pending send handles from non-terminal steps. All non-CPU send tensors record `torch.accelerator.current_stream(tensor.device)`.

### Test Plan

- **L1 CPU unit and contract tests.** The December 2 local run applied the release-cleanup patch and selected 21 modules with `-m 'core_model and cpu' -W error::pytest.PytestUnhandledThreadExceptionWarning`. It passed **804 tests**, with **11 deselected**. All four AR Diffusion release cases passed. Fault injection covered retirement of remaining requests, AR sessions, worker metadata and paged KV, and preservation of the original step exception. <!-- CPU checkout HEAD 78a7d1a89, plus the uncommitted release-cleanup patch -->
- **L1 follow-up.** Add a CLI and stage-config propagation check for `max_concurrent_batches` and run hosted CI.
- **L2 and L3 multi-device CUDA and Ascend tests.** The benchmark section reports December 1 decoded-image throughput and latency. Pending hardware checks cover paired same-seed outputs, peak memory, multiple in-flight batches with `max_num_seqs > 1`, real upstream KV replay, and request and resource cleanup after unexpected PP1 exit.

## 5. Open Questions & Discussions

1. **Concurrency limit and memory protection.** `max_concurrent_batches` accepts positive integers and defaults to `pipeline_parallel_size`. Should configurations far above that default emit a warning or enforce a static upper bound to guard against device out-of-memory errors?
2. **Documentation timing.** This PR updates the core design docs (`diffusion_runtime.md`, `pipeline_parallel.md`, `async_diffusion_output.md`), with the user guide and support matrix pending. Should the remaining user-facing docs land with this PR or in a follow-up PR?
3. **Model-level tolerances and baselines.** Should paired BF16 latents for Qwen-Image and HunyuanImage-3.0 use a common MSE or cosine threshold across Step-PP, PP×TP, and DP or TP comparisons? Another option is to require near-zero error for deterministic same-topology comparisons and ordinary BF16 tolerance across topology changes.

## 6. References

- **Existing vLLM-Omni design docs**
  - [Pipeline Parallel](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/pipeline_parallel.md)
  - [Diffusion Runtime](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/module/diffusion/diffusion_runtime.md)
  - [Async Diffusion Output](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/async_diffusion_output.md)
  - [Diffusion Continuous Batching](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/diffusion_continuous_batching.md)
- **Benchmark workload.** [Qwen-Image Serving Performance, Dataset C Mix-Resolution](https://github.com/vllm-project/vllm-omni/blob/main/benchmarks/diffusion/performance_dashboard/qwen_image_serving_performance.md#dataset-c-mix-resolution)
- **RFC and implementation links.** [RFC #11528](https://github.com/vllm-project/vllm-omni/issues/11528) · [Draft PR #11527](https://github.com/vllm-project/vllm-omni/pull/11527). Asynchronous non-blocking KV reception and unified Dense/Paged KV control-plane abstractions will be tracked under a separate RFC.
- **Related HunyuanImage-3.0 DiT PP work**
  - The open HunyuanImage-3.0 PP RFC covers model-level PP and microbatching by request and CFG branch in grouped `step_execution`. Its scope stops before two-phase asynchronous submission and cross-request in-flight scheduling. [RFC #4617](https://github.com/vllm-project/vllm-omni/issues/4617)
  - The corresponding implementation attempted DiT layer slicing and grouped step pipeline microbatching. It was closed on October 9, 2026 without merging. Discussion called for further work on the PP and grouped-execution abstractions. [PR #4618](https://github.com/vllm-project/vllm-omni/pull/4618)
  - An earlier implementation validated PP layer slicing and step execution in the no-CFG grouped-step case. It was closed on June 24, 2026 without merging. [PR #4625](https://github.com/vllm-project/vllm-omni/pull/4625)
  - HunyuanImage-3.0 grouped step batching merged as the non-PP foundation for those proposals. [PR #4041](https://github.com/vllm-project/vllm-omni/pull/4041)
  - The merged Wan 2.2 PP work and its closed RFC provide the general diffusion PP design. PR #4618 followed the layer slicing and `PipelineParallelMixin` approach. [PR #2322](https://github.com/vllm-project/vllm-omni/pull/2322) · [RFC #2363](https://github.com/vllm-project/vllm-omni/issues/2363)
- **Related real-time video work.** The Temporal PP and Stream Batch proposal focuses on video streaming throughput and time to first frame. It overlaps in step-wise diffusion execution and targets different models and scheduling contracts. [RFC #2280](https://github.com/vllm-project/vllm-omni/issues/2280)
