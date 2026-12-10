# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections.abc import Sequence
from functools import wraps
from os import environ
from typing import TYPE_CHECKING, Any

import torch
from vllm.logger import init_logger
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu_worker import AsyncIntermediateTensors

from vllm_omni.diffusion.distributed.cfg_parallel import (
    CFGParallelMixin,
    _slice_pred,
    _unwrap,
    _wrap,
)
from vllm_omni.diffusion.distributed.parallel_state import (
    get_cfg_group,
    get_classifier_free_guidance_rank,
    get_classifier_free_guidance_world_size,
    get_pipeline_parallel_world_size,
    get_pp_group,
    is_pipeline_first_stage,
    is_pipeline_last_stage,
)

if TYPE_CHECKING:
    from vllm.distributed.pp_transport.copy_engine import CopyEngineTransport

    from vllm_omni.diffusion.distributed.group_coordinator import PipelineGroupCoordinator
    from vllm_omni.diffusion.worker.utils import StepRequestState

logger = init_logger(__name__)


class AsyncLatents:
    """Transparent async wrapper returned by scheduler_step on rank 0.

    Wraps a pending ``irecv_tensor_dict`` and defers ``handle.wait()`` until the
    underlying tensor is actually consumed — either via attribute access
    (e.g. ``latents.to(dtype)``, ``latents.shape``) or via a torch operation
    (e.g. ``mask * latents``).  This keeps the first PP rank non-blocking after
    posting the receive, matching the async philosophy used everywhere else in
    the PP communication layer.
    """

    __slots__ = ("_tensor_dict", "_handles", "_postproc", "_tensor")

    def __init__(
        self,
        tensor_dict: dict[str, torch.Tensor],
        handles: list[torch.distributed.Work],
        postproc: list,
    ):
        self._tensor_dict = tensor_dict
        self._handles = handles
        self._postproc = postproc
        self._tensor: torch.Tensor | None = None

    def _resolve(self) -> torch.Tensor:
        if self._tensor is not None:
            return self._tensor
        for h in self._handles:
            h.wait()
        for fn in self._postproc:
            fn()
        self._tensor = self._tensor_dict["latents"]
        return self._tensor

    def resolve(self) -> torch.Tensor:
        """Resolve the receive explicitly at a transport drain boundary."""
        return self._resolve()

    # Attribute access (e.g. .shape, .to(), .dtype) delegates to the resolved tensor.
    def __getattr__(self, name: str):
        return getattr(self._resolve(), name)

    # Torch function protocol: any torch op involving an AsyncLatents resolves it first.
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}

        def _unwrap(x):
            if isinstance(x, AsyncLatents):
                return x._resolve()
            if isinstance(x, (list, tuple)):
                return type(x)(_unwrap(item) for item in x)  # type(x) return the class of x to preserve its type
            return x

        args = tuple(_unwrap(a) for a in args)
        kwargs = {k: _unwrap(v) for k, v in kwargs.items()}
        return func(*args, **kwargs)


class PipelineParallelMixin("CFGParallelMixin" if TYPE_CHECKING else object):  # type: ignore[misc,valid-type]
    """
    Mixin providing Pipeline Parallelism for diffusion pipelines.

    Extends CFGParallelMixin: the PP-aware ``predict_noise_maybe_with_cfg`` /
    ``scheduler_step_maybe_with_cfg`` overrides delegate to the CFG versions via
    ``super()``, so hosts must list this mixin before CFGParallelMixin
    (enforced in ``__init_subclass__``). The base is only declared under
    TYPE_CHECKING to keep the runtime import graph unchanged.

    All PP ranks run the full denoising loop in `forward()`.
    `predict_noise_maybe_with_cfg` and `scheduler_step_maybe_with_cfg` encapsulate all inter-rank communication.

    Communication pattern per denoising step:
      Forward chain : rank 0 → 1 → … → N-1  via the selected forward transport
      Next timestep : last rank → rank 0     via async isend/irecv (AsyncLatents)

    Only rank 0 needs updated latents for the next forward pass start.

    For sequential CFG (cfg_parallel_size=1) with PP, two full forward chains are
    executed — one for the positive pass and one for the negative pass — so that each
    PP stage operates on the correct encoder_hidden_states.
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        from vllm_omni.diffusion.distributed.cfg_parallel import CFGParallelMixin

        if not issubclass(cls, CFGParallelMixin):
            raise TypeError(
                f"{cls.__name__} inherits PipelineParallelMixin but not CFGParallelMixin. "
                "Pipeline Parallelism requires CFGParallelMixin for predict_noise(), "
                "predict_noise_maybe_with_cfg(), scheduler_step_maybe_with_cfg(), and combine_cfg_noise(). "
                "Add CFGParallelMixin to the base classes of your pipeline."
            )
        mro = cls.mro()
        if mro.index(PipelineParallelMixin) > mro.index(CFGParallelMixin):
            raise TypeError(
                f"{cls.__name__} must inherit PipelineParallelMixin before CFGParallelMixin so MRO selects "
                f"PP-aware predict/scheduler wrappers and their `super()` calls delegate to CFGParallelMixin."
            )

        init = cls.__dict__.get("__init__")
        if callable(init):

            @wraps(init)
            def wrapped_init(self, *args: Any, **kwargs: Any) -> None:
                init(self, *args, **kwargs)
                vae = getattr(self, "vae", None)
                if vae is not None and hasattr(vae, "decode"):
                    self._wrapped_vae_decode()

            cls.__init__ = wrapped_init  # type: ignore[method-assign]

        diffuse = cls.__dict__.get("diffuse")
        if callable(diffuse):

            @wraps(diffuse)
            def wrapped_diffuse(self, *args: Any, **kwargs: Any) -> Any:
                try:
                    latents = diffuse(self, *args, **kwargs)
                    if isinstance(latents, AsyncLatents):
                        latents = torch.as_tensor(latents)  # avoid copying
                    return latents
                finally:
                    self._sync_pp_send()

            cls.diffuse = wrapped_diffuse  # type: ignore[method-assign]

    if TYPE_CHECKING:
        # Provided by the concrete pipeline host (checked in __init_subclass__).
        vae: Any

    supports_pp_copy_engine = False
    if TYPE_CHECKING:
        _pp_copy_engine: "CopyEngineTransport | None" = None
    else:
        _pp_copy_engine = None
    _pp_copy_engine_max_rows: int

    def _pp_intermediate_token_counts(self, kwargs: dict[str, Any]) -> dict[str, int]:
        raise NotImplementedError

    def _get_pp_copy_engine(self, pp_group: "PipelineGroupCoordinator") -> "CopyEngineTransport | None":
        if self._pp_copy_engine is not None or environ.get("VLLM_PP_TRANSPORT") != "copy_engine":
            return self._pp_copy_engine

        try:
            from vllm.distributed.pp_transport import create_pp_transport
            from vllm.distributed.pp_transport.copy_engine import CopyEngineTransport
        except ModuleNotFoundError as exc:
            if exc.name != "vllm.distributed.pp_transport":
                raise
            raise RuntimeError("VLLM_PP_TRANSPORT=copy_engine requires a vLLM build with CopyEngineTransport") from exc

        from vllm_omni.diffusion.forward_context import get_forward_context

        ctx = get_forward_context()
        config = ctx.omni_diffusion_config
        assert config is not None and ctx.vllm_config is not None
        if not self.supports_pp_copy_engine:
            raise ValueError(f"{type(self).__name__} does not support CopyEngineTransport for diffusion PP")
        if config.max_num_batched_tokens is None or config.max_num_batched_tokens <= 0:
            raise ValueError("CopyEngineTransport requires positive max_num_batched_tokens for diffusion PP buffers")

        persistent = None
        allocation_error = None
        try:
            if not pp_group.is_first_rank:
                persistent = self.transformer.make_empty_intermediate_tensors(
                    config.max_num_batched_tokens, config.dtype, pp_group.device
                )
        except Exception as exc:
            allocation_error = exc
        errors: list[str | None] = [None] * pp_group.world_size
        torch.distributed.all_gather_object(
            errors,
            None if allocation_error is None else repr(allocation_error),
            group=pp_group.cpu_group,
        )
        if any(errors):
            raise RuntimeError(f"Failed to allocate PP intermediate buffers: {errors}") from allocation_error
        transport = create_pp_transport(ctx.vllm_config, persistent)
        assert isinstance(transport, CopyEngineTransport)
        self._pp_copy_engine = transport
        self._pp_copy_engine_max_rows = config.max_num_batched_tokens
        return self._pp_copy_engine

    def _wrapped_vae_decode(self) -> None:
        vae, orig_decode = self.vae, self.vae.decode

        @wraps(orig_decode)
        def wrapped_decode(z: torch.Tensor, *args: Any, **kwargs: Any):
            if hasattr(vae, "is_distributed_enabled") and vae.is_distributed_enabled():
                # Middle ranks (world size 3 or more) hold stale latents after the denoising loop.
                # Broadcast from rank 0 so every rank splits identical tiles.
                if get_pipeline_parallel_world_size() > 2:
                    z = get_pp_group().broadcast(z, src=0)
                return orig_decode(z, *args, **kwargs)
            elif (
                is_pipeline_last_stage()
                if getattr(getattr(self, "od_config", None), "step_execution", False)
                else is_pipeline_first_stage()
            ):
                return orig_decode(z, *args, **kwargs)
            return (None,)  # decoder returns a tuple

        self.vae.decode = wrapped_decode

    @property
    def _pp_send_work(self) -> list[Any]:
        if not hasattr(self, "_pp_send_work_list"):
            self._pp_send_work_list: list[Any] = []
        return self._pp_send_work_list

    @_pp_send_work.setter
    def _pp_send_work(self, work: list[Any]) -> None:
        self._pp_send_work_list = work

    @property
    def _step_pp_async(self) -> bool:
        return bool(
            getattr(getattr(self, "od_config", None), "step_execution", False)
            and getattr(self, "supports_step_pipeline_parallel", False)
        )

    def _prune_pp_send_work(self) -> None:
        self._pp_send_work = [work for work in self._pp_send_work if not work.is_completed()]

    def _sync_pp_send(self) -> None:
        """
        Wait on all pending non-blocking PP sends.

        Must be called after the denoising loop so that the isend handles
        from the last iteration are completed before any subsequent
        collective (e.g. VAE decode broadcast) or tensor reuse.
        """
        pending, self._pp_send_work = self._pp_send_work, []
        transport = self._pp_copy_engine
        first_error: Exception | None = None
        if transport is not None and getattr(transport, "peer_done", None) is not None:
            try:
                # The upstream transport protects its staging buffer with this event.
                transport.peer_done.wait()
            except Exception as exc:
                first_error = exc
            pending.extend(work for work, _ in transport.pending)
            transport.pending.clear()
        for handle in pending:
            try:
                handle.wait()
            except Exception as exc:  # noqa: BLE001 - drain remaining send handles
                if first_error is None:
                    first_error = exc
                else:
                    logger.exception("Additional error waiting on PP send handle")
        if first_error is not None:
            raise first_error

    def _forward_pp_branch(
        self,
        branch: str,
        kwargs: dict[str, Any] | None,
        pp_group: "PipelineGroupCoordinator",
        transport: "CopyEngineTransport | None",
        intermediate: IntermediateTensors | None,
    ) -> Any:
        """Consume one branch and release its receive buffer before reuse."""
        if transport is not None and not pp_group.is_first_rank:
            intermediate = transport.recv(pp_group)
        try:
            result = self._predict_noise_for_cfg_branch(
                branch, None if kwargs is None else {**kwargs, "intermediate_tensors": intermediate}
            )
        finally:
            if transport is not None and intermediate is not None:
                _ = intermediate.tensors
        if pp_group.is_last_rank:
            return result

        assert isinstance(result, IntermediateTensors)
        if transport is not None:
            tensors = {key: tensor.reshape(-1, tensor.shape[-1]) for key, tensor in result.tensors.items()}
            transport.send(tensors, pp_group)
        else:
            if self._step_pp_async:
                self._prune_pp_send_work()
            self._pp_send_work.extend(
                pp_group.isend_tensor_dict(result.tensors, nonblocking_metadata=self._step_pp_async)
            )
        return None

    @staticmethod
    def resolve_step_inputs(state: "StepRequestState") -> None:
        """Resolve this request's feedback when the next step consumes it."""
        latents = getattr(state, "latents", None)
        if isinstance(latents, AsyncLatents):
            state.latents = latents.resolve()

    @staticmethod
    def can_repack_step_latents(states: Sequence["StepRequestState"]) -> bool:
        """Allow repacking at the step tail only if it cannot wait for feedback."""
        return not any(isinstance(state.latents, AsyncLatents) for state in states)

    def release_step_request(self, state: "StepRequestState") -> None:
        """Drain unused feedback and outstanding sends before retiring a request."""
        try:
            self.resolve_step_inputs(state)
        except Exception:
            try:
                self._sync_pp_send()
            except Exception:
                logger.exception("Additional error draining PP sends for %s", state.request_id)
            raise
        self._sync_pp_send()

    def predict_noise_maybe_with_cfg(
        self,
        do_true_cfg: bool,
        true_cfg_scale: float,
        positive_kwargs: dict[str, Any],
        negative_kwargs: dict[str, Any] | None,
        cfg_normalize: bool = True,
        output_slice: int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...] | None:
        """
        Drop-in replacement for predict_noise_maybe_with_cfg that also handles PP.

        Supports three modes:
          - PP only, sequential CFG: both branches (cond and uncond) run through this PP pipeline.
            This doubles communication volume per denoising step compared to PP + CFG-parallel.
          - PP + CFG-parallel: each PP pipeline carries one branch. The last PP
            rank all-gathers across the CFG group and combines, mirroring
            CFGParallelMixin.predict_noise_maybe_with_cfg exactly.
          - PP only, no CFG: cond branch only.

        Also sets ``self.transformer.do_true_cfg`` (via CFGParallelMixin) before
        predicting, matching the non-PP CFG helper path for TeaCache.

        Returns:
            noise_pred on the last PP rank (all CFG ranks when CFG-parallel is active).
            None on all other ranks.
        """
        if get_pipeline_parallel_world_size() == 1:
            return super().predict_noise_maybe_with_cfg(
                do_true_cfg, true_cfg_scale, positive_kwargs, negative_kwargs, cfg_normalize, output_slice
            )

        CFGParallelMixin._set_transformer_do_true_cfg(self, do_true_cfg)

        step_pp_async = self._step_pp_async
        if not step_pp_async:
            self._sync_pp_send()

        pp_group = get_pp_group()
        transport = self._get_pp_copy_engine(pp_group)

        if transport is not None:
            # Every rank checks both branches before any PP receive or CFG collective.
            for branch_kwargs in (positive_kwargs, negative_kwargs if do_true_cfg else None):
                if branch_kwargs is None:
                    continue
                for key, count in self._pp_intermediate_token_counts(branch_kwargs).items():
                    if count > self._pp_copy_engine_max_rows:
                        raise ValueError(
                            f"PP tensor {key!r} has {count} rows, exceeding "
                            f"max_num_batched_tokens={self._pp_copy_engine_max_rows}"
                        )

        cfg_parallel_ready = do_true_cfg and get_classifier_free_guidance_world_size() > 1
        if cfg_parallel_ready:
            # Each PP pipeline carries exactly one CFG branch determined by cfg_rank.
            branch_name = "positive" if get_classifier_free_guidance_rank() == 0 else "negative"
            all_branches: list[tuple[str, dict[str, Any] | None]] = [
                (branch_name, positive_kwargs if branch_name == "positive" else negative_kwargs)
            ]
        else:
            # Sequential CFG (or no CFG): this PP pipeline handles all branches.
            all_branches = [("positive", positive_kwargs)]
            if do_true_cfg:
                all_branches.append(("negative", negative_kwargs))

        intermediates: list[IntermediateTensors | None] = [None] * len(all_branches)
        if transport is None and not pp_group.is_first_rank:
            intermediates = [AsyncIntermediateTensors(*pp_group.irecv_tensor_dict()) for _ in all_branches]
        noise_preds = [
            self._forward_pp_branch(branch, kwargs, pp_group, transport, intermediate)
            for (branch, kwargs), intermediate in zip(all_branches, intermediates)
        ]
        if not pp_group.is_last_rank:
            return None

        if cfg_parallel_ready:
            # All-gather the single-branch prediction across the CFG group and combine
            # on all CFG ranks so every last PP rank has an identical noise_pred.
            local_pred = _wrap(noise_preds[0])
            if output_slice is not None:
                local_pred = _slice_pred(local_pred, output_slice)
            gathered = [get_cfg_group().all_gather(p, separate_tensors=True) for p in local_pred]
            positive_noise_pred = tuple(g[0] for g in gathered)
            negative_noise_pred = tuple(g[1] for g in gathered)
            return self.combine_cfg_noise(positive_noise_pred, negative_noise_pred, true_cfg_scale, cfg_normalize)

        # Sequential CFG or no-CFG path.
        if do_true_cfg:
            pos = _wrap(noise_preds[0])
            neg = _wrap(noise_preds[1])
            if output_slice is not None:
                pos = _slice_pred(pos, output_slice)
                neg = _slice_pred(neg, output_slice)
            return self.combine_cfg_noise(pos, neg, true_cfg_scale, cfg_normalize)
        pred = noise_preds[0]
        if output_slice is not None:
            pred = _unwrap(_slice_pred(_wrap(pred), output_slice))
        return pred

    def scheduler_step_maybe_with_cfg(
        self,
        noise_pred: torch.Tensor | tuple[torch.Tensor, ...] | None,
        t: torch.Tensor | tuple[torch.Tensor, ...],
        latents: torch.Tensor | tuple[torch.Tensor, ...] | AsyncLatents,
        do_true_cfg: bool,
        per_request_scheduler: Any | None = None,
        generator: torch.Generator | None = None,
        *,
        feedback_required: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, ...] | AsyncLatents:
        """
        Drop-in replacement for scheduler_step_maybe_with_cfg that also handles PP.

        Only the last rank runs the scheduler (it already has noise_pred); the result
        is sent to rank 0 which needs it for the next forward pass.

        Returns a ``AsyncLatents`` on rank 0 that transparently defers
        ``handle.wait()`` until the tensor is actually consumed (via attribute
        access or a torch operation), keeping the rank non-blocking after the
        ``irecv`` is posted. Step pipelines whose final decode runs on the last
        stage can set ``feedback_required=False`` when no next step consumes the
        updated latents. Both ends then omit that unused transfer; existing
        communication still drains normally at request retirement.
        """
        if get_pipeline_parallel_world_size() == 1:
            return super().scheduler_step_maybe_with_cfg(
                noise_pred, t, latents, do_true_cfg, per_request_scheduler, generator
            )

        pp_group = get_pp_group()
        step_pp_async = self._step_pp_async
        if pp_group.is_last_rank:
            latents = super().scheduler_step_maybe_with_cfg(
                noise_pred, t, latents, do_true_cfg, per_request_scheduler, generator
            )
            if step_pp_async and not feedback_required:
                return latents
            if step_pp_async and isinstance(latents, torch.Tensor):
                feedback_work = pp_group.isend_tensor(latents, dst=0)
            else:
                feedback_work = pp_group.isend_tensor_dict({"latents": latents}, dst=0)
            if step_pp_async:
                self._prune_pp_send_work()
                self._pp_send_work.extend(feedback_work)
            else:
                self._pp_send_work = feedback_work
        elif pp_group.is_first_rank:
            if step_pp_async and not feedback_required:
                return latents
            if step_pp_async and isinstance(latents, AsyncLatents):
                latents = latents.resolve()
            if step_pp_async and isinstance(latents, torch.Tensor):
                received_latents = torch.empty_like(latents)
                feedback_handles = pp_group.irecv_tensor(
                    received_latents,
                    src=pp_group.world_size - 1,
                )
                latents = AsyncLatents({"latents": received_latents}, feedback_handles, [])
            else:
                latents = AsyncLatents(*pp_group.irecv_tensor_dict(src=pp_group.world_size - 1))
        return latents
