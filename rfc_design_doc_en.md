# Feature Design Doc: Asynchronous Diffusion Step Pipeline Parallelism

## 1. Overview

This design introduces a **two-phase asynchronous execution and control-plane contract** to the vLLM-Omni diffusion runtime for multi-stage pipeline parallelism with `step_execution=True` (Step-PP). Separating entry-stage readiness (`pp0_done`) from final-stage completion (`step_done`) lets `PP0` accept the next batch as soon as its local layers finish and activation sends start, while preserving strict FIFO ordering and existing synchronous KV reception contracts.

Combined with per-batch compatibility checks and continuation priority, `pp0_done` turns `max_concurrent_batches` from a rigid concurrency target into an **elastic buffering cap**: the runtime can admit a compatible short batch on demand while a slower batch runs downstream—avoiding `PP0` bubbles under mixed-resolution traffic without eagerly filling all slots and inflating per-request latency.

Related infrastructure baselines: [Pipeline Parallel](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/pipeline_parallel.md) · [Diffusion Runtime](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/module/diffusion/diffusion_runtime.md) · [Async Diffusion Output](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/async_diffusion_output.md)

## 2. Scope & Objectives

### Goals

1. **Two-phase asynchronous Step-PP:** For `MultiprocDiffusionExecutor` with `step_execution=True`, `pipeline_parallel_size > 1`, and pipelines declaring `supports_step_pipeline_parallel = True`, allow `PP0` to admit the next compatible batch before downstream stages finish. Preserve strict FIFO submission/retirement, configurable `max_concurrent_batches`, per-batch compatibility checks, control-plane/KV/shutdown drains, and deferred cancellation for shared in-flight batches. Support Qwen-Image, HunyuanImage-3.0 DiT `gen_image` (including `PP×TP`), and MixFusion × PP on CUDA and Ascend NPU.
2. **Preserve synchronous KV compatibility:** Maintain synchronous Legacy KV `PP×TP` consensus and `pp_group` broadcast from `PP0` (skipping distribution when unneeded) and keep synchronous Native paged KV drains progressing cleanly under Step-PP.
3. **Correctness and verification:** Paired latents and decoded images under matching seed, steps, and precision must match baselines within normal floating-point tolerance (no structural BF16 drift); CPU regressions must pass under `-W error::pytest.PytestUnhandledThreadExceptionWarning`; multi-device acceptance covers completion, abort, pause/resume, and clean/fault shutdown.

### Non-Goals

- **`RayDiffusionExecutor` support:** The two-phase `PipelineStepFutures` and local `MessageQueue` result pump target `MultiprocDiffusionExecutor`.
- **HunyuanImage-3.0 PP outside `gen_image`:** For example, the AR generation branch is out of scope.
- **Asynchronous non-blocking KV reception and unified Dense/Paged KV control-plane refactoring:** Spans `omni_connectors`, multi-reader SHM ownership, and unifying diverging Legacy/Native control planes; deferred to a separate RFC.

## 3. Design

### Architecture

The design spans four layers:

- **Engine and scheduler (`DiffusionEngine`, `BaseScheduler`, `StepScheduler`):**
  - `DiffusionEngine._busy_loop()` switches Step-PP from blocking `execute_step()` to `submit_step()` backed by an in-flight FIFO (`_pending_batches`). Submission is gated by `pp0_done`, `max_concurrent_batches`, and the drain gate; retirement waits for `step_done` strictly at the FIFO head.
  - With `step_pp_enabled=True`, `StepScheduler` internally tracks and excludes in-flight requests, checks sampling parameters, `mixfusion_info`, and step phase compatibility within the candidate batch only, and scales resident capacity to `max_num_seqs * max_concurrent_batches`.
- **Executor and IPC (`DiffusionExecutor`, `MultiprocDiffusionExecutor`, `RpcReply`):**
  - `_start_result_pump()` runs `_result_pump()` threads as sole consumers of `_result_mq` / `_result_mqs`, disabling idle spinning (`busy_loop_s = 0.0`) on local Step-PP result queues so workers wake the engine via events.
  - Each step registers two role RPC IDs—`entry` (entry-stage leader) and `result` (final-stage leader)—supporting `PP×TP` naturally without per-rank barriers.
- **Worker and model runtime (`WorkerProc`, `DiffusionModelRunner`, `PipelineParallelMixin`):**
  - The entry-stage leader sends the `entry` reply after PP0 forward, non-blocking activation send, and posting async receive for the next latent; all ranks continue processing subsequent broadcast batches in FIFO order.
  - The final-stage leader runs local layers, `step_scheduler`, and (on terminal steps) non-distributed VAE `post_decode()`, then replies immediately, offloads D2H/SHM packing to a background side stream (all-terminal non-streaming), or defers the reply behind a device event (non-terminal).
- **Distributed transport and synchronous KV compatibility (`GroupCoordinator`, `OmniKVTransferManager`):**
  - Adds non-blocking Gloo metadata sends (`_PendingSend`) and async fixed-shape latent sends/receives (`isend_tensor` / `irecv_tensor`), recording `torch.accelerator.current_stream(tensor.device)` for all non-CPU send tensors.
  - Adds synchronous Legacy KV `pp_group` broadcast after `PP0` TP-group consensus under `PP×TP` and an early-return guard when no KV transfer is required.

#### Data Flow: Asynchronous Step-PP

The sequence below shows a non-terminal denoising step on PP4 for disjoint batches A and B. Activations flow downstream and the final stage asynchronously returns the updated latent to `PP0`. The engine may submit B upon `pp0_done(A)` and retires A once `step_done(A)` resolves at the FIFO head (terminal steps include decoding and output packing). `PP0` waits for the returned latent before reading it or releasing request state.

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

#### Mixed-Resolution Scheduling and Continuation Priority

Under mixed-resolution workloads where per-step latencies vary sharply across batches, `pp0_done` decouples **entry-stage readiness** from **the maximum in-flight buffering cap (`max_concurrent_batches`)**:

| Scheduling policy | In-flight cap | Behavior under mixed-resolution traffic |
| --- | --- | --- |
| `step_done`-only (conventional fixed window) | `= PP stages` | A short batch queues behind a slower batch downstream and fills all slots, leaving `PP0` idle |
| `step_done`-only (raised fixed cap) | `> PP stages` | Cannot tell when `PP0` is free; eagerly fills all slots on arrival, disrupting continuation and inflating latency/memory |
| **`pp0_done` + elastic cap + continuation priority (this design)** | Elastic headroom | Dispatches one batch only on `pp0_done`; selects retired running requests first and admits a compatible new request only to fill `PP0` gaps |

The PP2 simulation below (one request per batch, omitting communication and decoding) illustrates the effect: raising the cap from 2 to 4 lets `pp0_done` pull in `C1` and `D1` on demand to fill the `PP0` gap and prioritize `A2` immediately when `A1` retires, cutting total time from 25 to 20 units.

![Simulated PP2 timeline: cap 2 leaves PP0 idle from time 5 to 8; cap 4 fills the gap with C1 and D1 on demand and reduces total time from 25 to 20.](figures/mixed-resolution-capacity.png)

The figure below shows a Dataset C local stage-compute trace for Qwen-Image PP2 with client concurrency 8 and `max_concurrent_batches=8` (370 local compute intervals per CFG pass on each rank). Even with the cap set to 8, `pp0_done`-driven dispatch and continuation priority saturate both ranks with just three concurrent requests (`q0–q2`) in steady state, admitting `q3`, `q4`, and `q5` on demand only as earlier requests free slots—confirming that elastic headroom does not blindly inflate active concurrency.

![Qwen-Image PP2 stage compute on rank 0 and rank 1: steady state runs only q0–q2 despite a cap of 8, admitting q3–q5 on demand as slots open.](figures/qwen-pp2-continuation-priority.png)

### API & Interface Changes

| Component | Symbols | Contract |
| --- | --- | --- |
| Config and CLI | `OmniDiffusionConfig.max_concurrent_batches`, `_DiffusionConfigProjection.max_concurrent_batches`, `OmniEngineArgs.max_concurrent_batches`, `--max-concurrent-batches` | Strict positive integer (`>= 1`, excluding `bool`); `None` defaults to `parallel_config.pipeline_parallel_size`. |
| IPC | `RpcReply(rpc_id, result, error)` | Routes replies by role; when a side stream is supplied, packs all device tensors into SHM (at least 1 byte for empty tensors) to avoid default-stream D2H during queue pickling. |
| Executor | `PipelineStepFutures(pp0_done, step_done)`, `DiffusionExecutor.supports_async_step_pp`, `DiffusionExecutor.submit_step()`, `MultiprocDiffusionExecutor.execute_step()` | `submit_step` registers `entry` and `result` RPC IDs and settles any unresolved `pp0_done` on error or `step_done` completion; Step-PP result pump uses `busy_loop_s = 0.0`. |
| Engine and scheduler | `DiffusionEngine._pipeline_async_enabled`, `_resolve_pipeline_async_enabled()`, `_submit_pipeline_batch()`, `_drain_pending_batches()`, `StepScheduler.step_pp_enabled`, `BaseScheduler.max_num_resident_reqs` | Requires `STEP_BATCH`, `executor.supports_async_step_pp`, `PP > 1`, and `supports_step_pipeline_parallel`; fails fast at init if `vae_patch_parallel_size > 1`; enforces per-batch compatibility, FIFO retirement, and deferred abort. |
| Distributed transport | `GroupCoordinator.isend_tensor_dict(..., nonblocking_metadata=True)`, `_PendingSend`, `isend_tensor()`, `irecv_tensor()`, `PipelineParallelMixin.release_step_request()`, `supports_step_pipeline_parallel` | Records `torch.accelerator.current_stream(tensor.device)` for non-CPU send tensors; final stage runs non-distributed VAE decoding in Step mode; `feedback_required=False` skips final latent return while preserving earlier send drains. |
| Worker and runner | `WorkerProc` role routing and background output, non-terminal device-event replies, terminal-step `AsyncLatents` handling | Errors fan out across `rpc_ids`; streaming and mixed batches keep synchronous output; release failures still retire remaining requests and send handles before re-raising. |
| Models and MixFusion | `QwenImagePipeline.supports_step_pipeline_parallel = True`, `HunyuanImage3Pipeline.supports_step_pipeline_parallel = True`, `MixFusionRootHook`, `MixFusionDriver` | Qwen-Image guards `txt_norm`/`txt_in` on stage 0 (Edit/EditPlus/Layered reject `PP > 1`); Hunyuan PP covers `gen_image` (including `PP×TP`); MixFusion reduces failure flags within the in-stage TP group when `PP > 1`. |

### Key Technical Decisions

1. **Use role-based `RpcReply` (`entry` / `result`) and two-phase `PipelineStepFutures` (`pp0_done` / `step_done`) instead of per-rank barriers or `step_done`-only fixed concurrency.**
   - **Rationale:** FIFO broadcasts keep intermediate stages and TP ranks ordered with just two role replies per step; adding `pp0_done` avoids both small-cap `PP0` bubbles and large-cap eager over-admission under mixed-resolution traffic (see scheduling analysis above).
2. **Enforce strict FIFO submission/retirement and deferred cancellation for shared in-flight batches.**
   - **Rationale:** Stages execute broadcast batches in FIFO order, so out-of-order retirement would desync step state and downstream activations; deferring abort until FIFO-head retirement marks requests `FINISHED_ABORTED` safely without freeing state still referenced by workers.
3. **Scope scheduling compatibility checks to each submitted batch when `step_pp_enabled=True`.**
   - **Rationale:** A global check across all resident requests would serialize heterogeneous workloads across stages; per-batch checks preserve intra-batch shape and fusion compatibility while enabling heterogeneous batches in flight.
4. **Defer non-terminal `result` replies via background device events and pack all-terminal non-streaming device tensors into SHM on a side stream.**
   - **Rationale:** Inline synchronization would stall the final-stage worker from starting the next broadcast batch, and inline pickling of small device tensors can trigger default-stream D2H copies.
5. **Keep synchronous KV contracts in Step-PP and defer asynchronous KV reception plus Dense/Paged unification to a separate RFC.**
   - **Rationale:** Legacy dense KV and Native paged KV differ widely across scheduling, transport, and storage management; separating them keeps this RFC self-contained while ensuring `PP×TP` synchronous KV correctness.

### Dependencies & Risks

- **Cross-platform stream lifetimes:** A CUDA-only stream guard would miss Ascend NPU send tensors and risk premature storage reuse; all non-CPU send tensors now record `torch.accelerator.current_stream(tensor.device)`.
- **Device memory pressure:** Up to `max_num_seqs * max_concurrent_batches` requests can retain intermediate state simultaneously; the conservative default `pipeline_parallel_size` should be raised only with peak-memory headroom.
- **Remaining closure work:** Hosted Buildkite CI pass, multi-device synchronous KV replay with real upstream KV across `PP×TP` ranks, and an Ascend Hunyuan regression pass once a `vLLM 0.35.0` Ascend container is available (unexpected `PP1` `SIGTERM`/`SIGKILL` cleanup and all 9 design/user docs are now completed in the implementation PR).

### Performance

#### Performance Trade-offs

- **vs. TP / SP+EP:** PP replaces frequent intra-layer collectives with asynchronous stage-boundary activation sends and lightweight latent returns, requiring concurrency `>= pipeline_parallel_size` to fill the pipeline; single requests see no intra-layer speedup.
- **vs. DLO:** When weights fit across devices by layer, PP avoids per-step H2D/AllGather weight streaming at BS 1–4 without assembling homogeneous waves; when memory-bound or scaled to BS 8, DLO keeps lower device memory and leads in throughput.
- **vs. DP and `PP×TP`:** PP shards weights roughly linearly across stages to fit models that exceed one device and composes with in-stage TP (`PP×TP`) to trade latency against throughput.
- **Cost:** Concurrent in-flight microbatches increase resident activation memory (Hunyuan BS 8 OOMs during warmup on 64 GiB devices) and include intra-pipeline queueing in low-concurrency latency measurements.

#### Benchmark and Comparison Results

The tables below report decoded-image (`output_type="pil"`) benchmarks for Qwen-Image and HunyuanImage-3.0-Instruct. Throughput is total logical image requests divided by measured round wall time; timing includes VAE decoding and image postprocessing, while image validation and PNG writes run after timing ends.

- **Qwen-Image on 2× NVIDIA A100 80 GB PCIe (Dataset C mixed resolution: 4×512²/20 steps, 4×768²/20 steps, 7×1024²/25 steps, 1×1536²/35 steps)** (same 2× A100 host and `vLLM 0.35.0` environment comparing candidate `0f61a2b439` against merge-base `5b4685dcf6`, BF16, client concurrency 8, `max_num_seqs=1`, 1 round of 16 requests after 2 warmups; timing ends at controller image-ready acknowledgement; DP2 routes round-robin across two replicas):

| Topology | PP batch cap | Throughput (req/s) | P50 (s) | P95 (s) | Peak GPU0 / GPU1 (MiB) | PP vs DP2 / TP2 (Throughput / P50 / P95) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **PP2** | 4 | **0.107195** | 67.774 | **99.212** | **39,849 / 49,107** | vs DP2 **+18.68%** / +85.02% / **-26.55%**, vs TP2 **+20.00%** / **-21.28%** / **-8.52%** |
| DP2 | — | 0.090322 | 36.630 | 135.066 | 69,097 / 59,959 | Baseline |
| TP2 | — | 0.089330 | 86.096 | 108.454 | 49,143 / 49,143 | Baseline |

Paired output parity: `PP2` vs `DP2` achieved **16/16 bit-exact matches** (`max_abs=0`, `RMSE=0.0`, `cosine=1.000000`), and `PP2` vs `TP2` showed observed BF16 numerical differences (`cosine 0.9699–0.9996`; root cause not separately attributed). Decoded PNGs and raw records are archived in [evidence/README.md](evidence/README.md).

- **Standalone HunyuanImage-3.0-Instruct DiT on 4× Ascend 910B1 (1024², 20 steps, guidance 0, VAE BS=1)** (BF16 weights exceed one 64 GiB 910B1 device; 18-point batch-size matrix on the same host with BF16, `TORCH_SDPA`, and matched branch base and `vLLM 0.34.0+empty` container, two measured rounds per point; PP4 kept 4 concurrent microbatches and PP2×TP2 kept 2 with 32 microbatches/round; TP4, SP4×EP4, and DLO DP4 submitted batches or waves serially with 16 batches or full waves/round):

| BS | Topology | Throughput (req/s) | P50 / P95 (s) | Peak Alloc / Resv (GiB) | Throughput vs same-BS baselines |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | **PP4 (C4)** | **0.245013** | 16.230 / 16.338 | 50.14 / 52.53 | **+69.5%** vs TP4, **+95.0%** vs SP4×EP4, **3.38×** vs DLO |
| 1 | **PP2×TP2 (C2)** | 0.180789 | 11.035 / 11.127 | 49.75 / 54.53 | +25.1% vs TP4 |
| 1 | TP4 | 0.144511 | 6.893 / 7.128 | 49.82 / 53.90 | Baseline |
| 1 | SP4×EP4 | 0.125666 | 7.864 / 8.167 | 54.69 / 57.41 | -13.0% vs TP4 |
| 1 | DLO DP4 | 0.072430 | 55.314 / 55.855 | 23.34 / 33.56 | -49.9% vs TP4 |
| 2 | **PP4 (C4)** | **0.283256** | 28.112 / 28.121 | 50.25 / 54.55 | **+71.9%** vs TP4, **+86.6%** vs SP4×EP4, **1.96×** vs DLO |
| 2 | **PP2×TP2 (C2)** | 0.200624 | 19.905 / 19.935 | 49.81 / 54.54 | +21.8% vs TP4 |
| 2 | TP4 | 0.164761 | 12.189 / 12.303 | 49.89 / 53.88 | Baseline |
| 2 | SP4×EP4 | 0.151773 | 13.082 / 13.436 | 54.76 / 57.39 | -7.9% vs TP4 |
| 2 | DLO DP4 | 0.144218 | 55.299 / 56.441 | 23.37 / 33.40 | -12.5% vs TP4 |
| 4 | **PP4 (C4)** | **0.297059** | 53.605 / 53.654 | 56.86 / 58.28 | **+65.1%** vs TP4, **+78.7%** vs SP4×EP4, **1.13×** vs DLO |
| 4 | **PP2×TP2 (C2)** | 0.208848 | 38.220 / 38.414 | 50.23 / 54.92 | +16.0% vs TP4 |
| 4 | TP4 | 0.179979 | 22.332 / 22.352 | 50.01 / 53.37 | Baseline |
| 4 | SP4×EP4 | 0.166277 | 24.146 / 24.358 | 54.88 / 57.38 | -7.6% vs TP4 |
| 4 | DLO DP4 | 0.262897 | 60.845 / 61.482 | 23.42 / 32.13 | +46.1% vs TP4 |
| 8 | **PP4 (C4) / PP2×TP2 (C2)** | OOM (warmup) | — | 51.67 / 57.59 (PP4)<br>53.97 / 58.52 (PP2×TP2) | Exceeds 64 GiB headroom at fixed C4/C2 |
| 8 | DLO DP4 | **0.317104** | 100.900 / 101.060 | 23.53 / 29.71 | 32-image wave; offline large-wave upper bound |

- **PP4 advantages and boundary:** Across BS 1–4, PP4 leads throughput (`+65.1%–71.9%` vs TP4, `+78.7%–95.0%` vs SP4×EP4, `1.13×–3.38×` vs DLO) with lower latency than DLO waves and no homogeneous wave-packing constraint; `PP2×TP2` offers a lower-latency middle point (`+16.0%–25.1%` vs TP4). At BS 8, PP4/PP2×TP2 OOM during warmup on 64 GiB devices, whereas DLO DP4 reaches `0.317104 req/s` with lower memory residency.
- **Latency accounting and low-concurrency queueing:** P50/P95 are measured per PP microbatch, per TP4/SP4×EP4 batch, and per DLO full wave. Serial TP4/SP4×EP4 measure queue-free single-request latency at BS 1 (`6.893 s` / `7.864 s`), whereas PP keeps `PP` microbatches concurrently in flight to fill stages and thus includes queueing delay. For example, across 4 requests submitted together on PP4 (BS 1, C4), beyond serial 4-stage traversal, the later 3 requests queue behind earlier ones at `PP0` entry and stage slots (`16.230 s` P50); submitting the same 4 requests concurrently to serial TP4/SP4×EP4 yields `~27.6 s` / `~31.5 s` for the 4th request.
- **Validation:** All outputs passed `1024×1024×3` image checks; PP and SP matched hashes image-for-image across two identical-seed rounds, with PP forward-BS and serial DLO waves verified at runtime; in paired `seed=42` sample checks, **`PP4 BS1` vs `DLO DP4 BS1` is bit-exact** (`max_abs=0`, `cosine=1.000000`), and `PP4 BS1` vs `SP4×EP4` / `PP2×TP2` / `TP4` achieve `cosine 0.999630` / `0.999483` / `0.999384` (decoded sample PNGs and 16-case raw records in [evidence/README.md](evidence/README.md)).

## 4. Correctness & Testing Plans

### Correctness Invariants

1. **Execution and retirement:** At most one in-flight step per request; batches retire strictly at the FIFO head on `step_done` before restoring capacity or rescheduling; control RPCs, synchronous KV operations, and shutdown first close submission and drain the entire FIFO; in-flight batches enforce bounded completion deadlines and shutdown drain limits so stalled workers always reach `executor.shutdown()`.
2. **Cancellation and errors:** Aborting a request in a shared in-flight batch defers transition to `FINISHED_ABORTED` (discarding normal output) until FIFO retirement; under `PP > 1`, last-stage `step_scheduler` errors before latent feedback send escalate to fatal step errors so `PP0` never hangs on an unmatched `irecv`; any worker exception fails both `entry` and `result` futures; on `SIGTERM`/`SIGINT`, workers skip blocking cross-rank process-group teardown and exit immediately, while concurrent shutdown callers block until all workers exit before marking shutdown complete.
3. **Transport and cleanup:** `post_decode()` and `release_step_request()` drain non-terminal send handles; release failures still retire remaining requests, send handles, and paged KV while preserving the first error; all non-CPU send tensors record `torch.accelerator.current_stream(tensor.device)`.

### Test Plan

- **L1 CPU unit and contract tests (`63a25730ab`, `vLLM 0.35.0`):** Full 35-module Buildkite L1 CPU suite (including `--max-concurrent-batches` serve CLI / YAML / projection tests, finite-positive `VLLM_OMNI_PIPELINE_STEP_TIMEOUT` validation, bounded broadcast-queue enqueue without holding `_cv`, idempotent fatal-callback notification on async enqueue timeouts and late unknown-RPC errors, last-stage `step_scheduler` error escalation, `SIGTERM`/`SIGKILL` shutdown race, and AR Diffusion / Hunyuan / MixFusion regressions) plus startup-ordering boundary cases passed **1,663/1,663 tests**; all 56 changed files passed `pre-commit`.
- **L2 and L3 multi-device CUDA and Ascend tests:** On 2× A100 (`vLLM 0.35.0`, `0f61a2b439`), Qwen-Image Dataset C A/B/C (including peak memory and 16/16 bit-exact `PP2` vs `DP2`) and all 5 lifecycle scenarios (`abort`, `pause`, `close`, `worker-loss SIGKILL`, `worker-loss SIGTERM`) passed; on 4× Ascend 910B1 (`vLLM 0.34.0+empty`), the 18-point HunyuanImage-3.0 batch-size matrix and paired sample checks are complete. Follow-up coverage tracks real upstream KV replay across `PP×TP` ranks and an Ascend `vLLM 0.35.0` regression pass.

## 5. Open Questions & Discussions

1. **Concurrency limit and memory protection:** `max_concurrent_batches` accepts positive integers and defaults to `pipeline_parallel_size`. Should values far above that default emit a warning or enforce a static upper bound to guard against OOM?
2. **Step timeout configurability:** Async Step-PP currently enforces an internal 600s per-batch completion deadline and 5s close drain limit; should the per-step timeout be exposed as a user-facing setting for very large resolutions?
3. **Model-level tolerances and baselines:** Should paired BF16 latents for Qwen-Image and HunyuanImage-3.0 use a common MSE/cosine threshold across Step-PP, `PP×TP`, and DP/TP, or require near-zero error for deterministic same-topology comparisons and ordinary BF16 tolerance across topology changes?

## 6. References

- **Existing vLLM-Omni design docs:**
  - [Pipeline Parallel](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/pipeline_parallel.md)
  - [Diffusion Runtime](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/module/diffusion/diffusion_runtime.md)
  - [Async Diffusion Output](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/async_diffusion_output.md)
  - [Diffusion Continuous Batching](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/diffusion_continuous_batching.md)
- **Benchmark workload:** [Qwen-Image Serving Performance — Dataset C Mix-Resolution](https://github.com/vllm-project/vllm-omni/blob/main/benchmarks/diffusion/performance_dashboard/qwen_image_serving_performance.md#dataset-c-mix-resolution)
- **RFC and implementation links:** [RFC #11528](https://github.com/vllm-project/vllm-omni/issues/11528) · [PR #11527](https://github.com/vllm-project/vllm-omni/pull/11527)
- **Related HunyuanImage-3.0 DiT PP work:**
  - [RFC #4617](https://github.com/vllm-project/vllm-omni/issues/4617) (open): model-level PP and microbatching in grouped `step_execution`; does not cover two-phase async submission or cross-request in-flight scheduling.
  - [PR #4618](https://github.com/vllm-project/vllm-omni/pull/4618) (closed 2026-10-09, unmerged) and [PR #4625](https://github.com/vllm-project/vllm-omni/pull/4625) (closed 2026-06-24, unmerged): earlier HunyuanImage-3.0 DiT PP attempts.
  - [PR #4041](https://github.com/vllm-project/vllm-omni/pull/4041) (merged): HunyuanImage-3.0 grouped step batching foundation (no PP).
  - [PR #2322](https://github.com/vllm-project/vllm-omni/pull/2322) (merged) and [RFC #2363](https://github.com/vllm-project/vllm-omni/issues/2363) (closed): general diffusion PP / `PipelineParallelMixin` foundation.
- **Related real-time video work:** [RFC #2280](https://github.com/vllm-project/vllm-omni/issues/2280) targets Temporal PP and Stream Batch for real-time video streaming, with different models and scheduling semantics.
