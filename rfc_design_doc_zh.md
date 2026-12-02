# Feature Design Doc: Asynchronous Diffusion Step Pipeline Parallelism

## 1. Overview

本设计为 vLLM-Omni 的 Diffusion 运行时引入面向 `step_execution=True` 多级流水并行的**两阶段异步 Step-PP 执行与控制面契约**。

当前实现中，`StepScheduler` 与 `DiffusionEngine` 要等末级完成计算、VAE 解码和输出打包才能提交下一批，导致上游级空闲。本设计分离 `pp0_done` 与 `step_done`，让首级完成本地层计算并发送中间激活后即可更早接活，同时保持严格的 FIFO 提交/回收顺序与现有同步 KV 接收契约（包括 `PP×TP` 下 PP0 读取后沿 `pp_group` 同步广播与同步 Paged KV drain 推进）。异步非阻塞 KV 接收及 Dense/Paged KV 统一控制面重构将通过独立 RFC 另行设计。

两阶段完成契约配合单 batch 兼容性检查与优先续步，可解决混合分辨率负载下普通固定并发 PP 的两难：`pp0_done` 使引擎仅在 PP0 真正空闲时按需提交下一批，把 `max_concurrent_batches` 变为弹性缓冲上限——慢批次（如 `1024×1024`）滞留于下游时可独立提交兼容的短批次（如 `512×512`）消除 PP0 气泡，同时通过优先续步避免多请求到达时盲目塞满并发上限而抬高单请求延迟。

已有相关基础设施设计基线可参考 [Pipeline Parallel](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/pipeline_parallel.md)、[Diffusion Runtime](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/module/diffusion/diffusion_runtime.md) 与 [Async Diffusion Output](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/async_diffusion_output.md)。

## 2. Scope & Objectives

### Goals

1. **异步两阶段 Step-PP**：
   - 当 `MultiprocDiffusionExecutor` 运行 `step_execution=True`、`pipeline_parallel_size > 1` 且模型流水线声明 `supports_step_pipeline_parallel = True` 时，允许在首级 leader 完成本地层计算并发送中间激活后立即提交下一批兼容请求，不再等待下游 Stage 完成整步。
   - 保持严格的 FIFO 提交与回收顺序、`max_concurrent_batches` 可配置并发深度（默认等于 `pipeline_parallel_size`）、每请求最多一个在途 step、以及单 batch 内采样/MixFusion/步态兼容性校验。
   - 支持控制面 RPC（含 `pause_scheduler`）、同步 KV 操作与引擎关闭时的全量 FIFO drain，以及针对共享在途 batch 的延迟取消（`FINISHED_ABORTED`）。
   - 将 Step 模式下非分布式 VAE 解码迁移至末级 Stage，非终态步在后台通过设备事件延迟回传结果，全终态非 streaming batch 在后台侧流完成 D2H 与 SHM 打包。
   - 为 Qwen-Image、HunyuanImage-3.0（DiT `gen_image`，支持 `PP×TP`）以及 MixFusion × PP 提供完整的 Step-PP 支持，覆盖 CUDA 与 Ascend NPU。
2. **保持既有同步 KV 兼容性**：
   - 同步 Legacy KV 在 `PP×TP` 下由 PP0 的 TP rank 读取并确认一致后沿 `pp_group` 同步广播，无主 KV 或 CFG companion 需求时跳过分发；同步 Native paged KV drain 在 Step-PP 下保持正常推进。
3. **正确性与质量标准**：
   - 异步 PP 开启时，配对请求在相同 seed、步数与精度下的生成 latent 与最终解码图像必须与对应单批/同构基线在常规浮点容差内一致（预期目标：BF16 配对输出无结构偏差）。
   - 全量 CPU 单测回归通过且无未捕获后台线程异常（`PytestUnhandledThreadExceptionWarning`），硬件端到端验收覆盖正常完成、请求取消（abort）、暂停/恢复（`pause_scheduler`）与正常/异常关停（shutdown）。

### Non-Goals

- **不支持 `RayDiffusionExecutor`**：本设计中的两阶段 `PipelineStepFutures` 与基于局部 `MessageQueue` 的 `_result_pump()` 线程面向 `MultiprocDiffusionExecutor`；Ray 执行器不在范围内。
- **不支持 HunyuanImage-3.0 非 `gen_image` 路径的 PP**：例如 AR 生成分支的跨阶段流水切分不在此特性范围内。
- **不包含异步非阻塞 KV 接收与 Dense/Paged KV 统一控制面重构**：跨阶段异步 KV 接收涉及 `omni_connectors`、SHM 多读者所有权与 Dense/Paged 控制面抽象统一，改动体量与关注点独立，将另行通过独立 RFC 讨论与交付。

## 3. Design

### Architecture

本特性围绕控制面调度、执行器两阶段回复、Worker 流水推进与非阻塞 Stage 传输四个层次展开：

- **Engine 与 Scheduler 层（`DiffusionEngine`、`BaseScheduler`、`StepScheduler`）**：
  - 在 `DiffusionEngine._busy_loop()` 中将 Step-PP 从同步阻塞 `execute_step()` 切换为 `submit_step()` 驱动的在途 FIFO 队列（`_pending_batches: deque[tuple[DiffusionSchedulerOutput, PipelineStepFutures]]`）。提交受 `pp0_done`、容量上限 `max_concurrent_batches` 与控制面 drain gate 约束；回收严格在队列头部等待 `step_done`。
  - `StepScheduler` 在 `step_pp_enabled=True` 时排除正在途的请求，并仅对当前待提交 batch 内部执行采样参数、`mixfusion_info`（MixFusion chunk budget）与阶段兼容性检查。
- **Executor 与 IPC 层（`DiffusionExecutor`、`MultiprocDiffusionExecutor`、`RpcReply`）**：
  - `MultiprocDiffusionExecutor` 通过 `_start_result_pump()` 启动 `_result_pump()` 线程（`_result_pump_threads`）作为 `_result_mq` / `_result_mqs` 唯一消费者，Step-PP 场景下关闭本地空闲自旋（`busy_loop_s = 0.0`），通过事件驱动唤醒协调线程。
  - 使用单步双角色 ID（`entry` 与 `result`）接收首级 leader 与末级 leader 回复。
- **Worker 与模型运行层（`WorkerProc`、`DiffusionModelRunner`、`PipelineParallelMixin`）**：
  - 首级 leader 在完成 PP0 前向及跨 Stage 发送、且为自身发起异步 latent 回传接收后，立即向 `result_mq` 发送 `entry` 角色回复；所有 rank 依一致的 FIFO 顺序继续处理下一批广播请求。
  - 末级 leader 完成末级前向、`step_scheduler`、（终态时的）`post_decode()`，并根据批成员状态决定立即回复、后台侧流 SHM 打包或非终态设备事件延迟回复。
- **分布式传输与同步 KV 兼容层（`GroupCoordinator`、`OmniKVTransferManager`）**：
  - 增加非阻塞 Gloo 元数据发送与固定 shape latent tensor 异步收发，并在全部非 CPU 设备张量上通过 `torch.accelerator.current_stream(tensor.device)` 记录 stream。
  - 为同步 Legacy KV 补充 `PP×TP` 下 PP0 组内确认后的 `pp_group` 同步广播与无 KV 需求时的早退守卫。

#### 数据流：异步 Step-PP

以 PP4 的一个非终态去噪步为例，A、B 是不含共同请求的批次。中间激活沿流水线向下传递，末级更新后的 latent 异步回传给 PP0。引擎收到 `pp0_done(A)` 后可以提交 B，待 `step_done(A)` 就绪且 A 到达 FIFO 队首时再回收 A。

`step_done` 在末级完成该步计算并准备好结果时就绪，终态请求还包括解码和输出打包。PP0 在下次读取该请求的 latent 或释放其状态前等待接收完成。

```mermaid
sequenceDiagram
    participant E as Engine
    participant X as Executor
    participant P0 as PP0 首级
    participant M as PP1、PP2
    participant P3 as PP3 末级
    participant W as 输出线程
    E->>X: submit_step(A)
    X->>P0: 广播 A 到各 stage
    P0->>M: 计算本地层，异步发送 A 的激活
    par 首级接收下一批
        P0->>P0: 发起 A 的下一步 latent 接收
        P0-->>X: entry 回复
        X-->>E: pp0_done(A)
        opt 有就绪请求、在途容量且提交入口开放
            E->>X: submit_step(B)
            X->>P0: 广播 B 到各 stage
            P0->>P0: 计算 B 的本地层
        end
    and 下游继续执行 A
        M->>P3: 逐级计算并传递 A 的激活
        P3->>P3: 完成末级前向和去噪更新
        P3-->>P0: 异步回传 A 的下一步 latent
        P3->>W: 提交设备事件
        W-->>X: 事件完成后发送 result 回复
        X-->>E: step_done(A)
        E->>E: A 到 FIFO 队首时回收并更新调度器
    end
```

### API & Interface Changes

#### 关键接口与契约变更

| 组件 | 符号 / 接口 | 变更说明与不变量 |
| --- | --- | --- |
| 配置与 CLI | `OmniDiffusionConfig.max_concurrent_batches`, `_DiffusionConfigProjection.max_concurrent_batches`, `OmniEngineArgs.max_concurrent_batches`, `--max-concurrent-batches` | 严格正整数校验（非 `bool` 整数且 `>= 1`），`None` 默认取 `parallel_config.pipeline_parallel_size`。 |
| IPC 数据契约 | `RpcReply(rpc_id, result, error)` | 按角色区分回复；非请求模式打包在侧流提供时对全设备张量强制走 SHM，0 字节分配最小 1 字节段。 |
| Executor 契约 | `PipelineStepFutures(pp0_done, step_done)`, `DiffusionExecutor.supports_async_step_pp`, `DiffusionExecutor.submit_step()`, `MultiprocDiffusionExecutor.execute_step()` | `submit_step` 注册 `entry` 与 `result` 两个 RPC ID；异常或 `step_done` 完成时保证反向或链式收敛 `pp0_done` 避免死等；Step-PP 泵开启时 `busy_loop_s = 0.0`。 |
| Engine 与 Scheduler | `DiffusionEngine._pipeline_async_enabled`, `_resolve_pipeline_async_enabled()`, `_submit_pipeline_batch()`, `_drain_pending_batches()`, `StepScheduler.step_pp_enabled`, `BaseScheduler.max_num_resident_reqs` | 启用前提为 `STEP_BATCH`、`executor.supports_async_step_pp`（`MultiprocDiffusionExecutor`）、`PP > 1` 且 `resolve_pipeline_cls(od_config)` 支持 `supports_step_pipeline_parallel`；单 batch 校验与 FIFO 回收、推迟在途取消。 |
| 分布式通信 | `GroupCoordinator.isend_tensor_dict(..., nonblocking_metadata=True)`, `_PendingSend`, `isend_tensor()`, `irecv_tensor()`, `PipelineParallelMixin.release_step_request()`, `supports_step_pipeline_parallel` | 对非 CPU 发送张量调用 `torch.accelerator.current_stream(tensor.device)` 记录 stream；step 模式下仅末级 Stage 执行非分布式 VAE 解码；`feedback_required=False` 可跳过末步 latent 回传但必须保留历史发送 drain。 |
| Worker 与 Runner | `WorkerProc` 角色路由与后台输出、非终态设备事件延迟回复、末步 `AsyncLatents` 跳过末尾 gather/scatter | 异常通过 `rpc_ids` 扇出到全部角色；streaming 或混批维持同步输出。 |
| 模型与 MixFusion | `QwenImagePipeline.supports_step_pipeline_parallel = True`, `HunyuanImage3Pipeline.supports_step_pipeline_parallel = True`, `MixFusionRootHook`, `MixFusionDriver` | Qwen-Image 对 `txt_norm`/`txt_in` 加 `is_pipeline_first_stage()` 保护；Hunyuan PP 当前仅覆盖 `gen_image`（支持 `PP×TP`）；MixFusion `PP > 1` 时 failure flag all-reduce 仅在 stage 内 TP 组执行。 |

##### 混合分辨率下的批次调度与续步优先

与普通 PP 仅凭 `step_done` 维护固定在途请求并发数（通常等于 `pipeline_parallel_size`）不同，异步 Step-PP 通过新增 `pp0_done` 将“首级何时真正空闲”与“允许排队在途的最大容量（`max_concurrent_batches`）”解耦。在混合分辨率负载下，各 batch 单步耗时差异悬殊：

- 若沿用普通 PP 将固定并发数锁在 PP stage 数，短批次离开 PP0 后排在下游慢批次之后就会占满名额，导致 PP0 空闲却无法提交队列里的其他请求；
- 若不引入 `pp0_done` 而直接调高固定并发上限，引擎无法感知 PP0 何时空出，会在多请求到达时提前把上限名额全部填满，新请求在旧请求回收前抢占 FIFO 顺序并迫使过多请求逐 step 交错推进，抬高单请求完成延迟与常驻显存占用。

借助 `pp0_done`，引擎只在首级真正空闲且在途批次数低于 `max_concurrent_batches` 时才按需调度下一批，从而将 `max_concurrent_batches` 转化为应对慢批次的**弹性缓冲上限**。调度器在下发瞬间基于最新的 FIFO 回收状态执行**优先续步**：先选取上一步已随 `step_done` 回收的运行中请求，仅在无就绪续步请求时才接纳兼容的新请求填补 PP0 空档。

下面的 PP2 模拟（每批 1 请求，忽略通信与解码；每步每级模拟耗时 A=4、B/C=1、D=2）展示了这一机制：上限为 2 时，B1 排在执行中的 A1 后占满名额，PP0 在时间 5 到 8 空闲；上限提高到 4 后，`pp0_done(B1)` 与 `pp0_done(C1)` 依次按需拉入 C1（5→6）与 D1（6→8）填满空档，随后在时间 8 A1 回收时立即优先续步 A2，整体完成时间从 25 缩短至 20。

![PP2 模拟时间线。上限为 2 时，PP0 在时间 5 到 8 因在途容量用尽而空闲。上限为 4 时，C 和 D 的首步填满这段空档。](figures/mixed-resolution-capacity.png)

12 月 1 日的混合分辨率 Qwen-Image PP2 trace 记录了本地 stage 计算区间，客户端并发和 `max_concurrent_batches` 均为 8。下图中 rank 0（PP0）和 rank 1（PP1）各占一行。每个色块表示一个去噪步内单个 CFG pass 的本地计算区间，同一请求的深色和浅色分别表示 CFG1 和 CFG2。

![Qwen-Image PP2 的 rank 0 和 rank 1 计算时间线。每个请求以深色和浅色区分 CFG1 和 CFG2。三个窗口展示 pipeline 启动与 q0–q2 稳态重叠，以及 q3、q4、q5 的首批计算区间。](figures/qwen-pp2-continuation-priority.png)

三个窗口使用相同的时间比例，分别展示 0–4.8、16.3–17.8 和 20.2–21.3 秒。第一段连续展示 pipeline 启动和 q0–q2 稳态重叠。灰色分隔栏标出省略的 11.5 秒和 2.4 秒。时间零点为采集到的首个 worker 去噪步开始时刻。q3、q4、q5 的标记位于各自在 rank 0 上的首个计算区间起点，分别为 16.581、16.860 和 20.442 秒。

图中展示各 rank 的本地 stage 计算区间。每个 rank 的两个 CFG pass 各记录 370 个区间。 <!-- Trace 81626ccf4c661b64af3298a4380f914ebfe41313 -->

### Key Technical Decisions

1. **Decision：采用基于角色（`entry` / `result`）的 `RpcReply` 与两阶段 `PipelineStepFutures`（`pp0_done` / `step_done`），而非 per-rank barrier 或仅靠 `step_done` 的固定并发窗口。**
   - **Alternatives**：（a）等待每个 stage 或所有 `world_size` 个 rank 都回传普通步结果后再推进 Engine；（b）省略 `pp0_done`，沿用普通 PP 仅依 `step_done` 维护固定在途并发数的下发方式。
   - **Rationale**：相比全 rank barrier，普通 Step-PP 只关心首级何时空闲可收新 batch（`entry` / `pp0_done`）及末级何时完成输出打包与 step 更新（`result` / `step_done`），TP 组内各 rank 与中间 stage 遵循一致的广播 FIFO 顺序即可保证正确性，将普通步通信与同步开销压到两份角色消息；相比仅依 `step_done` 维护固定并发窗口，新增 `pp0_done` 在混合分辨率负载下至关重要——它使引擎仅在 PP0 真正空闲时按需提交并把 `max_concurrent_batches` 变为弹性缓冲上限，从而在消除小上限 PP0 气泡的同时，配合优先续步避免大上限下过量并发导致的单请求延迟上升。
2. **Decision：严格 FIFO 提交/回收 + 对在途共享 batch 采用延迟取消（deferred abort）。**
   - **Alternatives**：允许先完成的后发 batch 乱序超车回收，或在收到 abort 后立即从共享在途 batch 中剔除并释放请求状态。
   - **Rationale**：各 stage 主循环按接收广播的 FIFO 顺序执行，允许乱序回收会导致 step 状态与下游已执行激活失配；而在途批中部分 rank 可能仍持有请求或中间激活引用，推迟到 FIFO 队首回收时再标记 `FINISHED_ABORTED` 并释放资源可避免提前释放导致的悬挂状态或通道残留。
3. **Decision：在 `step_pp_enabled=True` 时改为按单次提交 batch 校验调度兼容性。**
   - **Alternatives**：延续原先跨越所有 `running` 驻留请求的全局兼容性校验。
   - **Rationale**：若全局驻留请求必须具备相同的分辨率、MixFusion budget 和步数阶段，异构并发流下的多个不同请求无法同时驻留在管道不同级中，Step-PP 将退化为单批串行。将兼容范围收窄到单次提交的 batch，既保持单 batch 内算子融合与形状一致，又允许在途多个 batch 异构并行。
4. **Decision：非终态步通过非阻塞设备事件在后台线程延迟发布 `result` 回复；终态全完成非 streaming 步走侧流 SHM 打包且设备小张量同样走 SHM。**
   - **Alternatives**：Worker 执行线程同步 `synchronize()` 后直接发送非终态 `RpcReply`，或仅大于 `_SHM_TENSOR_THRESHOLD` 的张量走 SHM。
   - **Rationale**：在末级执行线程直接等设备同步会阻塞末级立刻接手下一个已广播的 batch；交给后台线程等待设备事件可在保持 `step_done` 语义准确的同时释放 Worker 主循环。若小于 1MB 的设备张量走 pickle 内联，MessageQueue 反序列化/序列化可能触发默认流同步 D2H，因此提供侧流时统一转走 SHM 并维持至少 1 字节段以规避同步开销。
5. **Decision：Step-PP 保持现有同步 KV 契约不变，将异步非阻塞 KV 接收与 Dense/Paged 统一控制面重构留给独立 RFC。**
   - **Alternatives**：在 Step-PP 同一个 RFC/PR 中直接叠加 Legacy 与 Native 两条 KV 路径的异步改造。
   - **Rationale**：Legacy dense KV 与 Native paged KV 在调度、传输与管理层机制差异较大，直接平铺进 Step-PP 会显著抬高 review 复杂度；Step-PP 侧仅补齐同步 Legacy `PP×TP` 广播、无 KV 早退及同步 Paged KV drain 推进即可保证正确性闭环，把异步 KV 与统一接口抽象留待独立 RFC 重新设计。

### Dependencies & Risks

- **跨平台流同步风险**：非阻塞 `isend_tensor_dict(..., nonblocking_metadata=True)` 与 `isend_tensor` 若错误使用 CUDA 专用 `record_stream` 守卫（如仅判断 `is_cuda`）会在 Ascend NPU 上遗漏 `record_stream`，导致重用发送张量显存引发数据损坏。本设计已统一采用 `if not tensor.is_cpu: tensor.record_stream(torch.accelerator.current_stream(tensor.device))` 加以消除。
- **显存驻留放大风险**：增大 `max_concurrent_batches` 会使 `max_num_seqs * max_concurrent_batches` 个请求的权重激活上下文与中间 latent 同时驻留，尤其与大型 DiT 模型和高分辨率负载叠加时需结合峰值显存评估合理默认上限（默认 `pipeline_parallel_size`）。
- **已记录的硬件/文档待收尾项**：
  - 复验 PP1 异常退出时的进程清理行为（`SIGTERM` 超时与 `SIGKILL` 关闭顺序）及带真实上游 KV 的多卡同步回放。
  - 补齐用户指南与功能支持矩阵更新。

### Performance

#### 机制级权衡

- **相比 Tensor Parallel (TP)**：PP 避免每层内的全卡 all-reduce，将跨卡通信降为 Stage 边界激活传递与轻量 latent 回传，代价是需要足够请求并发（`>= pipeline_parallel_size`）才能填满流水线；单请求时无跨请求重叠收益。
- **相比 Sequence Parallel (SP) / Data Parallel (DP)**：PP 按层切分权重，单卡显存占用随 `pipeline_parallel_size` 近似线性下降，能够在显存受限集群部署单卡装不下的大模型，同时可与 stage 内 TP 正交组合（`PP×TP`）。
- **潜在代价**：异步 Step-PP 通过保留多批中间态提升设备利用率，换取更高的吞吐与更低的尾部排队延迟，同时略微增加驻留激活与多缓冲显存占用。

#### 实测性能与对比

2026-12-01 使用 Step-PP PR1 测量 PP，并在分支基点上复测 DP 和 TP 基线。<!-- PP 78a7d1a89, baselines 9b753874d -->各拓扑以 BF16、客户端并发 8、`max_num_seqs=1` 测量一轮 16 个请求，预热 2 个请求（DP2 每副本各 2 个），种子为 `42 + request_index`。吞吐按整轮耗时计算。计时包括 VAE 解码和图像后处理（`output_type="pil"`），图像校验和 PNG 落盘在计时结束后执行。

- **Qwen-Image（2× NVIDIA A100 80 GB PCIe，Dataset C 混合分辨率：4×512²/20 步、4×768²/20 步、7×1024²/25 步、1×1536²/35 步）**：

计时至 controller 收到图像就绪回执。DP2 以轮转方式将请求分配给两个独立副本。

| 拓扑 | PP 批次上限 | 吞吐（req/s） | P50（秒） | P95（秒） | PP 对比 DP2 / TP2（吞吐 / P50 / P95） |
| --- | ---: | ---: | ---: | ---: | --- |
| **PP2** | 8 | 0.103936 | 68.158 | 108.896 | 较 DP2 +15.29% / +85.87% / -19.50%，较 TP2 +22.48% / -24.38% / -4.50% |
| DP2 | — | 0.090152 | 36.669 | 135.276 | 基线 |
| TP2 | — | 0.084861 | 90.136 | 114.028 | 基线 |

- **HunyuanImage-3.0-Instruct 独立 DiT（4× Ascend 910B1，1024²，20 步，guidance 0）**：

单张 Ascend 910B1（64 GiB HBM）无法容纳完整 BF16 权重，四卡对照以 TP4 为基线。计时从引擎提交到解码及图像后处理完成。

| 拓扑 | PP 批次上限 | 吞吐（req/s） | P50（秒） | P95（秒） | PP 对比 TP4（吞吐 / P50 / P95） |
| --- | ---: | ---: | ---: | ---: | --- |
| **PP4** | 4 | 0.244737 | 32.332 | 32.525 | +57.21% / -36.70% / -37.09% |
| **PP2×TP2** | 4 | 0.184397 | 40.295 | 49.940 | +18.45% / -21.11% / -3.41% |
| TP4 | — | 0.155678 | 51.076 | 51.704 | 基线 |

六组测量均核对了请求种子、图像数量和尺寸。

## 4. Correctness & Testing Plans

### 核心正确性不变量

1. **执行与回收不变量**：同一请求在任一时刻至多存在一个在途 step；所有提交 batch 严格按 FIFO 在队首 `step_done` 回收，且仅回收后才归还容量与重新开放该请求调度；非空控制 RPC、同步 KV 准备/清理与停机必先关闭入口并全量 FIFO drain。
2. **取消与错误不变量**：对正在途共享 batch 的成员执行 abort 仅登记推迟标志，待 FIFO 队首回收时转成 `FINISHED_ABORTED` 并丢弃正常输出；任意 Worker 异常必同时失败 `entry` 与 `result` 两个角色 Future。
3. **传输与存储生命周期不变量**：非终态发送句柄在 `post_decode()` 与 `release_step_request()` 完成 drain；全部非 CPU 发送张量均通过 `torch.accelerator.current_stream(tensor.device)` 记录当前流。

### 分级测试计划

- **L1 CPU 单元与契约测试**。12 月 2 日应用释放清理补丁后，按 `-m 'core_model and cpu' -W error::pytest.PytestUnhandledThreadExceptionWarning` 执行 21 个模块，**804 项通过，11 项被筛除**。4 项 AR Diffusion 释放回归均通过。故障注入覆盖了失败后的剩余请求回收、AR 会话、worker 和 paged KV 清理，以及原始 step 异常传播。 <!-- CPU checkout HEAD 78a7d1a89, plus the uncommitted release-cleanup patch -->
- **L1 待补验证**。补齐 `max_concurrent_batches` 的 CLI 和 stage config 参数传递测试，并运行托管 CI。
- **L2 / L3 多卡 CUDA 与 Ascend 验收**。吞吐和端到端延迟见 12 月 1 日性能实测。待验证同 seed 输出一致性、设备内存峰值、`max_num_seqs > 1` 时多个 batch 同时在途、真实上游 KV 回放，以及 PP1 异常退出后的请求收尾和资源回收。

## 5. Open Questions & Discussions

1. **`max_concurrent_batches` 的配置上界与显存保护建议**：当前实现仅校验 `max_concurrent_batches` 为正整数且默认值为 `pipeline_parallel_size`。社区是否需要为明显大于 `pipeline_parallel_size` 的显式配置增加告警日志或静态上界保护，以免误配导致 resident 缓存 OOM？
2. **文档拆分落地节奏**：当前 PR 已更新核心设计文档（`diffusion_runtime.md`、`pipeline_parallel.md`、`async_diffusion_output.md`），用户指南与功能支持矩阵待补齐；社区偏好随本 PR 一并合入还是分 PR 跟进？
3. **模型级数值一致性可接受容差与基线范围**：对于 Qwen-Image 与 HunyuanImage-3.0 开启 Step-PP / `PP×TP` 后与同并行或 DP/TP 基线的对比，社区是否统一要求配对请求在 BF16 下的 latent MSE / cosine 阈值标准，还是以确定性同拓扑配置下接近零误差、跨并行度按常规 BF16 容差评估为准？

## 6. References

- **vLLM-Omni 现有设计文档**：
  - [Pipeline Parallel](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/pipeline_parallel.md)
  - [Diffusion Runtime](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/module/diffusion/diffusion_runtime.md)
  - [Async Diffusion Output](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/async_diffusion_output.md)
  - [Diffusion Continuous Batching](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/diffusion_continuous_batching.md)
- **参考性能负载**：
  - [Qwen-Image Serving Performance — Dataset C Mix-Resolution](https://github.com/vllm-project/vllm-omni/blob/main/benchmarks/diffusion/performance_dashboard/qwen_image_serving_performance.md#dataset-c-mix-resolution)
- **关联 RFC 与实现 PR**
  - [RFC #11528](https://github.com/vllm-project/vllm-omni/issues/11528) · [Draft PR #11527](https://github.com/vllm-project/vllm-omni/pull/11527)。异步非阻塞 KV 接收与 Dense/Paged 统一控制面将另行通过独立 RFC 跟进。
- **HunyuanImage-3.0 DiT PP 相关 RFC / PR**：
  - [RFC #4617 — Pipeline Parallelism + grouped step-batching for the HunyuanImage-3.0 DiT pipeline](https://github.com/vllm-project/vllm-omni/issues/4617)：直接相关的 HunyuanImage-3.0 DiT PP 设计，聚焦 grouped `step_execution` 中按请求与 CFG 分支进行 microbatching；RFC 当前仍为 open。它提供模型级 PP 与 Step-PP 的设计参考，但不覆盖本文的两阶段异步提交或跨请求在途 batch 调度。
  - [PR #4618 — Pipeline Parallelism for HunyuanImage-3.0 DiT-only (+ grouped step path)](https://github.com/vllm-project/vllm-omni/pull/4618)：#4617 对应的实现尝试，覆盖 DiT layer slicing、grouped step 执行中的 PP 和 pipeline microbatching；PR 于 2026-10-09 关闭且未合并。讨论指出需要进一步考虑 PP 与 grouped step execution 的抽象方式。
  - [PR #4625 — Add HunyuanImage3 DiT pipeline parallel step path](https://github.com/vllm-project/vllm-omni/pull/4625)：更早的 HunyuanImage3 DiT Step-PP 实现尝试，验证了 PP layer slicing 和 step 执行路径；范围限于 no-CFG grouped step 场景，PR 于 2026-06-24 关闭且未合并。
  - [PR #4041 — Add HunyuanImage3 DiT grouped step batching](https://github.com/vllm-project/vllm-omni/pull/4041)：已合并，是 #4617 / #4618 所依赖的 grouped step-batching 基础，不含 PP。
  - [PR #2322 — Pipeline Parallelism for Wan 2.2](https://github.com/vllm-project/vllm-omni/pull/2322) 已合并；[RFC #2363 — Add support for Pipeline Parallel](https://github.com/vllm-project/vllm-omni/issues/2363) 已关闭。两者是通用 Diffusion PP 基础设施与设计参考，#4618 复用其 PP layer slicing / `PipelineParallelMixin` 思路。
- **相邻但不同的实时视频 PP RFC**：
  - [RFC #2280 — Pipeline Parallelism & Stream Batch for Real-Time Video Generation](https://github.com/vllm-project/vllm-omni/issues/2280)：讨论实时视频生成的 Temporal PP 与 Stream Batch，服务于视频流吞吐和低 TTFF。它与本文都涉及 Diffusion PP 和 step-wise 执行，但模型、调度目标与流水语义不同，不是 HunyuanImage-3.0 PP 的直接 RFC。
