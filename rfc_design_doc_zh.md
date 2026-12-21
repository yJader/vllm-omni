# Feature Design Doc: Asynchronous Diffusion Step Pipeline Parallelism

## 1. Overview

本设计为 vLLM-Omni 的 Diffusion 运行时引入面向 `step_execution=True` 多级流水并行的**两阶段异步 Step-PP 执行与控制面契约**，分离首级就绪信号（`pp0_done`）与末级完成信号（`step_done`），在保持严格 FIFO 顺序与既有同步 KV 接收契约的前提下，消除上游 Stage 等待整步完成的流水线停顿。

结合单 batch 兼容性校验与优先续步，`pp0_done` 将 `max_concurrent_batches` 从“必须填满的固定并发窗口”转化为应对慢批次的**弹性缓冲上限**：异构分辨率下可在慢批次滞留于下游时按需提交兼容短批次填补 PP0 空档，同时避免多请求并发时盲目塞满流水线导致单请求延迟上升。

相关基础设施基线：[Pipeline Parallel](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/pipeline_parallel.md) · [Diffusion Runtime](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/module/diffusion/diffusion_runtime.md) · [Async Diffusion Output](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/async_diffusion_output.md)

## 2. Scope & Objectives

### Goals

1. **两阶段异步 Step-PP**：在 `MultiprocDiffusionExecutor`、`step_execution=True`、`pipeline_parallel_size > 1` 且模型声明 `supports_step_pipeline_parallel = True` 时，允许 PP0 完成本地计算并发出激活后即接收下一兼容 batch；保持严格 FIFO 提交/回收、可配置并发上限 `max_concurrent_batches`、单 batch 兼容性校验、控制面/KV/停机 drain 与共享批次延迟取消，支持 Qwen-Image、HunyuanImage-3.0（DiT `gen_image`，含 `PP×TP`）及 MixFusion × PP（覆盖 CUDA 与 Ascend NPU）。
2. **保持既有同步 KV 兼容**：在 `PP×TP` 下保持同步 Legacy KV 的 PP0 读取确认与 `pp_group` 同步广播（无需求时跳过分发），并保持同步 Native paged KV drain 在 Step-PP 下正常推进。
3. **正确性与验证标准**：同 seed、步数与精度下的配对 latent 及解码图像在常规浮点容差内与基线一致（BF16 无结构偏差）；CPU 回归在 `-W error::pytest.PytestUnhandledThreadExceptionWarning` 下全量通过；多卡验收覆盖正常完成、abort、pause/resume 与异常/正常关停。

### Non-Goals

- **`RayDiffusionExecutor` 支持**：两阶段 `PipelineStepFutures` 与本地 `MessageQueue` 结果泵面向 `MultiprocDiffusionExecutor`。
- **HunyuanImage-3.0 非 `gen_image` 路径的 PP**：如 AR 生成分支不在本设计范围内。
- **异步非阻塞 KV 接收与 Dense/Paged KV 统一控制面重构**：涉及 `omni_connectors`、SHM 多读者所有权与双路径控制面统一，将通过独立 RFC 另行设计与交付。

## 3. Design

### Architecture

本特性分为控制面调度、执行器双角色回复、Worker 流水推进与非阻塞 Stage 传输四层：

- **Engine 与 Scheduler（`DiffusionEngine`、`BaseScheduler`、`StepScheduler`）**：
  - `DiffusionEngine._busy_loop()` 将 Step-PP 切换为 `submit_step()` 驱动的在途 FIFO 队列（`_pending_batches`）。提交受 `pp0_done`、容量上限 `max_concurrent_batches` 与控制面 drain gate 约束；回收严格在队首等待 `step_done`。
  - `StepScheduler` 在 `step_pp_enabled=True` 时内部跟踪并排除在途请求，将采样参数、`mixfusion_info` 与 step 阶段兼容性校验收窄至当前待提交 batch，同时把驻留容量扩展为 `max_num_seqs * max_concurrent_batches`。
- **Executor 与 IPC（`DiffusionExecutor`、`MultiprocDiffusionExecutor`、`RpcReply`）**：
  - `_start_result_pump()` 启动 `_result_pump()` 线程作为 `_result_mq` / `_result_mqs` 唯一消费者；Step-PP 下为本地结果队列关闭空闲自旋（`busy_loop_s = 0.0`），通过事件唤醒协调线程。
  - 每个 step 分配 `entry`（首级 leader）与 `result`（末级 leader）两个角色 RPC ID，自然兼容 `PP×TP` 而无需全 rank barrier。
- **Worker 与模型运行层（`WorkerProc`、`DiffusionModelRunner`、`PipelineParallelMixin`）**：
  - 首级 leader 完成 PP0 前向、非阻塞发送激活并发起下一步 latent 异步接收后，即回复 `entry`；所有 rank 按一致的广播 FIFO 顺序继续处理下一批。
  - 末级 leader 完成前向、`step_scheduler` 与（终态）非分布式 VAE `post_decode()`，按批成员状态选择立即回复、后台侧流 SHM 打包（全终态非 streaming）或后台设备事件延迟回复（非终态）。
- **分布式传输与同步 KV 兼容（`GroupCoordinator`、`OmniKVTransferManager`）**：
  - 增加非阻塞 Gloo 元数据发送（`_PendingSend`）与固定 shape latent 异步收发（`isend_tensor` / `irecv_tensor`），并对所有非 CPU 发送张量调用 `torch.accelerator.current_stream(tensor.device)` 记录 stream。
  - 补齐同步 Legacy KV 在 `PP×TP` 下的 PP0 组内确认与 `pp_group` 同步广播及无需求早退守卫。

#### 数据流：异步 Step-PP

以 PP4 的一个非终态去噪步为例（A、B 为互不重叠的批次）：激活沿流水线向下传递，末级将更新后的 latent 异步回传给 PP0。Engine 收到 `pp0_done(A)` 后可提交 B，待 `step_done(A)` 就绪且 A 到达 FIFO 队首时回收 A；终态请求的 `step_done` 覆盖解码与输出打包。PP0 在下次读取该请求 latent 或释放其状态前等待回传完成。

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

#### 混合分辨率调度与优先续步

在混合分辨率负载下，各 batch 单步耗时差异悬殊。引入 `pp0_done` 将“首级何时真正空闲”与“允许在途排队的最大缓冲上限（`max_concurrent_batches`）”解耦：

| 调度策略 | 在途上限 | 混合分辨率下的表现 |
| --- | --- | --- |
| 仅靠 `step_done`（传统固定并发） | `= PP stage 数` | 短批次离开 PP0 后排在下游慢批次之后即占满名额，导致 PP0 出现气泡 |
| 仅靠 `step_done`（直接调高上限） | `> PP stage 数` | 无法感知 PP0 空闲，多请求到达时提前填满名额，打乱续步并抬高单请求延迟与显存 |
| **`pp0_done` + 弹性上限 + 优先续步（本设计）** | 弹性缓冲上限 | 仅在 `pp0_done` 到达时按需下发；基于最新 FIFO 回收状态优先续步运行中请求，仅无续步请求时接纳新批次填补 PP0 空档 |

下图为 PP2 模拟（每批 1 请求，忽略通信与解码）：上限从 2 提至 4 后，`pp0_done` 按需拉入 C1、D1 填满 PP0 空档，并在 A1 回收时立即优先续步 A2，总耗时从 25 缩至 20。

![PP2 模拟时间线：上限为 2 时 PP0 在时间 5–8 空闲；上限为 4 时 C1、D1 按需填满空档，总耗时由 25 缩至 20。](figures/mixed-resolution-capacity.png)

下图为混合分辨率 Qwen-Image PP2 本地计算 trace（Dataset C，客户端并发 8、`max_concurrent_batches=8`，每 rank 每 CFG pass 共 370 个区间）。尽管上限设为 8，在 `pp0_done` 按需下发与优先续步下，稳态仅靠 `q0–q2` 三个请求即可打满两卡，`q3`、`q4`、`q5` 仅在前序请求收尾腾出空档后才按需进入，证明弹性上限不会在多请求下盲目拉高实际并发度。

![Qwen-Image PP2 的 rank 0 和 rank 1 计算时间线：上限为 8 时稳态仅并发 q0–q2，q3–q5 随空档按需接入。](figures/qwen-pp2-continuation-priority.png)

### API & Interface Changes

| 组件 | 符号 / 接口 | 变更说明与不变量 |
| --- | --- | --- |
| 配置与 CLI | `OmniDiffusionConfig.max_concurrent_batches`, `_DiffusionConfigProjection.max_concurrent_batches`, `OmniEngineArgs.max_concurrent_batches`, `--max-concurrent-batches` | 严格正整数校验（非 `bool` 且 `>= 1`），`None` 默认取 `parallel_config.pipeline_parallel_size`。 |
| IPC 契约 | `RpcReply(rpc_id, result, error)` | 按角色路由回复；提供侧流时所有设备张量均走 SHM（0 字节分配最小 1 字节段）以规避默认流隐式 D2H。 |
| Executor | `PipelineStepFutures(pp0_done, step_done)`, `DiffusionExecutor.supports_async_step_pp`, `DiffusionExecutor.submit_step()`, `MultiprocDiffusionExecutor.execute_step()` | `submit_step` 注册 `entry` 与 `result` 两个 RPC ID；异常或 `step_done` 完成时链式收敛未决的 `pp0_done` 防止死等；Step-PP 泵启用 `busy_loop_s = 0.0`。 |
| Engine 与 Scheduler | `DiffusionEngine._pipeline_async_enabled`, `_resolve_pipeline_async_enabled()`, `_submit_pipeline_batch()`, `_drain_pending_batches()`, `StepScheduler.step_pp_enabled`, `BaseScheduler.max_num_resident_reqs` | 启用前提为 `STEP_BATCH`、`executor.supports_async_step_pp`、`PP > 1` 且模型声明 `supports_step_pipeline_parallel`；启动 fail-fast 校验 `vae_patch_parallel_size = 1`；执行单 batch 校验、FIFO 回收与延迟取消。 |
| 分布式通信 | `GroupCoordinator.isend_tensor_dict(..., nonblocking_metadata=True)`, `_PendingSend`, `isend_tensor()`, `irecv_tensor()`, `PipelineParallelMixin.release_step_request()`, `supports_step_pipeline_parallel` | 非 CPU 发送张量统一调用 `torch.accelerator.current_stream(tensor.device)`；step 模式下仅末级执行非分布式 VAE 解码；`feedback_required=False` 跳过末步回传并保留历史发送 drain。 |
| Worker 与 Runner | `WorkerProc` 角色路由与后台输出、非终态设备事件延迟回复、末步 `AsyncLatents` 跳过 gather/scatter | 异常通过 `rpc_ids` 扇出到全部角色；streaming 或混批维持同步输出；释放失败时保持继续回收剩余请求与发送句柄。 |
| 模型与 MixFusion | `QwenImagePipeline.supports_step_pipeline_parallel = True`, `HunyuanImage3Pipeline.supports_step_pipeline_parallel = True`, `MixFusionRootHook`, `MixFusionDriver` | Qwen-Image 对 `txt_norm`/`txt_in` 加首级保护（Edit/EditPlus/Layered 在 `PP > 1` 时显式报错）；Hunyuan PP 覆盖 `gen_image`（支持 `PP×TP`）；MixFusion 在 `PP > 1` 时仅在 stage 内 TP 组执行 failure flag all-reduce。 |

### Key Technical Decisions

1. **采用双角色 `RpcReply`（`entry` / `result`）与两阶段 `PipelineStepFutures`（`pp0_done` / `step_done`），而非 per-rank barrier 或仅靠 `step_done` 的固定并发窗口。**
   - **Rationale**：相比全 rank 收集回复，TP rank 与中间 stage 沿广播 FIFO 顺序执行即可保证一致，普通步仅需两份角色回复；相比仅靠 `step_done` 维护固定窗口，新增 `pp0_done` 是混合分辨率下消除小上限气泡且避免大上限过量准入的关键（见上方调度分析）。
2. **严格 FIFO 提交/回收 + 对共享在途 batch 实行延迟取消（deferred abort）。**
   - **Rationale**：各 stage 按广播 FIFO 顺序执行，乱序回收会导致 step 状态与下游激活失配；提前释放被取消请求可能留下悬挂引用，推迟至队首回收时标记 `FINISHED_ABORTED` 并丢弃正常输出可保持生命周期安全。
3. **在 `step_pp_enabled=True` 时按单次提交 batch 校验兼容性。**
   - **Rationale**：跨所有驻留请求的全局校验会强迫管道内全部请求具备相同分辨率与步态，令异构流量退化为串行；单 batch 校验既保证批内算子融合一致，又允许异构批次并发在途。
4. **非终态步通过后台线程等待设备事件后发送 `result`；全终态非 streaming 步走侧流 SHM 打包（含小设备张量）。**
   - **Rationale**：末级主循环同步等待设备完成会阻塞接手下一批广播；小设备张量若走 pickle 内联会在默认流触发同步 D2H，因此提供侧流时统一经由 SHM 传输。
5. **Step-PP 保持现有同步 KV 契约不变，将异步 KV 接收与 Dense/Paged 统一控制面留给独立 RFC。**
   - **Rationale**：Legacy dense KV 与 Native paged KV 在调度、传输与管理层差异较大，拆分交付可控制评审边界，同时保证当前 `PP×TP` 同步 KV 正确性闭环。

### Dependencies & Risks

- **跨平台流生命周期**：非阻塞发送若仅按 `is_cuda` 守卫会在 Ascend NPU 上漏掉 `record_stream` 导致显存提前复用损坏数据；已统一使用 `if not tensor.is_cpu: tensor.record_stream(torch.accelerator.current_stream(tensor.device))`。
- **显存驻留放大**：增大 `max_concurrent_batches` 会使最多 `max_num_seqs * max_concurrent_batches` 个请求的中间状态同时驻留，默认保守设为 `pipeline_parallel_size`，调大时需结合峰值显存评估。
- **待收尾项**：托管 Buildkite CI 验证、带真实上游 KV 的 `PP×TP` 多卡同步回放，以及 Ascend `vLLM 0.35.0` 容器就绪后的 Hunyuan 回归（`PP1` `SIGTERM` / `SIGKILL` 异常退出清理及全部 9 篇设计/用户文档已在实现 PR 中完成）。

### Performance

#### 机制级权衡

- **相比 TP / SP+EP**：PP 将层内高频集体通信转为 stage 边界异步激活传递与轻量 latent 回传，需 `>= pipeline_parallel_size` 的并发填满流水线；单请求无层内并行加速。
- **相比 DLO**：当模型可按层常驻多卡时，PP 在 BS 1–4 免除每步 H2D/AllGather 权重搬运且无需凑齐同尺寸整波；当显存受限或推至 BS 8 触及卡上上限时，DLO 显存占用更低并具优势。
- **相比 DP 与 `PP×TP`**：PP 按层线性分摊单卡权重显存，支持单卡装不下的大模型，并可与 stage 内 TP 组合（`PP×TP`）平衡延迟与吞吐。
- **主要代价**：多微批并发在途会增加驻留激活显存（64 GiB 卡上 Hunyuan BS 8 warmup OOM），并在低并发对比中计入流水线内排队时延。

#### 实测性能与对比

下方分别给出 Qwen-Image 与 HunyuanImage-3.0-Instruct 的端到端解码图像（`output_type="pil"`）实测；吞吐统一按总逻辑图像请求数除以正式测量墙钟时间计算，计时包含 VAE 解码与图像后处理，校验与 PNG 落盘在计时结束后执行。

- **Qwen-Image（2× NVIDIA A100 80 GB PCIe，Dataset C 混合分辨率：4×512²/20 步、4×768²/20 步、7×1024²/25 步、1×1536²/35 步）**（同机同 `vLLM 0.35.0` 环境对照候选提交 `0f61a2b439` 与分支基点 `5b4685dcf6`，BF16、客户端并发 8、`max_num_seqs=1`、预热 2 请求后测 1 轮 16 请求，计时至 controller 收到图像就绪回执；DP2 轮转分配至两个独立副本）：

| 拓扑 | PP 批次上限 | 吞吐（req/s） | P50（秒） | P95（秒） | 峰值显存 GPU0 / GPU1（MiB） | PP 对比 DP2 / TP2（吞吐 / P50 / P95） |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **PP2** | 4 | **0.107195** | 67.774 | **99.212** | **39,849 / 49,107** | 较 DP2 **+18.68%** / +85.02% / **-26.55%**，较 TP2 **+20.00%** / **-21.28%** / **-8.52%** |
| DP2 | — | 0.090322 | 36.630 | 135.066 | 69,097 / 59,959 | 基线 |
| TP2 | — | 0.089330 | 86.096 | 108.454 | 49,143 / 49,143 | 基线 |

配对数值校验：`PP2` vs `DP2` **16/16 逐像素完全一致**（`max_abs=0`、`RMSE=0.0`、`cosine=1.000000`），`PP2` vs `TP2` 观察到 BF16 数值差异（`cosine 0.9699–0.9996`，具体成因未单独归因）。样例解码 PNG 与原始记录见 [evidence/README.md](evidence/README.md)。

- **HunyuanImage-3.0-Instruct 独立 DiT（4× Ascend 910B1，1024²，20 步，guidance 0，VAE BS=1）**（单张 910B1 64 GiB HBM 无法容纳完整 BF16 权重；在同机、BF16、`TORCH_SDPA`、同主干基点与 `vLLM 0.34.0+empty` 容器上完成 18 点批大小对照，正式每点 2 轮；PP4 固定 4 并发微批、PP2×TP2 固定 2 并发微批且每轮 32 微批；TP4、SP4×EP4 与 DLO DP4 逐批/逐波串行提交且每轮 16 批或完整波）：

| BS | 拓扑 | 吞吐（req/s） | P50 / P95（秒） | Peak Alloc / Resv（GiB） | 吞吐对比同 BS 基线 |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | **PP4（C4）** | **0.245013** | 16.230 / 16.338 | 50.14 / 52.53 | 较 TP4 **+69.5%**，较 SP4×EP4 **+95.0%**，较 DLO **3.38×** |
| 1 | **PP2×TP2（C2）** | 0.180789 | 11.035 / 11.127 | 49.75 / 54.53 | 较 TP4 +25.1% |
| 1 | TP4 | 0.144511 | 6.893 / 7.128 | 49.82 / 53.90 | 基线 |
| 1 | SP4×EP4 | 0.125666 | 7.864 / 8.167 | 54.69 / 57.41 | 较 TP4 -13.0% |
| 1 | DLO DP4 | 0.072430 | 55.314 / 55.855 | 23.34 / 33.56 | 较 TP4 -49.9% |
| 2 | **PP4（C4）** | **0.283256** | 28.112 / 28.121 | 50.25 / 54.55 | 较 TP4 **+71.9%**，较 SP4×EP4 **+86.6%**，较 DLO **1.96×** |
| 2 | **PP2×TP2（C2）** | 0.200624 | 19.905 / 19.935 | 49.81 / 54.54 | 较 TP4 +21.8% |
| 2 | TP4 | 0.164761 | 12.189 / 12.303 | 49.89 / 53.88 | 基线 |
| 2 | SP4×EP4 | 0.151773 | 13.082 / 13.436 | 54.76 / 57.39 | 较 TP4 -7.9% |
| 2 | DLO DP4 | 0.144218 | 55.299 / 56.441 | 23.37 / 33.40 | 较 TP4 -12.5% |
| 4 | **PP4（C4）** | **0.297059** | 53.605 / 53.654 | 56.86 / 58.28 | 较 TP4 **+65.1%**，较 SP4×EP4 **+78.7%**，较 DLO **1.13×** |
| 4 | **PP2×TP2（C2）** | 0.208848 | 38.220 / 38.414 | 50.23 / 54.92 | 较 TP4 +16.0% |
| 4 | TP4 | 0.179979 | 22.332 / 22.352 | 50.01 / 53.37 | 基线 |
| 4 | SP4×EP4 | 0.166277 | 24.146 / 24.358 | 54.88 / 57.38 | 较 TP4 -7.6% |
| 4 | DLO DP4 | 0.262897 | 60.845 / 61.482 | 23.42 / 32.13 | 较 TP4 +46.1% |
| 8 | **PP4（C4） / PP2×TP2（C2）** | OOM（warmup） | — | 51.67 / 57.59（PP4）<br>53.97 / 58.52（PP2×TP2） | 固定 C4/C2 下超出 64 GiB 显存余量 |
| 8 | DLO DP4 | **0.317104** | 100.900 / 101.060 | 23.53 / 29.71 | 每波 32 图，离线大波次容量/吞吐上限 |

- **PP4 优势与边界**：BS 1–4 下 PP4 吞吐全面领先（较 TP4 `+65.1%–71.9%`、较 SP4×EP4 `+78.7%–95.0%`、较 DLO `1.13×–3.38×`），且延迟低于 DLO 整波、无需凑齐同尺寸大波次；`PP2×TP2` 提供低延迟折中（较 TP4 `+16.0%–25.1%`）。BS 8 时 PP4/PP2×TP2 受 64 GiB 显存限制在 warmup 阶段 OOM，此时 DLO DP4 凭借更低显存占用达到 `0.317104 req/s`。
- **延迟口径与低并发排队说明**：各拓扑 P50/P95 分别按 PP 微批、TP4/SP4×EP4 整批和 DLO 完整波统计。TP4/SP4×EP4 逐批串行，BS 1 测得的是无排队单请求耗时（`6.893 s` / `7.864 s`）；PP 在低并发测试下为填满流水需并发在途多批，会计入请求排队时延。以一次 PP4（BS 1，C4）的 4 个请求为例，除串行经过 4 级外，后 3 个请求还需在 `PP0` 入口与各级槽位依次排队等待前序请求（实测 `16.230 s`）；若同样并发提交 4 个请求给串行 TP4/SP4×EP4，排队后第 4 个请求总延迟约为 `27.6 s` / `31.5 s`。
- **校验说明**：全部正式输出均通过 `1024×1024×3` 图像校验，两轮同 seed 下 PP 与 SP 逐图哈希一致，PP forward-BS 与 DLO 串行波次均经运行时校验；`seed=42` 样图对比中 **`PP4 BS1` 与 `DLO DP4 BS1` 逐像素完全一致**（`max_abs=0`、`cosine=1.000000`），对比 `SP4×EP4` / `PP2×TP2` / `TP4` 的 `cosine` 分别为 `0.999630` / `0.999483` / `0.999384`（样例解码 PNG 与 16 点原始记录见 [evidence/README.md](evidence/README.md)）。

## 4. Correctness & Testing Plans

### 核心正确性不变量

1. **执行与回收**：单请求任一时刻至多一个在途 step；批次严格在 FIFO 队首 `step_done` 回收后才归还容量与重新调度；控制 RPC、同步 KV 与停机必先关闭提交并全量 FIFO drain；在途批次受有界完成期限与关闭排空上限约束，确保异常停滞下必达 `executor.shutdown()`。
2. **取消与错误**：共享在途批次成员 abort 延迟至队首回收转为 `FINISHED_ABORTED` 并丢弃正常输出；`PP > 1` 末级 `step_scheduler` 异常升级为 fatal step error 防止 `PP0` 未配对 `irecv` 挂起；任意 Worker 异常必同时失败 `entry` 与 `result` 两个角色 Future；`SIGTERM`/`SIGINT` 下 worker 跳过跨 rank 阻塞销毁立即退出，并发 shutdown 清理阻塞等待全部 worker 退出后才标记关闭完成。
3. **传输与释放**：非终态发送句柄在 `post_decode()` 与 `release_step_request()` 完成 drain；释放出错时继续清理剩余请求、发送句柄与 paged KV 并保留首个异常；全部非 CPU 发送张量均记录当前加速器流。

### 分级测试计划

- **L1 CPU 单元与契约测试（`63a25730ab`，`vLLM 0.35.0`）**：全量 35 模块 Buildkite L1 CPU 回归（含 `--max-concurrent-batches` serve CLI / YAML / projection 校验、`VLLM_OMNI_PIPELINE_STEP_TIMEOUT` 有限正数解析、广播环形队列有界超时与释放 `_cv`、异步超时与迟到未知 RPC 错误的幂等故障回调通知、末级 `step_scheduler` 异常升级、`SIGTERM`/`SIGKILL` 清理竞态与全部 AR Diffusion / Hunyuan / MixFusion 回归）以及启动顺序边界用例共 **1,663 项全部通过**；56 个变更文件全量通过 `pre-commit`。
- **L2 / L3 多卡 CUDA 与 Ascend 验收**：2× A100（`vLLM 0.35.0`，`0f61a2b439`）已完成 Qwen-Image Dataset C 三拓扑对照（含峰值显存与 `PP2` vs `DP2` 16/16 逐像素一致）及全部 5 项生命周期场景（`abort` / `pause` / `close` / `worker-loss SIGKILL` / `worker-loss SIGTERM`）实测通过；4× Ascend 910B1（`vLLM 0.34.0+empty`）已完成 HunyuanImage-3.0 18 点批大小矩阵与样图校验。后续扩展验证覆盖真实上游 KV 的 `PP×TP` 多卡回放及 Ascend `vLLM 0.35.0` 容器回归。

## 5. Open Questions & Discussions

1. **`max_concurrent_batches` 的配置上界与显存保护**：当前仅校验正整数并默认取 `pipeline_parallel_size`。当显式值远大于 `pipeline_parallel_size` 时，社区是否需要告警日志或静态上界保护以防范 OOM？
2. **异步 Step-PP 步超时参数暴露**：当前内部为在途批次设置了默认 600s 完成期限与 5s 关闭排空上限；社区是否希望将单步超时作为可配置项暴露给超大分辨率场景？
3. **模型级数值一致性阈值**：Qwen-Image 与 HunyuanImage-3.0 开启 Step-PP / `PP×TP` 后对比 DP/TP 基线，社区偏好统一的 BF16 latent MSE/cosine 阈值，还是确定性同拓扑近零误差 + 跨拓扑常规 BF16 容差？

## 6. References

- **vLLM-Omni 现有设计文档**：
  - [Pipeline Parallel](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/pipeline_parallel.md)
  - [Diffusion Runtime](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/module/diffusion/diffusion_runtime.md)
  - [Async Diffusion Output](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/async_diffusion_output.md)
  - [Diffusion Continuous Batching](https://github.com/vllm-project/vllm-omni/blob/main/docs/design/feature/diffusion_continuous_batching.md)
- **参考性能负载**：
  - [Qwen-Image Serving Performance — Dataset C Mix-Resolution](https://github.com/vllm-project/vllm-omni/blob/main/benchmarks/diffusion/performance_dashboard/qwen_image_serving_performance.md#dataset-c-mix-resolution)
- **关联 RFC 与实现 PR**：
  - [RFC #11528](https://github.com/vllm-project/vllm-omni/issues/11528) · [PR #11527](https://github.com/vllm-project/vllm-omni/pull/11527)
- **HunyuanImage-3.0 DiT PP 相关 RFC / PR**：
  - [RFC #4617](https://github.com/vllm-project/vllm-omni/issues/4617)（open）：聚焦 HunyuanImage-3.0 DiT 模型级 PP 与 grouped `step_execution` 内的 microbatching，不覆盖两阶段异步提交与跨请求在途 batch 调度。
  - [PR #4618](https://github.com/vllm-project/vllm-omni/pull/4618)（2026-10-09 关闭未合入）与 [PR #4625](https://github.com/vllm-project/vllm-omni/pull/4625)（2026-06-24 关闭未合入）：早期 HunyuanImage-3.0 DiT PP 实现尝试。
  - [PR #4041](https://github.com/vllm-project/vllm-omni/pull/4041)（已合入）：HunyuanImage-3.0 grouped step batching 基础（不含 PP）。
  - [PR #2322](https://github.com/vllm-project/vllm-omni/pull/2322)（已合入）与 [RFC #2363](https://github.com/vllm-project/vllm-omni/issues/2363)（已关闭）：通用 Diffusion PP / `PipelineParallelMixin` 基础。
- **相邻但不同的实时视频 PP RFC**：
  - [RFC #2280](https://github.com/vllm-project/vllm-omni/issues/2280)：面向实时视频生成的 Temporal PP 与 Stream Batch，目标与流水语义不同。
