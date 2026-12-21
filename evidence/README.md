# Benchmark Output Artifacts and Raw Records (RFC #11528 / PR #11527)

This directory contains sanitized, reproducible output artifacts and raw benchmark records for both supported models in asynchronous diffusion Step-PP:

- **Conditioning prompt (both models):** `"A red panda reading a book in a sunlit garden, detailed photograph."` (`negative_prompt=""`, deterministic seeds `42 + request_index`, `output_type="pil"`, `dtype=bfloat16`).

---

## 1. Qwen-Image (`2× NVIDIA A100 80GB PCIe`, `vLLM 0.35.0`)

- **Runtime:** Python `3.12.9`, PyTorch `2.14.0+cu132`, CUDA `13.2`, vLLM `0.35.0`, Diffusers `0.42.1`, Transformers `5.25.1`
- **Commits:** PP2 candidate `0f61a2b439fa8225dc85fe2a931aa8e94037611c` vs merge-base `5b4685dcf6880e1525385fe9d799378b1fa715d1` (DP2, TP2)
- **Workload:** Dataset C mixed resolution (`4×512²/20 steps`, `4×768²/20 steps`, `7×1024²/25 steps`, `1×1536²/35 steps`), concurrency `8`, `max_num_seqs=1`, `2` warmups + `16` measured requests, `guidance_scale=4.0`, `PP2` `max_concurrent_batches=4`.
- **Manifest & raw records:**
  - [qwen/manifest.json](qwen/manifest.json)
  - [qwen/pp2/summary.json](qwen/pp2/summary.json) · [qwen/pp2/requests.json](qwen/pp2/requests.json)
  - [qwen/dp2/summary.json](qwen/dp2/summary.json) · [qwen/dp2/requests.json](qwen/dp2/requests.json)
  - [qwen/tp2/summary.json](qwen/tp2/summary.json) · [qwen/tp2/requests.json](qwen/tp2/requests.json)
  - Paired output comparisons: [qwen/compare-pp2-vs-dp2.json](qwen/compare-pp2-vs-dp2.json) (**16/16 bit-exact**, `max_abs=0`, `RMSE=0.0`, `cosine=1.000000`) · [qwen/compare-pp2-vs-tp2.json](qwen/compare-pp2-vs-tp2.json) (`cosine 0.9699–0.9996`)
  - Multi-GPU lifecycle (`abort`, `pause`, `close`, `worker-loss SIGKILL`, `worker-loss SIGTERM`): [qwen/lifecycle_0f61a2b4.json](qwen/lifecycle_0f61a2b4.json)

### Paired Decoded Image Samples (All 4 Dataset C Resolutions)

| Profile | Request ID (Seed) | PP2 (`0f61a2b439`) | DP2 (`5b4685dcf6`) | TP2 (`5b4685dcf6`) |
| --- | --- | --- | --- | --- |
| `512×512`, 20 steps | `c8-r0-q1` (`43`) | [PP2 PNG](qwen/pp2/c8-r0-q1_512x512-s20.png) | [DP2 PNG](qwen/dp2/c8-r0-q1_512x512-s20.png) | [TP2 PNG](qwen/tp2/c8-r0-q1_512x512-s20.png) |
| `768×768`, 20 steps | `c8-r0-q10` (`52`) | [PP2 PNG](qwen/pp2/c8-r0-q10_768x768-s20.png) | [DP2 PNG](qwen/dp2/c8-r0-q10_768x768-s20.png) | [TP2 PNG](qwen/tp2/c8-r0-q10_768x768-s20.png) |
| `1024×1024`, 25 steps | `c8-r0-q0` (`42`) | [PP2 PNG](qwen/pp2/c8-r0-q0_1024x1024-s25.png) | [DP2 PNG](qwen/dp2/c8-r0-q0_1024x1024-s25.png) | [TP2 PNG](qwen/tp2/c8-r0-q0_1024x1024-s25.png) |
| `1536×1536`, 35 steps | `c8-r0-q6` (`48`) | [PP2 PNG](qwen/pp2/c8-r0-q6_1536x1536-s35.png) | [DP2 PNG](qwen/dp2/c8-r0-q6_1536x1536-s35.png) | [TP2 PNG](qwen/tp2/c8-r0-q6_1536x1536-s35.png) |

| PP2 (`0f61a2b439`, `1024×1024`, seed 42) | DP2 (`5b4685dcf6`, `1024×1024`, seed 42 — bit-exact) | TP2 (`5b4685dcf6`, `1024×1024`, seed 42) |
| :---: | :---: | :---: |
| ![Qwen PP2 1024](qwen/pp2/c8-r0-q0_1024x1024-s25.png) | ![Qwen DP2 1024](qwen/dp2/c8-r0-q0_1024x1024-s25.png) | ![Qwen TP2 1024](qwen/tp2/c8-r0-q0_1024x1024-s25.png) |

---

## 2. HunyuanImage-3.0-Instruct DiT (`4× Ascend 910B1`, `vLLM 0.34.0+empty`)

- **Model revision:** `2ec2c78bee7d4b94157341fba86c4c2c7b1858b2`
- **Runtime:** PyTorch `2.10.0+cpu`, `torch-npu 2.10.0.post7`, vLLM `0.34.0+empty`, Diffusers `0.42.0`, Transformers `5.19.0`
- **Commits & harness:** PP candidate `dc62042337af05bb9ae4497baeef8c9bdd6b547f` (harness `7a75918edbdc320e742c1a76e09cbdb2811e0b97`), TP/SP baseline `9b753874d73fb40204418a457d22d802b731d19f` and DLO DP4 baseline `8430c2d2d2ddcc571a8182fb1f525c844a379f8b` (harness `b0ac5cd56a438d8b43f75dec1c8074cc144c7ea5`, DLO patch SHA256 `9d1f46625e44e985a395531aff5cc47d804f9e914d528b31c25873086723937e`). Not re-measured on `vLLM 0.35.0` Ascend.
- **Workload:** `1024×1024`, `20` steps, `guidance_scale=0.0`, `TORCH_SDPA`, `vae_bs=1`, `2` measured rounds per matrix point.
- **Manifest & raw records (all 16 passing matrix points + 2 warmup OOM boundaries):**
  - [hunyuan/manifest.json](hunyuan/manifest.json)
  - Passing points (`metrics.json`, `measure-0-summary.json`, `measure-1-summary.json`): `hunyuan/{pp4,pp2tp2,tp4,sp4ep4,dlo}_bs{1,2,4}/` and `hunyuan/dlo_bs8/`.
  - Warmup OOM boundaries (sanitized failure records): [hunyuan/pp4_bs8/failure.json](hunyuan/pp4_bs8/failure.json) (`51.67 GiB` allocated / `57.59 GiB` reserved) · [hunyuan/pp2tp2_bs8/failure.json](hunyuan/pp2tp2_bs8/failure.json) (`53.97 GiB` allocated / `58.52 GiB` reserved).
- **Cross-topology `seed=42` RGB parity vs `PP4 BS1`:**
  - `PP4 BS1` vs `DLO DP4 BS1`: **bit-exact** (`max_abs=0`, `RMSE=0.0000`, `cosine=1.000000`)
  - `PP4 BS1` vs `SP4×EP4 BS1`: `MAE=1.76`, `RMSE=4.36`, `cosine=0.999630`
  - `PP4 BS1` vs `PP2×TP2 BS1`: `MAE=2.39`, `RMSE=5.19`, `cosine=0.999483`
  - `PP4 BS1` vs `TP4 BS1`: `MAE=2.08`, `RMSE=5.78`, `cosine=0.999384`
  - `PP4 BS1` vs `PP4 BS4`: `MAE=1.97`, `RMSE=5.48`, `cosine=0.999438`

### Decoded Image Samples (`1024×1024`, `seed=42`)

| Case | Decoded PNG | Raw Summary & Metrics |
| --- | --- | --- |
| `PP4 BS1` | [measure-0-first.png](hunyuan/pp4_bs1/measure-0-first.png) | [metrics.json](hunyuan/pp4_bs1/metrics.json) · [measure-0-summary.json](hunyuan/pp4_bs1/measure-0-summary.json) |
| `PP2×TP2 BS1` | [measure-0-first.png](hunyuan/pp2tp2_bs1/measure-0-first.png) | [metrics.json](hunyuan/pp2tp2_bs1/metrics.json) · [measure-0-summary.json](hunyuan/pp2tp2_bs1/measure-0-summary.json) |
| `TP4 BS1` | [measure-0-first.png](hunyuan/tp4_bs1/measure-0-first.png) | [metrics.json](hunyuan/tp4_bs1/metrics.json) · [measure-0-summary.json](hunyuan/tp4_bs1/measure-0-summary.json) |
| `SP4×EP4 BS1` | [measure-0-first.png](hunyuan/sp4ep4_bs1/measure-0-first.png) | [metrics.json](hunyuan/sp4ep4_bs1/metrics.json) · [measure-0-summary.json](hunyuan/sp4ep4_bs1/measure-0-summary.json) |
| `DLO DP4 BS1` | [measure-0-first.png](hunyuan/dlo_bs1/measure-0-first.png) | [metrics.json](hunyuan/dlo_bs1/metrics.json) · [measure-0-summary.json](hunyuan/dlo_bs1/measure-0-summary.json) |
| `PP4 BS4` | [measure-0-first.png](hunyuan/pp4_bs4/measure-0-first.png) | [metrics.json](hunyuan/pp4_bs4/metrics.json) · [measure-0-summary.json](hunyuan/pp4_bs4/measure-0-summary.json) |
| `TP4 BS4` | [measure-0-first.png](hunyuan/tp4_bs4/measure-0-first.png) | [metrics.json](hunyuan/tp4_bs4/metrics.json) · [measure-0-summary.json](hunyuan/tp4_bs4/measure-0-summary.json) |
| `DLO DP4 BS8` | [measure-0-first.png](hunyuan/dlo_bs8/measure-0-first.png) | [metrics.json](hunyuan/dlo_bs8/metrics.json) · [measure-0-summary.json](hunyuan/dlo_bs8/measure-0-summary.json) |

| PP4 BS1 (`1024×1024`, seed 42) | DLO DP4 BS1 (`1024×1024`, seed 42 — bit-exact) | TP4 BS1 (`1024×1024`, seed 42) |
| :---: | :---: | :---: |
| ![Hunyuan PP4 BS1](hunyuan/pp4_bs1/measure-0-first.png) | ![Hunyuan DLO BS1](hunyuan/dlo_bs1/measure-0-first.png) | ![Hunyuan TP4 BS1](hunyuan/tp4_bs1/measure-0-first.png) |
