# Lab Log — Heterogeneous Model Adaptation

Hardware: `lucebox10` (Lucebox Zero 495)
- Target GPU (`hip:0`): AMD Radeon AI PRO R9700 (`gfx1201`), 32,624 MiB VRAM
- Expert GPU (`hip:1`): AMD Ryzen AI MAX+ PRO 495 (`gfx1151`), 131,072 MiB unified VRAM (+ 61 GiB host RAM)
- Baseline commit: `4c91581e` (`Luce-Org/lucebox` `main`)
- Primary model: Mistral 5 Nano 95B-A7B (`NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` + `MTP/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`)

---

## Run 00 — Baseline Characterization (`main`, pre-adaptation)

### Hypothesis & Expected Numbers (committed before run)
- **Default two-chip profile (`nemochonk-r9700-strix`, Asymmetric TP)**:
  - **With MTP (default depth=2, verify T=3):** Expect ~115–135 tok/s greedy decode (card cites 121.5–132.6 tok/s), ~16–20 ms/verify-step, ~2.0–2.4 tokens/step.
  - **Without MTP (`--no-draft`, T=1):** Expect ~55–70 tok/s (~14–18 ms/token).
  - **Memory:** ~27–30 GiB on R9700 (`hip:0`), ~30–40 GiB on Strix Halo (`hip:1`).
  - **Bottleneck:** Under Asymmetric TP, Strix Halo executes its `ff_e` slice of every routed expert in every split MoE layer on every token. Because Strix Halo unified memory bandwidth is ~2.6× slower than R9700 GDDR6, Strix Halo should dominate step time on split layers while R9700 sits idle waiting at the per-layer join.
- **Dynamic Hot-Expert EP (`NEMOCHONK_EXPERT_MODE=ep`)**:
  - Without model/routing adaptation, hot-slot hit rate will be moderate (~30–50% depending on slots/layer), and under MTP verify (`T=3`, 30 routed picks/layer), the union of cold experts will still stall Strix Halo on nearly every layer—expect slower or roughly comparable decode to Asymmetric TP.

### Planned Measurements
1. Greedy decode tok/s, TTFT, and MTP acceptance across 3 domains (prose, coding, math; `max_tokens=256`, `temperature=0`).
2. `NEMOCHONK_PROFILE=1` step/draft/verify breakdowns and peak VRAM on `hip:0` and `hip:1`.
3. Follow-up: instrument exact per-layer HIP event timeline (R9700 compute, Strix Halo compute, cross-device transfers, idle gaps).

### Actual Results (Run 00 — Mistral 5 Nano 95B-A7B MXFP4)

| Config | Avg Decode (tok/s) | Prose / Code / Math | Step Latency (median) | TTFT (avg) | Peak VRAM (R9700 / Strix) |
|---|---:|---|---:|---:|---|
| `tp_mtp` (`main` default, MTP `k=3`, `T=4`) | **128.24** | 103.9 / 122.9 / 158.0 | **15.37 ms** (`T=4`) + **3.64 ms** (MTP) | 191.2 ms | 28.06 / 27.58 GiB |
| `tp_ar` (`main` TP, `MTP=0`, `T=1`) | **77.24** | 77.1 / 77.3 / 77.3 | **13.18 ms** (`T=1`) | 204.2 ms | 26.99 / 27.37 GiB |
| `ep_mtp` (`NEMOCHONK_EXPERT_MODE=ep`, 273/512 slots) | **107.42** | 91.8 / 100.0 / 130.5 | **16.95 ms** (`T=4`, 63.0% hit) | 232.0 ms | 31.20 / 47.99 GiB |
| `ep_ar` (`NEMOCHONK_EXPERT_MODE=ep`, `MTP=0`, 278/512 slots) | **70.60** | 70.5 / 70.7 / 70.7 | **14.54 ms** (`T=1`, 78.6% hit) | 255.2 ms | 31.40 / 47.77 GiB |

### Hardware GPU Timeline Breakdown (`LUCE_SPLIT_TIMELINE`, median over 10 steady-state steps)

| Config | GPU Span | R9700 Active | R9700 Idle Gaps | Strix Halo Active | Strix Halo Idle | Transfers (sum / bytes) |
|---|---:|---:|---:|---:|---:|---:|
| `tp_mtp` (`T=4`) | 16.39 ms | **15.07 ms (91.9%)** | **1.32 ms (8.1%)** | 9.55 ms (58.2%) | 6.82 ms (41.6%) | 0.80 ms / 894 KiB |
| `tp_ar` (`T=1`) | 13.95 ms | **12.98 ms (93.0%)** | **0.98 ms (7.0%)** | 3.24 ms (23.2%) | 10.72 ms (76.9%) | 0.69 ms / 170 KiB |
| `ep_mtp` (`T=4`) | 18.89 ms | **16.45 ms (87.1%)** | **2.49 ms (13.2%)** | 10.12 ms (53.6%) | 8.88 ms (47.0%) | 1.55 ms / 2697 KiB |
| `ep_ar` (`T=1`) | 16.15 ms | **14.01 ms (86.8%)** | **2.05 ms (12.7%)** | 3.00 ms (18.6%) | 13.02 ms (80.7%) | 1.07 ms / 686 KiB |

*(Note: `LUCE_SPLIT_TIMELINE` adds ~0.8–1.0 ms instrumentation sync overhead only when explicitly enabled; unset = 0% overhead.)*

### Key Engineering Finding (Amdahl Law Ceiling on Mistral 5 Nano Default Profile)
- In `ep_ar` / `ep_mtp` (where R9700 routed `MUL_MAT_ID` is separated into its own split), R9700 **non-routed-expert work alone** (GDN/MQA attention + dense FFNs + always-on shared experts + router + LM head) takes **12.68 ms (`T=1`)** and **13.13 ms (`T=4`)**.
- Because `main` already uses finely balanced Asymmetric TP (`ab75c091`) on Mistral 5 Nano (only 50 GiB total, with 19.9 GiB of TP expert slices on R9700), **R9700 is already 92–93% utilized** and spends only **0.98–1.32 ms (7–8%)** waiting on slow memory.
- **Implication:** Cutting slow-memory routed expert work to *zero* on Mistral 5 Nano default profile has an Amdahl ceiling of only **~1.05× (`T=1`) / ~1.13× (`T=4` + MTP)**—far short of the 1.5×–2× wall-clock target unless R9700's own dense/shared/routed compute is also cut, **or** we evaluate **Qwen 3.8 Flash-Next** / **DeepSeek V4.1 Flash** where slow unified memory actually dominates wall-clock decode.
- Next: Discuss with team and profile **Qwen 3.8 Flash-Next** (and/or **DeepSeek V4.1 Flash**) using the same `LUCE_SPLIT_TIMELINE` profiler to check where R9700 actually stalls on slow memory.

---

## Run 01 — Baseline Characterization: Qwen 3.8 Flash-Next (`UD-Q4_K_XL` + MTP)

### Hypothesis & Expected Numbers (committed before run)
- **Model:** `Qwen3.8-Flash-Next-UD-Q4_K_XL` (48 layers: 36 GDN + 12 QSA, 512 routed experts top-10 + 1 shared expert, ~71.7 GiB routed experts on `hip:1` Strix Halo, dense + KV + MTP on `hip:0` R9700).
- **Profile:** `qwen-next-r9700-strix` (`--target-device hip:0 --expert-device hip:1`, tested at `--max-ctx 65536` and `--max-ctx auto` with `LUCE_HIP_NO_AUTO_UMA=1` so Strix Halo uses its 128 GiB dedicated VRAM).
- **Expected baseline speeds:**
  - **With MTP (adaptive verify):** ~60–75 tok/s greedy decode.
  - **Without MTP (`--verify-width 1`, `T=1`):** ~25–35 tok/s (~28–40 ms/token).
- **Expected GPU timeline breakdown:** Unlike Mistral 5 Nano (where R9700 was 92–93% busy due to Asymmetric TP), Qwen 3.8 Flash-Next keeps all 71.7 GiB of routed experts on Strix Halo (no TP). Expect **Strix Halo (`hip:1`) to dominate wall-clock decode (~65–80% of step time)** and **R9700 (`hip:0`) to spend >50–65% of the step idle waiting on slow unified memory**—giving a genuine >2× Amdahl ceiling from heterogeneous model adaptation.

### Actual Results (Run 01 — Qwen 3.8 Flash-Next `UD-Q4_K_XL` + MTP, `--max-ctx 65536`)

| Config | Avg Decode (tok/s) | Prose / Code / Math | Step Latency (median) | TTFT (avg) | Peak VRAM (R9700 / Strix) |
|---|---:|---|---:|---:|---|
| `qwen38_mtp` (`qwen-next-r9700-strix`, adaptive MTP) | **70.80** | 65.7 / 73.4 / 73.3 | **25.6 ms (`T=2`), 32.7 ms (`T=3`), 40.6 ms (`T=4`)** + 0.9 ms/draft | 317.3 ms | 11.23 / 74.32 GiB |
| `qwen38_ar` (`--verify-width 1`, `T=1`) | **58.62** | 58.4 / 58.7 / 58.7 | **17.0 ms** (`T=1`) | 329.8 ms | 7.34 / 74.23 GiB |

### Hardware GPU Timeline Breakdown (`LUCE_SPLIT_TIMELINE`, median over 10 steady-state steps)

| Config | GPU Span | R9700 Active (non-MoE) | R9700 Idle Gaps | Strix Halo Active (MoE `mmid`) | Strix Halo Idle | Transfers (sum / bytes) |
|---|---:|---:|---:|---:|---:|---:|
| `qwen38_mtp` (`T=3`) | 31.92 ms | **19.59 ms (61.4%)** | **12.33 ms (38.6%)** | **28.85 ms (90.4%)** (`17.32 ms` `mmid`) | 3.07 ms (9.6%) | 1.98 ms / 4.84 MiB |
| `qwen38_ar` (`T=1`) | 18.55 ms | **16.76 ms (90.4%)** | **1.79 ms (9.7%)** | **16.09 ms (86.7%)** (`6.07 ms` `mmid`) | 2.46 ms (13.3%) | 1.48 ms / 1.14 MiB |

### Key Engineering Finding (Qwen 3.8 Flash-Next)
- **Wall 1 is glaring on speculative verification:** Verify step time explodes linearly with draft width (`17.0 ms` at `T=1` → `25.6 ms` at `T=2` → `32.7 ms` at `T=3` → `40.6 ms` at `T=4`), forcing the adaptive MTP controller down to `k=1..2` (only 1.21× over AR despite 64–70% acceptance and 0.9 ms drafting!). Cutting Strix Halo MoE work by >50% (plus using the ~20 GiB of unused R9700 VRAM!) can unlock **~1.7×–2.2× speculative decode speedup** (from 70.8 → ~120–155 tok/s).
- **However, on single-token (`T=1`) decode:** R9700's own 48-layer non-MoE work (GDN/QSA + 4-stream HC + shared expert + router) already takes **16.76 ms** out of **18.55 ms** (90.4% active), while Strix Halo `MUL_MAT_ID` is only 6.07 ms—so single-token `T=1` Amdahl ceiling from cutting Strix Halo alone is only **~1.05×–1.10×** (unless R9700 compute is also reduced or we look at DeepSeek V4.1 Flash).
- **Next:** Measure DeepSeek V4.1 Flash (`LuceDS41-128G`) to complete our 3-model baseline map before picking the primary model.

---

## Run 02 — Baseline Characterization: DeepSeek V4.1 Flash (`LuceDS41-128G` + DSpark)

### Hypothesis & Expected Numbers (committed before run)
- **Model:** `DeepSeek-V4.1-Flash-1214-LuceDS41-128G.gguf` (40 layers, 384 routed experts top-5/6 + shared expert, LuceQuant LUT-VQ, 128 GB resident with zero SSD expert streaming) + `DeepSeek-V4.1-Flash-1214-DSpark-draft-Q2K-Q4K.gguf`.
- **Profile:** `luceds41-128g` (`--target-device hip:0 --expert-device hip:1 --draft-device hip:0`, KL-calibrated static router bias on 14,032 cold experts, 75 protected massive experts, ~33 hot experts/layer on R9700).
- **Expected baseline speeds:**
  - **With DSpark speculative decoding:** ~45–75 tok/s greedy decode (README cites 41.5–75.0 tok/s: code ~65, math ~75).
  - **Without speculative decoding (`--no-draft`, `T=1`):** ~20–32 tok/s (~30–50 ms/token).
- **Expected GPU timeline breakdown:** Because only ~8.6% of routed experts fit on R9700 (`~33/384` per layer) while dense weights are compact (~8 GiB), expect **both single-token (`T=1`) AND speculative verify steps to be heavily Strix-Halo-bound**, with R9700 spending **>55–75% of decode waiting in idle gaps** on slow unified memory—making DeepSeek V4.1 Flash the strongest candidate if we need >1.5×–2× speedup on *both* single-token and speculative decode.

### Actual Results (Run 02 — DeepSeek V4.1 Flash `LuceDS41-128G` + DSpark, `--max-ctx 65536`)

| Config | Avg Decode (tok/s) | Prose / Code / Math | Step Latency (median) | TTFT (avg) | Peak VRAM (R9700 / Strix) | Load Time |
|---|---:|---|---:|---:|---|---:|
| `ds41_spec` (`luceds41-128g` + DSpark) | **53.34** | 40.7 / 53.4 / 65.9 | **43.3–63.8 ms** (`q2`..`q5`) + **3.2 ms** DSpark | 986.8 ms | 26.50 / 110.15 GiB | 157 s |
| `ds41_ar` (`--no-draft`, `T=1`) | **32.99** | 32.7 / 33.2 / 33.1 | **30.3 ms** (`T=1`) | 977.8 ms | 21.69 / 110.04 GiB | 153 s |

### Hardware GPU Timeline Breakdown (`LUCE_SPLIT_TIMELINE`, median over 10 steady-state steps)

| Config | GPU Span | R9700 Active (`mmid` / `non-mmid`) | R9700 Idle Gaps | Strix Halo Active (`mmid`) | Strix Halo Idle | Transfers |
|---|---:|---|---:|---:|---:|---|
| `ds41_spec` (`q2..q5`) | 50.85 ms | **38.77 ms (76.3%)** (`16.46` / `22.32`) | **10.70 ms (21.0%)** | **23.71 ms (46.6%)** (`23.71`) | 25.87 ms | 0.93 ms / 3.13 MiB |
| `ds41_ar` (`T=1`) | 31.82 ms | **29.47 ms (92.6%)** (`12.01` / `17.46`) | **2.32 ms (7.3%)** | **8.90 ms (28.0%)** (`8.90`) | 22.93 ms | 0.59 ms / 0.78 MiB |

*(Note: In `ds41_spec`, Strix Halo cold work is concentrated in deep layers: Q1=1.88 ms, Q2=3.29 ms, Q3=3.92 ms, Q4=3.77 ms, matching the non-uniform `placement_luceds41_128g.json` + KL router bias.)*

---

## Complete 3-Model Baseline Comparison (`main`, `lucebox10`: R9700 32 GB + Strix Halo 192 GB)

| Model | Default Profile | Spec Decode | AR (`T=1`) | TTFT (Spec) | Load Time | Free R9700 VRAM | Spec Verify Strix `mmid` | Spec R9700 Idle | AR (`T=1`) R9700 Active |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Mistral 5 Nano 95B-A7B** | `nemochonk-r9700-strix` (Asymmetric TP + MTP) | **128.2 tok/s** | **77.2 tok/s** | 191 ms | 8 s | ~4.5 GiB | 8.5 ms / 16.4 ms | **1.3 ms (8%)** | 13.0 ms (93%) |
| **Qwen 3.8 Flash-Next** | `qwen-next-r9700-strix` (Hot/Cold EP + MTP) | **70.8 tok/s** | **58.6 tok/s** | 317 ms | 15 s | **~21.4 GiB** | **17.3–32.2 ms / 32–51 ms** | **12.3 ms (39%) at `T=3`** | 16.8 ms (90%) |
| **DeepSeek V4.1 Flash** | `luceds41-128g` (Hot/Cold + Router Bias + DSpark) | **53.3 tok/s** | **33.0 tok/s** | 987 ms | 155 s | ~6.1 GiB | 23.7 ms / 50.9 ms | **10.7 ms (21%)** | 29.5 ms (93%) |

---

## Task 4 — Toy Model Findings (`server/scripts/hma/toy_model/`)

- Built and ran `server/scripts/hma/toy_model/toy_two_walls.py` ($E=64$, top-6 + gated shared expert, 25% Prose-calibrated hot / 75% cold, unseen Code/Math specialist subspace).
- **Wall 1 confirmed analytically & empirically:** $\mathbb{E}[|U_{\text{cold}}(B)|] = \sum_{e \notin \mathcal{H}} (1 - (1 - q_e)^B)$ matched simulation to within 0.01–0.02 across all $\lambda$ (`85.7%` hit rate still yielded `4.08` distinct cold experts/layer at `B=5`, stalling `99.0%` of layers; correlated batches `corr=0.65` still yielded `3.40`).
- **Wall 2 confirmed:** Pushing static $\lambda$ high enough to cut `B=5` slow work by >80% drove unseen Code/Math KL to `0.227 -> 1.070` (`-2.1% -> -7.6%` top-1 drop).
- **Key algorithmic discoveries carried directly into Qwen 3.8 Flash-Next (Tasks 1–3):**
  1. **Confidence Gate ($\theta_l$) + Speculative Batch-Union Cold Cap ($C_l$)** cuts slow-memory work by **83%** on both `B=1` and `B=5` while cutting unseen Code/Math KL by **3.7×** (`0.2272 -> 0.0615`) and L2 by **56%** (`0.0688 -> 0.0303`) vs. static $\lambda$.
  2. **Hot-only drop-mass compensation ($\beta_l$)** strictly beats naive full weight renormalization (which blew up OOD L2 by +76%) and works synergistically with **scale-invariant $O(1)$-VRAM shared-expert ridge absorption** (`W_down_sh`).
  3. **Negative ablations ruled out early:** Naive cold-expert weight merging (`28.6%` Code acc) and statically forcing specialist layers cold-free (`4.4%` Code acc) both fail under domain shift.
