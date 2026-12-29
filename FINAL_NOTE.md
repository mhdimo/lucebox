# Heterogeneous Model Adaptation (HMA) — Final Engineering Note

**Hardware:** Lucebox Zero 495 (`hip:0` Radeon AI PRO R9700 32 GB GDDR6 + `hip:1` Ryzen AI MAX+ PRO 495 / Strix Halo 128 GB unified LPDDR5X, ROCm 7.2.4, `LUCE_HIP_NO_AUTO_UMA=1`).  
**Branch:** `feat/heterogeneous-adaptation` | **Full Experiment Log:** [`LAB_LOG.md`](LAB_LOG.md)

---

## 1. Executive Summary

Split MoE inference on a fast-small + slow-large two-chip node hits two compounding walls:
1. **Wall 1 — Speculative batch-union amplification:** Each token selects `top-k` routed experts (`k=10`). Verifying `T=4..5` speculative draft tokens together explodes the slow-memory expert union to `~36-43` unique experts per layer (`~5.5 GiB` streamed from Strix Halo LPDDR5X per verify step on Qwen 3.8), stalling the fast R9700 GPU **33% of every step** (`9.06 ms` idle).
2. **Wall 2 — OOD collapse without weight adaptation:** Naively dropping or rescaling cold experts degrades Coding/Math accuracy off-domain, while `main`'s existing `--expert-placement` caused a **5× PCIe transfer blowup** (`3.60 -> 17.48 MiB/step`) and regressed AR (`T=1`) decode by **-22%** (`59.4 -> 46.0 tok/s`).

We built an end-to-end **Heterogeneous Model Adaptation (HMA)** pipeline (`--hma-dir`) and model-agnostic CLI (`server/scripts/hma/hma_adapt.py`) calibrated **strictly on Prose only** (`wikitext2_train_prose.txt`, zero Coding/Math/test leakage) that combines four co-designed components:
1. **Non-uniform per-layer hot-expert placement** (`build_manifest.py`): allocates fast-GPU VRAM slots proportionally to per-layer speculative batch-union cold-reduction marginal gain (handling hybrid dense + MoE architectures automatically).
2. **Zero-scratch fused routing kernel + local fast-GPU combine** (`GGML_MOE_FUSED_HMA_ROUTES` in `moe-fused.cu` + `ggml_inkling2_moe_masked_sum`): runs in `0.107 ms/tok` (`2.2 us/layer`), eliminates the `5×` PCIe blowup (`17.48 -> 3.42 MiB`), and removes AR regression.
3. **Cold-only gating + rank-fair speculative batch-union cap**: locks `theta_hot = 0.0` (never pruning fast-GPU experts) and bounds unique slow-memory experts (`cap_base + cap_per_tok * T`) using rank-fair scoring (`+10.0` for `k==0`, `+2.0` for `k==1` across all verify tokens, `+0.05` tie-breaker for `t==0`) so draft tokens `t=1..T-1` are never starved of their top-1 Coding/Math specialists.
4. **Fast `O(1)`-VRAM closed-form weight adaptation folded in-place** (`hma_qwen4exp_adapt`, `hma_nemochonk_tool`): streams 16K Prose tokens in constant extra VRAM, solves per-layer cross-validated ridge regression to absorb dropped cold-expert residuals into the fast GPU's always-on shared expert (`ffn_down_shexp` on Qwen 3.8) or latent up-projection (`ffn_latent_up` on Mistral 5 Nano), and re-quantizes directly into `hma_weights.bin` (**0% extra serving VRAM, 0% runtime overhead, 2.1–3.6 min total wall time**).

---

## 2. Scorecards Across All 4 Tasks

### Tasks 1 & 2 — Primary Model: Qwen 3.8 Flash-Next (125B-A10B, 48 MoE Layers, 512 Experts Top-10, `UD-Q4_K_XL`)
*(All runs: HIP Graphs ON, `--max-ctx 65536`, strictly Prose-only calibration.)*

| Configuration | Adapt Cost / Overlay | Held-out Prose PPL (`B=4 1024` / `B=1 512`) | HumanEval (64) Acc / Med tok/s | GSM8K (64) Acc / Med tok/s | MATH-500 (32) Acc / Med tok/s | MTP Short Avg / 16K | AR (`T=1`) | Strix `mmid` (MTP / AR) | R9700 Idle (MTP) | PCIe (MTP) |
|---|---:|---|---:|---:|---:|---|---:|---|---:|---:|
| **`main` baseline** | — | `1.854 / 1.658` | `89.1% (57/64)` / `114.3` | `89.1% (57/64)` / `94.3` | `53.1% (17/32)` / `94.5` | `79.3 / 55.2` | `59.4 tok/s` | `14.39 / 6.51 ms` | `33%` | `3.60 MiB` |
| `main + --expert-placement` | 30s CSV | `1.854 / 1.658` | — | — | — | `90.4 / 61.0` | `46.0 (-22%)` | `9.73 / 3.22 ms` | `18%` | `17.48 MiB` |
| **HMA Best Balanced (`r06_c` + rank-fair)** | `3.5m` / `64.7 MiB` | `1.932` (`KL 0.172`) | **`82.8% (53/64)`** / **`184.7 (1.62x)`** | `84.4%*` / `137.1` | `50.0%*` / `133.7` | `101.5* / 72.0*` | **`59.2 tok/s`** | **`4.62 (-68%) / 2.59 (-60%) ms`** | **`9%`** | **`3.42 MiB`** |
| **HMA Safest (`r06_f_final`, `L00..05` prot.)** | **`3.4m` / `54.8 MiB`** | **`1.886 / 1.622`** (`KL 0.120`) | `78.1% (50/64)**` / **`165.3 (1.45x)`** | **`85.9% (55/64)`** / **`134.0 (1.42x)`** | **`59.4% (19/32, +6.3%)`** / **`130.9 (1.39x)`** | **`106.8 (1.35x) / 72.9 (1.32x)`** | **`59.1 tok/s`** | **`5.42 (-62%) / 2.96 (-55%) ms`** | **`10%`** | **`3.51 MiB`** |
| HMA Max-Speed (`r06_b`, `th_h=0.08` abl.) | `3.5m` / `79.7 MiB` | `2.051` (`KL 0.359`) | `70.3%` / `158.7` | `85.9%` / `139.7 (1.48x)` | `53.1%` / `138.3 (1.46x)` | **`116.0 (1.46x) / 75.0 (1.36x)`** | `59.1 tok/s` | **`3.51 (-76%) / 2.22 (-66%) ms`** | **`8%`** | `3.51 MiB` |

- **Per-Layer GPU Timeline Breakdown (`LUCE_SPLIT_TIMELINE`, Qwen 3.8 `main` vs HMA `r06_f_final`, median across 10 steady-state steps):**

| Layer Band (12 layers each) | `main` MTP: R9700 / **Strix (`mmid`)** / Xfer / **R9700 Idle** | **HMA MTP**: R9700 (`hot mmid`) / **Strix (`mmid`)** / Xfer / **R9700 Idle** | `main` AR: Strix (`mmid`) | **HMA AR**: Strix (`mmid`) |
|---|---|---|---|---|
| **`L00–L11`** | `4.66` / **`6.50` (`4.03`)** / `0.34` / **`2.52 ms`** | `5.25` (`1.76`) / **`1.39` (`1.39`, -66%)** / `0.34` / **`0.50 ms` (-80%)** | `3.91` (`1.72 ms`) | **`0.79` (`0.79 ms`, -54%)** |
| **`L12–L23`** | `4.38` / **`5.99` (`3.56`)** / `0.36` / **`2.10 ms`** | `4.80` (`1.41`) / **`1.39` (`1.39`, -61%)** / `0.37` / **`0.58 ms` (-72%)** | `3.85` (`1.60 ms`) | **`0.73` (`0.73 ms`, -54%)** |
| **`L24–L35`** | `4.36` / **`5.85` (`3.45`)** / `0.36` / **`1.97 ms`** | `4.74` (`1.34`) / **`1.39` (`1.39`, -60%)** / `0.37` / **`0.60 ms` (-70%)** | `3.83` (`1.59 ms`) | **`0.81` (`0.81 ms`, -49%)** |
| **`L36–L47`** | `4.35` / **`5.73` (`3.35`)** / `0.34` / **`1.82 ms`** | `5.00` (`1.65`) / **`1.31` (`1.31`, -61%)** / `0.37` / **`0.51 ms` (-72%)** | `3.85` (`1.59 ms`) | **`0.67` (`0.67 ms`, -58%)** |

*(On DeepSeek V4.1 Flash DSpark verify, R9700 idle dropped across every 10-layer band too: `L00–09: 0.90 -> 0.42 ms`, `L10–19: 2.59 -> 0.64 ms (-75%)`, `L20–29: 3.61 -> 1.44 ms (-60%)`, `L30–39: 2.73 -> 0.96 ms (-65%)`.)*
- **Hardware-verified `rocprofv3` Strix Halo compute cut:** `-79.8%` (`6.20 -> 1.25 ms/tok` on `r05_b_dual_gentle`), confirming real slow-memory reduction beyond wall-clock timers.
- **Cold TTFT (`4K / 16K`):** `2.13s / 7.83s` vs `2.10s / 7.57s` on `main` (no regression). Peak VRAM: `27.88 / 31.86 GiB` R9700, `72.98 / 128 GiB` Strix.
- **Why `T=1` AR plateaus at `59.2 tok/s`:** `rocprofv3` showed R9700's dense non-MoE layers alone take `12.19 ms/tok` at `T=1` (Amdahl floor); MTP amortizes dense layers across `T=4..5` tokens, converting the slow-memory cut directly into `1.35x-1.62x` end-to-end throughput gains.
- *(\*Pre-rank-fair measurements for `r06_c` GSM8K/MATH/short; HumanEval `82.8% @ 184.7 tok/s` was post-rank-fair. \*\*On `r06_f_final`, 8/14 HumanEval misses were unclosed markdown fences hitting `max_tokens=512`, vs 4/7 on `main`.)*

### Task 3 — Untouched Model-Agnostic CLI (`hma_adapt.py`) Blind Stress Tests

1. **Tighter Fast-GPU Budgets on Qwen 3.8 (`10 GiB` = 14% of routed experts, `8 GiB` = 11%):**
   - **`10 GiB` (3.6 min total, auto KL guardrail PASS `KL 0.191`):** Short avg MTP **`109.9 tok/s (1.39x)`**, 4K MTP **`83.6 tok/s (1.39x)`**, AR **`59.2 tok/s`** (`0%` reg), Strix `mmid` **`-62%` MTP / `-47%` AR**, R9700 idle **`12%`**, HumanEval(32) **`87.5% (28/32)` @ `165.8 tok/s (1.45x)`**, GSM8K(32) `78.1% (25/32)` @ **`123.7 tok/s (1.31x)`**.
   - **`8 GiB` (3.1 min total, auto KL guardrail PASS `KL 0.218`):** Short avg MTP **`106.0 tok/s (1.34x)`**, 16K MTP **`75.0 tok/s (1.36x)`**, AR **`59.2 tok/s`**, Strix `mmid` **`-47%` MTP / `-45%` AR**, R9700 idle **`14.5%`**.

2. **Second Split MoE Architecture — Mistral 5 Nano 95B-A7B (`nemochonk`, 40 layers = 28 MoE + 4 dense + 8 no-FFN, MXFP4) @ Tight `12 GiB` Budget:**
   - Completed end-to-end in **`2.1 min` (`127.2s`)** (`65.2s` streaming `768x768` latent ridge into `Q8_0` `ffn_latent_up`, `mean_R2 = 0.072`, `66.9 MiB` overlay).
   - Auto Prose KL Guardrail: **`PPL 4.677`** (vs `main` `4.660`), **`top1 = 95.02%`**, **`KL = 0.0130`**.

| Mistral 5 Nano Mode (`--max-ctx 65536`) | R9700 VRAM | Short MTP | Code MTP | AR (`T=1`) | Strix `mmid` (MTP / AR) | R9700 Idle | PCIe (MTP / AR) | HumanEval (32) | GSM8K (32) |
|---|---:|---:|---:|---:|---|---:|---|---|---|
| `main` EP (`NEMOCHONK_EXPERT_MODE=ep`) | `30.37 GiB` | `116.1` | `108.3` | `66.9` | `8.50 / 2.78 ms` | `11.2%` | `2.63 / 0.67 MiB` | `90.6% @ 135.4` | `62.5% @ 132.6` |
| `main` TP (default Asymmetric TP) | `27.29 GiB` | `126.2` | `113.0` | `78.7` | `8.51 / 3.41 ms` | `8.6%` | `0.87 / 0.17 MiB` | — | — |
| **HMA `12 GiB` (blind CLI, `2.1 min`)** | **`18.57 GiB`** | **`125.2`** | **`123.1`** | **`77.6`** | **`4.48 (-47%) / 2.12 (-38% vs TP) ms`** | **`5.8%`** | **`0.71 / 0.17 MiB`** | **`87.5% @ 147.4`** | **`59.4% @ 141.3`** |

3. **Bonus 3rd Split MoE Architecture — DeepSeek V4.1 Flash (`LuceDS41-128G`, 40 MoE Layers, 384 Experts Top-6, LuceQuant LUT-VQ + `Q8_0` Shared Experts):**
   - Plugged HMA directly into `deepseek4`'s single fused hybrid choke point (`build_moe_hybrid_ffn_graph` + `moe_spec_budget_kernel` with rank-fair cap & `no_renorm` for both `T=1` AR and `T=2..5` DSpark verify), plus streaming `O(1)`-VRAM `2304x2304` closed-form CV ridge folded in-place into all **40/40** `Q8_0` `blk.<il>.ffn_down_shexp.weight` tensors (`28.3 min`, `mean_R2 = 0.0383`, peaking at `0.1191` on `L39`, **`0.00 GiB` extra serving VRAM**, `0%` overhead).
   - Directly beat BOTH Lucebox's flagship `luceds41-128g` profile AND `main --verify-expert-budget 6` (which uses `t=0` hogging + naive `renorm` + no weight adaptation):

| DeepSeek V4.1 Flash (`LuceDS41-128G`, `--max-ctx 65536`) | Prose PPL (`1024 B=4`) / KL | Short Spec | Code / 4K Spec | AR (`T=1`) Short / 4K | HumanEval (32) | GSM8K (32) | Strix `mmid` (Spec / AR) | R9700 Idle (Spec) |
|---|---|---:|---|---|---|---|---|---:|
| **`main` (`luceds41-128g`)** | `2.374` / `0.000` | `51.3 tok/s` | `46.6 / 39.5` | `33.2 / 29.6` | `96.9% @ 81.1` | `93.8% @ 70.1` | `23.12 / 10.10 ms` | `21.2%` |
| `main` + `--verify-expert-budget 6` | `2.932` / `0.1872` | `63.3 tok/s` | `64.0 / 40.0` | *(no T=1)* | `96.9% @ 91.7` | — | `15.81 ms` / `—` | `10.0%` |
| **Our HMA (`--hma-dir`, 40/40 `Q8_0` ridge)** | **`2.491` / `0.0465` (`4.0x` lower KL!)** | **`66.1 (+29%)`** | **`70.1 (+50%) / 49.3 (+25%)`** | **`34.1 / 32.5 (+10%)`** | **`93.8% @ 94.0 (+16%)`** | **`93.8% (exact!) @ 82.5 (+18%)`** | **`17.16 / 8.45 ms`** | **`8.5%`** |

### Task 4 — Toy Model of the Two Walls (`server/scripts/hma/toy_model/`)
- Reproduces Wall 1 (`B=5` cold union `3.6x-4.4x` larger than `B=1`) and Wall 2 (static router penalties & blind pruning collapse OOD Code accuracy while Prose looks fine).
- Predicted two critical design choices later verified at 125B scale: (a) **surviving-weight renormalization hurts** because dropped tail experts are nearly orthogonal to surviving experts; (b) **CV ridge adaptation into the fast-GPU shared expert** recovers OOD quality at zero serving overhead.

---

## 3. What Broke & What We Fixed (Key Engineering Lessons)

1. **ROCm `private_segment_size = 2,320 B` scratch stall (`+6.48 ms/tok`):** Local arrays in `moe_hma_routes_kernel` spilled to scratch memory across 48 layers. Moving them to `__shared__` (`0 B` scratch) cut the kernel to `0.107 ms/tok`.
2. **`main`'s `5×` PCIe blowup (`combine_lanes`):** Combining hot+cold outputs locally on R9700 via `ggml_inkling2_moe_masked_sum` cut PCIe by `5.1×` on Qwen 3.8 and `3.7×-4.0×` on Mistral 5 Nano, eliminating the `-22%` AR regression.
3. **Batch-union cap `t=0` starvation bug (`+14.1%` HumanEval fix):** Giving token `t=0` a flat `+10.0` bonus on all its cold picks starved draft tokens `t=1..6` of their top-1 Coding specialists when adaptive MTP ramped to `T=6..8`. Switching to rank-fair scoring (`+10.0` for `k==0`, `+2.0` for `k==1` across all verify tokens, `+0.05` tie-breaker for `t==0`) immediately jumped HumanEval(64) from `68.75% -> 82.81%` at `184.7 tok/s`.
4. **Negative ablations explicitly dropped:** (a) Surviving-weight `renorm_beta > 0` strictly degraded PPL on both toy and 125B (`2.003 -> 2.199`), so `renorm_beta = 0.0`; (b) Hot-expert pruning (`theta_hot > 0`) hurt HumanEval (`70.3%`), so `theta_hot = 0.0` is locked by default.

---

## 4. Reproducible Commands & Tests

```bash
# 1. Adapt any supported split MoE model on main (Qwen 3.8, Mistral 5 Nano, or DeepSeek V4.1 Flash) to a target fast-GPU budget
LUCE_HIP_NO_AUTO_UMA=1 python3 server/scripts/hma/hma_adapt.py \
  --model <model.gguf> \
  --fast-budget-mb <MB> \
  --calib-text <prose_train.txt> \
  --eval-text <prose_test.txt> \
  --out-dir <out_hma_dir>

# 2. Serve adapted model directly with zero runtime overhead
LUCE_HIP_NO_AUTO_UMA=1 ./server/build/luce_server <model.gguf> \
  --target-device hip:0 --expert-device hip:1 --max-ctx 65536 --hma-dir <out_hma_dir>

# 3. Run HMA unit tests + CPU regression suite
python3 -m unittest -v server/scripts/hma/test_hma.py
cmake --build server/build --target test_hma_config && ctest --test-dir server/build -R test_hma_config --output-on-failure
cmake --build server/build --target check-cpu

# 4. Reproduce Task 4 toy model
python3 server/scripts/hma/toy_model/toy_two_walls.py
```

---

## 5. What to Try Next

- **Hybrid HMA + Asymmetric TP for Prefill on `nemochonk`:** Keep `12 GiB` HMA EP for decode (`-47%` Strix `mmid`, `18.6 GiB` R9700) while reusing unused R9700 headroom for prefill-only TP slices to match TP's `13.3s` 16K TTFT alongside HMA's low-VRAM decode.
- **2-Stage Low-Rank Adaptation (`W_down` + `W_gate/W_up`):** On Qwen 3.8, adapting `ffn_down_shexp` alone achieved `mean_R2 ~ 0.025` vs `0.072` on Mistral 5 Nano's latent `768x768` space; adding a 1-step alternating ridge pass on the shared-expert `gate/up` projection could further close the remaining Coding gap at tight (`8-10 GiB`) budgets while staying `< 6 min` and `0%` serving overhead.
- **Dynamic Per-Token Budget Scaling for Adaptive MTP (`T=2..8`):** Automatically tighten `cap_per_tok` only when MTP speculation confidence is high (`T >= 6`) while staying conservative on low-acceptance tokens.
