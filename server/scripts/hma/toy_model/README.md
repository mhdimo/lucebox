# Task 4 Toy Model — Reproducing & Solving the Two Walls of Heterogeneous MoE Decode

`toy_two_walls.py` is a self-contained, fast (~3 s on CPU, pure `numpy`) miniature SwiGLU MoE + always-on gated shared expert ($d=128$, $d_{\text{ff}}=64$, $d_{\text{ff,sh}}=128$, $E=64$, $\text{top-}6$, 16 Prose-calibrated hot experts / 48 cold experts) designed to mirror Qwen 3.8 Flash-Next's heterogeneous fast-GPU + slow-unified-memory split and test candidate fixes before touching the 125B model.

## Run

```bash
python3 server/scripts/hma/toy_model/toy_two_walls.py
```

Outputs `results.json` and prints three reproducible tables.

---

## Wall 1 — Speculative Verification Batch-Union Amplification

Under speculative verification of $B$ tokens in parallel, the slow chip must load the **union** of every cold expert selected by *any* token in the batch. For per-token cold selection probabilities $q_e = P(e \in \text{top-}k(x))$ (i.i.d. tokens):

$$\mathbb{E}[|U_{\text{cold}}(B)|] = \sum_{e \notin \mathcal{H}} \left(1 - (1 - q_e)^B\right), \qquad P(\text{layer stalls}) = 1 - \prod_{e \notin \mathcal{H}} (1 - q_e)^B$$

Across the full static-penalty sweep (`lam = 0.0 .. 2.4`), the analytical formula matches simulation to within `0.01–0.03` experts/layer. Even when per-pick hot hit rate reaches **90.9%** (`lam=0.7`), a `B=5` verify batch still invokes **`2.64` distinct cold experts/layer** (`2.63` predicted; **`2.40`** even with realistic `corr=0.65` within-batch topic correlation), stalling **92.5%** of layers! Even at **97.0%** hit rate (`lam=1.0`), **57.5%** of layers still stall on Prose (and `U5 = 5.21` on unseen Code/Math).

---

## Wall 2 — Out-of-Domain Collapse Without Routing + Weight Adaptation

When hot placement (16/64 = `0..15`, zero overlap with unseen Code/Math specialists `16..31`) and static penalty $\lambda$ are calibrated strictly on **Prose**:

| Static $\lambda$ | Prose Hit | $U_1$ (Prose) | $U_5$ (Prose / pred / corr=0.65) | Stall % ($B=5$) | $U_5$ (Code) | Prose Acc / L2 | Unseen Code Acc / L2 / KL |
|---:|---:|---:|---|---:|---:|---|---|
| `0.0` | 58.2% | 2.51 | 11.04 / 11.01 / 9.60 | 100.0% | 15.03 | 100.00% / 0.0000 | 100.00% / 0.0000 / 0.0000 |
| `0.4` | 79.3% | 1.24 | 5.77 / 5.75 / 5.21 | 100.0% | 10.06 | 94.73% / 0.0773 | 88.65% / 0.0953 / 0.5509 |
| `0.7` | 90.9% | 0.55 | 2.64 / 2.63 / 2.40 | 92.5% | 7.01 | 91.67% / 0.1130 | 83.20% / 0.1354 / 1.0139 |
| `1.0` | 97.0% | 0.18 | 0.88 / 0.88 / 0.79 | 57.5% | 5.21 | 90.12% / 0.1355 | 80.17% / 0.1674 / 1.4205 |
| `1.4` | 99.6% | 0.02 | 0.11 / 0.11 / 0.09 | 10.4% | 4.38 | 89.22% / 0.1512 | 77.42% / 0.1971 / 1.8855 |
| `1.8` | 100.0% | 0.00 | 0.01 / 0.01 / 0.01 | 1.1% | 3.92 | 89.10% / 0.1533 | 73.08% / 0.2392 / 2.6210 |
| `2.4` | 100.0% | 0.00 | 0.00 / 0.00 / 0.00 | 0.0% | 2.94 | 89.10% / 0.1537 | **59.25%** / 0.3969 / **5.1508** |

Pushing static $\lambda$ hard enough to break Wall 1 collapses unseen Code/Math accuracy (`100% -> 75.8% -> 59.3%`, `KL -> 5.15`) AND degrades in-domain Prose (`89.1%`, `L2 = 0.153`) because redirected cold tail mass lands on unadapted hot output projections.

---

## Head-to-Head Fix Comparison (Calibrated Strictly on Prose, $O(1)$ Extra VRAM)

| Method | $U_1$ (P/C) | $U_5$ (P/C) | Slow Cut ($B=1$ / $B=5$) | Modeled $B=5$ Speedup | Prose Acc / L2 / KL | Unseen Code Acc / L2 / KL |
|---|---:|---:|---:|---:|---|---|
| 0. Baseline ($\lambda=0$) | 2.51 / 3.76 | 11.04 / 15.03 | 0.0% / 0.0% | 1.00× | 100.00% / 0.0000 / 0.0000 | 100.00% / 0.0000 / 0.0000 |
| 1. Static penalty ($\lambda=1.6$, no adapt) | 0.01 / 0.97 | 0.03 / 4.15 | 84.5% / 84.0% | 2.25× | 89.12% / 0.1527 / 0.1955 | 75.75% / 0.2147 / 2.1682 |
| 2. Static $\lambda=1.6$ + CV $O(1)$ ridge | 0.01 / 0.97 | 0.03 / 4.15 | 84.5% / 84.0% | 2.25× | 91.57% / 0.1089 / 0.1070 | 76.50% / 0.2081 / 1.9849 |
| 3. ConfGate + Cap (naive renorm, no adapt) | 0.00 / 1.01 | 0.00 / 4.30 | 83.8% / 83.5% | 2.23× | 89.55% / 0.1554 / 0.1851 | 77.95% / **0.3348** / 1.9809 |
| 4. ConfGate + Cap + Surrogate (no adapt) | 0.00 / 1.01 | 0.00 / 4.30 | 83.8% / 83.5% | 2.23× | 88.95% / 0.1534 / 0.2027 | 76.95% / 0.1789 / 1.7424 |
| **5. Full HMA (Gate+Cap+Surr + CV $O(1)$ ridge)** | **0.00 / 1.01** | **0.00 / 4.30** | **83.8% / 83.5%** | **2.23×** | **91.15% / 0.1094 / 0.1107** | **78.30% / 0.1702 / 1.5595** |
| 6. Blind Cold-Free ($\theta=1.0$) + ridge *(neg. ablation)* | 0.00 / 0.00 | 0.00 / 0.00 | 100.0% / 100.0% | 3.06× | 91.03% / 0.1109 / 0.1143 | **5.85%** / 1.0103 / 13.8719 |
| 7. Cold Merging (48→16) + ridge *(neg. ablation)* | 2.32 / 3.44 | 7.73 / 9.86 | 8.2% / 32.5% | 1.27× | 97.78% / 0.0279 / 0.0094 | **31.82%** / 0.7627 / 9.0399 |

---

## Five Concrete Lessons Carried Directly Into Qwen 3.8 Flash-Next (Tasks 1–3)

1. **Routing + Weight Adaptation are strictly complementary — neither alone breaks both walls.**
   - Weight adaptation on static $\lambda$ (Row 2) recovers Prose (`+2.45%` acc, halves KL), but static $\lambda$ still damages OOD specialists (`CodeAcc 76.5%, KL 1.98`).
   - Routing without weight adaptation (Row 4) protects OOD specialists (`CodeL2 0.179` vs `0.215`), but leaves redirected cold tail error unabsorbed (`ProseAcc 88.95%, KL 0.203`).
   - **Full HMA (Row 5)** combines both: at an identical **~84% slow-memory cut** on both $B=1$ and $B=5$, it lifts Prose accuracy by **+2.20%** (`-45%` KL) *and* improves unseen Code/Math by **+2.55% over static $\lambda$** (`-28%` KL, `-21%` L2) using strictly Prose-only calibration.
2. **Never use naive full weight renormalization after pruning cold experts.** Row 3 shows naive renormalization blows up OOD L2 by **+56%** (`0.215 -> 0.335`) by over-scaling surviving cold specialists. Use **Cold-to-Hot Surrogate Redirection** (zero extra runtime ops, folds into hot-lane routing) instead.
3. **Scale the batch-union cold cap $C_l$ with verify width $B$ ($C_l \ge B$ on specialist layers).** Setting `CAP = 4 < B = 5` starved 1 of 5 unseen Code tokens of its #1 specialist (`-4.2%` CodeAcc), whereas `CAP = 5` protected every token's top specialist while still eliminating `83.5%` of cold work.
4. **Cross-validate scale-invariant ridge damping ($\alpha = \gamma \cdot \operatorname{tr}(G)/d_{\text{ff}}$) with proportional residual sharing.** Without trace-normalized damping and proportional residual sharing across co-active hot experts, $O(1)$-VRAM Gram-matrix updates either underfit or overshoot by $k_{\text{hot}}\times$.
5. **Ruled-out negative ablations saved weeks of dead ends:** Blind cold-free layers (`5.85%` Code acc) and cold-expert weight merging (`31.8%` Code acc) both fail catastrophically under domain shift and will not be used on specialist layers.
