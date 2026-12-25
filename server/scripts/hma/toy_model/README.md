# Task 4 — Toy Model: The Two Walls of Heterogeneous MoE Decode

Reproducible standalone script: [`toy_two_walls.py`](toy_two_walls.py) (requires only `python3` + `numpy`; runs in ~2.3 s, writes [`results.json`](results.json)).

```bash
python3 server/scripts/hma/toy_model/toy_two_walls.py
```

---

## 1. Setup (Miniature Replica of Qwen 3.8 Flash-Next on Lucebox)

- **Model:** $d = 128$, SwiGLU routed experts $E = 64$ ($d_{\text{ff}} = 64$, top-$k = 6$), plus **1 always-on gated shared expert** ($d_{\text{ff,sh}} = 128$) on the fast chip.
- **Two-chip split:** Fast GPU (R9700) holds the $H = 16$ (**25%**) busiest experts calibrated **strictly on Prose** + the shared expert; slow unified memory (Strix Halo) holds the remaining $48$ (**75%**) cold experts at $4.5\times$ lower bandwidth per expert load.
- **Two domains (strictly disjoint):**
  - **Prose (calibration + held-out ID eval):** Concentrated on core prose/generalist experts (`0..15`) plus redundant long-tail experts (`32..63`).
  - **Code / Math (unseen OOD eval):** Lives in a shifted subspace activating distinct specialist cold experts (`16..31`, 0/16 of which are selected by Prose calibration!).

---

## 2. Why the Two Walls Happen (Math + Empirical Reproduction)

### Wall 1 — Speculative Verification Batch-Union Amplification

During decode, slow unified memory is bandwidth-bound by loading cold expert weights. Loading a cold expert's weights for 1 token vs. 5 tokens costs nearly the same time, so slow-chip latency scales with the number of **distinct cold experts in the union across all $B$ tokens in the verify batch**:

$$U_{\text{cold}}(B) = \bigcup_{t=1}^{B} \big\{ e \in \text{TopK}(x_t) : e \notin \mathcal{H} \big\}$$

For i.i.d. tokens with per-expert single-token selection probability $q_e = \Pr(e \in \text{TopK}(x))$, the exact expected union size is:

$$\mathbb{E}\big[|U_{\text{cold}}(B)|\big] = \sum_{e \notin \mathcal{H}} \Big(1 - (1 - q_e)^B\Big) \approx B \sum_{e \notin \mathcal{H}} q_e \quad \text{when } q_e \ll 1/B$$

Because $E - H$ is large (e.g., 380–512 cold experts in real MoEs), each individual $q_e$ is small, so **collisions across $B$ draft tokens are rare**—distinct cold loads grow nearly linearly with $B$! Even when per-pick hot hit rate reaches **85.7%** ($\lambda = 2.8$), a 5-token verify batch makes $5 \times 6 = 30$ picks and hits **4.08 distinct cold experts/layer** (analytical prediction: **4.07**), stalling **99.0% of all layers** on slow memory. Even under strong temporal sequence correlation (`corr = 0.65`), `U(B=5)` remains **3.40**.

### Wall 2 — Out-of-Domain Collapse Without Routing & Weight Adaptation

Static router bias $s_i' = s_i - \lambda$ subtracts the same penalty from a **weak redundant tail pick** ($w \approx 0.05$) and a **critical unseen Code/Math specialist** ($w \approx 0.35$). Pushing $\lambda$ high enough to shrink the `B=5` cold union (`lam = 5.5 -> 7.5`) suppresses unseen Code/Math specialists and forces those tokens onto Prose-calibrated hot experts whose weights do not span the Code/Math subspace: unseen Code/Math KL jumps to **0.23 → 1.07** and top-1 agreement drops **-2.1% → -7.6%**.

| Static $\lambda$ | Prose Hit Rate | $U(B=1)$ | $U(B=4)$ | $U(B=5)$ Emp. | $U(B=5)$ Formula | $U(B=5)$ Corr. | $P(\text{stall}, B=5)$ | $U_{\text{code}}(B=5)$ | Prose Acc / L2 | Code Acc / L2 / KL |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0.0 | 45.3% | 3.28 | 11.74 | 14.18 | 14.06 | 12.02 | 100.0% | 17.05 | 100.00% / 0.0000 | 100.00% / 0.0000 / 0.0000 |
| 1.2 | 64.6% | 2.12 | 7.88 | 9.67 | 9.58 | 8.21 | 100.0% | 13.18 | 99.84% / 0.0071 | 99.80% / 0.0033 / 0.0008 |
| 2.0 | 76.5% | 1.41 | 5.33 | 6.58 | 6.55 | 5.58 | 100.0% | 10.40 | 99.44% / 0.0123 | 99.72% / 0.0066 / 0.0013 |
| **2.8** | **85.7%** | 0.86 | 3.30 | **4.08** | **4.07** | **3.40** | **99.0%** | **8.00** | 99.24% / 0.0198 | 99.48% / 0.0122 / 0.0067 |
| **4.0** | **93.5%** | 0.39 | 1.50 | **1.86** | **1.85** | **1.42** | **84.0%** | **5.66** | 99.04% / 0.0327 | 99.12% / 0.0284 / 0.0608 |
| **5.5** | **96.4%** | 0.22 | 0.84 | **1.04** | **1.03** | **0.67** | **69.0%** | **4.50** | 98.56% / 0.0587 | 97.88% / 0.0688 / **0.2272** |
| **7.5** | **97.5%** | 0.15 | 0.57 | 0.70 | 0.70 | 0.44 | 56.0% | 4.00 | 97.00% / 0.1127 | **92.40%** / **0.2055** / **1.0698** |

---

## 3. Head-to-Head Fix Comparison (Calibrated Strictly on Prose, $O(1)$ VRAM)

At a **matched ~83% slow-memory work reduction** on both `B=1` and `B=5`:

| Method (Prose-Calibrated Only) | $U_1$ (P/C) | $U_5$ (P/C) | Cut ($B=1$ / $B=5$) | Modeled $B=5$ Speedup | Prose Acc / L2 | Unseen Code Acc / L2 / KL |
|---|---:|---:|---:|---:|---|---|
| 0. Baseline ($\lambda = 0$) | 3.28 / 4.37 | 14.18 / 17.05 | 0% / 0% | 1.00× | 100.00% / 0.0000 | 100.00% / 0.0000 / 0.0000 |
| 1. Static penalty ($\lambda=5.5$, no adapt) | 0.22 / 1.06 | 1.04 / 4.50 | 83.2% / 82.3% | 2.36× | 98.56% / 0.0587 | 97.88% / 0.0688 / **0.2272** |
| 2. Static $\lambda=5.5$ + $O(1)$ ridge adapt | 0.22 / 1.06 | 1.04 / 4.50 | 83.2% / 82.3% | 2.36× | 97.68% / 0.0574 | 97.68% / 0.0688 / 0.2278 |
| 3. ConfGate + UnionCap (naive renorm) | 0.23 / 1.01 | 1.08 / 4.29 | 83.8% / 82.8% | 2.38× | 98.88% / 0.0270 | 98.64% / 0.0537 / 0.0733 |
| 4. ConfGate + UnionCap (unrenormed) | 0.23 / 1.01 | 1.08 / 4.29 | 83.8% / 82.8% | 2.38× | 98.64% / 0.0436 | 98.64% / 0.0305 / 0.0607 |
| **5a. HMA (ConfGate + UnionCap + optimal $\beta_l=0.82$)** | **0.23 / 1.01** | **1.08 / 4.29** | **83.8% / 82.8%** | **2.38×** | **98.92% / 0.0332** | **98.64% / 0.0303 / 0.0615** |
| **5b. Full HMA (+ $O(1)$ $W_{\text{down}}^{\text{sh}}$ ridge)** | **0.23 / 1.01** | **1.08 / 4.29** | **83.8% / 82.8%** | **2.38×** | 98.40% / **0.0325** | 98.44% / **0.0303 / 0.0618** |
| 6. Blind Cold-Free ($\theta=1.0$) + ridge | 0.00 / 0.00 | 0.00 / 0.01 | 100% / 100% | 3.34× | 78.96% / 0.3402 | **4.40%** / 0.9977 / 7.8756 |
| 7. Cold Merging ($48 \to 16$) + ridge | 2.76 / 3.84 | 8.36 / 10.52 | 13.7% / 39.6% | 1.38× | 94.16% / 0.1329 | **28.56%** / 0.8400 / 12.1327 |

---

## 4. Direct Design Lessons Applied to Qwen 3.8 Flash-Next (Tasks 1–3)

1. **Replace blind static $\lambda$ with Confidence-Gated Cold Routing ($\theta_l$) + Speculative Batch-Union Cap ($C_l$):** Cuts unseen Code/Math KL by **3.7×** (`0.2272 -> 0.0615`) and L2 error by **56%** (`0.0688 -> 0.0303`) at the exact same >82% slow-memory reduction, because weak tail cold picks are pruned while high-margin OOD specialists survive.
2. **Never blindly renormalize all surviving weights (including cold specialists) after cold skipping:** Naive renormalization (`Method 3`) inflates OOD error by **+76%** (`0.0305 -> 0.0537`) by over-scaling surviving cold specialists. Instead, our closed-form **hot-only drop-mass compensation** $w_j' = w_j (1 + \beta_l \frac{w_{\text{drop}}}{\max(w_{\text{kept}}, \epsilon)})$ for hot picks (leaving cold specialists at $1.0\times$) + damped $O(1)$-VRAM `W_down_sh` absorption cuts Prose L2 by **-25%** while keeping unseen Code/Math L2 at its minimum (`0.0303`) with **0% extra serving ops**.
3. **Rule out blind cold-free layers on specialist layers & naive cold-expert merging:** Both (`Methods 6 & 7`) collapse on unseen Code/Math (`4.4%` and `28.6%`). On real MoEs, cold-free fast paths should trigger *dynamically* whenever a batch's gated cold count hits zero (or only on empirically verified non-specialist layers), and we skip naive cold weight-averaging.
4. **Prevent multi-expert ridge overshoot & use scale-invariant damping:** When adapting weights in $O(1)$ VRAM, ridge damping must be scaled relative to $\text{tr}(G)/d_{\text{ff}}$, and per-hot-expert residual updates must divide the residual proportionally across active hot experts (otherwise $k_{\text{hot}}$ experts each absorb $100\%$ of the residual and overshoot by $k_{\text{hot}}\times$).
