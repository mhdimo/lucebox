#!/usr/bin/env python3
"""
Task 4 Toy Model: Reproducing and Solving the Two Walls of Heterogeneous MoE Decode.

Reproduces both walls of Lucebox's existing approach (busiest experts on fast GPU +
static slow-tier router penalty s'_i = s_i - lambda):

  1. Wall 1 — Speculative Verification Batch-Union Amplification:
       When verifying B draft tokens at once, the slow chip must load/execute the UNION
       of every cold expert picked by ANY token in the batch:
           E[|U_cold(B)|] = sum_{e in Cold} (1 - (1 - q_e)^B)   (i.i.d. tokens)
       Even at 85-90% per-pick hot hit rate, almost every layer still stalls on slow memory
       under speculative verification (both i.i.d. and temporally correlated batches).

  2. Wall 2 — Out-of-Domain Collapse Without Weight Adaptation:
       When hot placement and static penalty lambda are calibrated on Prose, pushing lambda
       high enough to break Wall 1 suppresses unseen Code/Math cold specialists and redirects
       tokens onto hot experts whose weights never learned to cover the redirected mass,
       breaking accuracy on unseen domains unless BOTH routing and fast weights adapt.

Compares candidate fixes calibrated STRICTLY on Prose with O(1) extra VRAM in token count:
  0. Baseline (lambda=0, 25% hot on fast GPU)
  1. Static penalty lambda (no weight adaptation) -> hits Wall 2 on unseen Code/Math
  2. Static penalty lambda + O(1)-VRAM shared/hot ridge absorption -> recovers Prose, still hurts OOD
  3. Confidence gate (theta) + Batch-union cap (C), naive renorm (no adapt) -> shows renorm variance blowup
  4. Confidence gate (theta) + Batch-union cap (C), unrenormed (no adapt) -> preserves OOD specialists
  5. Full HMA: Confidence gate + Batch-union cap + optimal keep-scale beta + O(1)-VRAM ridge absorption
  6. Cold-expert merging (48 cold -> 16 merged) + O(1)-VRAM ridge absorption -> negative ablation
"""

import json
import math
import os
import time
import numpy as np


def silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def softmax(x, axis=-1):
    xm = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(xm)
    return ex / np.sum(ex, axis=axis, keepdims=True)


class ToyHeterogeneousMoE:
    """Miniature SwiGLU MoE + gated shared expert mirroring Qwen 3.8 Flash-Next.

    Models realistic LLM hidden-state geometry:
      - Activations lie on a structured low-rank manifold (general + prose + code/math factors)
        with power-law singular value decay + small isotropic residual.
      - E = 64 routed experts (top_k = 6) + 1 always-on gated shared expert on fast GPU:
          0..15:  core prose/generalist experts (Zipf-popular on Prose -> placed hot)
          16..31: unseen code/math specialists (high-signal distinct maps on Code/Math)
          32..63: long-tail experts (partially redundant with shared/hot basis + unique delta)
    """

    def __init__(self, d=128, d_ff=64, d_ff_sh=128, n_experts=64, top_k=6, n_hot=16, seed=42):
        self.d = d
        self.d_ff = d_ff
        self.d_ff_sh = d_ff_sh
        self.E = n_experts
        self.k = top_k
        self.H = n_hot
        rng = np.random.default_rng(seed)

        # Orthonormal basis for structured low-rank semantic subspaces
        Q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(d, d)))
        Q = Q.astype(np.float32)
        self.U_gen = Q[:, :16]     # 16 shared/general semantic directions
        self.U_prose = Q[:, 16:32] # 16 prose-specific directions
        self.U_code = Q[:, 32:48]  # 16 code/math-specific directions (unseen during calibration)
        self.U_tail = Q[:, 48:80]  # 32 long-tail directions

        # Router keys: matched logit scale across Prose and Code/Math!
        self.W_router = rng.normal(0.0, 0.12, size=(self.E, d)).astype(np.float32)
        # General alignment for all experts
        gen_c = rng.normal(0.0, 1.0, size=(self.E, 16)).astype(np.float32)
        gen_c /= np.linalg.norm(gen_c, axis=1, keepdims=True) + 1e-8
        self.W_router += 0.45 * (gen_c @ self.U_gen.T)

        # Core prose experts 0..15 (Zipf popularity on Prose)
        zipf_p = np.linspace(1.35, 0.70, 16, dtype=np.float32)
        self.W_router[:16] += (1.75 * zipf_p[:, None]) * self.U_prose.T
        # Code/math specialists 16..31 (strong alignment on Code/Math, dormant on Prose)
        zipf_c = np.linspace(1.35, 0.80, 16, dtype=np.float32)
        self.W_router[16:32] += (1.80 * zipf_c[:, None]) * self.U_code.T
        # Long-tail experts 32..63 (moderate alignment on general + tail + prose/code overlap)
        tail_c = rng.normal(0.0, 1.0, size=(32, 32)).astype(np.float32)
        tail_c /= np.linalg.norm(tail_c, axis=1, keepdims=True) + 1e-8
        prose_ov = rng.normal(0.0, 1.0, size=(32, 16)).astype(np.float32)
        prose_ov /= np.linalg.norm(prose_ov, axis=1, keepdims=True) + 1e-8
        code_ov = rng.normal(0.0, 1.0, size=(32, 16)).astype(np.float32)
        code_ov /= np.linalg.norm(code_ov, axis=1, keepdims=True) + 1e-8
        self.W_router[32:] += (
            0.90 * (tail_c @ self.U_tail.T)
            + 0.70 * (prose_ov @ self.U_prose.T)
            + 0.65 * (code_ov @ self.U_code.T)
        )

        # Always-on gated shared expert on fast R9700:
        # Its hidden units cover the semantic manifold (general + prose + code + tail)
        # just like a real pretrained shared expert in Qwen 3.8 / DeepSeek / Mistral!
        scale = 1.0 / math.sqrt(d)
        self.W_gate_sh = rng.normal(0.0, 0.6 * scale, size=(d_ff_sh, d)).astype(np.float32)
        self.W_up_sh = rng.normal(0.0, 0.6 * scale, size=(d_ff_sh, d)).astype(np.float32)
        # Ensure shared expert reads strongly from all semantic subspaces
        sub_all = np.concatenate([self.U_gen, self.U_prose, self.U_code, self.U_tail], axis=1)  # [d, 80]
        mix_g = rng.normal(0.0, 1.0 / math.sqrt(80), size=(d_ff_sh, 80)).astype(np.float32)
        mix_u = rng.normal(0.0, 1.0 / math.sqrt(80), size=(d_ff_sh, 80)).astype(np.float32)
        self.W_gate_sh += 1.2 * (mix_g @ sub_all.T)
        self.W_up_sh += 1.2 * (mix_u @ sub_all.T)
        self.W_down_sh = rng.normal(0.0, 1.2 / math.sqrt(d_ff_sh), size=(d, d_ff_sh)).astype(np.float32)
        self.w_gsh = rng.normal(0.0, 0.15 * scale, size=(d,)).astype(np.float32)

        # Routed expert weights:
        # Real MoEs have (a) a large shared/overlapping semantic component across experts
        # (absorbable by shared/hot weights) PLUS (b) expert-specific specialist deltas.
        self.W_gate = rng.normal(0.0, scale, size=(self.E, d_ff, d)).astype(np.float32)
        self.W_up = rng.normal(0.0, scale, size=(self.E, d_ff, d)).astype(np.float32)
        self.W_down = rng.normal(0.0, 0.9 / math.sqrt(d_ff), size=(self.E, d, d_ff)).astype(np.float32)

        # Common semantic SwiGLU features embedded in shared expert's first d_ff units
        common_g = self.W_gate_sh[:d_ff].copy()
        common_u = self.W_up_sh[:d_ff].copy()
        common_d_gen = rng.normal(0.0, 4.5 / math.sqrt(d_ff), size=(d, d_ff)).astype(np.float32)
        common_d_prose = rng.normal(0.0, 3.5 / math.sqrt(d_ff), size=(d, d_ff)).astype(np.float32)

        # Core prose experts 0..15
        for e in range(16):
            self.W_gate[e] = 0.85 * common_g + 0.35 * self.W_gate[e]
            self.W_up[e] = 0.85 * common_u + 0.35 * self.W_up[e]
            self.W_down[e] = 0.80 * common_d_gen + 0.60 * common_d_prose + 0.45 * self.W_down[e]

        # Long-tail experts 32..63 (heavily overlapping with shared semantic core + modest unique residual)
        for e in range(32, self.E):
            self.W_gate[e] = 0.92 * common_g + 0.25 * self.W_gate[e]
            self.W_up[e] = 0.92 * common_u + 0.25 * self.W_up[e]
            self.W_down[e] = 0.95 * common_d_gen + 0.55 * common_d_prose + 0.30 * self.W_down[e]

        # Code/Math specialists 16..31: genuinely distinct high-signal maps on Code/Math
        # (cannot be replaced by prose-calibrated hot experts if silenced by a high static lambda!)
        for e in range(16, 32):
            spec_g = rng.normal(0.0, 1.0 / math.sqrt(16), size=(d_ff, 16)).astype(np.float32) @ self.U_code.T
            spec_u = rng.normal(0.0, 1.0 / math.sqrt(16), size=(d_ff, 16)).astype(np.float32) @ self.U_code.T
            self.W_gate[e] = 0.20 * common_g + 1.35 * spec_g
            self.W_up[e] = 0.20 * common_u + 1.35 * spec_u
            self.W_down[e] = 9.0 * self.W_down[e]

        # Downstream LM head readout (next-token prediction proxy)
        self.n_classes = 32
        self.W_lm = rng.normal(0.0, 1.0 / math.sqrt(d), size=(self.n_classes, d)).astype(np.float32)

    def sample_tokens(self, n_tokens, domain, seed=0, batch_size=1, corr=0.0):
        rng = np.random.default_rng(seed)
        n_batches = (n_tokens + batch_size - 1) // batch_size
        total = n_batches * batch_size
        X = np.zeros((total, self.d), dtype=np.float32)

        decay_16 = np.power(np.arange(1, 17, dtype=np.float32), -0.45)
        decay_32 = np.power(np.arange(1, 33, dtype=np.float32), -0.55)
        p_probs = softmax(np.linspace(1.1, -0.7, 16))
        c_probs = softmax(np.linspace(1.0, -0.5, 16))

        for b in range(n_batches):
            topic_g = rng.normal(0.0, 1.0, size=(16,)).astype(np.float32) * decay_16
            topic_idx = rng.choice(16, p=p_probs if domain == "prose" else c_probs)
            for t in range(batch_size):
                row = b * batch_size + t
                g_c = corr * topic_g + math.sqrt(max(0.0, 1.0 - corr * corr)) * (rng.normal(0.0, 1.0, size=(16,)) * decay_16)
                t_c = rng.normal(0.0, 0.55, size=(32,)).astype(np.float32) * decay_32
                vec = 0.90 * (self.U_gen @ g_c) + 0.85 * (self.U_tail @ t_c)

                if domain == "prose":
                    idx = topic_idx if rng.random() < corr else rng.choice(16, p=p_probs)
                    vec += 1.45 * self.U_prose[:, idx] + 0.35 * (self.U_prose @ (rng.normal(0.0, 1.0, size=(16,)) * decay_16))
                    vec += 0.10 * (self.U_code @ rng.normal(0.0, 1.0, size=(16,)))
                else:
                    # Code/Math: 1 dominant specialist (clear margin) + secondary code + general/tail
                    idx = topic_idx if rng.random() < corr else rng.choice(16, p=c_probs)
                    vec += 1.55 * self.U_code[:, idx] + 0.35 * (self.U_code @ (rng.normal(0.0, 1.0, size=(16,)) * decay_16))
                    vec += 0.30 * (self.U_prose @ (rng.normal(0.0, 1.0, size=(16,)) * decay_16))

                vec += rng.normal(0.0, 0.08, size=(self.d,))
                X[row] = vec

        X = X[:n_tokens]
        rms = np.sqrt(np.mean(X * X, axis=1, keepdims=True) + 1e-6)
        return (X / rms).astype(np.float32)

    def shared_hidden(self, X):
        sh_raw = silu(X @ self.W_gate_sh.T) * (X @ self.W_up_sh.T)
        g = sigmoid(X @ self.w_gsh)[:, None]
        return g * sh_raw

    def eval_expert(self, e, X_sub, W_down_override=None):
        h = silu(X_sub @ self.W_gate[e].T) * (X_sub @ self.W_up[e].T)
        Wd = self.W_down[e] if W_down_override is None else W_down_override[e]
        return h @ Wd.T

    def router_logits(self, X):
        return X @ self.W_router.T

    def forward_routed(self, X, sel, weights, W_down_override=None, expert_map=None):
        N = X.shape[0]
        out = np.zeros((N, self.d), dtype=np.float32)
        for e_slot in range(self.k):
            ids = sel[:, e_slot]
            ws = weights[:, e_slot]
            valid = ids >= 0
            if not np.any(valid):
                continue
            v_idx = np.where(valid)[0]
            e_ids = ids[v_idx]
            if expert_map is not None:
                e_ids = expert_map[e_ids]
            for e in np.unique(e_ids):
                m = e_ids == e
                tok_idx = v_idx[m]
                y_e = self.eval_expert(int(e), X[tok_idx], W_down_override=W_down_override)
                out[tok_idx] += ws[tok_idx, None] * y_e
        return out

    def forward_full(self, X, sel, weights, W_down_sh=None, W_down_override=None, expert_map=None):
        sh_h = self.shared_hidden(X)
        Wsh = self.W_down_sh if W_down_sh is None else W_down_sh
        return sh_h @ Wsh.T + self.forward_routed(X, sel, weights, W_down_override=W_down_override, expert_map=expert_map)


def route_static_lambda(logits, k, hot_mask, lam):
    """Main baseline: static slow-tier penalty s'_i = s_i - lam before top-k."""
    N, E = logits.shape
    cold_mask = ~hot_mask
    biased = logits.copy()
    if lam != 0.0:
        biased[:, cold_mask] -= lam
    probs = softmax(logits, axis=1)
    idx = np.argpartition(-biased, k - 1, axis=1)[:, :k]
    row_idx = np.arange(N)[:, None]
    vals = biased[row_idx, idx]
    order = np.argsort(-vals, axis=1)
    sel = idx[row_idx, order]
    w = probs[row_idx, sel]
    w = w / np.maximum(np.sum(w, axis=1, keepdims=True), 1e-8)
    return sel, w


def route_confidence_and_batch_cap(logits, k, hot_mask, theta_cold=0.0,
                                    batch_size=1, union_cap=None, renorm=False):
    """HMA Routing:
      1. Native top-k selection (preserves true ranking of OOD specialists).
      2. Hot picks ALWAYS run on fast GPU.
      3. Per-token confidence gate: drop cold pick if normalized weight < theta_cold.
      4. Speculative batch-union cap (B > 1): keep at most `union_cap` distinct cold experts
         per batch, ranked by total router mass across all B tokens (free in-batch reuse!).
    """
    N, E = logits.shape
    probs = softmax(logits, axis=1)
    idx = np.argpartition(-logits, k - 1, axis=1)[:, :k]
    row_idx = np.arange(N)[:, None]
    vals = logits[row_idx, idx]
    order = np.argsort(-vals, axis=1)
    sel = idx[row_idx, order].copy()
    w = probs[row_idx, sel].copy()
    w /= np.maximum(np.sum(w, axis=1, keepdims=True), 1e-8)

    is_cold = ~hot_mask[sel]
    drop = is_cold & (w < theta_cold)
    sel[drop] = -1
    w[drop] = 0.0

    if union_cap is not None and batch_size > 1:
        n_batches = N // batch_size
        for b in range(n_batches):
            s0, s1 = b * batch_size, (b + 1) * batch_size
            b_sel = sel[s0:s1]
            b_w = w[s0:s1]
            cold_mass = {}
            for t in range(batch_size):
                for j in range(k):
                    e = int(b_sel[t, j])
                    if e >= 0 and not hot_mask[e]:
                        cold_mass[e] = cold_mass.get(e, 0.0) + float(b_w[t, j])
            if len(cold_mass) > union_cap:
                kept_cold = set(sorted(cold_mass, key=lambda e: -cold_mass[e])[:union_cap])
                for t in range(batch_size):
                    for j in range(k):
                        e = int(b_sel[t, j])
                        if e >= 0 and (not hot_mask[e]) and (e not in kept_cold):
                            b_sel[t, j] = -1
                            b_w[t, j] = 0.0

    if renorm:
        w_sum = np.sum(w, axis=1, keepdims=True)
        w = np.where(w_sum > 1e-8, w / np.maximum(w_sum, 1e-8), 0.0)
    return sel, w


def apply_drop_scale(sel, w, hot_mask, beta_hot):
    """Scale kept hot weights by (1 + beta_hot * w_drop / max(w_kept, 0.25)) — 0% extra ops."""
    if beta_hot == 0.0:
        return w
    w_kept = np.sum(w, axis=1)
    w_drop = 1.0 - w_kept
    hm = (sel >= 0) & hot_mask[np.maximum(sel, 0)]
    sc = 1.0 + beta_hot * w_drop / np.maximum(w_kept, 0.25)
    return np.where(hm, w * sc[:, None], w)


def measure_batch_cold_stats(sel, hot_mask, batch_size, expert_map=None):
    N, k = sel.shape
    n_batches = N // batch_size
    sel_trim = sel[: n_batches * batch_size]

    valid = sel_trim >= 0
    is_hot = np.zeros_like(valid)
    is_hot[valid] = hot_mask[sel_trim[valid]]
    is_cold = valid & (~is_hot)

    hot_hit_rate = float(np.sum(is_hot)) / max(1, float(np.sum(valid)))
    distinct_colds = []
    for b in range(n_batches):
        sub = sel_trim[b * batch_size : (b + 1) * batch_size]
        c_ids = sub[(sub >= 0) & (~hot_mask[np.maximum(sub, 0)])]
        if expert_map is not None and len(c_ids) > 0:
            c_ids = expert_map[c_ids]
        distinct_colds.append(len(np.unique(c_ids)))
    distinct_colds = np.array(distinct_colds, dtype=np.float64)
    return {
        "hot_hit_rate": hot_hit_rate,
        "mean_u_cold": float(np.mean(distinct_colds)),
        "p_stall": float(np.mean(distinct_colds >= 1.0)),
    }


def analytical_union_cold(sel, hot_mask, batch_size):
    E = len(hot_mask)
    q = np.zeros(E, dtype=np.float64)
    for e in range(E):
        if not hot_mask[e]:
            q[e] = np.mean(np.any(sel == e, axis=1))
    u_pred = float(np.sum(1.0 - np.power(1.0 - q, batch_size)))
    p_stall_pred = float(1.0 - np.prod(np.power(1.0 - q, batch_size)))
    return u_pred, p_stall_pred


def fit_o1_vram_hma(model, X_calib, y_orig, sel_adapt, w_adapt, hot_mask,
                    fit_beta=True, rel_alpha_sh=0.08, rel_alpha_hot=0.50, chunk_size=256):
    """Streaming O(1)-VRAM closed-form adaptation (NO backprop, NO Adam states!).
      Step 0 (optional): 1-parameter closed-form optimal hot keep-scale beta_hot.
      Step 1: Streaming Gram accumulation G_sh = sum z_t z_t^T, B_sh = sum r_t z_t^T
              -> damped ridge update Delta W_down_sh (folded into existing shared expert).
      Step 2: Streaming per-hot-expert Gram accumulation with proportional residual sharing
              -> damped ridge update Delta W_down[e] (prevents k_hot x multi-expert overshoot).
    Peak extra memory is strictly O(d_ff_sh^2 + H * d_ff^2) — constant in token count N!
    """
    N = X_calib.shape[0]
    d = model.d
    d_sh = model.d_ff_sh
    d_ff = model.d_ff

    # Step 0: streaming dot products for optimal scalar beta_hot
    beta_hot = 0.0
    if fit_beta:
        num = 0.0
        den = 0.0
        for i0 in range(0, N, chunk_size):
            i1 = min(N, i0 + chunk_size)
            Xc = X_calib[i0:i1]
            sc, wc = sel_adapt[i0:i1], w_adapt[i0:i1]
            wk = np.sum(wc, axis=1)
            wd = 1.0 - wk
            hm = (sc >= 0) & hot_mask[np.maximum(sc, 0)]
            y_cur = model.forward_full(Xc, sc, wc).astype(np.float64)
            y_hot = model.forward_routed(Xc, np.where(hm, sc, -1), np.where(hm, wc, 0.0)).astype(np.float64)
            f = ((wd / np.maximum(wk, 0.25))[:, None] * y_hot)
            r = y_orig[i0:i1].astype(np.float64) - y_cur
            num += float(np.sum(f * r))
            den += float(np.sum(f * f))
        beta_hot = float(np.clip(num / (den + 1e-8), 0.0, 1.0))

    w_sc = apply_drop_scale(sel_adapt, w_adapt, hot_mask, beta_hot)

    # Step 1: streaming shared-expert down-projection ridge update
    G_sh = np.zeros((d_sh, d_sh), dtype=np.float64)
    B_sh = np.zeros((d, d_sh), dtype=np.float64)
    for i0 in range(0, N, chunk_size):
        i1 = min(N, i0 + chunk_size)
        Xc = X_calib[i0:i1]
        zc = model.shared_hidden(Xc).astype(np.float64)
        y_cur = model.forward_full(Xc, sel_adapt[i0:i1], w_sc[i0:i1]).astype(np.float64)
        res = y_orig[i0:i1].astype(np.float64) - y_cur
        G_sh += zc.T @ zc
        B_sh += res.T @ zc

    sc_sh = max(float(np.trace(G_sh)) / d_sh, 1e-8)
    dW_sh = np.linalg.solve(G_sh + (rel_alpha_sh * sc_sh) * np.eye(d_sh), B_sh.T).T.astype(np.float32)
    W_down_sh_new = model.W_down_sh + dW_sh

    # Step 2: streaming per-hot-expert ridge update with proportional residual sharing
    hot_ids = np.where(hot_mask)[0]
    G_hot = {int(e): np.zeros((d_ff, d_ff), dtype=np.float64) for e in hot_ids}
    B_hot = {int(e): np.zeros((d, d_ff), dtype=np.float64) for e in hot_ids}
    for i0 in range(0, N, chunk_size):
        i1 = min(N, i0 + chunk_size)
        Xc = X_calib[i0:i1]
        sc, wc = sel_adapt[i0:i1], w_sc[i0:i1]
        y_cur = model.forward_full(Xc, sc, wc, W_down_sh=W_down_sh_new).astype(np.float64)
        res = y_orig[i0:i1].astype(np.float64) - y_cur
        hm = (sc >= 0) & hot_mask[np.maximum(sc, 0)]
        for e in hot_ids:
            e = int(e)
            tm = np.any(sc == e, axis=1)
            if not np.any(tm):
                continue
            ti = np.where(tm)[0]
            ew = np.sum(np.where(sc[ti] == e, wc[ti], 0.0), axis=1).astype(np.float64)
            hw = np.sum(np.where(hm[ti], wc[ti], 0.0), axis=1).astype(np.float64)
            share = ew / np.maximum(hw, 1e-8)
            he = (silu(Xc[ti] @ model.W_gate[e].T) * (Xc[ti] @ model.W_up[e].T)).astype(np.float64)
            whe = ew[:, None] * he
            G_hot[e] += whe.T @ whe
            B_hot[e] += (share[:, None] * res[ti]).T @ whe

    W_down_new = model.W_down.copy()
    for e in hot_ids:
        e = int(e)
        sc_h = max(float(np.trace(G_hot[e])) / d_ff, 1e-8)
        dW = np.linalg.solve(G_hot[e] + (rel_alpha_hot * sc_h) * np.eye(d_ff), B_hot[e].T).T.astype(np.float32)
        W_down_new[e] += dW

    return W_down_sh_new, W_down_new, beta_hot


def build_cold_expert_merging(model, hot_mask, n_cold_clusters=16, seed=123):
    cold_ids = np.where(~hot_mask)[0]
    feats = np.concatenate([
        model.W_router[cold_ids],
        model.W_down[cold_ids].reshape(len(cold_ids), -1)[:, :128],
    ], axis=1)
    feats /= np.linalg.norm(feats, axis=1, keepdims=True) + 1e-8

    rng = np.random.default_rng(seed)
    centers = feats[rng.choice(len(cold_ids), size=n_cold_clusters, replace=False)].copy()
    assign = np.zeros(len(cold_ids), dtype=np.int32)
    for _ in range(20):
        dists = np.sum((feats[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        assign = np.argmin(dists, axis=1)
        for c in range(n_cold_clusters):
            m = assign == c
            if np.any(m):
                centers[c] = np.mean(feats[m], axis=0)
                centers[c] /= np.linalg.norm(centers[c]) + 1e-8

    expert_map = np.arange(model.E, dtype=np.int32)
    W_gate_m = model.W_gate.copy()
    W_up_m = model.W_up.copy()
    W_down_m = model.W_down.copy()
    for c in range(n_cold_clusters):
        members = cold_ids[assign == c]
        if len(members) == 0:
            continue
        rep = int(members[0])
        for m_id in members:
            expert_map[int(m_id)] = rep
        W_gate_m[rep] = np.mean(model.W_gate[members], axis=0)
        W_up_m[rep] = np.mean(model.W_up[members], axis=0)
        W_down_m[rep] = np.mean(model.W_down[members], axis=0)
    return expert_map, W_gate_m, W_up_m, W_down_m


def evaluate_quality(model, X, y_ref, y_hat):
    diff = y_hat - y_ref
    rel_l2 = float(np.linalg.norm(diff) / (np.linalg.norm(y_ref) + 1e-8))
    cos = float(np.mean(
        np.sum(y_ref * y_hat, axis=1) /
        (np.linalg.norm(y_ref, axis=1) * np.linalg.norm(y_hat, axis=1) + 1e-8)
    ))
    h_ref = X + y_ref
    h_hat = X + y_hat
    pred_ref = np.argmax(h_ref @ model.W_lm.T, axis=1)
    pred_hat = np.argmax(h_hat @ model.W_lm.T, axis=1)
    top1_agree = float(np.mean(pred_ref == pred_hat))
    p_ref = softmax((h_ref @ model.W_lm.T) * 2.0, axis=1)
    p_hat = softmax((h_hat @ model.W_lm.T) * 2.0, axis=1)
    kl = float(np.mean(np.sum(p_ref * (np.log(p_ref + 1e-9) - np.log(p_hat + 1e-9)), axis=1)))
    return {
        "rel_l2": round(rel_l2, 4),
        "cos_sim": round(cos, 4),
        "top1_agree_pct": round(100.0 * top1_agree, 2),
        "kl": round(kl, 4),
    }


def modeled_layer_ms(u_cold, n_hot_used=4.0, t_dense=0.20, t_hot_per=0.008, t_cold_per=0.036, t_cold_sync=0.04):
    t_hot = n_hot_used * t_hot_per
    t_cold = (t_cold_sync + u_cold * t_cold_per) if u_cold > 1e-6 else 0.0
    return t_dense + max(t_hot, t_cold)


def main():
    t0 = time.time()
    model = ToyHeterogeneousMoE(d=128, d_ff=64, d_ff_sh=128, n_experts=64, top_k=6, n_hot=16, seed=42)

    X_calib = model.sample_tokens(5000, domain="prose", seed=101, batch_size=1, corr=0.0)
    X_prose_eval = model.sample_tokens(2500, domain="prose", seed=202, batch_size=5, corr=0.0)
    X_code_eval = model.sample_tokens(2500, domain="code_math", seed=303, batch_size=5, corr=0.0)
    X_prose_corr = model.sample_tokens(2500, domain="prose", seed=404, batch_size=5, corr=0.65)
    X_code_corr = model.sample_tokens(2500, domain="code_math", seed=505, batch_size=5, corr=0.65)

    # Calibrate hot placement STRICTLY on Prose
    calib_logits = model.router_logits(X_calib)
    sel_calib_0, w_calib_0 = route_static_lambda(calib_logits, model.k, np.zeros(model.E, dtype=bool), 0.0)
    counts = np.bincount(sel_calib_0.ravel(), minlength=model.E)
    hot_ids = np.argsort(-counts)[: model.H]
    hot_mask = np.zeros(model.E, dtype=bool)
    hot_mask[hot_ids] = True
    print(f"Prose-calibrated hot experts ({model.H}/{model.E}): {sorted(hot_ids.tolist())}")
    print(f"  Overlap with core prose experts (0..15):  {int(np.sum(hot_mask[:16]))}/16")
    print(f"  Overlap with code/math experts (16..31):  {int(np.sum(hot_mask[16:32]))}/16")

    logits_prose = model.router_logits(X_prose_eval)
    logits_code = model.router_logits(X_code_eval)
    logits_prose_corr = model.router_logits(X_prose_corr)

    sel_p0, w_p0 = route_static_lambda(logits_prose, model.k, hot_mask, 0.0)
    sel_c0, w_c0 = route_static_lambda(logits_code, model.k, hot_mask, 0.0)
    y_calib_ref = model.forward_full(X_calib, sel_calib_0, w_calib_0)
    y_prose_ref = model.forward_full(X_prose_eval, sel_p0, w_p0)
    y_code_ref = model.forward_full(X_code_eval, sel_c0, w_c0)

    # =========================================================================
    # EXPERIMENT 1 & 2: Static Router Penalty Sweep (Wall 1 & Wall 2)
    # =========================================================================
    lambdas = [0.0, 0.6, 1.2, 2.0, 2.8, 4.0, 5.5, 7.5]
    wall_rows = []
    print("\n=== EXPERIMENT 1 & 2: STATIC ROUTER PENALTY SWEEP (WALL 1 & WALL 2) ===")
    print(f"{'lam':>4} | {'hit_P':>6} | {'U1_P':>5} {'U4_P':>5} {'U5_P':>5} {'pred5':>5} {'U5cor':>5} {'stl5':>5} | "
          f"{'U5_C':>5} | {'ProseAcc':>8} {'ProseL2':>7} {'CodeAcc':>8} {'CodeL2':>7} {'CodeKL':>6}")
    for lam in lambdas:
        sp, wp = route_static_lambda(logits_prose, model.k, hot_mask, lam)
        sc, wc = route_static_lambda(logits_code, model.k, hot_mask, lam)
        spc, _ = route_static_lambda(logits_prose_corr, model.k, hot_mask, lam)

        st1 = measure_batch_cold_stats(sp, hot_mask, 1)
        st4 = measure_batch_cold_stats(sp, hot_mask, 4)
        st5 = measure_batch_cold_stats(sp, hot_mask, 5)
        st5_corr = measure_batch_cold_stats(spc, hot_mask, 5)
        st5_c = measure_batch_cold_stats(sc, hot_mask, 5)
        pred5, _ = analytical_union_cold(sp, hot_mask, 5)

        yp = model.forward_full(X_prose_eval, sp, wp)
        yc = model.forward_full(X_code_eval, sc, wc)
        qp = evaluate_quality(model, X_prose_eval, y_prose_ref, yp)
        qc = evaluate_quality(model, X_code_eval, y_code_ref, yc)

        row = {
            "lambda": lam,
            "prose_hit_rate": round(100.0 * st1["hot_hit_rate"], 1),
            "u_cold_b1_prose": round(st1["mean_u_cold"], 2),
            "u_cold_b4_prose": round(st4["mean_u_cold"], 2),
            "u_cold_b5_prose": round(st5["mean_u_cold"], 2),
            "u_cold_b5_analytical": round(pred5, 2),
            "u_cold_b5_corr": round(st5_corr["mean_u_cold"], 2),
            "p_stall_b5_pct": round(100.0 * st5["p_stall"], 1),
            "u_cold_b5_code": round(st5_c["mean_u_cold"], 2),
            "prose_top1": qp["top1_agree_pct"],
            "prose_rel_l2": qp["rel_l2"],
            "code_top1": qc["top1_agree_pct"],
            "code_rel_l2": qc["rel_l2"],
            "code_kl": qc["kl"],
        }
        wall_rows.append(row)
        print(f"{lam:4.1f} | {row['prose_hit_rate']:5.1f}% | {row['u_cold_b1_prose']:5.2f} {row['u_cold_b4_prose']:5.2f} "
              f"{row['u_cold_b5_prose']:5.2f} {row['u_cold_b5_analytical']:5.2f} {row['u_cold_b5_corr']:5.2f} {row['p_stall_b5_pct']:4.1f}% | "
              f"{row['u_cold_b5_code']:5.2f} | {row['prose_top1']:7.2f}% {row['prose_rel_l2']:7.4f} "
              f"{row['code_top1']:7.2f}% {row['code_rel_l2']:7.4f} {row['code_kl']:6.4f}")

    # =========================================================================
    # EXPERIMENT 3: Head-to-Head Fix Comparison (Calibrated on Prose ONLY)
    # =========================================================================
    st1_p0 = measure_batch_cold_stats(sel_p0, hot_mask, 1)
    st5_p0 = measure_batch_cold_stats(sel_p0, hot_mask, 5)
    st1_c0 = measure_batch_cold_stats(sel_c0, hot_mask, 1)
    st5_c0 = measure_batch_cold_stats(sel_c0, hot_mask, 5)
    base_u1_avg = 0.5 * (st1_p0["mean_u_cold"] + st1_c0["mean_u_cold"])
    base_u5_avg = 0.5 * (st5_p0["mean_u_cold"] + st5_c0["mean_u_cold"])

    methods = []

    def record_method(label, sp1, wp1, sp5, wp5, sc1, wc1, sc5, wc5,
                      W_sh=None, W_down=None, expert_map=None, W_gate_m=None, W_up_m=None):
        orig_g, orig_u = model.W_gate, model.W_up
        if W_gate_m is not None:
            model.W_gate = W_gate_m
            model.W_up = W_up_m
        try:
            yp5 = model.forward_full(X_prose_eval, sp5, wp5, W_down_sh=W_sh, W_down_override=W_down, expert_map=expert_map)
            yc5 = model.forward_full(X_code_eval, sc5, wc5, W_down_sh=W_sh, W_down_override=W_down, expert_map=expert_map)
        finally:
            model.W_gate, model.W_up = orig_g, orig_u

        s1_p = measure_batch_cold_stats(sp1, hot_mask, 1, expert_map=expert_map)
        s5_p = measure_batch_cold_stats(sp5, hot_mask, 5, expert_map=expert_map)
        s1_c = measure_batch_cold_stats(sc1, hot_mask, 1, expert_map=expert_map)
        s5_c = measure_batch_cold_stats(sc5, hot_mask, 5, expert_map=expert_map)
        qp = evaluate_quality(model, X_prose_eval, y_prose_ref, yp5)
        qc = evaluate_quality(model, X_code_eval, y_code_ref, yc5)

        u1_avg = 0.5 * (s1_p["mean_u_cold"] + s1_c["mean_u_cold"])
        u5_avg = 0.5 * (s5_p["mean_u_cold"] + s5_c["mean_u_cold"])
        cut_b1 = 100.0 * (1.0 - u1_avg / base_u1_avg)
        cut_b5 = 100.0 * (1.0 - u5_avg / base_u5_avg)
        sp_b5 = modeled_layer_ms(base_u5_avg) / modeled_layer_ms(u5_avg)

        methods.append({
            "method": label,
            "u1_prose": round(s1_p["mean_u_cold"], 2),
            "u5_prose": round(s5_p["mean_u_cold"], 2),
            "u1_code": round(s1_c["mean_u_cold"], 2),
            "u5_code": round(s5_c["mean_u_cold"], 2),
            "slow_cut_b1_pct": round(cut_b1, 1),
            "slow_cut_b5_pct": round(cut_b5, 1),
            "modeled_b5_speedup": round(sp_b5, 2),
            "prose_acc": qp["top1_agree_pct"],
            "prose_l2": qp["rel_l2"],
            "code_acc": qc["top1_agree_pct"],
            "code_l2": qc["rel_l2"],
            "code_kl": qc["kl"],
        })

    # 0. Baseline
    record_method("0. Baseline (lambda=0)", sel_p0, w_p0, sel_p0, w_p0, sel_c0, w_c0, sel_c0, w_c0)

    # 1. Static penalty lambda=2.8 (strong enough to cut B=5 cold work >65%), NO adapt
    sp_l, wp_l = route_static_lambda(logits_prose, model.k, hot_mask, 5.5)
    sc_l, wc_l = route_static_lambda(logits_code, model.k, hot_mask, 5.5)
    record_method("1. Static penalty (lam=5.5, no adapt)", sp_l, wp_l, sp_l, wp_l, sc_l, wc_l, sc_l, wc_l)

    # 2. Static penalty lambda=5.5 + O(1) ridge absorption (Prose-only)
    s_cal_l, w_cal_l = route_static_lambda(calib_logits, model.k, hot_mask, 5.5)
    W_sh_l, W_dn_l, _ = fit_o1_vram_hma(model, X_calib, y_calib_ref, s_cal_l, w_cal_l, hot_mask, fit_beta=False)
    record_method("2. Static lam=5.5 + O(1) ridge adapt", sp_l, wp_l, sp_l, wp_l, sc_l, wc_l, sc_l, wc_l,
                  W_sh=W_sh_l, W_down=W_dn_l)

    # 3. Confidence gate + Batch-union cap (naive renorm, no adapt)
    THETA = 0.22
    CAP = 5
    sp_rn1, wp_rn1 = route_confidence_and_batch_cap(logits_prose, model.k, hot_mask, theta_cold=THETA, batch_size=1, union_cap=None, renorm=True)
    sp_rn5, wp_rn5 = route_confidence_and_batch_cap(logits_prose, model.k, hot_mask, theta_cold=THETA, batch_size=5, union_cap=CAP, renorm=True)
    sc_rn1, wc_rn1 = route_confidence_and_batch_cap(logits_code, model.k, hot_mask, theta_cold=THETA, batch_size=1, union_cap=None, renorm=True)
    sc_rn5, wc_rn5 = route_confidence_and_batch_cap(logits_code, model.k, hot_mask, theta_cold=THETA, batch_size=5, union_cap=CAP, renorm=True)
    record_method("3. ConfGate+Cap (naive renorm, no adapt)", sp_rn1, wp_rn1, sp_rn5, wp_rn5, sc_rn1, wc_rn1, sc_rn5, wc_rn5)

    # 4. Confidence gate + Batch-union cap (unrenormed, no adapt)
    sp_g1, wp_g1 = route_confidence_and_batch_cap(logits_prose, model.k, hot_mask, theta_cold=THETA, batch_size=1, union_cap=None, renorm=False)
    sp_g5, wp_g5 = route_confidence_and_batch_cap(logits_prose, model.k, hot_mask, theta_cold=THETA, batch_size=5, union_cap=CAP, renorm=False)
    sc_g1, wc_g1 = route_confidence_and_batch_cap(logits_code, model.k, hot_mask, theta_cold=THETA, batch_size=1, union_cap=None, renorm=False)
    sc_g5, wc_g5 = route_confidence_and_batch_cap(logits_code, model.k, hot_mask, theta_cold=THETA, batch_size=5, union_cap=CAP, renorm=False)
    record_method("4. ConfGate+Cap (unrenormed, no adapt)", sp_g1, wp_g1, sp_g5, wp_g5, sc_g1, wc_g1, sc_g5, wc_g5)

    # 5a. HMA Routing + closed-form hot drop-scale beta_l (Prose-only!)
    s_cal_g, w_cal_g = route_confidence_and_batch_cap(calib_logits, model.k, hot_mask, theta_cold=THETA, batch_size=5, union_cap=CAP, renorm=False)
    W_sh_hma, W_dn_hma, beta_hot = fit_o1_vram_hma(model, X_calib, y_calib_ref, s_cal_g, w_cal_g, hot_mask,
                                                    fit_beta=True, rel_alpha_sh=0.15, rel_alpha_hot=0.50)
    wp_hma1 = apply_drop_scale(sp_g1, wp_g1, hot_mask, beta_hot)
    wp_hma5 = apply_drop_scale(sp_g5, wp_g5, hot_mask, beta_hot)
    wc_hma1 = apply_drop_scale(sc_g1, wc_g1, hot_mask, beta_hot)
    wc_hma5 = apply_drop_scale(sc_g5, wc_g5, hot_mask, beta_hot)
    record_method(f"5a. HMA (Gate+Cap+beta={beta_hot:.2f})", sp_g1, wp_hma1, sp_g5, wp_hma5, sc_g1, wc_hma1, sc_g5, wc_hma5)
    record_method(f"5b. Full HMA (+O(1) W_sh ridge)", sp_g1, wp_hma1, sp_g5, wp_hma5, sc_g1, wc_hma1, sc_g5, wc_hma5,
                  W_sh=W_sh_hma)

    # 6. Cold-Free Layer (100% hot-only, theta=1.0) + O(1) ridge -> shows why specialist layers MUST keep cold fallback
    s_cal_cf, w_cal_cf = route_confidence_and_batch_cap(calib_logits, model.k, hot_mask, theta_cold=1.0, renorm=False)
    sp_cf, wp_cf = route_confidence_and_batch_cap(logits_prose, model.k, hot_mask, theta_cold=1.0, renorm=False)
    sc_cf, wc_cf = route_confidence_and_batch_cap(logits_code, model.k, hot_mask, theta_cold=1.0, renorm=False)
    W_sh_cf, W_dn_cf, bh_cf = fit_o1_vram_hma(model, X_calib, y_calib_ref, s_cal_cf, w_cal_cf, hot_mask,
                                              fit_beta=True, rel_alpha_sh=0.05, rel_alpha_hot=0.25)
    record_method("6. Blind Cold-Free (theta=1.0) + ridge",
                  sp_cf, apply_drop_scale(sp_cf, wp_cf, hot_mask, bh_cf),
                  sp_cf, apply_drop_scale(sp_cf, wp_cf, hot_mask, bh_cf),
                  sc_cf, apply_drop_scale(sc_cf, wc_cf, hot_mask, bh_cf),
                  sc_cf, apply_drop_scale(sc_cf, wc_cf, hot_mask, bh_cf),
                  W_sh=W_sh_cf, W_down=W_dn_cf)

    # 6. Cold Merging (48 -> 16) + O(1) ridge absorption
    emap, Wg_m, Wu_m, Wd_m = build_cold_expert_merging(model, hot_mask, n_cold_clusters=16)
    orig_g, orig_u = model.W_gate, model.W_up
    model.W_gate, model.W_up = Wg_m, Wu_m
    W_sh_m, W_dn_m, _ = fit_o1_vram_hma(model, X_calib, y_calib_ref, sel_calib_0, w_calib_0, hot_mask, fit_beta=False)
    cold_ids = np.where(~hot_mask)[0]
    W_dn_m[cold_ids] = Wd_m[cold_ids]
    model.W_gate, model.W_up = orig_g, orig_u
    record_method("7. Cold Merging (48->16) + O(1) ridge", sel_p0, w_p0, sel_p0, w_p0, sel_c0, w_c0, sel_c0, w_c0,
                  W_sh=W_sh_m, W_down=W_dn_m, expert_map=emap, W_gate_m=Wg_m, W_up_m=Wu_m)

    print("\n=== EXPERIMENT 3: HEAD-TO-HEAD FIX COMPARISON (CALIBRATED ON PROSE ONLY) ===")
    print(f"{'Method':<44} | {'U1(P/C)':>9} {'U5(P/C)':>9} | {'CutB1':>6} {'CutB5':>6} {'SpdB5':>5} | {'ProseAcc':>8} {'ProseL2':>7} {'CodeAcc':>8} {'CodeL2':>7} {'CodeKL':>6}")
    for m in methods:
        print(f"{m['method']:<44} | {m['u1_prose']:4.2f}/{m['u1_code']:4.2f} {m['u5_prose']:4.2f}/{m['u5_code']:4.2f} | "
              f"{m['slow_cut_b1_pct']:5.1f}% {m['slow_cut_b5_pct']:5.1f}% {m['modeled_b5_speedup']:4.2f}x | "
              f"{m['prose_acc']:7.2f}% {m['prose_l2']:7.4f} {m['code_acc']:7.2f}% {m['code_l2']:7.4f} {m['code_kl']:6.4f}")

    out_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(out_path, "w") as f:
        json.dump({
            "config": {"d": model.d, "d_ff": model.d_ff, "d_ff_sh": model.d_ff_sh,
                       "E": model.E, "k": model.k, "H": model.H, "theta": THETA, "union_cap": CAP,
                       "beta_hot": round(beta_hot, 4)},
            "wall_sweep": wall_rows,
            "methods": methods,
            "elapsed_s": round(time.time() - t0, 2),
        }, f, indent=2)
    print(f"\nSaved results to {out_path} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
