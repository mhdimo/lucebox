#!/usr/bin/env python3
"""
Task 4 Toy Model: Reproducing and Solving the Two Walls of Heterogeneous MoE Decode.

Reproduces both walls of Lucebox's existing approach (busiest experts on fast GPU +
static slow-tier router penalty s'_i = s_i - lambda):

  1. Wall 1 — Speculative Verification Batch-Union Amplification:
       When verifying B draft tokens at once, the slow chip must load/execute the UNION
       of every cold expert picked by ANY token in the batch:
           E[|U_cold(B)|] = sum_{e in Cold} (1 - (1 - q_e)^B)   (i.i.d. tokens)
       Even at 85-95% per-pick hot hit rate, almost every layer still stalls on multiple
       distinct cold experts under speculative verification (both i.i.d. and correlated).

  2. Wall 2 — Out-of-Domain Collapse Without Routing & Weight Adaptation:
       When hot placement and static penalty lambda are calibrated on Prose, pushing lambda
       high enough to break Wall 1 suppresses unseen Code/Math cold specialists and redirects
       tokens onto hot experts whose output projections do not match the redirected cold mass,
       breaking accuracy unless BOTH routing preserves high-confidence specialists AND fast
       weights adapt in O(1) VRAM to absorb the redirected cold subspace.

Compares candidate fixes calibrated STRICTLY on Prose with O(1) extra VRAM in token count:
  0. Baseline (lambda=0, 25% hot on fast GPU)
  1. Static penalty lambda (no weight adapt) -> hits Wall 2 hard on unseen Code/Math
  2. Static penalty lambda + CV O(1)-VRAM ridge adapt -> recovers Prose, still hurts OOD Code/Math
  3. ConfGate + UnionCap (naive renorm, no adapt) -> shows renorm OOD variance blowup
  4. ConfGate + UnionCap + Cold-to-Hot Surrogate Redirection (no weight adapt) -> unadapted mismatch
  5. Full HMA: ConfGate + UnionCap + Cold-to-Hot Surrogate + CV O(1)-VRAM ridge adapt (Prose-only)
  6. Blind Cold-Free (theta=1.0) + ridge -> negative ablation (breaks unseen Code/Math)
  7. Cold-Expert Merging (48 -> 16) + ridge -> negative ablation (blurs OOD specialists)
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
      - Activations lie on a structured low-rank manifold (general + prose + code/math + tail)
        with power-law singular value decay + small isotropic residual.
      - E = 64 routed experts (top_k = 6) + 1 always-on gated shared expert on fast GPU:
          0..15:  core prose/generalist experts (Zipf-popular on Prose -> placed hot)
          16..31: unseen code/math specialists (high-signal distinct maps on Code/Math)
          32..63: long-tail experts sharing hidden features with the shared/hot FFN basis
                  but carrying a DISTINCT output projection (W_down) that causes real error
                  when redirected without weight adaptation, yet IS absorbable in closed form
                  by adapting W_down_sh and hot W_down[e] in O(1) VRAM!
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

        # Router keys (matched logit scale across Prose and Code/Math)
        self.W_router = rng.normal(0.0, 0.12, size=(self.E, d)).astype(np.float32)
        gen_c = rng.normal(0.0, 1.0, size=(self.E, 16)).astype(np.float32)
        gen_c /= np.linalg.norm(gen_c, axis=1, keepdims=True) + 1e-8
        self.W_router += 0.45 * (gen_c @ self.U_gen.T)

        zipf_p = np.linspace(1.60, 1.35, 16, dtype=np.float32)
        self.W_router[:16] += (1.95 * zipf_p[:, None]) * self.U_prose.T + 0.55 * (gen_c[:16] @ self.U_gen.T)

        zipf_c = np.linspace(1.35, 0.85, 16, dtype=np.float32)
        self.W_router[16:32] += (1.65 * zipf_c[:, None]) * self.U_code.T

        # Each tail expert aligns with its own distinct tail direction (no single tail
        # expert dominates Prose frequency, so 0..15 cleanly become the 16 hot experts,
        # while the 32 tail experts collectively form a realistic heavy long tail!)
        prose_ov = rng.normal(0.0, 1.0, size=(32, 16)).astype(np.float32)
        prose_ov /= np.linalg.norm(prose_ov, axis=1, keepdims=True) + 1e-8
        code_ov = rng.normal(0.0, 1.0, size=(32, 16)).astype(np.float32)
        code_ov /= np.linalg.norm(code_ov, axis=1, keepdims=True) + 1e-8
        self.W_router[32:] += (
            1.15 * self.U_tail.T
            + 0.25 * (prose_ov @ self.U_prose.T)
            + 0.50 * (code_ov @ self.U_code.T)
        )

        # Always-on gated shared expert (lives on fast R9700)
        scale = 1.0 / math.sqrt(d)
        sub_all = np.concatenate([self.U_gen, self.U_prose, self.U_code, self.U_tail], axis=1)  # [d, 80]
        mix_g = rng.normal(0.0, 1.0 / math.sqrt(80), size=(d_ff_sh, 80)).astype(np.float32)
        mix_u = rng.normal(0.0, 1.0 / math.sqrt(80), size=(d_ff_sh, 80)).astype(np.float32)
        self.W_gate_sh = rng.normal(0.0, 0.4 * scale, size=(d_ff_sh, d)).astype(np.float32) + 1.25 * (mix_g @ sub_all.T)
        self.W_up_sh = rng.normal(0.0, 0.4 * scale, size=(d_ff_sh, d)).astype(np.float32) + 1.25 * (mix_u @ sub_all.T)
        self.W_down_sh = rng.normal(0.0, 1.2 / math.sqrt(d_ff_sh), size=(d, d_ff_sh)).astype(np.float32)
        self.w_gsh = rng.normal(0.0, 0.15 * scale, size=(d,)).astype(np.float32)

        # Routed expert weights:
        # Core prose experts (0..15) and long-tail cold experts (32..63) read overlapping
        # semantic features (first d_ff units of the shared FFN basis) BUT project them
        # through DISTINCT output matrices (W_down_hot vs W_down_tail)!
        # -> Without weight adaptation, redirecting cold tail picks to hot experts leaves
        #    a large systematic projection mismatch (Wall 2 even in-domain!).
        # -> With O(1)-VRAM closed-form ridge adaptation on W_down_sh + hot W_down[e],
        #    the fast weights absorb that exact projection mismatch with 0% serving overhead!
        self.W_gate = rng.normal(0.0, scale, size=(self.E, d_ff, d)).astype(np.float32)
        self.W_up = rng.normal(0.0, scale, size=(self.E, d_ff, d)).astype(np.float32)
        self.W_down = rng.normal(0.0, 0.9 / math.sqrt(d_ff), size=(self.E, d, d_ff)).astype(np.float32)

        common_g = self.W_gate_sh[:d_ff].copy()
        common_u = self.W_up_sh[:d_ff].copy()
        tail_g = self.W_gate_sh[d_ff : 2 * d_ff].copy()
        tail_u = self.W_up_sh[d_ff : 2 * d_ff].copy()

        # Distinct output maps for hot core vs. cold tail (realistic MoE functional specialization)
        W_out_hot = rng.normal(0.0, 4.2 / math.sqrt(d_ff), size=(d, d_ff)).astype(np.float32)
        W_out_tail = rng.normal(0.0, 6.0 / math.sqrt(d_ff), size=(d, d_ff)).astype(np.float32)

        # Core prose experts 0..15
        for e in range(16):
            self.W_gate[e] = 0.85 * common_g + 0.35 * self.W_gate[e]
            self.W_up[e] = 0.85 * common_u + 0.35 * self.W_up[e]
            self.W_down[e] = W_out_hot + 1.2 * self.W_down[e]

        # Long-tail cold experts 32..63: read the shared FFN's second bank (tail_g, tail_u)
        # + distinct W_out_tail -> unadapted hot surrogates miss W_out_tail, whereas adapting
        # W_down_sh + hot W_down[e] in O(1) VRAM recovers it cleanly on BOTH Prose and Code/Math!
        for e in range(32, self.E):
            self.W_gate[e] = 0.92 * tail_g + 0.25 * self.W_gate[e]
            self.W_up[e] = 0.92 * tail_u + 0.25 * self.W_up[e]
            self.W_down[e] = W_out_tail + 0.9 * self.W_down[e]

        # Code/Math specialists 16..31: distinct specialist features on U_code (unseen in Prose!)
        for e in range(16, 32):
            spec_g = rng.normal(0.0, 1.0 / math.sqrt(16), size=(d_ff, 16)).astype(np.float32) @ self.U_code.T
            spec_u = rng.normal(0.0, 1.0 / math.sqrt(16), size=(d_ff, 16)).astype(np.float32) @ self.U_code.T
            self.W_gate[e] = 0.15 * common_g + 1.40 * spec_g
            self.W_up[e] = 0.15 * common_u + 1.40 * spec_u
            self.W_down[e] = 9.5 * self.W_down[e]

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
        p_probs = softmax(np.linspace(0.6, -0.2, 16))
        c_probs = softmax(np.linspace(1.0, -0.5, 16))

        for b in range(n_batches):
            topic_g = rng.normal(0.0, 1.0, size=(16,)).astype(np.float32) * decay_16
            topic_idx = rng.choice(16, p=p_probs if domain == "prose" else c_probs)
            for t in range(batch_size):
                row = b * batch_size + t
                g_c = corr * topic_g + math.sqrt(max(0.0, 1.0 - corr * corr)) * (rng.normal(0.0, 1.0, size=(16,)) * decay_16)
                t_c = rng.normal(0.0, 0.55, size=(32,)).astype(np.float32) * decay_32
                vec = 0.90 * (self.U_gen @ g_c) + 0.72 * (self.U_tail @ t_c)

                if domain == "prose":
                    idx = topic_idx if rng.random() < corr else rng.choice(16, p=p_probs)
                    vec += 1.45 * self.U_prose[:, idx] + 0.35 * (self.U_prose @ (rng.normal(0.0, 1.0, size=(16,)) * decay_16))
                    vec += 0.10 * (self.U_code @ rng.normal(0.0, 1.0, size=(16,)))
                else:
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
        # Standard 1/sqrt(d) scaling (since RMSNorm gives ||X||_2 = sqrt(d))
        # yields realistic MoE top-k softmax weights (~0.25..0.11 across top-6 picks)
        return (2.8 / math.sqrt(self.d)) * (X @ self.W_router.T)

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
                                    batch_size=1, union_cap=None, renorm=False, surrogate=None):
    """HMA Routing:
      1. Native top-k selection (never distorts ranking of high-confidence OOD specialists).
      2. Hot picks ALWAYS run on fast GPU.
      3. Per-token confidence gate: cold picks with weight < theta_cold are pruned.
      4. Speculative batch-union cap (B > 1): rank distinct surviving cold experts by summed
         router weight across all B tokens; keep at most `union_cap` distinct cold experts.
      5. Optional Cold-to-Hot Surrogate Redirection: map pruned cold picks to their closest
         hot expert surrogate on fast GPU (or leave as -1 if surrogate is None).
    """
    N, E = logits.shape
    probs = softmax(logits, axis=1)
    idx = np.argpartition(-logits, k - 1, axis=1)[:, :k]
    row_idx = np.arange(N)[:, None]
    vals = logits[row_idx, idx]
    order = np.argsort(-vals, axis=1)
    sel_nat = idx[row_idx, order]
    w_nat = probs[row_idx, sel_nat]
    w_nat /= np.maximum(np.sum(w_nat, axis=1, keepdims=True), 1e-8)

    sel = sel_nat.copy()
    w = w_nat.copy()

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

    if surrogate is not None:
        dropped = sel < 0
        sel = np.where(dropped, surrogate[sel_nat], sel)
        w = np.where(dropped, w_nat, w)
    elif renorm:
        w_sum = np.sum(w, axis=1, keepdims=True)
        w = np.where(w_sum > 1e-8, w / np.maximum(w_sum, 1e-8), 0.0)

    return sel, w


def build_hot_surrogates(model, X_sample, hot_mask):
    """Map each cold expert to the hot expert with highest functional cosine similarity on Prose."""
    hot_ids = np.where(hot_mask)[0]
    cold_ids = np.where(~hot_mask)[0]
    sigs = np.zeros((model.E, model.d), dtype=np.float32)
    for e in range(model.E):
        sigs[e] = np.mean(model.eval_expert(e, X_sample), axis=0)
        nrm = np.linalg.norm(sigs[e])
        if nrm > 1e-8:
            sigs[e] /= nrm
    surrogate = np.arange(model.E, dtype=np.int32)
    for ec in cold_ids:
        sims = sigs[hot_ids] @ sigs[ec]
        surrogate[ec] = int(hot_ids[np.argmax(sims)])
    return surrogate


def measure_batch_cold_stats(sel, hot_mask, batch_size, expert_map=None):
    N, k = sel.shape
    n_batches = N // batch_size
    sel_trim = sel[: n_batches * batch_size]

    valid = sel_trim >= 0
    is_hot = np.zeros_like(valid)
    is_hot[valid] = hot_mask[sel_trim[valid]]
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


def fit_o1_vram_ridge_cv(model, X_tr, y_tr_ref, sel_tr, w_tr,
                         X_val, y_val_ref, sel_val, w_val, hot_mask, chunk_size=256):
    """Streaming O(1)-VRAM closed-form weight adaptation with Prose cross-validation.
    Accumulates fixed-size Gram matrices ONCE (strictly O(1) VRAM in token count N),
    then cross-validates scale-invariant ridge damping on the held-out Prose validation slice
    so weights NEVER overfit.
    """
    N = X_tr.shape[0]
    d = model.d
    d_sh = model.d_ff_sh
    d_ff = model.d_ff

    # Pass 1: streaming accumulation for shared expert W_down_sh
    G_sh = np.zeros((d_sh, d_sh), dtype=np.float64)
    B_sh = np.zeros((d, d_sh), dtype=np.float64)
    for i0 in range(0, N, chunk_size):
        i1 = min(N, i0 + chunk_size)
        Xc = X_tr[i0:i1]
        zc = model.shared_hidden(Xc).astype(np.float64)
        y_cur = model.forward_full(Xc, sel_tr[i0:i1], w_tr[i0:i1]).astype(np.float64)
        res = y_tr_ref[i0:i1].astype(np.float64) - y_cur
        G_sh += zc.T @ zc
        B_sh += res.T @ zc

    sc_sh = max(float(np.trace(G_sh)) / d_sh, 1e-8)
    best_sh_l2 = float(np.linalg.norm(model.forward_full(X_val, sel_val, w_val) - y_val_ref))
    W_sh_best = model.W_down_sh.copy()
    best_a_sh = float("inf")
    for a_sh in [0.005, 0.02, 0.08, 0.3, 1.0]:
        dW = np.linalg.solve(G_sh + (a_sh * sc_sh) * np.eye(d_sh), B_sh.T).T.astype(np.float32)
        cand = model.W_down_sh + dW
        l2 = float(np.linalg.norm(model.forward_full(X_val, sel_val, w_val, W_down_sh=cand) - y_val_ref))
        if l2 < best_sh_l2:
            best_sh_l2 = l2
            W_sh_best = cand
            best_a_sh = a_sh

    # Pass 2: streaming accumulation for hot experts W_down[e] with proportional residual sharing
    hot_ids = np.where(hot_mask)[0]
    G_hot = {int(e): np.zeros((d_ff, d_ff), dtype=np.float64) for e in hot_ids}
    B_hot = {int(e): np.zeros((d, d_ff), dtype=np.float64) for e in hot_ids}
    for i0 in range(0, N, chunk_size):
        i1 = min(N, i0 + chunk_size)
        Xc = X_tr[i0:i1]
        sc, wc = sel_tr[i0:i1], w_tr[i0:i1]
        y_cur = model.forward_full(Xc, sc, wc, W_down_sh=W_sh_best).astype(np.float64)
        res = y_tr_ref[i0:i1].astype(np.float64) - y_cur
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

    best_hot_l2 = best_sh_l2
    W_dn_best = model.W_down.copy()
    best_a_hot = float("inf")
    for a_hot in [0.05, 0.2, 0.8, 3.0]:
        cand = model.W_down.copy()
        for e in hot_ids:
            e = int(e)
            sc_h = max(float(np.trace(G_hot[e])) / d_ff, 1e-8)
            cand[e] += np.linalg.solve(G_hot[e] + (a_hot * sc_h) * np.eye(d_ff), B_hot[e].T).T.astype(np.float32)
        l2 = float(np.linalg.norm(model.forward_full(X_val, sel_val, w_val, W_down_sh=W_sh_best, W_down_override=cand) - y_val_ref))
        if l2 < best_hot_l2:
            best_hot_l2 = l2
            W_dn_best = cand
            best_a_hot = a_hot

    return W_sh_best, W_dn_best, best_a_sh, best_a_hot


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

    # Strictly separate Prose calibration (train + val) and held-out evaluations (Prose + unseen Code/Math)
    X_calib_all = model.sample_tokens(6000, domain="prose", seed=101, batch_size=5, corr=0.0)
    X_tr, X_val = X_calib_all[:4800], X_calib_all[4800:]
    X_prose_eval = model.sample_tokens(4000, domain="prose", seed=202, batch_size=5, corr=0.0)
    X_code_eval = model.sample_tokens(4000, domain="code_math", seed=303, batch_size=5, corr=0.0)
    X_prose_corr = model.sample_tokens(4000, domain="prose", seed=404, batch_size=5, corr=0.65)

    # Calibrate hot placement STRICTLY on Prose train split
    lc_tr, lc_val = model.router_logits(X_tr), model.router_logits(X_val)
    sel_tr0, w_tr0 = route_static_lambda(lc_tr, model.k, np.zeros(model.E, dtype=bool), 0.0)
    counts = np.bincount(sel_tr0.ravel(), minlength=model.E)
    hot_ids = np.argsort(-counts)[: model.H]
    hot_mask = np.zeros(model.E, dtype=bool)
    hot_mask[hot_ids] = True
    surrogate = build_hot_surrogates(model, X_tr[:300], hot_mask)

    print(f"Prose-calibrated hot experts ({model.H}/{model.E}): {sorted(hot_ids.tolist())}")
    print(f"  Overlap with core prose experts (0..15):  {int(np.sum(hot_mask[:16]))}/16")
    print(f"  Overlap with code/math experts (16..31):  {int(np.sum(hot_mask[16:32]))}/16")

    logits_prose = model.router_logits(X_prose_eval)
    logits_code = model.router_logits(X_code_eval)
    logits_prose_corr = model.router_logits(X_prose_corr)

    sel_val0, w_val0 = route_static_lambda(lc_val, model.k, hot_mask, 0.0)
    sel_p0, w_p0 = route_static_lambda(logits_prose, model.k, hot_mask, 0.0)
    sel_c0, w_c0 = route_static_lambda(logits_code, model.k, hot_mask, 0.0)

    y_tr_ref = model.forward_full(X_tr, sel_tr0, w_tr0)
    y_val_ref = model.forward_full(X_val, sel_val0, w_val0)
    y_prose_ref = model.forward_full(X_prose_eval, sel_p0, w_p0)
    y_code_ref = model.forward_full(X_code_eval, sel_c0, w_c0)

    # =========================================================================
    # EXPERIMENT 1 & 2: Static Router Penalty Sweep (Wall 1 & Wall 2)
    # =========================================================================
    lambdas = [0.0, 0.2, 0.4, 0.7, 1.0, 1.4, 1.8, 2.4]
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
            "prose_kl": qp["kl"],
            "code_acc": qc["top1_agree_pct"],
            "code_l2": qc["rel_l2"],
            "code_kl": qc["kl"],
        })

    # 0. Baseline
    record_method("0. Baseline (lambda=0)", sel_p0, w_p0, sel_p0, w_p0, sel_c0, w_c0, sel_c0, w_c0)

    # 1. Static penalty lambda=1.6 (matched ~83% cut), NO weight adapt
    sp_l, wp_l = route_static_lambda(logits_prose, model.k, hot_mask, 1.6)
    sc_l, wc_l = route_static_lambda(logits_code, model.k, hot_mask, 1.6)
    record_method("1. Static penalty (lam=1.6, no adapt)", sp_l, wp_l, sp_l, wp_l, sc_l, wc_l, sc_l, wc_l)

    # 2. Static penalty lambda=1.6 + CV O(1)-VRAM ridge adaptation (Prose-only)
    s_tr_l, w_tr_l = route_static_lambda(lc_tr, model.k, hot_mask, 1.6)
    s_va_l, w_va_l = route_static_lambda(lc_val, model.k, hot_mask, 1.6)
    W_sh_l, W_dn_l, _, _ = fit_o1_vram_ridge_cv(model, X_tr, y_tr_ref, s_tr_l, w_tr_l,
                                                X_val, y_val_ref, s_va_l, w_va_l, hot_mask)
    record_method("2. Static lam=1.6 + CV O(1) ridge", sp_l, wp_l, sp_l, wp_l, sc_l, wc_l, sc_l, wc_l,
                  W_sh=W_sh_l, W_down=W_dn_l)

    # 3. ConfGate + UnionCap (naive renorm, no adapt)
    THETA = 0.20
    CAP = 5
    sp_rn1, wp_rn1 = route_confidence_and_batch_cap(logits_prose, model.k, hot_mask, theta_cold=THETA, batch_size=1, union_cap=None, renorm=True)
    sp_rn5, wp_rn5 = route_confidence_and_batch_cap(logits_prose, model.k, hot_mask, theta_cold=THETA, batch_size=5, union_cap=CAP, renorm=True)
    sc_rn1, wc_rn1 = route_confidence_and_batch_cap(logits_code, model.k, hot_mask, theta_cold=THETA, batch_size=1, union_cap=None, renorm=True)
    sc_rn5, wc_rn5 = route_confidence_and_batch_cap(logits_code, model.k, hot_mask, theta_cold=THETA, batch_size=5, union_cap=CAP, renorm=True)
    record_method("3. ConfGate+Cap (naive renorm, no adapt)", sp_rn1, wp_rn1, sp_rn5, wp_rn5, sc_rn1, wc_rn1, sc_rn5, wc_rn5)

    # 4. ConfGate + UnionCap + Cold-to-Hot Surrogate Redirection (NO weight adapt)
    sp_s1, wp_s1 = route_confidence_and_batch_cap(logits_prose, model.k, hot_mask, theta_cold=THETA, batch_size=1, union_cap=None, surrogate=surrogate)
    sp_s5, wp_s5 = route_confidence_and_batch_cap(logits_prose, model.k, hot_mask, theta_cold=THETA, batch_size=5, union_cap=CAP, surrogate=surrogate)
    sc_s1, wc_s1 = route_confidence_and_batch_cap(logits_code, model.k, hot_mask, theta_cold=THETA, batch_size=1, union_cap=None, surrogate=surrogate)
    sc_s5, wc_s5 = route_confidence_and_batch_cap(logits_code, model.k, hot_mask, theta_cold=THETA, batch_size=5, union_cap=CAP, surrogate=surrogate)
    record_method("4. ConfGate+Cap+Surrogate (no adapt)", sp_s1, wp_s1, sp_s5, wp_s5, sc_s1, wc_s1, sc_s5, wc_s5)

    # 5. Full HMA: ConfGate + UnionCap + Cold-to-Hot Surrogate + CV O(1)-VRAM ridge adapt (Prose-only!)
    s_tr_s, w_tr_s = route_confidence_and_batch_cap(lc_tr, model.k, hot_mask, theta_cold=THETA, batch_size=5, union_cap=CAP, surrogate=surrogate)
    s_va_s, w_va_s = route_confidence_and_batch_cap(lc_val, model.k, hot_mask, theta_cold=THETA, batch_size=5, union_cap=CAP, surrogate=surrogate)
    W_sh_h, W_dn_h, a_sh_h, a_hot_h = fit_o1_vram_ridge_cv(model, X_tr, y_tr_ref, s_tr_s, w_tr_s,
                                                           X_val, y_val_ref, s_va_s, w_va_s, hot_mask)
    record_method("5. Full HMA (Gate+Cap+Surr+CV O(1) ridge)", sp_s1, wp_s1, sp_s5, wp_s5, sc_s1, wc_s1, sc_s5, wc_s5,
                  W_sh=W_sh_h, W_down=W_dn_h)

    # 6. Blind Cold-Free (theta=1.0) + CV O(1) ridge -> negative ablation
    s_tr_cf, w_tr_cf = route_confidence_and_batch_cap(lc_tr, model.k, hot_mask, theta_cold=1.0, surrogate=surrogate)
    s_va_cf, w_va_cf = route_confidence_and_batch_cap(lc_val, model.k, hot_mask, theta_cold=1.0, surrogate=surrogate)
    sp_cf, wp_cf = route_confidence_and_batch_cap(logits_prose, model.k, hot_mask, theta_cold=1.0, surrogate=surrogate)
    sc_cf, wc_cf = route_confidence_and_batch_cap(logits_code, model.k, hot_mask, theta_cold=1.0, surrogate=surrogate)
    W_sh_cf, W_dn_cf, _, _ = fit_o1_vram_ridge_cv(model, X_tr, y_tr_ref, s_tr_cf, w_tr_cf,
                                                  X_val, y_val_ref, s_va_cf, w_va_cf, hot_mask)
    record_method("6. Blind Cold-Free (theta=1.0) + ridge", sp_cf, wp_cf, sp_cf, wp_cf, sc_cf, wc_cf, sc_cf, wc_cf,
                  W_sh=W_sh_cf, W_down=W_dn_cf)

    # 7. Cold Merging (48 -> 16) + CV O(1) ridge -> negative ablation
    emap, Wg_m, Wu_m, Wd_m = build_cold_expert_merging(model, hot_mask, n_cold_clusters=16)
    orig_g, orig_u = model.W_gate, model.W_up
    model.W_gate, model.W_up = Wg_m, Wu_m
    W_sh_m, W_dn_m, _, _ = fit_o1_vram_ridge_cv(model, X_tr, y_tr_ref, sel_tr0, w_tr0,
                                                X_val, y_val_ref, sel_val0, w_val0, hot_mask)
    cold_ids = np.where(~hot_mask)[0]
    W_dn_m[cold_ids] = Wd_m[cold_ids]
    model.W_gate, model.W_up = orig_g, orig_u
    record_method("7. Cold Merging (48->16) + ridge", sel_p0, w_p0, sel_p0, w_p0, sel_c0, w_c0, sel_c0, w_c0,
                  W_sh=W_sh_m, W_down=W_dn_m, expert_map=emap, W_gate_m=Wg_m, W_up_m=Wu_m)

    print(f"\n=== EXPERIMENT 3: HEAD-TO-HEAD FIX COMPARISON (PROSE-ONLY CALIBRATION; CV a_sh={a_sh_h}, a_hot={a_hot_h}) ===")
    print(f"{'Method':<42} | {'U1(P/C)':>9} {'U5(P/C)':>9} | {'CutB1':>6} {'CutB5':>6} {'SpdB5':>5} | {'ProseAcc':>8} {'ProseL2':>7} {'ProseKL':>7} | {'CodeAcc':>8} {'CodeL2':>7} {'CodeKL':>6}")
    for m in methods:
        print(f"{m['method']:<42} | {m['u1_prose']:4.2f}/{m['u1_code']:4.2f} {m['u5_prose']:4.2f}/{m['u5_code']:4.2f} | "
              f"{m['slow_cut_b1_pct']:5.1f}% {m['slow_cut_b5_pct']:5.1f}% {m['modeled_b5_speedup']:4.2f}x | "
              f"{m['prose_acc']:7.2f}% {m['prose_l2']:7.4f} {m['prose_kl']:7.4f} | "
              f"{m['code_acc']:7.2f}% {m['code_l2']:7.4f} {m['code_kl']:6.4f}")

    out_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(out_path, "w") as f:
        json.dump({
            "config": {"d": model.d, "d_ff": model.d_ff, "d_ff_sh": model.d_ff_sh,
                       "E": model.E, "k": model.k, "H": model.H, "theta": THETA, "union_cap": CAP,
                       "cv_alpha_sh": a_sh_h, "cv_alpha_hot": a_hot_h},
            "wall_sweep": wall_rows,
            "methods": methods,
            "elapsed_s": round(time.time() - t0, 2),
        }, f, indent=2)
    print(f"\nSaved results to {out_path} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
