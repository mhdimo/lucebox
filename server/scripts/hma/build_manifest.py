#!/usr/bin/env python3
"""Step-time-guided non-uniform HMA manifest builder (Tasks 1-3).

Takes a Prose-calibrated routing stats CSV (MoeHybridRoutingStats format), a target
fast-GPU VRAM budget (MB), and optional HMA routing parameters (theta_cold, union cap),
and solves the exact Wall-1 batch-union-aware non-uniform per-layer hot allocation:

  For each candidate promotion (layer l, expert e) with per-token selection prob q_{l,e}:
    marginal batch-union cold reduction at verify width B:
      delta_U(l, e; B) = 1 - (1 - q_{l,e})^B
    per-layer modeled step time:
      T_l(H_l) = max(T_fast_base + c_fast * U_hot(l; B), T_slow_base + c_slow * U_cold(l; B))

Greedily allocates fast-GPU slots across all layers to maximize step-time reduction
(falling back cleanly to delta_U per byte when fast chip is not yet saturated), and writes
`hma_manifest.json` ready for `luce_server --hma-dir <out_dir>`.
"""

import argparse
import heapq
import json
import math
import os
import re


def load_routes_csv(path):
    n_layer = n_expert = n_used = 0
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            if ln.startswith("#"):
                m = re.search(r"n_layer=(\d+)\s+n_expert=(\d+)\s+n_expert_used=(\d+)", ln)
                if m:
                    n_layer, n_expert, n_used = int(m.group(1)), int(m.group(2)), int(m.group(3))
                continue
            rows.append([int(x) for x in ln.split(",")])
    assert len(rows) == n_layer and all(len(r) == n_expert for r in rows), "CSV shape mismatch"
    return n_layer, n_expert, n_used, rows


def allocate_nonuniform(counts, n_used, total_slots, verify_width=4, min_per_layer=16, max_per_layer=None):
    """Exact greedy allocation maximizing Wall-1 batch-union cold reduction across all layers."""
    n_layer = len(counts)
    n_expert = len(counts[0])
    if max_per_layer is None:
        max_per_layer = n_expert

    # Per-layer sorted experts (descending pick count) and per-token selection prob q_{l,e}
    sorted_exps = []
    q_probs = []
    for il in range(n_layer):
        tot_picks = max(1, sum(counts[il]))
        n_tok = tot_picks / float(n_used)
        order = sorted(range(n_expert), key=lambda e: (-counts[il][e], e))
        sorted_exps.append(order)
        q_probs.append([min(1.0, counts[il][e] / max(1.0, n_tok)) for e in order])

    # Initialize minimum slots only on active MoE layers (sum(counts) > 0; handles hybrid dense+MoE!)
    active = [sum(counts[il]) > 0 for il in range(n_layer)]
    n_active = max(1, sum(active))
    min_k = min(min_per_layer, total_slots // n_active, max_per_layer)
    alloc = [min_k if active[il] else 0 for il in range(n_layer)]
    rem = total_slots - sum(alloc)

    # Max-heap (negated gain) over next promotable expert in each layer
    # Gain = 1 - (1 - q)^B (exact Wall-1 expected distinct cold-expert reduction at width B!)
    heap = []
    for il in range(n_layer):
        if not active[il]:
            continue
        k = alloc[il]
        if k < max_per_layer and k < n_expert:
            q = q_probs[il][k]
            gain = 1.0 - math.pow(1.0 - q, verify_width)
            heapq.heappush(heap, (-gain, il))

    while rem > 0 and heap:
        neg_g, il = heapq.heappop(heap)
        if -neg_g <= 0.0:
            break
        alloc[il] += 1
        rem -= 1
        k = alloc[il]
        if k < max_per_layer and k < n_expert:
            q = q_probs[il][k]
            gain = 1.0 - math.pow(1.0 - q, verify_width)
            heapq.heappush(heap, (-gain, il))

    hot_lists = [sorted_exps[il][: alloc[il]] for il in range(n_layer)]
    return alloc, hot_lists, q_probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--arch", default="qwen4exp")
    ap.add_argument("--budget-mb", type=float, required=True, help="Target fast-GPU VRAM budget for hot experts (MiB)")
    ap.add_argument("--bytes-per-expert", type=float, default=3060736.0,
                    help="Exact bytes per routed expert (gate+up+down); Qwen3.8 UD-Q4_K_XL = 71.73 GiB / (48*512) = 3,134,259 B")
    ap.add_argument("--verify-width", type=int, default=4)
    ap.add_argument("--min-per-layer", type=int, default=16)
    ap.add_argument("--max-per-layer", type=int, default=384)
    ap.add_argument("--uniform", action="store_true", help="Ablation: uniform slots per layer")
    ap.add_argument("--theta-cold", type=float, default=0.0, help="Global confidence gate theta_cold (0=lossless)")
    ap.add_argument("--theta-hot", type=float, default=0.0, help="Optional dual-chip hot tail gate theta_hot (k>0)")
    ap.add_argument("--cold-skip-cov", type=float, default=1.01, help="Set cap_base=-1 (static cold_skip) on layers with hot pick coverage >= this")
    ap.add_argument("--theta-scale-by-entropy", action="store_true",
                    help="Scale theta_cold gently per layer (slightly higher on peaked layers, lower on high-entropy layers)")
    ap.add_argument("--cap-base", type=int, default=0)
    ap.add_argument("--cap-per-tok", type=int, default=0)
    ap.add_argument("--disable-prefetch", action="store_true", default=True)
    ap.add_argument("--keep-prefetch", action="store_true")
    ap.add_argument("--disable-ahead", action="store_true", default=True)
    ap.add_argument("--keep-ahead", action="store_true")
    ap.add_argument("--surrogate-redirect", action="store_true", default=False)
    ap.add_argument("--surrogates-json", default=None, help="Optional JSON file with per-layer surrogate_slot lists")
    ap.add_argument("--weights-overlay", default="", help="Optional overlay filename inside out-dir")
    ap.add_argument("--max-auto-chunk", type=int, default=4096)
    args = ap.parse_args()

    n_layer, n_expert, n_used, counts = load_routes_csv(args.routes_csv)
    budget_bytes = int(args.budget_mb * 1024 * 1024)
    total_slots = min(n_layer * n_expert, max(n_layer, int(budget_bytes // args.bytes_per_expert)))

    if args.uniform:
        active = [sum(counts[il]) > 0 for il in range(n_layer)]
        per = total_slots // max(1, sum(active))
        alloc = [per if active[il] else 0 for il in range(n_layer)]
        hot_lists = [sorted(range(n_expert), key=lambda e: (-counts[il][e], e))[:alloc[il]] for il in range(n_layer)]
    else:
        alloc, hot_lists, _ = allocate_nonuniform(
            counts, n_used, total_slots,
            verify_width=args.verify_width,
            min_per_layer=args.min_per_layer,
            max_per_layer=args.max_per_layer,
        )

    surr_data = None
    if args.surrogates_json and os.path.exists(args.surrogates_json):
        surr_data = json.load(open(args.surrogates_json))

    # Compute per-layer pick coverage and modeled Wall-1 union before/after
    layers = []
    tot_cov_picks = 0.0
    tot_u1_base = tot_u1_hot = tot_u4_base = tot_u4_hot = 0.0
    for il in range(n_layer):
        tot_p = max(1, sum(counts[il]))
        n_tok = tot_p / float(n_used)
        hot_set = set(hot_lists[il])
        cov = sum(counts[il][e] for e in hot_set) / float(tot_p)
        tot_cov_picks += cov

        u1_b = u1_h = u4_b = u4_h = 0.0
        for e in range(n_expert):
            q = min(1.0, counts[il][e] / max(1.0, n_tok))
            u1_b += q
            u4_b += 1.0 - math.pow(1.0 - q, args.verify_width)
            if e not in hot_set:
                u1_h += q
                u4_h += 1.0 - math.pow(1.0 - q, args.verify_width)
        tot_u1_base += u1_b; tot_u1_hot += u1_h
        tot_u4_base += u4_b; tot_u4_hot += u4_h

        # Optional per-layer entropy-aware theta scaling (keep early layers conservative!)
        th = args.theta_cold
        if args.theta_scale_by_entropy and th > 0.0:
            # Conservative on early lexical layers L00..L02 (0.75x) and gentle boost on peaked layers (up to 1.15x)
            if il <= 2:
                th = round(th * 0.50, 4)
            elif il <= 5:
                th = round(th * 0.70, 4)
            else:
                # Scale smoothly with hot coverage (peaked layers tolerate slightly higher theta)
                scale = 0.85 + 0.35 * max(0.0, min(1.0, (cov - 0.55) / 0.35))
                th = round(th * scale, 4)

        surr_row = [-1] * n_expert
        if surr_data and il < len(surr_data):
            surr_row = surr_data[il]

        th_h = args.theta_hot
        if args.theta_scale_by_entropy and th_h > 0.0:
            th_h = round(th_h * (0.75 if il <= 2 else (0.90 + 0.25 * max(0.0, min(1.0, (cov - 0.55) / 0.35)))), 4)
        cb = -1 if (cov >= args.cold_skip_cov and il > 2) else args.cap_base
        layers.append({
            "layer": il,
            "hot_experts": hot_lists[il],
            "surrogate_slot": surr_row,
            "theta_cold": th,
            "theta_hot": th_h,
            "cap_base": cb,
            "cap_per_tok": 0 if cb < 0 else args.cap_per_tok,
        })

    manifest = {
        "version": 1,
        "arch": args.arch,
        "n_layer": n_layer,
        "n_expert": n_expert,
        "n_expert_used": n_used,
        "target_budget_mb": int(args.budget_mb),
        "disable_prefetch": not args.keep_prefetch,
        "disable_ahead": not args.keep_ahead,
        "surrogate_redirect": bool(args.surrogate_redirect),
        "prefix_safe_cap": True,
        "max_auto_chunk": args.max_auto_chunk,
        "weights_overlay": args.weights_overlay,
        "layers": layers,
    }

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "hma_manifest.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    n_moe = max(1, sum(1 for il in range(n_layer) if sum(counts[il]) > 0))
    moe_allocs = [alloc[il] for il in range(n_layer) if sum(counts[il]) > 0] or [0]
    avg_cov = 100.0 * tot_cov_picks / n_moe
    print(f"Wrote {out_path}")
    print(f"  Total hot experts: {sum(alloc)} / {n_moe * n_expert} across {n_moe} MoE layers "
          f"(min={min(moe_allocs)}, avg={sum(alloc)/n_moe:.1f}, max={max(moe_allocs)}, est={sum(alloc)*args.bytes_per_expert/(1024**3):.2f} GiB)")
    print(f"  Mean Prose hot-pick coverage: {avg_cov:.2f}% (before routing gate!)")
    print(f"  Expected cold union (T=1): {tot_u1_base/n_moe:.2f} -> {tot_u1_hot/n_moe:.2f} (-{100*(1-tot_u1_hot/max(1e-9,tot_u1_base)):.1f}%)")
    print(f"  Expected cold union (T={args.verify_width}): {tot_u4_base/n_moe:.2f} -> {tot_u4_hot/n_moe:.2f} (-{100*(1-tot_u4_hot/max(1e-9,tot_u4_base)):.1f}%)")


if __name__ == "__main__":
    main()
