#!/usr/bin/env python3
"""Model-agnostic Heterogeneous Model Adaptation (HMA) CLI (Task 3).

Takes (model GGUF, target fast-GPU budget MB, Prose calibration text, output dir),
automatically detects the model architecture and exact per-expert byte size from
GGUF metadata, profiles Prose routing behavior, computes the step-time-guided
Wall-1 non-uniform hot allocation + rank-fair routing policy, runs streaming
O(1)-VRAM closed-form weight adaptation, verifies quality with an automatic
post-adaptation Prose KL guardrail (backing off gently if KL exceeds --max-kl),
and writes ready-to-serve files for `luce_server --hma-dir <out-dir>`.

Supported architectures:
  - qwen4exp  (Qwen 3.8 Flash-Next)
  - nemochonk (Mistral 5 Nano 95B-A7B)
"""

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import time


# ggml_type -> (block_size, type_size_bytes)
GGML_TYPE_INFO = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    30: (1, 2),     # BF16
    39: (32, 17),   # MXFP4 (32 elems = 16B nibbles + 1B E8M0 scale = 17B)
}


def inspect_gguf(model_path):
    """Inspect GGUF shard(s) to extract arch, layer/expert counts, and exact mean bytes per routed expert."""
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", model_path)
    if m:
        n_shards = int(m.group(2))
        prefix = model_path[: m.start()]
        shards = [f"{prefix}-{i:05d}-of-{n_shards:05d}.gguf" for i in range(1, n_shards + 1)]
        shards = [p for p in shards if os.path.exists(p)]
    else:
        shards = [model_path]

    meta = {}
    exp_bytes_by_layer = {}
    TS = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    for sp in shards:
        with open(sp, "rb") as f:
            magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
            assert magic == b"GGUF", f"Not a GGUF file: {sp}"

            def rstr():
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n).decode("utf-8", "replace")

            def rval(t):
                if t == 8:
                    return rstr()
                if t == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    for _ in range(cnt):
                        rval(et)
                    return None
                return f.read(TS[t])

            for _ in range(n_kv):
                k = rstr()
                t = struct.unpack("<I", f.read(4))[0]
                v = rval(t)
                if k == "general.architecture" and isinstance(v, str):
                    meta["arch"] = v
                elif isinstance(v, bytes) and len(v) == 4:
                    if k.endswith(".block_count") or k.endswith(".num_hidden_layers"):
                        meta["n_layer"] = struct.unpack("<I", v)[0]
                    elif k.endswith(".expert_count") or k.endswith(".n_routed_experts"):
                        meta["n_expert"] = struct.unpack("<I", v)[0]
                    elif k.endswith(".expert_used_count") or k.endswith(".num_experts_per_tok"):
                        meta["n_expert_used"] = struct.unpack("<I", v)[0]
                    elif k.endswith(".embedding_length"):
                        meta["n_embd"] = struct.unpack("<I", v)[0]

            for _ in range(n_tensors):
                name = rstr()
                nd = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
                tt, _off = struct.unpack("<IQ", f.read(12))
                tm = re.match(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$", name)
                if tm and nd >= 3:
                    il = int(tm.group(1))
                    bs, ts = GGML_TYPE_INFO.get(tt, (32, 18))
                    n_elems_one = dims[0] * dims[1]
                    b_one = (n_elems_one // bs) * ts
                    exp_bytes_by_layer[il] = exp_bytes_by_layer.get(il, 0) + b_one

    n_moe = len(exp_bytes_by_layer)
    mean_b_per_exp = (sum(exp_bytes_by_layer.values()) / max(1, n_moe)) if n_moe > 0 else 3134259.0
    meta["n_moe_layers"] = n_moe
    meta["bytes_per_expert"] = mean_b_per_exp
    meta["total_routed_gib"] = (sum(exp_bytes_by_layer.values()) * meta.get("n_expert", 512)) / (1024 ** 3)
    return meta


def run_cmd(cmd, env=None, capture=False):
    print("[hma_adapt] $", " ".join(cmd), flush=True)
    e = os.environ.copy()
    e["LUCE_HIP_NO_AUTO_UMA"] = "1"
    if env:
        e.update(env)
    if capture:
        p = subprocess.run(cmd, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(p.stdout, flush=True)
        if p.returncode != 0:
            raise RuntimeError(f"Command failed (rc={p.returncode}): {' '.join(cmd)}")
        return p.stdout
    subprocess.run(cmd, env=e, check=True)
    return ""


def parse_ppl_kl(output_text):
    m = re.search(r"Prose PPL=([0-9.]+).*?top1=([0-9.]+)%.*?kl=([0-9.]+)", output_text)
    if not m:
        return None
    return {"ppl": float(m.group(1)), "top1_pct": float(m.group(2)), "kl": float(m.group(3))}


def select_routing_policy(fast_budget_mb, total_routed_gib, n_used, attempt=0):
    """Step-time-guided routing policy scaled cleanly to fast-GPU budget and guardrail backoff."""
    hot_frac = min(1.0, (fast_budget_mb / 1024.0) / max(0.1, total_routed_gib))
    # Never prune hot experts (theta_hot=0) - proven critical for OOD Coding/Math!
    if hot_frac >= 0.20:
        theta_cold = 0.085
        cap_base = 1
        cap_per_tok = 1
    elif hot_frac >= 0.12:
        theta_cold = 0.080
        cap_base = 2
        cap_per_tok = 1
    else:
        theta_cold = 0.075
        cap_base = 2
        cap_per_tok = 1

    if attempt > 0:
        theta_cold = round(theta_cold * (0.80 ** attempt), 4)
        cap_base += attempt
    return theta_cold, 0.0, cap_base, cap_per_tok


def main():
    ap = argparse.ArgumentParser(description="Model-agnostic HMA adaptation CLI (Task 3)")
    ap.add_argument("--model", required=True, help="Path to GGUF model (shard 1 for multi-shard)")
    ap.add_argument("--fast-budget-mb", type=float, required=True,
                    help="Target fast-GPU VRAM budget for hot experts in MiB (e.g., 16800, 10240, 8192)")
    ap.add_argument("--calib-text", required=True, help="Prose-only calibration text file")
    ap.add_argument("--out-dir", required=True, help="Output HMA directory for `luce_server --hma-dir`")
    ap.add_argument("--build-dir", default="server/build", help="Path to lucebox build directory")
    ap.add_argument("--routes-csv", default="", help="Optional pre-computed Prose routes CSV to reuse")
    ap.add_argument("--eval-text", default="", help="Optional held-out Prose text for post-adaptation KL guardrail")
    ap.add_argument("--ref-bin", default="", help="Optional pre-computed main reference logits bin for KL guardrail")
    ap.add_argument("--profile-tokens", type=int, default=16384)
    ap.add_argument("--adapt-tokens", type=int, default=16384)
    ap.add_argument("--eval-tokens", type=int, default=512)
    ap.add_argument("--verify-width", type=int, default=4)
    ap.add_argument("--min-alpha", type=float, default=0.03)
    ap.add_argument("--max-kl", type=float, default=0.22,
                    help="Post-adaptation Prose KL guardrail (auto-backs off theta_cold if exceeded)")
    ap.add_argument("--skip-guardrail", action="store_true")
    ap.add_argument("--ds4-placement", default="server/share/deepseek41/placement_luceds41_128g.json")
    ap.add_argument("--ds4-router-bias", default="server/share/deepseek41/router_bias_luceds41_128g_40x384_f32.bin")
    ap.add_argument("--ds4-protected-experts", default="server/share/deepseek41/massive_experts_luceds41_128g.json")
    ap.add_argument("--target-gpu", type=int, default=0)
    ap.add_argument("--expert-gpu", type=int, default=1)
    args = ap.parse_args()

    t0 = time.perf_counter()
    os.makedirs(args.out_dir, exist_ok=True)

    meta = inspect_gguf(args.model)
    arch = meta.get("arch", "")
    print(f"[hma_adapt] Detected GGUF: arch={arch} layers={meta.get('n_layer')} "
          f"moe_layers={meta.get('n_moe_layers')} experts={meta.get('n_expert')} "
          f"used={meta.get('n_expert_used')} bytes/expert={meta['bytes_per_expert']:,.0f} "
          f"total_routed={meta['total_routed_gib']:.2f} GiB", flush=True)

    if arch not in ("qwen4exp", "nemochonk", "deepseek41"):
        raise ValueError(f"Unsupported architecture '{arch}' (supported: qwen4exp, nemochonk, deepseek41)")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    build_manifest_py = os.path.join(script_dir, "build_manifest.py")
    qwen_eval_bin = os.path.join(args.build_dir, "hma_qwen4exp_eval")
    qwen_adapt_bin = os.path.join(args.build_dir, "hma_qwen4exp_adapt")
    nemo_tool_bin = os.path.join(args.build_dir, "hma_nemochonk_tool")
    ds4_tool_bin = os.path.join(args.build_dir, "hma_deepseek4_tool")

    routes_csv = args.routes_csv
    if arch == "deepseek41":
        # DeepSeek V4.1 Flash uses LuceQuant LUT-VQ hot/cold placement + HMA rank-fair cap + Q8_0 shared-expert ridge.
        ds4_env = os.environ.copy()
        ds4_env["LUCE_EXPERT_BUDGET_MB"] = str(int(args.fast_budget_mb))
        ds4_common = [
            ds4_tool_bin, args.model,
            "--target-gpu", str(args.target_gpu), "--expert-gpu", str(args.expert_gpu),
        ]
        if os.path.isfile(args.ds4_placement):
            ds4_common += ["--placement", args.ds4_placement]
        if os.path.isfile(args.ds4_router_bias):
            ds4_common += ["--router-bias", args.ds4_router_bias]
        if os.path.isfile(args.ds4_protected_experts):
            ds4_common += ["--protected-experts", args.ds4_protected_experts]

        ref_bin = args.ref_bin
        eval_text = args.eval_text or args.calib_text
        if not args.skip_guardrail and eval_text and (not ref_bin or not os.path.isfile(ref_bin)):
            ref_bin = os.path.join(args.out_dir, "main_ref.bin")
            run_cmd(ds4_common + [
                "--eval-ppl", eval_text, "--tokens", str(args.eval_tokens), "--batch", "4",
                "--save-ref", ref_bin,
            ], env=ds4_env)

        guardrail_history = []
        final_eval = None
        n_layer = int(meta.get("n_layer", 40))
        n_expert = int(meta.get("n_expert", 384))
        n_used = int(meta.get("n_expert_used", 6))
        for attempt in range(3):
            th_c = max(0.05, round(0.11 - 0.02 * attempt, 3))
            cb = 2 + attempt
            layers_cfg = []
            for il in range(n_layer):
                layers_cfg.append({
                    "layer": il, "hot_experts": [],
                    "theta_cold": round(th_c * 0.55, 3) if il < 4 else th_c,
                    "theta_hot": 0.0, "cap_base": (cb + 1) if il < 4 else cb, "cap_per_tok": 1,
                })
            mf = {
                "version": 1, "arch": "deepseek41", "n_layer": n_layer,
                "n_expert": n_expert, "n_expert_used": n_used,
                "target_budget_mb": int(args.fast_budget_mb),
                "disable_prefetch": False, "disable_ahead": False,
                "surrogate_redirect": False, "prefix_safe_cap": True, "renorm_beta": 0.0,
                "weights_overlay": "", "layers": layers_cfg,
            }
            with open(os.path.join(args.out_dir, "hma_manifest.json"), "w", encoding="utf-8") as f:
                json.dump(mf, f, indent=2)

            adapt_cmd = ds4_common + [
                "--adapt-dir", args.out_dir, "--calib-text", args.calib_text,
                "--tokens", str(min(args.adapt_tokens, 4096)), "--verify-width", "4",
                "--min-alpha", "0.03", "--update-manifest",
            ]
            if not args.skip_guardrail and eval_text:
                adapt_cmd += ["--eval-ppl", eval_text, "--eval-tokens", str(args.eval_tokens), "--batch", "4", "--cmp-ref", ref_bin]
            out_txt = run_cmd(adapt_cmd, env=ds4_env, capture=not args.skip_guardrail)
            if args.skip_guardrail or not eval_text:
                break
            ev = parse_ppl_kl(out_txt)
            guardrail_history.append({"attempt": attempt, "theta_cold": th_c, "cap_base": cb, "cap_per_tok": 1, "eval": ev})
            final_eval = ev
            if ev and ev["kl"] <= args.max_kl:
                print(f"[hma_adapt] Guardrail PASSED: Prose PPL={ev['ppl']:.4f} top1={ev['top1_pct']:.2f}% KL={ev['kl']:.4f} <= {args.max_kl}", flush=True)
                break
            print(f"[hma_adapt] Guardrail backoff triggered (KL={ev['kl'] if ev else 'N/A'} > {args.max_kl}), relaxing policy...", flush=True)

        total_s = time.perf_counter() - t0
        summary = {"model": args.model, "arch": arch, "meta": meta, "fast_budget_mb": args.fast_budget_mb,
                   "out_dir": args.out_dir, "total_wall_s": round(total_s, 1),
                   "guardrail_history": guardrail_history, "final_eval": final_eval}
        with open(os.path.join(args.out_dir, "hma_adapt_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"[hma_adapt] COMPLETE in {total_s:.1f}s -> ready for `luce_server --profile luceds41-128g --hma-dir {args.out_dir}`", flush=True)
        return

    if not routes_csv:
        routes_csv = os.path.join(args.out_dir, "routes_prose.csv")
        stats_json = os.path.join(args.out_dir, "prose_stats.json")
        if arch == "qwen4exp":
            run_cmd([
                qwen_eval_bin, args.model,
                "--profile-prose", args.calib_text,
                "--tokens", str(args.profile_tokens), "--chunk", "512",
                "--target-gpu", str(args.target_gpu), "--expert-gpu", str(args.expert_gpu),
                "--out-csv", routes_csv, "--out-stats", stats_json,
            ])
        else:
            run_cmd([
                nemo_tool_bin, args.model,
                "--profile-prose", args.calib_text,
                "--tokens", str(args.profile_tokens), "--chunk", "64",
                "--target-gpu", str(args.target_gpu), "--expert-gpu", str(args.expert_gpu),
                "--out-csv", routes_csv, "--out-stats", stats_json,
            ])

    eval_text = args.eval_text
    ref_bin = args.ref_bin
    if not args.skip_guardrail and eval_text:
        if not ref_bin or not os.path.exists(ref_bin):
            ref_bin = os.path.join(args.out_dir, "main_ref.bin")
            if arch == "qwen4exp":
                run_cmd([
                    qwen_eval_bin, args.model,
                    "--eval-ppl", eval_text, "--tokens", str(args.eval_tokens), "--batch", "4",
                    "--target-gpu", str(args.target_gpu), "--expert-gpu", str(args.expert_gpu),
                    "--save-ref", ref_bin,
                ])
            else:
                run_cmd([
                    nemo_tool_bin, args.model,
                    "--eval-ppl", eval_text, "--tokens", str(args.eval_tokens), "--batch", "1",
                    "--target-gpu", str(args.target_gpu), "--expert-gpu", str(args.expert_gpu),
                    "--save-ref", ref_bin,
                ])

    guardrail_history = []
    final_eval = None
    for attempt in range(3):
        theta_cold, theta_hot, cap_base, cap_per_tok = select_routing_policy(
            args.fast_budget_mb, meta["total_routed_gib"], meta.get("n_expert_used", 10), attempt=attempt
        )
        print(f"[hma_adapt] Attempt {attempt}: budget={args.fast_budget_mb:.0f} MiB -> "
              f"theta_cold={theta_cold} theta_hot={theta_hot} cap={cap_base}+{cap_per_tok}*T", flush=True)

        run_cmd([
            sys.executable, build_manifest_py,
            "--routes-csv", routes_csv,
            "--out-dir", args.out_dir,
            "--arch", arch,
            "--budget-mb", str(args.fast_budget_mb),
            "--bytes-per-expert", str(meta["bytes_per_expert"]),
            "--verify-width", str(args.verify_width),
            "--theta-cold", str(theta_cold),
            "--theta-hot", str(theta_hot),
            "--cap-base", str(cap_base),
            "--cap-per-tok", str(cap_per_tok),
            "--theta-scale-by-entropy",
        ])

        if arch == "qwen4exp":
            run_cmd([
                qwen_adapt_bin, args.model,
                "--hma-dir", args.out_dir,
                "--calib-text", args.calib_text,
                "--tokens", str(args.adapt_tokens), "--chunk", "64",
                "--verify-width", str(args.verify_width),
                "--min-alpha", str(args.min_alpha),
                "--target-gpu", str(args.target_gpu), "--expert-gpu", str(args.expert_gpu),
                "--update-manifest",
            ])
        else:
            run_cmd([
                nemo_tool_bin, args.model,
                "--adapt-dir", args.out_dir,
                "--calib-text", args.calib_text,
                "--tokens", str(args.adapt_tokens), "--chunk", "64",
                "--verify-width", str(args.verify_width),
                "--min-alpha", str(args.min_alpha),
                "--target-gpu", str(args.target_gpu), "--expert-gpu", str(args.expert_gpu),
                "--update-manifest",
            ])

        if args.skip_guardrail or not eval_text:
            break

        if arch == "qwen4exp":
            out_txt = run_cmd([
                qwen_eval_bin, args.model,
                "--eval-ppl", eval_text, "--tokens", str(args.eval_tokens), "--batch", "4",
                "--hma-dir", args.out_dir, "--cmp-ref", ref_bin,
                "--target-gpu", str(args.target_gpu), "--expert-gpu", str(args.expert_gpu),
            ], capture=True)
        else:
            out_txt = run_cmd([
                nemo_tool_bin, args.model,
                "--eval-ppl", eval_text, "--tokens", str(args.eval_tokens), "--batch", "1",
                "--hma-dir", args.out_dir, "--cmp-ref", ref_bin,
                "--target-gpu", str(args.target_gpu), "--expert-gpu", str(args.expert_gpu),
            ], capture=True)

        ev = parse_ppl_kl(out_txt)
        guardrail_history.append({
            "attempt": attempt, "theta_cold": theta_cold, "cap_base": cap_base,
            "cap_per_tok": cap_per_tok, "eval": ev,
        })
        final_eval = ev
        if ev and ev["kl"] <= args.max_kl:
            print(f"[hma_adapt] Guardrail PASSED: Prose PPL={ev['ppl']:.4f} top1={ev['top1_pct']:.2f}% KL={ev['kl']:.4f} <= {args.max_kl}", flush=True)
            break
        print(f"[hma_adapt] Guardrail backoff triggered (KL={ev['kl'] if ev else 'N/A'} > {args.max_kl}), relaxing policy...", flush=True)

    total_s = time.perf_counter() - t0
    summary = {
        "model": args.model,
        "arch": arch,
        "meta": meta,
        "fast_budget_mb": args.fast_budget_mb,
        "out_dir": args.out_dir,
        "total_wall_s": round(total_s, 1),
        "guardrail_history": guardrail_history,
        "final_eval": final_eval,
    }
    with open(os.path.join(args.out_dir, "hma_adapt_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[hma_adapt] COMPLETE in {total_s:.1f}s -> ready for `luce_server --hma-dir {args.out_dir}`", flush=True)


if __name__ == "__main__":
    main()
