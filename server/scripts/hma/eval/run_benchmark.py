#!/usr/bin/env python3
"""End-to-end Lucebox benchmark runner:
  1. Launches `luce_server` with specified args & env (optionally with LUCE_SPLIT_TIMELINE).
  2. Waits for health check, records model load time and baseline/peak VRAM (hip:0 & hip:1).
  3. Runs `eval_suite.py` (speed/TTFT + optional HumanEval / GSM8K / MATH-500).
  4. Parses `luce_server` logs for MTP acceptance rate & verify step statistics.
  5. Parses `LUCE_SPLIT_TIMELINE` JSONL (if enabled) for per-layer R9700, Strix Halo,
     transfers, and idle gap breakdown.
  6. Cleanly terminates `luce_server` and writes a unified JSON report.
"""

import argparse
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.request


def query_rocm_vram_gib():
    """Return dict {'gpu0_gib': ..., 'gpu1_gib': ...} via rocm-smi --showmeminfo vram --json."""
    try:
        out = subprocess.check_output(
            ["rocm-smi", "--showmeminfo", "vram", "--json"],
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).decode("utf-8", errors="replace")
        data = json.loads(out)
        res = {}
        for k, v in data.items():
            m = re.search(r"card(\d+)", k)
            if not m:
                continue
            idx = int(m.group(1))
            used = int(v.get("VRAM Total Used Memory (B)", 0))
            tot = int(v.get("VRAM Total Memory (B)", 0))
            res[f"gpu{idx}_used_gib"] = round(used / (1024 ** 3), 2)
            res[f"gpu{idx}_total_gib"] = round(tot / (1024 ** 3), 2)
        return res
    except Exception:
        return {}


def parse_timeline_jsonl(path):
    """Aggregate LUCE_SPLIT_TIMELINE JSONL into steady-state decode/verify metrics + per-layer summary."""
    if not path or not os.path.exists(path):
        return None
    steps = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError:
                continue
            # Filter to decode / verify steps (small n_nodes or short GPU span < 200ms)
            if obj.get("span_ms", 9999) < 200.0 and obj.get("span_ms", 0) > 1.0:
                steps.append(obj)
    if not steps:
        return {"n_steps": 0}

    # Skip first 3 warmup steps if enough steps exist
    steady = steps[3:] if len(steps) > 8 else steps
    # Take last 20 steady-state steps for clean median
    tail = steady[-20:]

    def med(key, default=0.0):
        vals = [float(s.get(key, default)) for s in tail if key in s]
        return round(statistics.median(vals), 3) if vals else default

    # Group by backend stats if present in format {"backends": [...], "transfers_ms": ..., "layers": ...}
    out = {
        "n_steps_total": len(steps),
        "n_steps_sampled": len(tail),
        "span_ms_med": med("span_ms"),
        "transfers_ms_med": med("transfers_ms"),
        "transfer_mib_med": round(med("transfer_bytes") / (1024 * 1024), 3) if any("transfer_bytes" in s for s in tail) else 0.0,
    }
    # Extract per-backend active/idle if present
    for b_idx in (0, 1):
        act_vals, idle_vals, mmid_vals = [], [], []
        for s in tail:
            bks = s.get("backends") or []
            if len(bks) > b_idx:
                b = bks[b_idx]
                act_vals.append(float(b.get("active_ms", 0.0)))
                idle_vals.append(float(b.get("idle_ms", 0.0)))
                mmid_vals.append(float(b.get("mmid_ms", 0.0)))
        if act_vals:
            out[f"gpu{b_idx}_active_ms_med"] = round(statistics.median(act_vals), 3)
            out[f"gpu{b_idx}_idle_ms_med"] = round(statistics.median(idle_vals), 3)
            out[f"gpu{b_idx}_mmid_ms_med"] = round(statistics.median(mmid_vals), 3)
            if out["span_ms_med"] > 0:
                out[f"gpu{b_idx}_active_pct"] = round(100.0 * out[f"gpu{b_idx}_active_ms_med"] / out["span_ms_med"], 1)
                out[f"gpu{b_idx}_idle_pct"] = round(100.0 * out[f"gpu{b_idx}_idle_ms_med"] / out["span_ms_med"], 1)

    # Also save last steady step raw record for per-layer inspection if present
    out["sample_step"] = tail[-1]
    return out


def parse_mtp_stats_from_log(log_path):
    """Extract MTP acceptance rate, drafted/accepted tokens, and verify latencies from server log."""
    if not log_path or not os.path.exists(log_path):
        return {}
    text = open(log_path, encoding="utf-8", errors="replace").read()
    # Look for Qwen4Exp MTP summary lines e.g.:
    #   mtp: drafted=... accepted=... (67.3%) ...
    #   or accept=...
    acc_rates = [float(x) for x in re.findall(r"accept(?:ance|ed)?[=:\s]+(\d+(?:\.\d+)?)%", text, flags=re.I)]
    drafted_tot, accepted_tot = 0, 0
    for d, a in re.findall(r"drafted[=:\s]+(\d+).*?accepted[=:\s]+(\d+)", text, flags=re.I):
        drafted_tot += int(d)
        accepted_tot += int(a)
    # Also parse `[qwen4exp]` timing/step summary lines if present
    qwen_lines = [ln.strip() for ln in text.splitlines() if "mtp" in ln.lower() or "hot expert" in ln.lower() or "hma" in ln.lower()]
    res = {
        "accept_pct_matches": acc_rates[-10:],
        "drafted_total": drafted_tot,
        "accepted_total": accepted_tot,
        "log_highlights": qwen_lines[-20:],
    }
    if drafted_tot > 0:
        res["overall_accept_pct"] = round(100.0 * accepted_tot / drafted_tot, 2)
    return res


def wait_for_server(url, proc, timeout_s=240):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if proc.poll() is not None:
            return False, time.perf_counter() - t0
        try:
            with urllib.request.urlopen(f"{url}/v1/models", timeout=2) as r:
                if r.status == 200:
                    return True, time.perf_counter() - t0
        except Exception:
            pass
        time.sleep(0.5)
    return False, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-bin", default="./server/build/luce_server")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--name", required=True, help="Run identifier")
    ap.add_argument("--out", required=True, help="Output unified JSON report path")
    ap.add_argument("--log", default=None, help="Server stderr/stdout log path")
    ap.add_argument("--timeline", default=None, help="Optional LUCE_SPLIT_TIMELINE JSONL output path")
    ap.add_argument("--env", action="append", default=[], help="Extra KEY=VAL env vars for server")
    ap.add_argument("--humaneval", type=int, default=0)
    ap.add_argument("--gsm8k", type=int, default=0)
    ap.add_argument("--math500", type=int, default=0)
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--gen-tokens", type=int, default=256)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("server_args", nargs=argparse.REMAINDER, help="Args passed after `--` to luce_server")
    args = ap.parse_args()

    srv_args = list(args.server_args)
    if srv_args and srv_args[0] == "--":
        srv_args = srv_args[1:]

    log_path = args.log or (args.out + ".server.log")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)

    env = os.environ.copy()
    env.setdefault("LUCE_HIP_NO_AUTO_UMA", "1")
    for kv in args.env:
        k, v = kv.split("=", 1)
        env[k] = v
    if args.timeline:
        if os.path.exists(args.timeline):
            os.remove(args.timeline)
        env["LUCE_SPLIT_TIMELINE"] = args.timeline

    cmd = [args.server_bin] + srv_args + ["--host", "127.0.0.1", "--port", str(args.port)]
    print(f"[{args.name}] Launching: {' '.join(cmd)}", flush=True)
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    url = f"http://127.0.0.1:{args.port}"

    eval_json_path = args.out + ".eval_raw.json"
    report = {"name": args.name, "cmd": cmd, "env_extra": args.env}

    try:
        ok, load_s = wait_for_server(url, proc)
        report["load_time_s"] = round(load_s, 2)
        if not ok:
            log_f.flush()
            tail = open(log_path, encoding="utf-8", errors="replace").read()[-2000:]
            raise RuntimeError(f"Server failed to start in {load_s:.1f}s:\n{tail}")
        print(f"[{args.name}] Server ready in {load_s:.1f}s", flush=True)
        vram_loaded = query_rocm_vram_gib()
        report["vram_after_load"] = vram_loaded

        eval_script = os.path.join(os.path.dirname(__file__), "eval_suite.py")
        ecmd = [
            sys.executable, eval_script,
            "--url", url,
            "--humaneval", str(args.humaneval),
            "--gsm8k", str(args.gsm8k),
            "--math500", str(args.math500),
            "--gen-tokens", str(args.gen_tokens),
            "--out", eval_json_path,
        ]
        if args.speed:
            ecmd.append("--speed")
        if args.verbose:
            ecmd.append("--verbose")
        subprocess.check_call(ecmd)

        vram_after = query_rocm_vram_gib()
        report["vram_after_eval"] = vram_after
        with open(eval_json_path, encoding="utf-8") as ef:
            report["eval"] = json.load(ef)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        log_f.close()
        if os.path.exists(eval_json_path):
            os.remove(eval_json_path)

    report["mtp_log"] = parse_mtp_stats_from_log(log_path)
    if args.timeline:
        report["timeline"] = parse_timeline_jsonl(args.timeline)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[{args.name}] Unified report saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
