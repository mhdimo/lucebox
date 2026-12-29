#!/usr/bin/env python3
"""Deterministic Coding (HumanEval), Math (GSM8K + MATH-500), and Speed/TTFT eval suite
for Lucebox heterogeneous MoE benchmarking.

Talks to a live `luce_server` OpenAI-compatible HTTP endpoint (/v1/chat/completions) with
greedy decoding (temperature=0, enable_thinking=false by default) for reproducible accuracy
and latency comparisons between `main` and adapted models.
"""

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request


def post_chat_stream(base_url, messages, max_tokens=512, temperature=0.0, enable_thinking=False, timeout=300):
    """Stream /v1/chat/completions via SSE so we measure exact TTFT and inter-token decode tok/s."""
    payload = {
        "model": "default",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_start = time.perf_counter()
    t_first = None
    chunks = []
    usage = None
    timings = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            if "timings" in obj and obj["timings"]:
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or ""
                if not txt:
                    txt = delta.get("reasoning_content") or ""
                if txt:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(txt)

    t_end = time.perf_counter()
    text = "".join(chunks)
    ttft_ms = ((t_first or t_end) - t_start) * 1000.0
    total_ms = (t_end - t_start) * 1000.0
    gen_ms = max(1e-3, (t_end - (t_first or t_start)) * 1000.0)
    comp_tokens = (usage or {}).get("completion_tokens", max(1, len(chunks)))
    prompt_tokens = (usage or {}).get("prompt_tokens", 0)
    # Decode speed over generated tokens after first token (standard TTFT-excluded decode tok/s)
    decode_tps = (max(0, comp_tokens - 1) / (gen_ms / 1000.0)) if comp_tokens > 1 else (comp_tokens / (total_ms / 1000.0))
    if timings and timings.get("predicted_per_second"):
        decode_tps = float(timings["predicted_per_second"])
    return {
        "text": text,
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "decode_tps": decode_tps,
        "timings": timings,
    }


def extract_python_code(reply, entry_point, prompt):
    """Extract clean Python code implementing `entry_point` from model reply."""
    # Prefer fenced python block if present
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", reply, flags=re.DOTALL | re.IGNORECASE)
    cand = blocks[0] if blocks else reply
    cand = cand.strip("\r\n")

    # If the model wrote the full function signature `def <entry_point>`, use it directly
    # (prepending imports from prompt if missing); otherwise append as indented body to prompt.
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", cand, flags=re.MULTILINE):
        # Include any imports/helpers from the original prompt above `def <entry_point>`
        m = re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", prompt, flags=re.MULTILINE)
        prefix = prompt[:m.start()] if m else ""
        return prefix + "\n" + cand + "\n"

    # Otherwise, treat cand as body completion for `prompt`
    lines = cand.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        lines = ["    " + ln if ln.strip() else "" for ln in lines]
    return prompt + "\n".join(lines) + "\n"


def run_humaneval_test(code, test_src, entry_point, timeout_s=5.0):
    script = f"{code}\n\n{test_src}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
        )
        return proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")[:300]
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def eval_humaneval(base_url, dataset_path, limit=64, max_tokens=512, verbose=False):
    rows = [json.loads(ln) for ln in open(dataset_path, encoding="utf-8") if ln.strip()]
    if limit and limit < len(rows):
        # Deterministic evenly-spaced stratified subset
        idxs = [int(round(i * (len(rows) - 1) / (limit - 1))) for i in range(limit)]
        rows = [rows[i] for i in idxs]

    passed = 0
    tps_list = []
    ttft_list = []
    details = []
    t0 = time.perf_counter()
    for i, item in enumerate(rows):
        prompt = item["prompt"]
        entry = item["entry_point"]
        msgs = [
            {
                "role": "system",
                "content": (
                    "You are an expert Python programmer. Complete the given Python function. "
                    "Return ONLY the complete Python function inside a ```python``` code block, "
                    "with no explanation or extra text."
                ),
            },
            {"role": "user", "content": f"Complete the following Python function:\n\n```python\n{prompt}```"},
        ]
        res = post_chat_stream(base_url, msgs, max_tokens=max_tokens, temperature=0.0, enable_thinking=False)
        code = extract_python_code(res["text"], entry, prompt)
        ok, err = run_humaneval_test(code, item["test"], entry)
        passed += int(ok)
        tps_list.append(res["decode_tps"])
        ttft_list.append(res["ttft_ms"])
        details.append({
            "task_id": item["task_id"],
            "passed": ok,
            "tokens": res["completion_tokens"],
            "decode_tps": round(res["decode_tps"], 2),
            "err": "" if ok else err,
        })
        if verbose and ((i + 1) % 10 == 0 or i + 1 == len(rows)):
            print(f"  [HumanEval] {i+1}/{len(rows)}: pass@1={100.0*passed/(i+1):.1f}% ({passed}/{i+1}), med_tps={statistics.median(tps_list):.1f}", flush=True)

    return {
        "benchmark": "HumanEval",
        "total": len(rows),
        "passed": passed,
        "pass_at_1_pct": round(100.0 * passed / max(1, len(rows)), 2),
        "median_decode_tps": round(statistics.median(tps_list), 2) if tps_list else 0.0,
        "median_ttft_ms": round(statistics.median(ttft_list), 1) if ttft_list else 0.0,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "details": details,
    }


def normalize_number(s):
    if s is None:
        return None
    s = s.strip().replace(",", "").replace("$", "").replace("%", "").rstrip(".")
    # Remove trailing .0 or .00
    try:
        val = float(s)
        if abs(val - round(val)) < 1e-6:
            return str(int(round(val)))
        return f"{val:.6g}"
    except ValueError:
        return s.strip()


def extract_boxed(text):
    idx = text.rfind("\\boxed{")
    if idx != -1:
        depth = 0
        start = idx + 7
        for j in range(start, len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                if depth == 0:
                    return text[start:j].strip()
                depth -= 1
    m = re.findall(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m[-1].strip()
    m = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return m[-1].strip() if m else None


def eval_gsm8k(base_url, dataset_path, limit=64, max_tokens=512, verbose=False):
    rows = [json.loads(ln) for ln in open(dataset_path, encoding="utf-8") if ln.strip()]
    if limit and limit < len(rows):
        idxs = [int(round(i * (len(rows) - 1) / (limit - 1))) for i in range(limit)]
        rows = [rows[i] for i in idxs]

    correct = 0
    tps_list = []
    ttft_list = []
    details = []
    t0 = time.perf_counter()
    for i, item in enumerate(rows):
        gt_raw = item["answer"].split("####")[-1].strip()
        gt = normalize_number(gt_raw)
        msgs = [
            {
                "role": "system",
                "content": (
                    "You are a careful math solver. Solve the problem concisely step by step, "
                    "and put your final numeric answer inside \\boxed{...}."
                ),
            },
            {"role": "user", "content": item["question"]},
        ]
        res = post_chat_stream(base_url, msgs, max_tokens=max_tokens, temperature=0.0, enable_thinking=False)
        pred_raw = extract_boxed(res["text"])
        pred = normalize_number(pred_raw)
        ok = (pred is not None and gt is not None and pred == gt)
        correct += int(ok)
        tps_list.append(res["decode_tps"])
        ttft_list.append(res["ttft_ms"])
        details.append({
            "idx": i,
            "gt": gt,
            "pred": pred,
            "correct": ok,
            "tokens": res["completion_tokens"],
            "decode_tps": round(res["decode_tps"], 2),
        })
        if verbose and ((i + 1) % 10 == 0 or i + 1 == len(rows)):
            print(f"  [GSM8K]     {i+1}/{len(rows)}: acc={100.0*correct/(i+1):.1f}% ({correct}/{i+1}), med_tps={statistics.median(tps_list):.1f}", flush=True)

    return {
        "benchmark": "GSM8K",
        "total": len(rows),
        "correct": correct,
        "accuracy_pct": round(100.0 * correct / max(1, len(rows)), 2),
        "median_decode_tps": round(statistics.median(tps_list), 2) if tps_list else 0.0,
        "median_ttft_ms": round(statistics.median(ttft_list), 1) if ttft_list else 0.0,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "details": details,
    }


def normalize_math_expr(s):
    if s is None:
        return None
    s = s.strip()
    s = s.replace("\\left", "").replace("\\right", "").replace("\\,", "").replace(" ", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.strip("$")
    # Try numeric equality if both look like numbers/simple fractions
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    if m and int(m.group(2)) != 0:
        return f"{int(m.group(1))/int(m.group(2)):.6g}"
    m = re.fullmatch(r"(-?)\\frac\{(\d+)\}\{(\d+)\}", s)
    if m and int(m.group(3)) != 0:
        sign = -1 if m.group(1) == "-" else 1
        return f"{sign * int(m.group(2))/int(m.group(3)):.6g}"
    try:
        val = float(s)
        if abs(val - round(val)) < 1e-6:
            return str(int(round(val)))
        return f"{val:.6g}"
    except ValueError:
        return s


def eval_math500(base_url, dataset_path, limit=32, max_tokens=768, verbose=False):
    rows = [json.loads(ln) for ln in open(dataset_path, encoding="utf-8") if ln.strip()]
    if limit and limit < len(rows):
        idxs = [int(round(i * (len(rows) - 1) / (limit - 1))) for i in range(limit)]
        rows = [rows[i] for i in idxs]

    correct = 0
    tps_list = []
    ttft_list = []
    details = []
    t0 = time.perf_counter()
    for i, item in enumerate(rows):
        gt = normalize_math_expr(item["answer"])
        msgs = [
            {
                "role": "system",
                "content": (
                    "You are an expert mathematician. Solve the problem concisely step by step, "
                    "and put only your final simplified answer inside \\boxed{...}."
                ),
            },
            {"role": "user", "content": item["problem"]},
        ]
        res = post_chat_stream(base_url, msgs, max_tokens=max_tokens, temperature=0.0, enable_thinking=False)
        pred = normalize_math_expr(extract_boxed(res["text"]))
        ok = (pred is not None and gt is not None and pred == gt)
        correct += int(ok)
        tps_list.append(res["decode_tps"])
        ttft_list.append(res["ttft_ms"])
        details.append({
            "unique_id": item.get("unique_id", str(i)),
            "level": item.get("level"),
            "gt": gt,
            "pred": pred,
            "correct": ok,
            "tokens": res["completion_tokens"],
            "decode_tps": round(res["decode_tps"], 2),
        })
        if verbose and ((i + 1) % 8 == 0 or i + 1 == len(rows)):
            print(f"  [MATH-500]  {i+1}/{len(rows)}: acc={100.0*correct/(i+1):.1f}% ({correct}/{i+1}), med_tps={statistics.median(tps_list):.1f}", flush=True)

    return {
        "benchmark": "MATH-500",
        "total": len(rows),
        "correct": correct,
        "accuracy_pct": round(100.0 * correct / max(1, len(rows)), 2),
        "median_decode_tps": round(statistics.median(tps_list), 2) if tps_list else 0.0,
        "median_ttft_ms": round(statistics.median(ttft_list), 1) if ttft_list else 0.0,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "details": details,
    }


def eval_speed_and_ttft(base_url, prose_eval_path, gen_tokens=256, verbose=False):
    """Measure short-prompt (prose/coding/math) and long-prompt (4K & 16K context) TTFT and decode tok/s."""
    with open(prose_eval_path, encoding="utf-8") as f:
        prose_blob = f.read()

    # Build deterministic ~4K-token (~18K chars) and ~16K-token (~72K chars) prompts from held-out WikiText-2 test
    # Use unique non-repeating prefixes to bypass server prefix caching cleanly!
    p4k = prose_blob[:18000]
    p16k = prose_blob[20000:92000]

    cases = [
        ("short_prose", "Explain in detail how medieval European guilds regulated craftsmanship, apprenticeships, and urban trade networks across the 13th and 14th centuries."),
        ("short_code", "Write a clean, well-documented Python implementation of a Red-Black Tree supporting insert, search, in-order traversal, and tree-height verification."),
        ("short_math", "Derive the closed-form solution for the linear recurrence a_n = 5 a_{n-1} - 6 a_{n-2} + 2^n with a_0 = 1, a_1 = 4, and verify your formula for n = 2, 3, 4."),
        ("ctx4k_prose", f"[RUN_4K_EVAL] Read the following reference encyclopedia excerpts carefully and write a structured 250-word analytical summary of the major historical and technical themes covered.\n\n{p4k}\n\nSummary:"),
        ("ctx16k_prose", f"[RUN_16K_EVAL] Read the following reference encyclopedia excerpts carefully and write a structured 250-word analytical summary contrasting the main topics and historical periods described.\n\n{p16k}\n\nSummary:"),
    ]

    # Warmup (excluded from reported metrics)
    _ = post_chat_stream(base_url, [{"role": "user", "content": "Say hello in one sentence."}], max_tokens=32, temperature=0.0, enable_thinking=False)

    results = {}
    for name, prompt in cases:
        res = post_chat_stream(
            base_url,
            [{"role": "user", "content": prompt}],
            max_tokens=gen_tokens,
            temperature=0.0,
            enable_thinking=False,
        )
        results[name] = {
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "ttft_ms": round(res["ttft_ms"], 1),
            "decode_tps": round(res["decode_tps"], 2),
            "prefill_tps": round(res["prompt_tokens"] / max(1e-3, res["ttft_ms"] / 1000.0), 1) if res["prompt_tokens"] else 0.0,
        }
        if verbose:
            r = results[name]
            print(f"  [Speed] {name:<13} prompt={r['prompt_tokens']:5d} tok | TTFT={r['ttft_ms']:7.1f} ms ({r['prefill_tps']:6.1f} tok/s) | decode={r['decode_tps']:6.2f} tok/s ({r['completion_tokens']} tok)", flush=True)

    short_avg = round(statistics.mean([results[k]["decode_tps"] for k in ("short_prose", "short_code", "short_math")]), 2)
    return {"cases": results, "short_avg_decode_tps": short_avg}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--datasets-dir", default=os.path.expanduser("~/mihal_technical_asessment/datasets"))
    ap.add_argument("--humaneval", type=int, default=64, help="Number of HumanEval coding problems (0=skip, 164=all)")
    ap.add_argument("--gsm8k", type=int, default=64, help="Number of GSM8K math problems (0=skip)")
    ap.add_argument("--math500", type=int, default=32, help="Number of MATH-500 problems (0=skip)")
    ap.add_argument("--speed", action="store_true", help="Run short + 4K/16K TTFT & decode speed benchmark")
    ap.add_argument("--gen-tokens", type=int, default=256)
    ap.add_argument("--eval-max-tokens", type=int, default=0, help="Override max_tokens for HumanEval/GSM8K/MATH-500 (0 = defaults 512/512/768)")
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    summary = {"url": args.url, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
    if args.speed:
        summary["speed"] = eval_speed_and_ttft(
            args.url,
            os.path.join(args.datasets_dir, "wikitext2_test_prose.txt"),
            gen_tokens=args.gen_tokens,
            verbose=args.verbose,
        )
    if args.humaneval > 0:
        summary["humaneval"] = eval_humaneval(
            args.url,
            os.path.join(args.datasets_dir, "humaneval.jsonl"),
            limit=args.humaneval,
            max_tokens=(args.eval_max_tokens or 512),
            verbose=args.verbose,
        )
    if args.gsm8k > 0:
        summary["gsm8k"] = eval_gsm8k(
            args.url,
            os.path.join(args.datasets_dir, "gsm8k_test.jsonl"),
            limit=args.gsm8k,
            max_tokens=(args.eval_max_tokens or 512),
            verbose=args.verbose,
        )
    if args.math500 > 0:
        summary["math500"] = eval_math500(
            args.url,
            os.path.join(args.datasets_dir, "math500_test.jsonl"),
            limit=args.math500,
            max_tokens=(args.eval_max_tokens or 768),
            verbose=args.verbose,
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved eval results -> {args.out}")
    if "speed" in summary:
        print(f"  Short avg decode: {summary['speed']['short_avg_decode_tps']} tok/s")
    if "humaneval" in summary:
        h = summary["humaneval"]
        print(f"  HumanEval: {h['pass_at_1_pct']}% ({h['passed']}/{h['total']}), med {h['median_decode_tps']} tok/s")
    if "gsm8k" in summary:
        g = summary["gsm8k"]
        print(f"  GSM8K:     {g['accuracy_pct']}% ({g['correct']}/{g['total']}), med {g['median_decode_tps']} tok/s")
    if "math500" in summary:
        m = summary["math500"]
        print(f"  MATH-500:  {m['accuracy_pct']}% ({m['correct']}/{m['total']}), med {m['median_decode_tps']} tok/s")


if __name__ == "__main__":
    main()
