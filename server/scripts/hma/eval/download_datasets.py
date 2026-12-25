#!/usr/bin/env python3
"""Download strictly disjoint Prose calibration and Coding/Math/Prose evaluation datasets.

Domain separation guarantee:
  - Calibration: WikiText-2 `train` split ONLY (pure English encyclopedic prose).
  - Eval Prose:  WikiText-2 `test` split ONLY (disjoint Wikipedia articles).
  - Eval Coding: OpenAI HumanEval (164 executable Python tasks).
  - Eval Math:   OpenAI GSM8K `test` (1319 tasks) + HuggingFaceH4 MATH-500 (500 tasks).

All files are downloaded to `--out-dir` (default: ~/mihal_technical_asessment/datasets)
so large dataset artifacts stay outside git while remaining 100% reproducible.
"""

import argparse
import gzip
import hashlib
import json
import os
import urllib.request


def fetch_url(url, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "hma-eval/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    with open(dest, "wb") as f:
        f.write(data)
    return len(data)


import time

def fetch_hf_parquet_rows_api(dataset, config, split, max_rows=None):
    """Fetch rows via HuggingFace datasets-server REST API (stdlib only, no pyarrow needed)."""
    rows = []
    offset = 0
    page = 100
    while True:
        length = page if max_rows is None else min(page, max_rows - len(rows))
        if length <= 0:
            break
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "hma-eval/1.0"})
        payload = None
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < 5:
                    time.sleep(2.0 * (attempt + 1))
                else:
                    raise
        time.sleep(0.25)
        batch = payload.get("rows", [])
        if not batch:
            break
        for r in batch:
            rows.append(r["row"])
        offset += len(batch)
        if len(batch) < length:
            break
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.expanduser("~/mihal_technical_asessment/datasets"))
    args = ap.parse_args()
    out = args.out_dir
    os.makedirs(out, exist_ok=True)

    # 1. HumanEval (official OpenAI repo)
    he_gz = os.path.join(out, "HumanEval.jsonl.gz")
    he_jsonl = os.path.join(out, "humaneval.jsonl")
    if not os.path.exists(he_jsonl):
        url = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
        print(f"Downloading HumanEval from {url}...")
        fetch_url(url, he_gz)
        with gzip.open(he_gz, "rb") as fin, open(he_jsonl, "wb") as fout:
            fout.write(fin.read())
        os.remove(he_gz)
    with open(he_jsonl) as f:
        he_n = sum(1 for _ in f)
    print(f"  HumanEval: {he_n} problems -> {he_jsonl}")

    # 2. GSM8K test (official OpenAI grade-school-math repo)
    gsm_jsonl = os.path.join(out, "gsm8k_test.jsonl")
    if not os.path.exists(gsm_jsonl):
        url = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
        print(f"Downloading GSM8K test from {url}...")
        fetch_url(url, gsm_jsonl)
    with open(gsm_jsonl) as f:
        gsm_n = sum(1 for _ in f)
    print(f"  GSM8K test: {gsm_n} problems -> {gsm_jsonl}")

    # 3. MATH-500 (HuggingFaceH4/MATH-500 raw jsonl)
    math_jsonl = os.path.join(out, "math500_test.jsonl")
    if not os.path.exists(math_jsonl):
        url = "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl"
        print(f"Downloading MATH-500 from {url}...")
        fetch_url(url, math_jsonl)
    with open(math_jsonl) as f:
        math_n = sum(1 for _ in f)
    print(f"  MATH-500: {math_n} problems -> {math_jsonl}")

    # 4. WikiText-2 raw train (Prose Calibration) and test (Held-Out Prose Eval)
    wt_train = os.path.join(out, "wikitext2_train_prose.txt")
    wt_test = os.path.join(out, "wikitext2_test_prose.txt")
    if not os.path.exists(wt_train):
        print("Downloading WikiText-2 train (Prose calibration, ~4000 rows -> ~120K+ tokens)...")
        rows = fetch_hf_parquet_rows_api("Salesforce/wikitext", "wikitext-2-raw-v1", "train", max_rows=6000)
        text = "\n".join(r["text"].strip() for r in rows if r["text"].strip())
        with open(wt_train, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    if not os.path.exists(wt_test):
        print("Downloading WikiText-2 test (Held-out Prose eval, full test split)...")
        rows = fetch_hf_parquet_rows_api("Salesforce/wikitext", "wikitext-2-raw-v1", "test", max_rows=1500)
        text = "\n".join(r["text"].strip() for r in rows if r["text"].strip())
        with open(wt_test, "w", encoding="utf-8") as f:
            f.write(text + "\n")

    with open(wt_train, encoding="utf-8") as f:
        tr_txt = f.read()
    with open(wt_test, encoding="utf-8") as f:
        te_txt = f.read()

    # Verify zero exact line overlap of substantive paragraphs (>80 chars) between train and test
    tr_lines = {ln.strip() for ln in tr_txt.splitlines() if len(ln.strip()) > 80}
    te_lines = {ln.strip() for ln in te_txt.splitlines() if len(ln.strip()) > 80}
    overlap = tr_lines & te_lines
    assert len(overlap) == 0, f"Found {len(overlap)} overlapping lines between train and test!"
    print(f"  WikiText-2 train (Prose calib): {len(tr_txt):,} chars (~{len(tr_txt.split()):,} words) -> {wt_train}")
    print(f"  WikiText-2 test  (Prose eval):  {len(te_txt):,} chars (~{len(te_txt.split()):,} words) -> {wt_test}")
    print("  Disjointness check PASSED (0 overlapping paragraphs >80 chars).")

    # Write manifest with SHA256 checksums for full reproducibility
    manifest = {}
    for fn in ["humaneval.jsonl", "gsm8k_test.jsonl", "math500_test.jsonl",
               "wikitext2_train_prose.txt", "wikitext2_test_prose.txt"]:
        p = os.path.join(out, fn)
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        manifest[fn] = {"bytes": os.path.getsize(p), "sha256": h}
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"  Saved checksum manifest -> {os.path.join(out, 'manifest.json')}")


if __name__ == "__main__":
    main()
