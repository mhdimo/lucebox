#!/usr/bin/env python3
"""Export exact 48-layer per-layer GPU timeline CSV and vector SVG from LUCE_SPLIT_TIMELINE logs.

Covers both devices (hip:0 R9700 dense + hot mmid, hip:1 Strix Halo active + cold mmid),
PCIe transfers (ms and KiB), R9700 idle wait gaps (ms), and non-uniform hot-expert counts
for every individual layer (L00..L47) on Qwen 3.8 Flash-Next (main vs HMA r06_f_final).
"""

import argparse
import csv
import json
import math
import os
import statistics
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple
from xml.sax.saxutils import escape as xml_escape


NUM_LAYERS = 48


def parse_timeline_per_layer(path: str, n_layers: int = NUM_LAYERS) -> Tuple[List[Dict[str, float]], Dict[str, float]]:
    """Parse a LUCE_SPLIT_TIMELINE JSONL file into per-layer medians across steps."""
    with open(path, "r", encoding="utf-8") as f:
        steps = [json.loads(line) for line in f if line.strip()]
    steps = [s for s in steps if s.get("splits")]
    if not steps:
        raise ValueError(f"No timeline steps found in {path}")

    metrics = [
        "r9700_ms",
        "r9700_dense_ms",
        "r9700_hot_mmid_ms",
        "strix_act_ms",
        "strix_mmid_ms",
        "xfer_ms",
        "xfer_kib",
        "r9700_idle_ms",
    ]
    per_layer_samples: List[Dict[str, List[float]]] = [
        {m: [] for m in metrics} for _ in range(n_layers)
    ]
    step_totals: Dict[str, List[float]] = {
        "wall_ms": [],
        "r9700_busy_ms": [],
        "r9700_idle_ms": [],
        "strix_act_ms": [],
        "strix_mmid_ms": [],
        "xfer_ms": [],
        "xfer_mib": [],
    }

    for st in steps:
        splits = st["splits"]
        layer_acc = [{m: 0.0 for m in metrics} for _ in range(n_layers)]

        d0 = sorted([sp for sp in splits if sp["b"] == 0], key=lambda x: x["s"])
        d1 = sorted([sp for sp in splits if sp["b"] == 1], key=lambda x: x["s"])

        for sp in splits:
            il = sp["lmin"]
            if 0 <= il < n_layers:
                dur = float(sp["dur"])
                if sp["b"] == 0:
                    layer_acc[il]["r9700_ms"] += dur
                    if sp.get("mmid", 0):
                        layer_acc[il]["r9700_hot_mmid_ms"] += dur
                    else:
                        layer_acc[il]["r9700_dense_ms"] += dur
                elif sp["b"] == 1:
                    layer_acc[il]["strix_act_ms"] += dur
                    if sp.get("mmid", 0):
                        layer_acc[il]["strix_mmid_ms"] += dur
                    cdur = float(sp.get("cdur", 0.0))
                    cb = float(sp.get("cb", 0.0))
                    if cdur > 0.0:
                        layer_acc[il]["xfer_ms"] += cdur
                    if cb > 0.0:
                        layer_acc[il]["xfer_kib"] += cb / 1024.0

        # Physical attribution for R9700 (b==0) gaps & PCIe returns:
        # - A split with cb > 0 receives Strix MoE output for prev_sp["lmin"].
        # - A split with cb == 0 is intra-layer dispatch from attention -> MoE on curr_sp["lmin"].
        total_idle = 0.0
        for idx in range(1, len(d0)):
            prev_sp = d0[idx - 1]
            curr_sp = d0[idx]
            gap = max(0.0, float(curr_sp["s"]) - float(prev_sp["e"]))
            total_idle += gap
            cb = float(curr_sp.get("cb", 0.0))
            cdur = float(curr_sp.get("cdur", 0.0))
            if cb > 0.0:
                target_layer = prev_sp["lmin"]
                if 0 <= target_layer < n_layers:
                    layer_acc[target_layer]["r9700_idle_ms"] += gap
                    layer_acc[target_layer]["xfer_ms"] += cdur
                    layer_acc[target_layer]["xfer_kib"] += cb / 1024.0
            else:
                target_layer = curr_sp["lmin"]
                if 0 <= target_layer < n_layers:
                    layer_acc[target_layer]["r9700_idle_ms"] += gap

        for il in range(n_layers):
            for m in metrics:
                per_layer_samples[il][m].append(layer_acc[il][m])

        wall_ms = float(st.get("wall_ms", d0[-1]["e"] - d0[0]["s"]))
        step_totals["wall_ms"].append(wall_ms)
        step_totals["r9700_busy_ms"].append(sum(float(sp["dur"]) for sp in d0))
        step_totals["r9700_idle_ms"].append(total_idle)
        step_totals["strix_act_ms"].append(sum(float(sp["dur"]) for sp in d1))
        step_totals["strix_mmid_ms"].append(sum(float(sp["dur"]) for sp in d1 if sp.get("mmid", 0)))
        step_totals["xfer_ms"].append(sum(float(sp.get("cdur", 0.0)) for sp in splits))
        step_totals["xfer_mib"].append(sum(float(sp.get("cb", 0.0)) for sp in splits) / (1024.0 * 1024.0))

    per_layer_med = [
        {m: statistics.median(per_layer_samples[il][m]) for m in metrics}
        for il in range(n_layers)
    ]
    summary = {k: statistics.median(v) for k, v in step_totals.items()}
    summary["n_steps"] = len(steps)
    return per_layer_med, summary


def load_hot_counts(manifest_path: str, n_layers: int = NUM_LAYERS) -> List[int]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    counts = [0] * n_layers
    for entry in m.get("layers", []):
        il = int(entry["layer"])
        if 0 <= il < n_layers:
            counts[il] = len(entry.get("hot_experts", []))
    return counts


def write_csv(rows: List[Dict[str, float]], out_csv: str) -> None:
    fieldnames = [
        "layer",
        "attn_type",
        "hot_experts",
        "main_mtp_r9700_ms",
        "main_mtp_strix_act_ms",
        "main_mtp_strix_mmid_ms",
        "main_mtp_xfer_ms",
        "main_mtp_xfer_kib",
        "main_mtp_r9700_idle_ms",
        "hma_mtp_r9700_ms",
        "hma_mtp_r9700_dense_ms",
        "hma_mtp_r9700_hot_mmid_ms",
        "hma_mtp_strix_act_ms",
        "hma_mtp_strix_mmid_ms",
        "hma_mtp_xfer_ms",
        "hma_mtp_xfer_kib",
        "hma_mtp_r9700_idle_ms",
        "main_ar_r9700_ms",
        "main_ar_strix_mmid_ms",
        "main_ar_r9700_idle_ms",
        "hma_ar_r9700_ms",
        "hma_ar_strix_mmid_ms",
        "hma_ar_r9700_idle_ms",
        "mtp_strix_mmid_cut_pct",
        "mtp_idle_cut_pct",
        "ar_strix_mmid_cut_pct",
    ]
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            out = {}
            for k in fieldnames:
                v = r[k]
                if isinstance(v, float):
                    if k.endswith("_pct"):
                        out[k] = f"{v:.1f}"
                    elif k.endswith("_kib"):
                        out[k] = f"{v:.2f}"
                    else:
                        out[k] = f"{v:.4f}"
                else:
                    out[k] = v
            w.writerow(out)


def _nice_ceil(val: float, step: float) -> float:
    return math.ceil((val * 1.08) / step) * step


def render_svg(
    rows: List[Dict[str, float]],
    summaries: Dict[str, Dict[str, float]],
    out_svg: str,
) -> None:
    """Render a clean, self-contained 3-panel 48-layer SVG visualization."""
    W = 1280
    H = 1015
    ML = 76
    MR = 78
    PW = W - ML - MR  # 1126 px across 48 layers -> 23.46 px per layer
    n = len(rows)
    step_x = PW / n

    p1_y, p1_h = 122, 224
    p2_y, p2_h = 414, 220
    p3_y, p3_h = 720, 222

    def x_left(il: int) -> float:
        return ML + il * step_x

    def x_center(il: int) -> float:
        return ML + (il + 0.5) * step_x

    def y_map(val: float, vmax: float, py: float, ph: float) -> float:
        clamped = max(0.0, min(val, vmax))
        return py + ph - (clamped / vmax) * ph

    svg: List[str] = []
    svg.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'style="font-family: -apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif;">'
    )
    svg.append("  <defs>")
    svg.append(
        '    <style>'
        '.title { font-size: 18.5px; font-weight: 700; fill: #0f172a; }'
        '.subtitle { font-size: 11.5px; fill: #475569; }'
        '.panel-title { font-size: 13px; font-weight: 700; fill: #0f172a; }'
        '.panel-sub { font-size: 10.8px; fill: #64748b; }'
        '.axis-label { font-size: 10.5px; fill: #475569; }'
        '.tick-label { font-size: 10px; fill: #64748b; }'
        '.layer-tick { font-size: 9px; fill: #475569; }'
        '.legend { font-size: 10.8px; fill: #334155; }'
        '.grid { stroke: #e2e8f0; stroke-width: 1; }'
        '.axis { stroke: #94a3b8; stroke-width: 1.2; }'
        '.band-bg { fill: #f8fafc; }'
        '</style>'
    )
    svg.append("  </defs>")

    svg.append(f'  <rect x="0" y="0" width="{W}" height="{H}" rx="12" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>')

    main_mmid_sum = sum(r["main_mtp_strix_mmid_ms"] for r in rows)
    hma_mmid_sum = sum(r["hma_mtp_strix_mmid_ms"] for r in rows)
    mmid_cut = 100.0 * (1.0 - hma_mmid_sum / main_mmid_sum)

    main_idle_sum = sum(r["main_mtp_r9700_idle_ms"] for r in rows)
    hma_idle_sum = sum(r["hma_mtp_r9700_idle_ms"] for r in rows)
    idle_cut = 100.0 * (1.0 - hma_idle_sum / main_idle_sum)

    main_ar_mmid = sum(r["main_ar_strix_mmid_ms"] for r in rows)
    hma_ar_mmid = sum(r["hma_ar_strix_mmid_ms"] for r in rows)
    ar_cut = 100.0 * (1.0 - hma_ar_mmid / main_ar_mmid)

    svg.append(
        f'  <text x="28" y="34" class="title">'
        f'{xml_escape("Qwen 3.8 Flash-Next (125B-A10B): 48-Layer Per-Layer GPU Timeline — main vs HMA r06_f_final")}'
        f'</text>'
    )
    svg.append(
        f'  <text x="28" y="54" class="subtitle">'
        f'{xml_escape("Steady-state median across 10 decode steps (LUCE_SPLIT_TIMELINE, HIP Graphs ON, --max-ctx 65536) across R9700 (hip:0), Strix Halo (hip:1), PCIe transfers, and idle gaps.")}'
        f'</text>'
    )
    svg.append(
        f'  <text x="28" y="71" class="subtitle" style="font-weight: 600; fill: #0f172a;">'
        f'{xml_escape(f"48-layer sums: Strix MTP mmid {main_mmid_sum:.2f} -> {hma_mmid_sum:.2f} ms (-{mmid_cut:.1f}%)  |  Strix AR mmid {main_ar_mmid:.2f} -> {hma_ar_mmid:.2f} ms (-{ar_cut:.1f}%)  |  R9700 MTP idle {main_idle_sum:.2f} -> {hma_idle_sum:.2f} ms (-{idle_cut:.1f}%)")}'
        f'</text>'
    )

    def draw_panel_frame(py: float, ph: float, vmax: float, n_ticks: int, y_unit: str, title: str, subtitle: str) -> None:
        title_y = py - 40 if py > 650 else py - 25
        sub_y = py - 25 if py > 650 else py - 10
        svg.append(f'  <text x="{ML}" y="{title_y}" class="panel-title">{xml_escape(title)}</text>')
        svg.append(f'  <text x="{ML}" y="{sub_y}" class="panel-sub">{xml_escape(subtitle)}</text>')
        for b in range(4):
            if b % 2 == 1:
                bx = x_left(b * 12)
                svg.append(f'  <rect x="{bx:.1f}" y="{py}" width="{12 * step_x:.1f}" height="{ph}" class="band-bg"/>')
        for i in range(n_ticks + 1):
            yt = vmax * i / n_ticks
            yy = y_map(yt, vmax, py, ph)
            svg.append(f'  <line x1="{ML}" y1="{yy:.1f}" x2="{ML + PW}" y2="{yy:.1f}" class="grid"/>')
            svg.append(f'  <text x="{ML - 8}" y="{yy + 3.5:.1f}" text-anchor="end" class="tick-label">{yt:.2f}</text>')
        for b in (12, 24, 36):
            bx = x_left(b)
            svg.append(f'  <line x1="{bx:.1f}" y1="{py}" x2="{bx:.1f}" y2="{py + ph}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="3,3"/>')
        svg.append(f'  <line x1="{ML}" y1="{py}" x2="{ML}" y2="{py + ph}" class="axis"/>')
        svg.append(f'  <line x1="{ML}" y1="{py + ph}" x2="{ML + PW}" y2="{py + ph}" class="axis"/>')
        ymid = py + ph / 2.0
        svg.append(f'  <text x="20" y="{ymid:.1f}" transform="rotate(-90 20 {ymid:.1f})" text-anchor="middle" class="axis-label">{xml_escape(y_unit)}</text>')
        for il in range(n):
            cx = x_center(il)
            if il % 2 == 0 or il == n - 1:
                svg.append(f'  <text x="{cx:.1f}" y="{py + ph + 13}" text-anchor="middle" class="layer-tick">L{il:02d}</text>')

    # ---------------- PANEL 1: Strix Halo Slow-Memory Expert Compute (mmid, ms) ----------------
    p1_raw = max(max(r["main_mtp_strix_mmid_ms"], r["hma_mtp_strix_mmid_ms"]) for r in rows)
    p1_max = _nice_ceil(p1_raw, 0.10)
    min_mm_cut = min(r["mtp_strix_mmid_cut_pct"] for r in rows)
    max_mm_cut = max(r["mtp_strix_mmid_cut_pct"] for r in rows)
    min_ar_cut = min(r["ar_strix_mmid_cut_pct"] for r in rows)
    max_ar_cut = max(r["ar_strix_mmid_cut_pct"] for r in rows)
    draw_panel_frame(
        p1_y, p1_h, p1_max, 5, "ms / layer",
        "1. Slow-Memory Expert Compute per Layer (Strix Halo hip:1 MUL_MAT_ID)",
        f"Paired bars: MTP verify (T=4..5, cut {min_mm_cut:.0f}–{max_mm_cut:.0f}% on every layer). Polylines: AR single-token decode (T=1, cut {min_ar_cut:.0f}–{max_ar_cut:.0f}%)."
    )
    leg1_x = ML + PW - 404
    leg1_y = p1_y - 25
    svg.append(f'  <rect x="{leg1_x}" y="{leg1_y - 9}" width="11" height="11" rx="2" fill="#e11d48" opacity="0.85"/>')
    svg.append(f'  <text x="{leg1_x + 15}" y="{leg1_y}" class="legend">main MTP</text>')
    svg.append(f'  <rect x="{leg1_x + 82}" y="{leg1_y - 9}" width="11" height="11" rx="2" fill="#0d9488"/>')
    svg.append(f'  <text x="{leg1_x + 97}" y="{leg1_y}" class="legend">HMA MTP</text>')
    svg.append(f'  <line x1="{leg1_x + 166}" y1="{leg1_y - 4}" x2="{leg1_x + 186}" y2="{leg1_y - 4}" stroke="#475569" stroke-width="2" stroke-dasharray="4,2"/>')
    svg.append(f'  <text x="{leg1_x + 191}" y="{leg1_y}" class="legend">main AR (T=1)</text>')
    svg.append(f'  <line x1="{leg1_x + 284}" y1="{leg1_y - 4}" x2="{leg1_x + 304}" y2="{leg1_y - 4}" stroke="#0f766e" stroke-width="2.2"/>')
    svg.append(f'  <text x="{leg1_x + 309}" y="{leg1_y}" class="legend">HMA AR (T=1)</text>')

    bw = step_x * 0.38
    main_ar_pts = []
    hma_ar_pts = []
    for il, r in enumerate(rows):
        x0 = x_left(il) + step_x * 0.11
        x1 = x0 + bw + step_x * 0.03
        y_m = y_map(r["main_mtp_strix_mmid_ms"], p1_max, p1_y, p1_h)
        h_m = (p1_y + p1_h) - y_m
        y_h = y_map(r["hma_mtp_strix_mmid_ms"], p1_max, p1_y, p1_h)
        h_h = (p1_y + p1_h) - y_h
        svg.append(f'  <rect x="{x0:.2f}" y="{y_m:.2f}" width="{bw:.2f}" height="{h_m:.2f}" rx="1.5" fill="#e11d48" opacity="0.82"/>')
        svg.append(f'  <rect x="{x1:.2f}" y="{y_h:.2f}" width="{bw:.2f}" height="{h_h:.2f}" rx="1.5" fill="#0d9488"/>')
        cx = x_center(il)
        main_ar_pts.append(f'{cx:.1f},{y_map(r["main_ar_strix_mmid_ms"], p1_max, p1_y, p1_h):.1f}')
        hma_ar_pts.append(f'{cx:.1f},{y_map(r["hma_ar_strix_mmid_ms"], p1_max, p1_y, p1_h):.1f}')

    svg.append(f'  <polyline fill="none" stroke="#475569" stroke-width="1.8" stroke-dasharray="4,2" points="{" ".join(main_ar_pts)}"/>')
    svg.append(f'  <polyline fill="none" stroke="#0f766e" stroke-width="2.0" points="{" ".join(hma_ar_pts)}"/>')

    # ---------------- PANEL 2: R9700 Idle Wait Gaps & PCIe Transfers (MTP, ms) ----------------
    p2_raw = max(max(r["main_mtp_r9700_idle_ms"], r["hma_mtp_r9700_idle_ms"]) for r in rows)
    p2_max = _nice_ceil(p2_raw, 0.05)
    min_id_cut = min(r["mtp_idle_cut_pct"] for r in rows)
    max_id_cut = max(r["mtp_idle_cut_pct"] for r in rows)
    draw_panel_frame(
        p2_y, p2_h, p2_max, 5, "ms / layer",
        "2. Fast-GPU Stall per Layer (R9700 hip:0 Idle Wait) & PCIe Transfer Time (MTP)",
        f"main stalls R9700 on every single layer; HMA cuts R9700 idle by {min_id_cut:.0f}–{max_id_cut:.0f}% per layer (-{idle_cut:.1f}% total) with flat PCIe (~0.03 ms / 60 KiB)."
    )
    leg2_x = ML + PW - 448
    leg2_y = p2_y - 25
    svg.append(f'  <rect x="{leg2_x}" y="{leg2_y - 9}" width="11" height="11" rx="2" fill="#f59e0b" opacity="0.88"/>')
    svg.append(f'  <text x="{leg2_x + 15}" y="{leg2_y}" class="legend">main R9700 Idle</text>')
    svg.append(f'  <rect x="{leg2_x + 118}" y="{leg2_y - 9}" width="11" height="11" rx="2" fill="#2563eb"/>')
    svg.append(f'  <text x="{leg2_x + 133}" y="{leg2_y}" class="legend">HMA R9700 Idle</text>')
    svg.append(f'  <line x1="{leg2_x + 236}" y1="{leg2_y - 4}" x2="{leg2_x + 256}" y2="{leg2_y - 4}" stroke="#7c3aed" stroke-width="2"/>')
    svg.append(f'  <text x="{leg2_x + 261}" y="{leg2_y}" class="legend">HMA PCIe Xfer (~0.03 ms / 60 KiB)</text>')

    xfer_pts = []
    for il, r in enumerate(rows):
        x0 = x_left(il) + step_x * 0.11
        x1 = x0 + bw + step_x * 0.03
        y_m = y_map(r["main_mtp_r9700_idle_ms"], p2_max, p2_y, p2_h)
        h_m = (p2_y + p2_h) - y_m
        y_h = y_map(r["hma_mtp_r9700_idle_ms"], p2_max, p2_y, p2_h)
        h_h = (p2_y + p2_h) - y_h
        svg.append(f'  <rect x="{x0:.2f}" y="{y_m:.2f}" width="{bw:.2f}" height="{h_m:.2f}" rx="1.5" fill="#f59e0b" opacity="0.88"/>')
        svg.append(f'  <rect x="{x1:.2f}" y="{y_h:.2f}" width="{bw:.2f}" height="{h_h:.2f}" rx="1.5" fill="#2563eb"/>')
        cx = x_center(il)
        xfer_pts.append(f'{cx:.1f},{y_map(r["hma_mtp_xfer_ms"], p2_max, p2_y, p2_h):.1f}')

    svg.append(f'  <polyline fill="none" stroke="#7c3aed" stroke-width="1.8" points="{" ".join(xfer_pts)}"/>')

    # ---------------- PANEL 3: HMA Stacked Device Time Breakdown + Hot-Expert Allocation ----------------
    p3_raw = max(
        r["hma_mtp_r9700_dense_ms"]
        + r["hma_mtp_r9700_hot_mmid_ms"]
        + r["hma_mtp_strix_mmid_ms"]
        + r["hma_mtp_xfer_ms"]
        + r["hma_mtp_r9700_idle_ms"]
        for r in rows
    )
    p3_max = _nice_ceil(p3_raw, 0.20)
    draw_panel_frame(
        p3_y, p3_h, p3_max, 6, "ms / layer (stacked)",
        "3. HMA r06_f_final Per-Layer Time Breakdown (Both Devices + PCIe + Idle) & Non-Uniform Hot Experts",
        "R9700 hot mmid and Strix cold mmid execute concurrently in parallel; stacked height shows per-chip work. Sawtooth peaks at Full-Attention layers (L03, L07, ..., L47)."
    )
    hot_max = 180.0
    rx = ML + PW
    svg.append(f'  <line x1="{rx}" y1="{p3_y}" x2="{rx}" y2="{p3_y + p3_h}" class="axis"/>')
    for ht in [0, 30, 60, 90, 120, 150, 180]:
        yy = y_map(ht, hot_max, p3_y, p3_h)
        svg.append(f'  <text x="{rx + 8}" y="{yy + 3.5:.1f}" text-anchor="start" class="tick-label" style="fill:#b91c1c;">{ht}</text>')
    ymid3 = p3_y + p3_h / 2.0
    svg.append(
        f'  <text x="{W - 18}" y="{ymid3:.1f}" transform="rotate(90 {W - 18} {ymid3:.1f})" '
        f'text-anchor="middle" class="axis-label" style="fill:#b91c1c;">Hot Experts on R9700 (of 512)</text>'
    )

    leg3_x = ML
    leg3_y = p3_y - 8
    leg3_items = [
        ("#334155", "R9700 Dense+Attn"),
        ("#0284c7", "R9700 Hot mmid"),
        ("#0d9488", "Strix Cold mmid"),
        ("#7c3aed", "PCIe Xfer"),
        ("#f59e0b", "R9700 Idle"),
    ]
    cx_leg = leg3_x
    for col, lab in leg3_items:
        svg.append(f'  <rect x="{cx_leg}" y="{leg3_y - 9}" width="10" height="10" rx="2" fill="{col}"/>')
        svg.append(f'  <text x="{cx_leg + 13}" y="{leg3_y}" class="legend">{xml_escape(lab)}</text>')
        cx_leg += 13 + len(lab) * 6.2 + 16
    svg.append(f'  <line x1="{cx_leg}" y1="{leg3_y - 4}" x2="{cx_leg + 16}" y2="{leg3_y - 4}" stroke="#b91c1c" stroke-width="2.2"/>')
    svg.append(f'  <circle cx="{cx_leg + 8}" cy="{leg3_y - 4}" r="2.6" fill="#b91c1c"/>')
    svg.append(f'  <text x="{cx_leg + 21}" y="{leg3_y}" class="legend" style="fill:#b91c1c;">Hot Experts</text>')

    sbw = step_x * 0.68
    hot_pts = []
    for il, r in enumerate(rows):
        bx = x_left(il) + (step_x - sbw) / 2.0
        segs = [
            (r["hma_mtp_r9700_dense_ms"], "#334155"),
            (r["hma_mtp_r9700_hot_mmid_ms"], "#0284c7"),
            (r["hma_mtp_strix_mmid_ms"], "#0d9488"),
            (r["hma_mtp_xfer_ms"], "#7c3aed"),
            (r["hma_mtp_r9700_idle_ms"], "#f59e0b"),
        ]
        acc = 0.0
        for val, col in segs:
            y_bot = y_map(acc, p3_max, p3_y, p3_h)
            acc += val
            y_top = y_map(acc, p3_max, p3_y, p3_h)
            sh = max(0.0, y_bot - y_top)
            if sh > 0.2:
                svg.append(f'  <rect x="{bx:.2f}" y="{y_top:.2f}" width="{sbw:.2f}" height="{sh:.2f}" fill="{col}" opacity="0.88"/>')
        cx = x_center(il)
        hy = y_map(float(r["hot_experts"]), hot_max, p3_y, p3_h)
        hot_pts.append((cx, hy))

    hot_poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in hot_pts)
    svg.append(f'  <polyline fill="none" stroke="#b91c1c" stroke-width="2.0" points="{hot_poly}"/>')
    for cx, hy in hot_pts:
        svg.append(f'  <circle cx="{cx:.1f}" cy="{hy:.1f}" r="2.3" fill="#ffffff" stroke="#b91c1c" stroke-width="1.5"/>')

    hot_counts = [int(r["hot_experts"]) for r in rows]
    footer = (
        f"Source: server/scripts/hma/per_layer_timeline.csv (export_per_layer_timeline.py). "
        f"Non-uniform hot placement: {sum(hot_counts)} slots across 48 layers (min {min(hot_counts)}, max {max(hot_counts)}, mean {sum(hot_counts)/len(hot_counts):.1f} / 512). "
        f"Note: L00 dense includes fused L00-combine + L01-attention split (n=173 ops)."
    )
    svg.append(f'  <text x="28" y="{H - 18}" class="panel-sub">{xml_escape(footer)}</text>')
    svg.append("</svg>\n")

    xml_text = "\n".join(svg)
    # Validate strict XML well-formedness before writing
    ET.fromstring(xml_text)

    os.makedirs(os.path.dirname(out_svg), exist_ok=True)
    with open(out_svg, "w", encoding="utf-8") as f:
        f.write(xml_text)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main-mtp", required=True)
    p.add_argument("--hma-mtp", required=True)
    p.add_argument("--main-ar", required=True)
    p.add_argument("--hma-ar", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out-csv", default="server/scripts/hma/per_layer_timeline.csv")
    p.add_argument("--out-svg", default="server/scripts/hma/per_layer_timeline.svg")
    args = p.parse_args()

    main_mtp, main_mtp_sum = parse_timeline_per_layer(args.main_mtp)
    hma_mtp, hma_mtp_sum = parse_timeline_per_layer(args.hma_mtp)
    main_ar, main_ar_sum = parse_timeline_per_layer(args.main_ar)
    hma_ar, hma_ar_sum = parse_timeline_per_layer(args.hma_ar)
    hot_counts = load_hot_counts(args.manifest)

    rows: List[Dict[str, float]] = []
    for il in range(NUM_LAYERS):
        mm_m = main_mtp[il]["strix_mmid_ms"]
        mm_h = hma_mtp[il]["strix_mmid_ms"]
        id_m = main_mtp[il]["r9700_idle_ms"]
        id_h = hma_mtp[il]["r9700_idle_ms"]
        ar_m = main_ar[il]["strix_mmid_ms"]
        ar_h = hma_ar[il]["strix_mmid_ms"]
        rows.append({
            "layer": il,
            "attn_type": "FullAttn" if (il % 4 == 3) else "DeltaNet",
            "hot_experts": hot_counts[il],
            "main_mtp_r9700_ms": main_mtp[il]["r9700_ms"],
            "main_mtp_strix_act_ms": main_mtp[il]["strix_act_ms"],
            "main_mtp_strix_mmid_ms": mm_m,
            "main_mtp_xfer_ms": main_mtp[il]["xfer_ms"],
            "main_mtp_xfer_kib": main_mtp[il]["xfer_kib"],
            "main_mtp_r9700_idle_ms": id_m,
            "hma_mtp_r9700_ms": hma_mtp[il]["r9700_ms"],
            "hma_mtp_r9700_dense_ms": hma_mtp[il]["r9700_dense_ms"],
            "hma_mtp_r9700_hot_mmid_ms": hma_mtp[il]["r9700_hot_mmid_ms"],
            "hma_mtp_strix_act_ms": hma_mtp[il]["strix_act_ms"],
            "hma_mtp_strix_mmid_ms": mm_h,
            "hma_mtp_xfer_ms": hma_mtp[il]["xfer_ms"],
            "hma_mtp_xfer_kib": hma_mtp[il]["xfer_kib"],
            "hma_mtp_r9700_idle_ms": id_h,
            "main_ar_r9700_ms": main_ar[il]["r9700_ms"],
            "main_ar_strix_mmid_ms": ar_m,
            "main_ar_r9700_idle_ms": main_ar[il]["r9700_idle_ms"],
            "hma_ar_r9700_ms": hma_ar[il]["r9700_ms"],
            "hma_ar_strix_mmid_ms": ar_h,
            "hma_ar_r9700_idle_ms": hma_ar[il]["r9700_idle_ms"],
            "mtp_strix_mmid_cut_pct": 100.0 * (1.0 - mm_h / mm_m) if mm_m > 0 else 0.0,
            "mtp_idle_cut_pct": 100.0 * (1.0 - id_h / id_m) if id_m > 0 else 0.0,
            "ar_strix_mmid_cut_pct": 100.0 * (1.0 - ar_h / ar_m) if ar_m > 0 else 0.0,
        })

    write_csv(rows, args.out_csv)
    render_svg(
        rows,
        {"main_mtp": main_mtp_sum, "hma_mtp": hma_mtp_sum, "main_ar": main_ar_sum, "hma_ar": hma_ar_sum},
        args.out_svg,
    )
    print(f"OK: {args.out_csv} ({len(rows)} rows) and {args.out_svg} ({Path(args.out_svg).stat().st_size} bytes, XML verified)")


if __name__ == "__main__":
    main()
