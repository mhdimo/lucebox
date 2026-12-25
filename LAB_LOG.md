# Lab Log — Heterogeneous Model Adaptation

Hardware: `lucebox10` (Lucebox Zero 495)
- Target GPU (`hip:0`): AMD Radeon AI PRO R9700 (`gfx1201`), 32,624 MiB VRAM
- Expert GPU (`hip:1`): AMD Ryzen AI MAX+ PRO 495 (`gfx1151`), 131,072 MiB unified VRAM (+ 61 GiB host RAM)
- Baseline commit: `4c91581e` (`Luce-Org/lucebox` `main`)
- Primary model: Mistral 5 Nano 95B-A7B (`NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` + `MTP/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`)

---

## Run 00 — Baseline Characterization (`main`, pre-adaptation)

### Hypothesis & Expected Numbers (committed before run)
- **Default two-chip profile (`nemochonk-r9700-strix`, Asymmetric TP)**:
  - **With MTP (default depth=2, verify T=3):** Expect ~115–135 tok/s greedy decode (card cites 121.5–132.6 tok/s), ~16–20 ms/verify-step, ~2.0–2.4 tokens/step.
  - **Without MTP (`--no-draft`, T=1):** Expect ~55–70 tok/s (~14–18 ms/token).
  - **Memory:** ~27–30 GiB on R9700 (`hip:0`), ~30–40 GiB on Strix Halo (`hip:1`).
  - **Bottleneck:** Under Asymmetric TP, Strix Halo executes its `ff_e` slice of every routed expert in every split MoE layer on every token. Because Strix Halo unified memory bandwidth is ~2.6× slower than R9700 GDDR6, Strix Halo should dominate step time on split layers while R9700 sits idle waiting at the per-layer join.
- **Dynamic Hot-Expert EP (`NEMOCHONK_EXPERT_MODE=ep`)**:
  - Without model/routing adaptation, hot-slot hit rate will be moderate (~30–50% depending on slots/layer), and under MTP verify (`T=3`, 30 routed picks/layer), the union of cold experts will still stall Strix Halo on nearly every layer—expect slower or roughly comparable decode to Asymmetric TP.

### Planned Measurements
1. Greedy decode tok/s, TTFT, and MTP acceptance across 3 domains (prose, coding, math; `max_tokens=256`, `temperature=0`).
2. `NEMOCHONK_PROFILE=1` step/draft/verify breakdowns and peak VRAM on `hip:0` and `hip:1`.
3. Follow-up: instrument exact per-layer HIP event timeline (R9700 compute, Strix Halo compute, cross-device transfers, idle gaps).
