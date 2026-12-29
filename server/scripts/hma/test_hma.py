#!/usr/bin/env python3
"""Unit tests for HMA manifest builder, model-agnostic CLI helpers, and Task 4 toy artifacts."""

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest

HMA_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HMA_DIR)

import hma_adapt


def _write_synthetic_gguf(path, arch="nemochonk", n_layer=4, n_embd=64, n_expert=16, n_used=2):
    """Write a minimal valid GGUF v3 header with MoE tensors on layers 1 and 3 (hybrid)."""
    def pack_str(s):
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs = [
        ("general.architecture", 8, pack_str(arch)),
        (f"{arch}.block_count", 4, struct.pack("<I", n_layer)),
        (f"{arch}.embedding_length", 4, struct.pack("<I", n_embd)),
        (f"{arch}.expert_count", 4, struct.pack("<I", n_expert)),
        (f"{arch}.expert_used_count", 4, struct.pack("<I", n_used)),
    ]
    tensors = []
    for il in (1, 3):
        tensors.append((f"blk.{il}.ffn_up_exps.weight", [64, 128, n_expert], 39))
        tensors.append((f"blk.{il}.ffn_down_exps.weight", [64, 64, n_expert], 39))

    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
        for k, vtype, payload in kvs:
            f.write(pack_str(k))
            f.write(struct.pack("<I", vtype))
            f.write(payload)
        off = 0
        for name, dims, ttype in tensors:
            f.write(pack_str(name))
            f.write(struct.pack("<I", len(dims)))
            for d in dims:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<IQ", ttype, off))
            off += 1024


class TestHmaTooling(unittest.TestCase):
    def test_gguf_header_inspector_hybrid(self):
        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, "mini.gguf")
            _write_synthetic_gguf(gp, arch="nemochonk", n_layer=4, n_embd=64, n_expert=16, n_used=2)
            meta = hma_adapt.inspect_gguf(gp)
            self.assertEqual(meta["arch"], "nemochonk")
            self.assertEqual(meta["n_layer"], 4)
            self.assertEqual(meta["n_moe_layers"], 2)
            self.assertEqual(meta["n_expert"], 16)
            self.assertEqual(meta["n_expert_used"], 2)
            self.assertAlmostEqual(meta["bytes_per_expert"], 6528.0, places=2)

    def test_build_manifest_hybrid_nonuniform_and_budget(self):
        with tempfile.TemporaryDirectory() as td:
            csv_path = os.path.join(td, "routes.csv")
            out_dir = os.path.join(td, "out")
            with open(csv_path, "w") as f:
                f.write("# n_layer=4 n_expert=16 n_expert_used=2\n")
                f.write(",".join(["0"] * 16) + "\n")
                f.write(",".join([str(1000 if e < 4 else 10) for e in range(16)]) + "\n")
                f.write(",".join(["0"] * 16) + "\n")
                f.write(",".join([str(100 + (16 - e)) for e in range(16)]) + "\n")
            bpe = 1024 * 1024  # 1 MiB/expert -> 10 MiB = exactly 10 hot experts
            cmd = [
                sys.executable, os.path.join(HMA_DIR, "build_manifest.py"),
                "--routes-csv", csv_path,
                "--out-dir", out_dir,
                "--arch", "nemochonk",
                "--budget-mb", "10",
                "--bytes-per-expert", str(bpe),
                "--theta-cold", "0.085",
                "--theta-hot", "0.0",
                "--cap-base", "1",
                "--cap-per-tok", "1",
                "--theta-scale-by-entropy",
            ]
            subprocess.run(cmd, capture_output=True, text=True, check=True)
            with open(os.path.join(out_dir, "hma_manifest.json")) as f:
                manifest = json.load(f)
            self.assertEqual(manifest["n_layer"], 4)
            self.assertEqual(manifest["n_expert"], 16)
            layers = manifest["layers"]
            self.assertEqual(len(layers[0]["hot_experts"]), 0)
            self.assertEqual(len(layers[2]["hot_experts"]), 0)
            total_hot = sum(len(L["hot_experts"]) for L in layers)
            self.assertEqual(total_hot, 10)
            self.assertTrue({0, 1, 2, 3}.issubset(set(layers[1]["hot_experts"])))

    def test_policy_selector_and_backoff(self):
        for frac in (0.10, 0.16, 0.25, 0.35):
            th0, th_h0, cb0, cpt0 = hma_adapt.select_routing_policy(frac * 72.0 * 1024.0, 72.0, 10, attempt=0)
            th1, th_h1, cb1, cpt1 = hma_adapt.select_routing_policy(frac * 72.0 * 1024.0, 72.0, 10, attempt=1)
            self.assertEqual(th_h0, 0.0)
            self.assertEqual(th_h1, 0.0)
            self.assertGreater(th0, th1)
            self.assertLessEqual(cb0, cb1)
            self.assertEqual(cpt0, 1)

    def test_parse_ppl_kl_output(self):
        line = "[hma_nemo] Prose PPL=4.6766 (NLL=1.54258 over 1024 tokens, batch=1, 16.6s) | vs_ref: top1=95.02% top10=9.32/10 kl=0.012977"
        res = hma_adapt.parse_ppl_kl(line)
        self.assertIsNotNone(res)
        self.assertAlmostEqual(res["ppl"], 4.6766, places=4)
        self.assertAlmostEqual(res["top1_pct"], 95.02, places=2)
        self.assertAlmostEqual(res["kl"], 0.012977, places=6)

    def test_gguf_header_inspector_deepseek41(self):
        with tempfile.TemporaryDirectory() as td:
            gp = os.path.join(td, "mini_ds41.gguf")
            def pack_str(s):
                b = s.encode("utf-8")
                return struct.pack("<Q", len(b)) + b
            kvs = [
                ("general.architecture", 8, pack_str("deepseek41")),
                ("deepseek41.num_hidden_layers", 4, struct.pack("<I", 40)),
                ("deepseek41.n_routed_experts", 4, struct.pack("<I", 384)),
                ("deepseek41.num_experts_per_tok", 4, struct.pack("<I", 6)),
            ]
            with open(gp, "wb") as f:
                f.write(b"GGUF")
                f.write(struct.pack("<IQQ", 3, 0, len(kvs)))
                for k, vt, pay in kvs:
                    f.write(pack_str(k)); f.write(struct.pack("<I", vt)); f.write(pay)
            meta = hma_adapt.inspect_gguf(gp)
            self.assertEqual(meta["arch"], "deepseek41")
            self.assertEqual(meta["n_layer"], 40)
            self.assertEqual(meta["n_expert"], 384)
            self.assertEqual(meta["n_expert_used"], 6)

    def test_toy_two_walls_results_valid(self):
        res_path = os.path.join(HMA_DIR, "toy_model", "results.json")
        self.assertTrue(os.path.isfile(res_path))
        with open(res_path) as f:
            data = json.load(f)
        self.assertIn("wall_sweep", data)
        self.assertIn("methods", data)
        self.assertGreaterEqual(len(data["wall_sweep"]), 5)
        # Verify Wall 1 amplification: B=5 cold union > 3x B=1 cold union at lambda=0
        b0 = data["wall_sweep"][0]
        self.assertGreater(b0["u_cold_b5_prose"], 3.0 * b0["u_cold_b1_prose"])


    def test_per_layer_timeline_artifacts_valid(self):
        import csv
        import xml.etree.ElementTree as ET
        csv_path = os.path.join(HMA_DIR, "per_layer_timeline.csv")
        svg_path = os.path.join(HMA_DIR, "per_layer_timeline.svg")
        self.assertTrue(os.path.isfile(csv_path))
        self.assertTrue(os.path.isfile(svg_path))
        with open(csv_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 48)
        self.assertEqual([int(r["layer"]) for r in rows], list(range(48)))
        for r in rows:
            self.assertGreater(float(r["main_mtp_strix_mmid_ms"]), float(r["hma_mtp_strix_mmid_ms"]))
            self.assertGreater(float(r["main_mtp_r9700_idle_ms"]), float(r["hma_mtp_r9700_idle_ms"]))
            self.assertGreater(int(r["hot_experts"]), 0)
        root = ET.parse(svg_path).getroot()
        self.assertTrue(root.tag.endswith("svg"))


if __name__ == "__main__":
    unittest.main()
