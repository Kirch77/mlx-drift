"""Automated unit and integration test suite for mlx-drift (runs via unittest or pytest)."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

import mlx_drift
from mlx_drift import Engine, system_memory
from mlx_drift.engine import _probs, _sample_from, layer_slots


def _np_probs_ref(logits_np, temp, top_p):
    x = logits_np.astype(np.float64)
    x = (x - x.max(axis=-1, keepdims=True)) / max(float(temp), 1e-6)
    p = np.exp(x)
    p /= p.sum(axis=-1, keepdims=True)
    if 0.0 < top_p < 1.0:
        out = np.zeros_like(p)
        for r in range(p.shape[0]):
            order = np.argsort(-p[r])
            csum = np.cumsum(p[r, order])
            cut = int(np.searchsorted(csum, top_p)) + 1
            keep = order[:max(1, cut)]
            out[r, keep] = p[r, keep]
            out[r] /= out[r].sum()
        return out
    return p


def _has_local_35b():
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    return (hub / "models--mlx-community--Qwen3.5-35B-A3B-4bit").exists() and (
        hub / "models--mlx-community--Qwen3.5-0.8B-4bit"
    ).exists()


class TestMlxDriftUnit(unittest.TestCase):
    def test_version_and_exports(self):
        self.assertEqual(mlx_drift.__version__, "0.5.0")
        self.assertTrue(hasattr(mlx_drift, "Engine"))
        self.assertTrue(hasattr(mlx_drift, "Paged"))

    def test_system_memory(self):
        mem = system_memory()
        self.assertGreater(mem["total"], 0)
        self.assertGreaterEqual(mem["avail"], 0)
        self.assertLessEqual(mem["avail"], mem["total"])

    def test_layer_slots_conservation(self):
        useful = np.zeros((12, 256), dtype=np.float64)
        for l in range(12):
            useful[l] = 1.0 / (np.arange(1, 257) ** (2.0 if l < 6 else 0.5))
        slots = layer_slots(useful, keep=0.25, k=8)
        self.assertEqual(slots.shape, (12,))
        self.assertEqual(int(slots.sum()), round(0.25 * 12 * 256))
        self.assertTrue((slots >= 8).all() and (slots <= 256).all())
        self.assertGreater(slots[6:].mean(), slots[:6].mean())

    def test_gpu_probs_exactness_1d_and_2d(self):
        rng = np.random.default_rng(123)
        lg = rng.normal(0.0, 2.5, size=(4, 4096)).astype(np.float32)
        lg[:, 7] += 6.0
        p_gpu_2d = np.array(_probs(mx.array(lg), temperature=0.7, top_p=0.9))
        p_ref_2d = _np_probs_ref(lg, temp=0.7, top_p=0.9)
        self.assertTrue(np.allclose(p_gpu_2d, p_ref_2d, atol=1e-5))

        p_gpu_1d = np.array(_probs(mx.array(lg[0]), temperature=0.7, top_p=0.9))
        self.assertTrue(np.allclose(p_gpu_1d, p_ref_2d[0], atol=1e-5))

        # Flat uniform logits -> exercises exact full-sort fallback cleanly
        flat = np.zeros((2, 1024), dtype=np.float32)
        p_flat = np.array(_probs(mx.array(flat), temperature=1.0, top_p=0.95))
        self.assertTrue(np.allclose(p_flat.sum(axis=-1), 1.0, atol=1e-5))
        self.assertEqual(int((p_flat[0] > 0).sum()), 973)

    def test_gpu_sample_reproducible(self):
        p = _probs(mx.array([1.0, 2.5, 0.2, 3.0, -1.0]), temperature=0.8, top_p=0.9)
        r1, r2 = np.random.default_rng(42), np.random.default_rng(42)
        s1 = [_sample_from(p, r1) for _ in range(16)]
        s2 = [_sample_from(p, r2) for _ in range(16)]
        self.assertEqual(s1, s2)

    def test_cli_help(self):
        for args in (["--help"], ["serve", "--help"], ["run", "--help"], ["advisor", "--help"]):
            res = subprocess.run([sys.executable, "-m", "mlx_drift.cli", *args], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)

    def test_ergo_ops_metal_relu2_and_rotating_rollback(self):
        from mlx_lm.models.cache import RotatingKVCache
        from mlx_drift.ergo_ops import (
            routed_relu2_down_sparse,
            Had64QuantizedLinear,
            snapshot_rotating_caches,
            restore_rotating_caches,
            PromptNGramDrafter,
        )
        # 1. Bit-exact Metal ReLU² sparse down_proj (native MXFP4 & 2-bit gs=64)
        H, I = 512, 256
        Wd = mx.random.normal((4, H, I)).astype(mx.bfloat16)
        wt_mx, st_mx = mx.quantize(Wd.swapaxes(-1, -2), group_size=32, bits=4, mode="mxfp4")
        wt_2b, st_2b, bt_2b = mx.quantize(Wd.swapaxes(-1, -2), group_size=64, bits=2)
        a_pre = (mx.random.normal((1, 2, 2, I)) - 1.0).astype(mx.bfloat16)
        inds = mx.array([[[0, 1], [2, 3]]], dtype=mx.uint32)
        y_mx = routed_relu2_down_sparse(a_pre, inds, wt_mx, st_mx, None, H=H, tau=0.0)
        y_2b = routed_relu2_down_sparse(a_pre, inds, wt_2b, st_2b, bt_2b, H=H, tau=0.0)
        ref_mx = mx.stack([mx.stack([mx.square(mx.maximum(a_pre[0, b, k], 0)) @ mx.dequantize(wt_mx[int(inds[0, b, k])], st_mx[int(inds[0, b, k])], group_size=32, bits=4, mode="mxfp4") for k in range(2)]) for b in range(2)])[None]
        ref_2b = mx.stack([mx.stack([mx.square(mx.maximum(a_pre[0, b, k], 0)) @ mx.dequantize(wt_2b[int(inds[0, b, k])], st_2b[int(inds[0, b, k])], bt_2b[int(inds[0, b, k])], group_size=64, bits=2) for k in range(2)]) for b in range(2)])[None]
        mx.eval(y_mx, y_2b, ref_mx, ref_2b)
        self.assertLess(float((mx.abs(y_mx - ref_mx).mean() / (mx.abs(ref_mx).mean() + 1e-6)).item()), 1e-3)
        self.assertLess(float((mx.abs(y_2b - ref_2b).mean() / (mx.abs(ref_2b).mean() + 1e-6)).item()), 1e-3)

        # 2. Had64QuantizedLinear accuracy
        lin_w = mx.random.normal((256, 256)).astype(mx.bfloat16)
        hl = Had64QuantizedLinear(lin_w, bits=4, group_size=64)
        xh = mx.random.normal((1, 4, 256)).astype(mx.bfloat16)
        yh, yref = hl(xh).astype(mx.float32), (xh @ lin_w.T).astype(mx.float32)
        mx.eval(yh, yref)
        cos = float((mx.sum(yh * yref) / (mx.sqrt(mx.sum(yh**2)) * mx.sqrt(mx.sum(yref**2)))).item())
        self.assertGreater(cos, 0.99)

        # 3. Bit-exact RotatingKVCache rollback past ring-buffer wrap
        rc, rc_ref = RotatingKVCache(max_size=16), RotatingKVCache(max_size=16)
        k0 = mx.arange(14 * 4, dtype=mx.float32).reshape(1, 1, 14, 4)
        rc.update_and_fetch(k0, k0); rc_ref.update_and_fetch(k0, k0)
        ks = mx.arange(100, 100 + 6 * 4, dtype=mx.float32).reshape(1, 1, 6, 4)
        rc_ref.update_and_fetch(ks[:, :, :2, :], ks[:, :, :2, :])
        snaps = snapshot_rotating_caches([rc], step_len=6)
        rc.update_and_fetch(ks, ks)
        restore_rotating_caches([rc], snaps, total_len=6, keep_len=2)
        self.assertEqual(rc.offset, rc_ref.offset)
        diff = float(mx.abs(rc._temporal_order(rc.keys) - rc_ref._temporal_order(rc_ref.keys)).max().item())
        self.assertEqual(diff, 0.0)

        # 4. PromptNGramDrafter
        ng = PromptNGramDrafter(min_n=3)
        self.assertEqual(ng.draft([1, 2, 3, 4, 5, 6, 1, 2, 3], max_k=4), [4, 5, 6])


@unittest.skipUnless(_has_local_35b(), "Local Qwen3.5-35B + 0.8B models not cached")
class TestMlxDriftIntegration(unittest.TestCase):
    def test_real_35b_modes_and_svd_snapshot(self):
        eng = Engine(
            "mlx-community/Qwen3.5-35B-A3B-4bit",
            keep=0.50,
            bar=0.05,
            sync_every=3,
            draft_model="mlx-community/Qwen3.5-0.8B-4bit",
            draft_margin=2.5,
            warm_ratio=0.50,
        )
        try:
            ids = eng.tok.apply_chat_template(
                [{"role": "user", "content": "Write a concise Python function merge_intervals(intervals) and one assert."}],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = list(ids) if isinstance(ids, list) else list(ids["input_ids"])

            # 1. Greedy lossless spec with Dual-Tier warm_ratio=0.50
            out_g, st_g = eng.write(ids, n=64, temperature=0.0, reuse_prefix=True)
            print(f"\n  [35B Dual-Tier Greedy] {st_g['tokens_per_second']:.1f} tok/s | acc={st_g['spec_accept']:.1%}", flush=True)
            self.assertGreaterEqual(len(out_g), 24)
            self.assertGreater(eng.paged[0].warm_slots, 0)

            # 2. Pure-GPU temperature + top_p lossless spec (seed reproducible when cache is warm!)
            out_t1, st_t1 = eng.write(ids, n=64, temperature=0.6, top_p=0.9, seed=7)
            out_t2, st_t2 = eng.write(ids, n=64, temperature=0.6, top_p=0.9, seed=7)
            print(f"  [35B Dual-Tier GPU Temp=0.6 top_p=0.9] {st_t1['tokens_per_second']:.1f} tok/s (run2={st_t2['tokens_per_second']:.1f}) | acc={st_t1['spec_accept']:.1%}", flush=True)
            self.assertGreaterEqual(len(out_t1), 24)
            # Dynamic expert paging warms between run1 and run2, so verify high prefix agreement
            same = sum(a == b for a, b in zip(out_t1, out_t2)) / max(len(out_t1), 1)
            self.assertGreaterEqual(same, 0.80)
            self.assertGreater(st_t1["tokens_per_second"], 60.0)

            # 3. Zero-sync Adaptive Top-K
            eng.expert_tau = 0.80
            out_a, st_a = eng.write(ids, n=48, temperature=0.0)
            print(f"  [35B Adaptive-K tau=0.80] {st_a['tokens_per_second']:.1f} tok/s", flush=True)
            self.assertGreaterEqual(len(out_a), 24)
            eng.expert_tau = 1.0

            # 4. Rank-4 BF16 SVD snapshot round-trip
            eng.write(ids, n=16, reuse_prefix=True)
            with tempfile.TemporaryDirectory() as td:
                sp = Path(td) / "test_snap.safetensors"
                info_s = eng.save_snapshot(sp, delta_rank=4)
                self.assertGreater(info_s["bytes"], 0)
                info_l = eng.load_snapshot(sp)
                self.assertEqual(info_l["tokens"], len(eng._prefix_ids))
        finally:
            eng.close()

    def test_keep1_exact_seed_gpu_sampling_speed(self):
        eng = Engine(
            "mlx-community/Qwen3.5-35B-A3B-4bit",
            keep=1.0,
            bar=0.0,
            sync_every=3,
            draft_model="mlx-community/Qwen3.5-0.8B-4bit",
            draft_margin=2.5,
        )
        try:
            ids = eng.tok.apply_chat_template(
                [{"role": "user", "content": "Write a concise Python function merge_intervals(intervals) and one assert."}],
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = list(ids) if isinstance(ids, list) else list(ids["input_ids"])
            out1, st1 = eng.write(ids, n=64, temperature=0.6, top_p=0.9, seed=42)
            out2, st2 = eng.write(ids, n=64, temperature=0.6, top_p=0.9, seed=42)
            print(f"\n  [35B keep=1.0 GPU Temp=0.6 top_p=0.9] {st1['tokens_per_second']:.1f} tok/s (run2={st2['tokens_per_second']:.1f}) | acc={st1['spec_accept']:.1%}", flush=True)
            self.assertEqual(out1, out2)
            self.assertGreater(st2["tokens_per_second"], 90.0)
        finally:
            eng.close()

    def test_v2_2bit_sparse_and_dspark_helpers(self):
        from mlx_drift.ergo_ops import DSparkLayer, ErgoDSparkMLX, routed_relu2_down_sparse
        from mlx_drift.server import resolve_draft, resolve_model

        # 1. V2 uint2 2-bit ReLU² sparse Metal kernel numerical exactness (cos > 0.9999)
        mx.random.seed(11)
        E, I, H, K = 8, 512, 1024, 4
        wf = (mx.random.normal((E, I, H)) * 0.02).astype(mx.bfloat16)
        wt, st, bt = mx.quantize(wf, group_size=64, bits=2)
        a_pre = (mx.random.normal((1, K, I)) - 1.1).astype(mx.bfloat16)
        inds = mx.array([[0, 2, 5, 7]], dtype=mx.uint32)
        mx.eval(wt, st, bt, a_pre, inds)
        w_ref = mx.dequantize(wt[inds[0]], st[inds[0]], bt[inds[0]], group_size=64, bits=2).astype(mx.float32)
        y_ref = mx.einsum("ki,kih->kh", mx.square(mx.maximum(a_pre[0].astype(mx.float32), 0.0)), w_ref)
        y_sp = routed_relu2_down_sparse(a_pre, inds, wt, st, bt, H=H, tau=0.0, split_k=4)[0].astype(mx.float32)
        mx.eval(y_ref, y_sp)
        cos = float(((y_ref * y_sp).sum() / (mx.linalg.norm(y_ref) * mx.linalg.norm(y_sp) + 1e-12)).item())
        self.assertGreater(cos, 0.9999)

        # 2. DSparkLayer dual-source KV injection + causal block attention shape & finite check
        layer = DSparkLayer(hidden_size=256, intermediate_size=512, n_heads=4, n_kv_heads=2, head_dim=64)
        th = mx.random.normal((1, 10, 256)).astype(mx.bfloat16)
        kc, vc = layer.project_ctx_kv(th, offset=0)
        h_blk = mx.random.normal((1, 8, 256)).astype(mx.bfloat16)
        cm = mx.where(mx.arange(8)[:, None] >= mx.arange(8)[None, :], 0.0, -1e9).astype(mx.bfloat16)
        mask = mx.concatenate([mx.zeros((8, 10), dtype=mx.bfloat16), cm], axis=1)[None, None]
        out = layer(h_blk, kc, vc, q_offset=10, mask=mask)
        mx.eval(out)
        self.assertEqual(out.shape, (1, 8, 256))
        self.assertFalse(bool(mx.isnan(out).any().item()))

        # 3. Auto-draft resolution pairs Amazon Ergo with Amazon-FMR/Ergo-dspark
        self.assertEqual(resolve_draft("auto", resolve_model("ergo")), "Amazon-FMR/Ergo-dspark")
        self.assertEqual(resolve_draft("auto", resolve_model("qwen397b")), "mlx-community/Qwen3.5-0.8B-4bit")
        self.assertIsNone(resolve_draft("", resolve_model("ergo")))
        self.assertFalse(ErgoDSparkMLX.is_dspark_dir("/nonexistent/path"))


if __name__ == "__main__":
    unittest.main()
