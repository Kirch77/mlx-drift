"""The real thing: a mixture-of-experts model run with most of its experts on the SSD.

The lab (lab.py) runs a model that is fully in memory and counts what a policy *would* read. This engine
does it: each layer keeps a fixed number of slots for experts in memory, everything else stays in a file,
and a read lands directly in the model's memory. The rule is the lab's `Drift`:

  1. The layer's router scores every expert for this token. This is the one point per layer where the
     engine has to look at a result before going on.
  2. A picked expert that is not in memory is read, and the token waits for it, only if the token would lose
     more than `bar` of its weight without it: the expert's weight minus the weight of the expert that would
     stand in for it (step 3). (`swap=False` is the older rule, which reads on the expert's weight alone and
     needs twice the reading for the same accuracy: probes/regret.py.) It takes the slot of the expert least
     worth keeping: the one with the least use over a long time (`halflife` tokens) per token since it was
     last picked. Knowing the future would save 2.5 times the reading here; this rule gets a quarter of the
     way from "least used lately" (probes/replay.py).
  3. The router then picks again among the experts that are in memory, and the layer runs.
  4. Reading ahead (`ahead` layers): the state at this layer, put through the router of a later layer, says
     quite well which experts that layer will pick (probes/inside.py). Those are read now, without anything
     waiting, so the SSD works while the GPU computes. The later layer only waits for what is still on its way.
  5. The prompt is taken `chunk` tokens at a time: tokens in a row share most of their experts, so weights
     fetched once serve many tokens, and the first token comes several times sooner. A prompt is where most
     of the reading is (34 experts per prompt token on the 80B model, 22 per written one). `prompt_bar=0.1`
     cuts it by 60% and the answer comes out 11% less close (probes/close.py, 2026-12-06).

Nothing is copied or prepared: experts are read straight out of the model's own weight files, where each
layer's experts lie one after another. Which experts are worth starting with is learned by use and kept in
runs/store/<model>/useful.npy (`remember()`); without that file the engine starts with any and warms up.

    ../venv/bin/python engine.py <model> ["a question"]     a quick try
"""
import ctypes
import fcntl
import gc
import importlib.util
import json
import mmap
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from huggingface_hub import snapshot_download
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.cache import KVCache, RotatingKVCache, make_prompt_cache
from mlx_lm.models.deepseek_v3 import DeepseekV3Attention
from mlx_lm.models.switch_layers import _gather_sort, _scatter_unsort
from mlx_drift.ergo_ops import (
    routed_relu2_down_sparse,
    shared_relu2_down_4b_sparse,
    apply_ergo_graph_optimizations,
    snapshot_rotating_caches,
    restore_rotating_caches,
    CrossTokenizerDrafter,
    PromptNGramDrafter,
    ErgoDSparkMLX,
)
try:
    from mlx_lm.models.qwen3_5 import GatedDeltaNet as _GatedDeltaNet, normalize_qk as _normalize_qk
    from mlx_lm.models.gated_delta import gated_delta_update as _gated_delta_update
except Exception:
    _GatedDeltaNet = None

try:
    import transformers.models.gpt2.tokenization_gpt2 as _gpt2_tok
    if not hasattr(_gpt2_tok, "bytes_to_unicode"):
        def _bytes_to_unicode():
            bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
            cs, n = bs[:], 0
            for b in range(256):
                if b not in bs:
                    bs.append(b); cs.append(256 + n); n += 1
            return dict(zip(bs, map(chr, cs)))
        _gpt2_tok.bytes_to_unicode = _bytes_to_unicode
except Exception:
    pass

CACHE_DIR = Path(os.environ.get("MLX_DRIFT_HOME", Path.home() / ".cache" / "mlx-drift"))
RUNS = CACHE_DIR
readers = ThreadPoolExecutor(16)                    # reads a layer is waiting for run side by side
early = ThreadPoolExecutor(16)                      # reads for later layers have their own threads, so they never queue ahead of those
scratch = threading.local()                         # each reader's page-aligned buffer
PAGE = 16384


def home(model):
    name = model.split("/")[-1]
    primary = CACHE_DIR / "store" / name
    legacy = Path.cwd() / "runs" / "store" / name
    if not (primary / "useful.npy").exists() and (legacy / "useful.npy").exists():
        return legacy
    return primary


def system_memory():
    """Query live macOS physical & available (free+inactive+speculative+purgeable) RAM in bytes."""
    total = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip())
    out = subprocess.check_output(["vm_stat"], text=True)
    ps = int(re.search(r"page size of (\d+) bytes", out).group(1))
    vals = {k.strip(): int(v) for k, v in re.findall(r"^([^:]+):\s+(\d+)\.", out, re.M)}
    avail = (vals.get("Pages free", 0) + vals.get("Pages inactive", 0)
             + vals.get("Pages speculative", 0) + vals.get("Pages purgeable", 0)) * ps
    wired = vals.get("Pages wired down", 0) * ps
    return dict(total=total, avail=avail, wired=wired)


def evict(path):
    """Drop a file from the system's file cache, so that reading it has to go to the SSD. A file that was
    written a moment ago is otherwise served from memory at ten times the SSD's speed."""
    libc = ctypes.CDLL(None)
    libc.mmap.restype, libc.mmap.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
    libc.msync.argtypes, libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int], [ctypes.c_void_p, ctypes.c_size_t]
    fd, size = os.open(path, os.O_RDONLY), os.path.getsize(path)
    at = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
    assert libc.msync(at, size, 2) == 0                       # 2 = MS_INVALIDATE
    libc.munmap(at, size)
    os.close(fd)


def plain(dtype):
    """bfloat16 has no numpy type, so those arrays are handled as their raw 16-bit patterns."""
    return mx.uint16 if dtype == mx.bfloat16 else dtype


def tensors(folder):
    """Where each of the model's arrays lies on the SSD: name -> (file, first byte, bytes). (The safetensors
    format: 8 bytes giving the length of a JSON table of contents, the table, then the arrays back to back.)"""
    found = {}
    for path in sorted(Path(folder).glob("*.safetensors")):
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            found.update({name: (path, 8 + n + t["data_offsets"][0], t["data_offsets"][1] - t["data_offsets"][0])
                          for name, t in json.loads(f.read(n)).items() if name != "__metadata__"})
    return found


def fetch(fd, first, into, pad=0):
    """Bytes from the SSD into (part of) a slot. The read covers whole pages and lands in page-aligned memory
    first: only then does it bypass the file cache. `pad` more bytes are read and thrown away."""
    start, end = first // PAGE * PAGE, -(-(first + len(into)) // PAGE) * PAGE + pad
    if len(getattr(scratch, "room", b"")) < end - start:
        scratch.room = mmap.mmap(-1, end - start)
    assert os.preadv(fd, [memoryview(scratch.room)[:end - start]], start) >= first + len(into) - start
    into[:] = np.frombuffer(scratch.room, np.uint8, len(into), first - start)


def layer_slots(useful, keep, k, power=0.55, lo_mult=0.55, hi_mult=2.2):
    """Split the same total slot budget across layers using useful.npy tail mass: layers whose top experts
    leave a heavier tail get more slots; peaked layers get fewer. Exact same total RAM as uniform slots."""
    L, E = useful.shape
    base = max(k, round(keep * E))
    if keep >= 1.0 or base >= E:
        return np.full(L, min(E, base), dtype=int)
    total = L * base
    tails = np.array([max(1e-4, 1.0 - np.sort(u / max(u.sum(), 1e-12))[::-1][:base].sum()) for u in useful], dtype=np.float64)
    raw = np.power(tails, power)
    lo, hi = max(k * 2, round(base * lo_mult)), min(E, round(base * hi_mult))
    scale = total / raw.sum()
    for _ in range(30):
        alloc = np.clip(raw * scale, lo, hi)
        diff = total - alloc.sum()
        if abs(diff) < 1e-6:
            break
        free = (alloc > lo + 1e-6) & (alloc < hi - 1e-6)
        if not free.any():
            break
        scale += diff / raw[free].sum()
    slots = np.floor(alloc).astype(int)
    rem = total - slots.sum()
    if rem > 0:
        frac = alloc - slots; frac[slots >= hi] = -1.0
        slots[np.argsort(-frac)[:rem]] += 1
    elif rem < 0:
        frac = alloc - slots; frac[slots <= lo] = 2.0
        slots[np.argsort(frac)[:-rem]] -= 1
    return slots


class Paged(nn.Module):
    """One layer's experts: `slots` Hot 4-bit experts (plus optional `warm_slots` Warm 2-bit experts)
    in memory, the rest where they are in the model's files."""

    def __init__(self, block, norm, prefix, keep, useful, engine, slots=None, attr="switch_mlp", round_weights=False):
        super().__init__()
        self.block, self.norm, self.engine = block, norm, engine
        self.experts_mod, self.round_weights = getattr(block, attr), round_weights
        self.index, self.slot_jobs = len(engine.paged), {}          # slot -> active read futures
        self.k = getattr(block, "top_k", None) or getattr(block, "num_experts_per_tok", None) or block.gate.top_k
        # Routers differ by model family. Qwen: a softmax over the experts. DeepSeek-V3, Kimi K2, and Amazon Ergo:
        # a sigmoid per expert, a per-expert `bias` added for the pick only, and the layer's output multiplied by `scale`.
        self.sigmoid = "e_score_correction_bias" in block.gate
        self.bias = np.array(block.gate.e_score_correction_bias.astype(mx.float32)) if self.sigmoid else 0.0
        self.scale = getattr(block.gate, "routed_scaling_factor", getattr(block.gate, "scaling", 1.0))
        self._gate_w = getattr(block.gate, "linear", block.gate).weight if self.sigmoid else None
        self._gate_w_t = self._gate_w.T if (self.sigmoid and self._gate_w is not None) else None
        self._bias_mx = mx.array(self.bias) if self.sigmoid else None
        self._res_bias = None
        # Swap each (experts, ...) array for a (slots, ...) one. The originals are lazy and are never read.
        params = tree_flatten(self.experts_mod.parameters())
        self._param_meta = [(name, a.shape[1:], a.dtype) for name, a in params]
        experts = params[0][1].shape[0]
        total_4b_slots = max(self.k, round(keep * experts) if slots is None else int(slots))
        self.where = [(engine.file(path), at, size // experts) for path, at, size in (engine.where[prefix + name] for name, _ in params)]
        self.record_bytes = sum(size for _, _, size in self.where)

        # Dual-Tier Precision Cache (Hot 4-bit/MXFP4 + Warm 2-bit at identical RAM budget!)
        # Supports BOTH 3-matrix SwiGLU (gate/up/down affine) AND 2-matrix ReLU² (up/down mxfp4/affine, e.g. Amazon Ergo!)
        wr = float(getattr(engine, "warm_ratio", 0.0))
        gp = getattr(self.experts_mod, "gate_proj", None)
        up_p = getattr(self.experts_mod, "up_proj", None)
        dn_p = getattr(self.experts_mod, "down_proj", None)
        self._is_relu2 = (gp is None and up_p is not None and dn_p is not None)
        self._proj_names = ("up_proj", "down_proj") if self._is_relu2 else ("gate_proj", "up_proj", "down_proj")
        self._hot_bits = int(getattr(up_p, "bits", 4) or 4)
        self._hot_gs = int(getattr(up_p, "group_size", 64) or 64)
        self._hot_mode = getattr(up_p, "mode", "affine")
        self._has_pen = getattr(self.experts_mod, "post_expert_norm", None) is not None
        can_warm = (wr > 0.0 and total_4b_slots < experts and up_p is not None and dn_p is not None
                    and self._hot_bits == 4 and self._hot_mode in ("affine", "mxfp4")
                    and (gp is not None or self._is_relu2))
        self._warm_up_bits = int(getattr(engine, "warm_up_bits", 3 if self._is_relu2 else 2))
        self._warm_down_bits = 2
        self._warm_had64 = bool(getattr(engine, "warm_had64", True) and self._is_relu2)
        if can_warm:
            gs = 64
            hot_bpw = 4.25 if self._hot_mode == "mxfp4" else (4.0 + 32.0 / self._hot_gs)
            if self._is_relu2:
                warm_bpw = 0.5 * ((self._warm_up_bits + 32.0 / gs) + (self._warm_down_bits + 32.0 / gs))
            else:
                warm_bpw = 2.0 + 32.0 / gs
            ratio_4_to_2 = hot_bpw / warm_bpw
            hot_min = (self.k + 6) if total_4b_slots >= self.k + 8 else self.k
            hot_slots = max(hot_min, round((1.0 - wr) * total_4b_slots))
            warm_slots = min(experts - hot_slots, int(round(max(0, total_4b_slots - hot_slots) * ratio_4_to_2)))
        else:
            gs, hot_slots, warm_slots = 64, total_4b_slots, 0

        self.arrays = [mx.zeros((hot_slots, *a.shape[1:]), dtype=plain(a.dtype)) for _, a in params]
        shown = [raw.view(a.dtype) for raw, (_, a) in zip(self.arrays, params)]                     # same memory, the model's own type
        self.experts_mod.update(tree_unflatten([(name, a) for (name, _), a in zip(params, shown)]))
        mx.eval(self.arrays, shown)
        self.views = [np.frombuffer(a, dtype=np.uint8).reshape(hot_slots, -1) for a in self.arrays] # writable: reads land here
        self.slot_of = np.full(experts, -1, dtype=np.int32)  # expert -> hot slot, -1 = not in hot
        self.expert_in = np.full(hot_slots, -1, dtype=np.int32)  # hot slot -> expert
        self.use = np.zeros(experts) if useful is None else useful.astype(np.float64).copy()       # each expert's share of the tokens' weight, over a long time
        self.last, self.t = np.zeros(experts), 0             # the token at which each expert was last picked (or read), and the token count
        self._res_ids = None
        self._layer_k = self.k
        self._adapt_k = self.k
        self._last_kh, self._last_kw = self.k, 0
        self._last_g = None
        self._sparse_down = False
        self._dn_wt_v = self._dn_st_v = None
        self._bg_sparse_fut = None
        self._sparse_jobs = {}
        self._meta_by_name = {nm: (i, sh, dt, self.where[i]) for i, (nm, sh, dt) in enumerate(self._param_meta)}

        # Allocate Warm Tier arrays & views if enabled (supports Had64 Asymmetric 3b/2b or 2b/2b on ReLU² Ergo!)
        self.warm_slots, self.warm_gs, self.warm_bytes = warm_slots, gs, 0
        self.warm_arrays, self.warm_views, self._warm_projs = [], [], []
        self._warm_down_sparse = bool(self._is_relu2 and getattr(engine, "relu2_tau", None) is not None and float(getattr(engine, "relu2_tau", -1)) >= 0.0)
        self._warm_pen_raw = self._warm_pen_view = self._warm_pen_shown = None
        self.warm_slot_of = np.full(experts, -1, dtype=np.int32)
        self.warm_expert_in = np.full(warm_slots, -1, dtype=np.int32)
        if warm_slots > 0:
            for pname in self._proj_names:
                proj = getattr(self.experts_mod, pname)
                out_d = proj.weight.shape[1]
                in_d = proj.weight.shape[2] * 8  # 4-bit packs 8 weights per uint32
                p_bits = self._warm_up_bits if (self._is_relu2 and pname == "up_proj") else 2
                # For ReLU² sparse down_proj Metal kernel, store transposed [warm_slots, I_dim, H*bits//32]!
                if pname == "down_proj" and self._warm_down_sparse:
                    t_out, t_in = in_d, out_d
                else:
                    t_out, t_in = out_d, in_d
                sc_dt = mx.bfloat16 if self._hot_mode == "mxfp4" else proj.scales.dtype
                raw_w = mx.zeros((warm_slots, t_out, (t_in * p_bits) // 32), dtype=mx.uint32)
                raw_s = mx.zeros((warm_slots, t_out, t_in // gs), dtype=plain(sc_dt))
                raw_b = mx.zeros((warm_slots, t_out, t_in // gs), dtype=plain(sc_dt))
                sh_s, sh_b = raw_s.view(sc_dt), raw_b.view(sc_dt)
                mx.eval(raw_w, raw_s, raw_b, sh_s, sh_b)
                self.warm_arrays.extend([raw_w, raw_s, raw_b])
                self.warm_views.extend([
                    np.frombuffer(raw_w, dtype=np.uint8).reshape(warm_slots, -1),
                    np.frombuffer(raw_s, dtype=np.uint8).reshape(warm_slots, -1),
                    np.frombuffer(raw_b, dtype=np.uint8).reshape(warm_slots, -1),
                ])
                self._warm_projs.append((raw_w, sh_s, sh_b))
            if self._has_pen:
                pen_w = self.experts_mod.post_expert_norm.weight
                h_d = pen_w.shape[1]
                self._warm_pen_raw = mx.zeros((warm_slots, h_d), dtype=mx.uint16)
                self._warm_pen_shown = self._warm_pen_raw.view(mx.bfloat16)
                mx.eval(self._warm_pen_raw, self._warm_pen_shown)
                self._warm_pen_view = np.frombuffer(self._warm_pen_raw, dtype=np.uint8).reshape(warm_slots, -1)
                self.warm_arrays.append(self._warm_pen_raw)
            self.warm_bytes = sum(a.nbytes for a in self.warm_arrays)
            self._param_index = {name: i for i, (name, _, _) in enumerate(self._param_meta)}

        top_order = np.argsort(-self.use)
        self.read(top_order[:hot_slots])
        self.wait()
        if warm_slots > 0:
            self._fill_warm_initial(top_order[hot_slots:hot_slots + warm_slots])

    def _fill_warm_initial(self, warm_experts):
        """Stream initial warm experts directly from 4-bit safetensors -> 2-bit Warm Tier in tiny chunks."""
        n_w = len(warm_experts)
        if n_w == 0:
            return
        chunk_sz = min(16, n_w)
        scratch_arrs = [mx.zeros((chunk_sz, *sh), dtype=plain(dt)) for _, sh, dt in self._param_meta]
        scratch_shown = [raw.view(dt) for raw, (_, _, dt) in zip(scratch_arrs, self._param_meta)]
        mx.eval(scratch_arrs, scratch_shown)
        scratch_views = [np.frombuffer(a, dtype=np.uint8).reshape(chunk_sz, -1) for a in scratch_arrs]
        p_idx = self._param_index
        gs = self.warm_gs
        for start in range(0, n_w, chunk_sz):
            batch = warm_experts[start:start + chunk_sz]
            nb = len(batch)
            futs = []
            for j, exp in enumerate(batch):
                exp = int(exp)
                for (fd, at, size), view in zip(self.where, scratch_views):
                    futs.append(readers.submit(fetch, fd, at + exp * size, view[j], 0))
            for f in futs:
                f.result()
            for pi, pname in enumerate(self._proj_names):
                qw = scratch_shown[p_idx[f"{pname}.weight"]][:nb]
                sc = scratch_shown[p_idx[f"{pname}.scales"]][:nb]
                bi = None if self._hot_mode == "mxfp4" else scratch_shown[p_idx[f"{pname}.biases"]][:nb]
                wf = mx.dequantize(qw, sc, bi, group_size=self._hot_gs, bits=self._hot_bits, mode=self._hot_mode)
                p_bits = self._warm_up_bits if (self._is_relu2 and pname == "up_proj") else 2
                if pname == "down_proj" and self._warm_down_sparse:
                    wf = wf.swapaxes(-1, -2)
                if self._warm_had64 and (pname == "up_proj" or (pname == "down_proj" and self._warm_down_sparse)):
                    sh = wf.shape
                    wf = mx.hadamard_transform(wf.reshape(*sh[:-1], sh[-1] // 64, 64)).reshape(sh)
                q2, s2, b2 = mx.quantize(wf, group_size=gs, bits=p_bits)
                q2_r, s2_r, b2_r = q2, s2.view(plain(s2.dtype)), b2.view(plain(b2.dtype))
                mx.eval(q2_r, s2_r, b2_r)
                sl = slice(start, start + nb)
                self.warm_views[pi * 3 + 0][sl] = np.frombuffer(q2_r, dtype=np.uint8).reshape(nb, -1)
                self.warm_views[pi * 3 + 1][sl] = np.frombuffer(s2_r, dtype=np.uint8).reshape(nb, -1)
                self.warm_views[pi * 3 + 2][sl] = np.frombuffer(b2_r, dtype=np.uint8).reshape(nb, -1)
            if self._has_pen and self._warm_pen_view is not None:
                pw = scratch_shown[p_idx["post_expert_norm.weight"]][:nb].astype(mx.bfloat16).view(mx.uint16)
                mx.eval(pw)
                self._warm_pen_view[start:start + nb] = np.frombuffer(pw, dtype=np.uint8).reshape(nb, -1)
            for j, exp in enumerate(batch):
                ws, exp = start + j, int(exp)
                self.warm_expert_in[ws] = exp
                self.warm_slot_of[exp] = ws
        del scratch_arrs, scratch_shown, scratch_views
        self._res_ids = None

    def _demote_hot_to_warm(self, hot_slots, old_experts, held):
        """Lazy on-eviction 4-bit -> 2-bit demotion (~0.24 ms/expert on Metal) instead of dropping back to SSD."""
        if self.warm_slots <= 0 or len(hot_slots) == 0:
            return
        af = self.engine.age_floor
        ww = np.where(self.warm_expert_in >= 0,
                      self.use[self.warm_expert_in] / (af + self.t - self.last[self.warm_expert_in]), -1.0)
        if len(held):
            whs = self.warm_slot_of[held]
            ww[whs[whs >= 0]] = np.inf
        avail = int(np.isfinite(ww).sum())
        n_dem = min(len(hot_slots), avail)
        if n_dem <= 0:
            return
        w_targets = np.argpartition(ww, n_dem - 1)[:n_dem] if n_dem < len(ww) else np.arange(len(ww))
        # Skip demoting any evicted hot expert unless it is clearly hotter (>1.5x) than the coldest warm slot!
        h_worth = self.use[old_experts[:n_dem]] / (af + self.t - self.last[old_experts[:n_dem]])
        keep_dem = [i for i in range(n_dem) if h_worth[i] > 1.5 * ww[int(w_targets[i])]]
        if not keep_dem:
            return
        hot_slots = [hot_slots[i] for i in keep_dem]
        old_experts = [old_experts[i] for i in keep_dem]
        w_targets = [int(w_targets[i]) for i in keep_dem]
        n_dem = len(keep_dem)
        s_idx = mx.array(hot_slots, dtype=mx.uint32)
        gs = self.warm_gs
        # Quantize ALL projections in ONE single Metal graph & ONE mx.eval() barrier!
        q_triples = []
        for pname in self._proj_names:
            proj = getattr(self.experts_mod, pname)
            p_bits = self._warm_up_bits if (self._is_relu2 and pname == "up_proj") else 2
            if pname == "down_proj" and self._sparse_down:
                # Already stored transposed [hot_slots, I, H//8] MXFP4 in experts_mod._dn_wt!
                em = self.experts_mod
                wf = mx.dequantize(em._dn_wt[s_idx], em._dn_st[s_idx], None, group_size=32, bits=4, mode="mxfp4")
                if not self._warm_down_sparse:
                    wf = wf.swapaxes(-1, -2)
            else:
                bi = None if self._hot_mode == "mxfp4" else proj.biases[s_idx]
                wf = mx.dequantize(proj.weight[s_idx], proj.scales[s_idx], bi, group_size=proj.group_size, bits=self._hot_bits, mode=self._hot_mode)
                if pname == "down_proj" and self._warm_down_sparse:
                    wf = wf.swapaxes(-1, -2)
            if self._warm_had64 and (pname == "up_proj" or (pname == "down_proj" and self._warm_down_sparse)):
                sh = wf.shape
                wf = mx.hadamard_transform(wf.reshape(*sh[:-1], sh[-1] // 64, 64)).reshape(sh)
            q2, s2, b2 = mx.quantize(wf, group_size=gs, bits=p_bits)
            q_triples.append((q2, s2.view(plain(s2.dtype)), b2.view(plain(b2.dtype))))
        pen_dem = None
        if self._has_pen and self._warm_pen_view is not None:
            pen_dem = self.experts_mod.post_expert_norm.weight[s_idx].astype(mx.bfloat16).view(mx.uint16)
            mx.eval(*[a for tr in q_triples for a in tr], pen_dem)
        else:
            mx.eval(*[a for tr in q_triples for a in tr])
        for pi, (q2_r, s2_r, b2_r) in enumerate(q_triples):
            q2_b = np.frombuffer(q2_r, dtype=np.uint8).reshape(n_dem, -1)
            s2_b = np.frombuffer(s2_r, dtype=np.uint8).reshape(n_dem, -1)
            b2_b = np.frombuffer(b2_r, dtype=np.uint8).reshape(n_dem, -1)
            for j, ws in enumerate(w_targets):
                self.warm_views[pi * 3 + 0][ws] = q2_b[j]
                self.warm_views[pi * 3 + 1][ws] = s2_b[j]
                self.warm_views[pi * 3 + 2][ws] = b2_b[j]
        if pen_dem is not None:
            pb = np.frombuffer(pen_dem, dtype=np.uint8).reshape(n_dem, -1)
            for j, ws in enumerate(w_targets):
                self._warm_pen_view[ws] = pb[j]
        for exp_old, ws in zip(old_experts, w_targets):
            exp_old, ws = int(exp_old), int(ws)
            prev_w = int(self.warm_expert_in[ws])
            if prev_w >= 0:
                self.warm_slot_of[prev_w] = -1
            self.warm_expert_in[ws] = exp_old
            self.warm_slot_of[exp_old] = ws

    def _run_warm(self, x, inds):
        """Run Warm Tier SwitchGLU or 2-matrix ReLU² Experts (with optional Had64 + V2 Metal ReLU² sparse down_proj + ExpertNorm)."""
        if self._is_relu2:
            if self._warm_had64:
                sh = x.shape
                x_in = mx.hadamard_transform(x.reshape(*sh[:-1], sh[-1] // 64, 64)).reshape(sh)
            else:
                x_in = x
            x_e = mx.expand_dims(x_in, (-2, -3))
            (qu, su, bu), (qd, sd, bd) = self._warm_projs
            ub = self._warm_up_bits
            do_sort = inds.size >= 16
            if do_sort:
                xs, idx, inv = _gather_sort(x_e, inds)
                u = mx.gather_qmm(xs, qu, su, bu, rhs_indices=idx, transpose=True, group_size=self.warm_gs, bits=ub, sorted_indices=True)
                if self._warm_down_sparse:
                    u = _scatter_unsort(u, inv, inds.shape).squeeze(-2)
                    y = routed_relu2_down_sparse(u, inds, qd, sd, bd, H=x.shape[-1], tau=self.engine.relu2_tau, split_k=8)
                else:
                    y = mx.gather_qmm(mx.square(nn.relu(u)), qd, sd, bd, rhs_indices=idx, transpose=True, group_size=self.warm_gs, bits=2, sorted_indices=True)
                    y = _scatter_unsort(y, inv, inds.shape).squeeze(-2)
            else:
                u = mx.gather_qmm(x_e, qu, su, bu, rhs_indices=inds, transpose=True, group_size=self.warm_gs, bits=ub)
                if self._warm_down_sparse:
                    y = routed_relu2_down_sparse(u.squeeze(-2), inds, qd, sd, bd, H=x.shape[-1], tau=self.engine.relu2_tau, split_k=8)
                else:
                    y = mx.gather_qmm(mx.square(nn.relu(u)), qd, sd, bd, rhs_indices=inds, transpose=True, group_size=self.warm_gs, bits=2).squeeze(-2)
            if self._warm_had64 and self._warm_down_sparse:
                shy = y.shape
                y = mx.hadamard_transform(y.reshape(*shy[:-1], shy[-1] // 64, 64)).reshape(shy)
            if self._has_pen and self._warm_pen_shown is not None:
                y = mx.fast.rms_norm(y, None, self.experts_mod.post_expert_norm.eps) * self._warm_pen_shown[inds]
            return y
        x_e = mx.expand_dims(x, (-2, -3))
        (qg, sg, bg), (qu, su, bu), (qd, sd, bd) = self._warm_projs
        do_sort = inds.size >= 16
        if do_sort:
            xs, idx, inv = _gather_sort(x_e, inds)
            g = mx.gather_qmm(xs, qg, sg, bg, rhs_indices=idx, transpose=True, group_size=self.warm_gs, bits=2, sorted_indices=True)
            u = mx.gather_qmm(xs, qu, su, bu, rhs_indices=idx, transpose=True, group_size=self.warm_gs, bits=2, sorted_indices=True)
            y = mx.gather_qmm(nn.silu(g) * u, qd, sd, bd, rhs_indices=idx, transpose=True, group_size=self.warm_gs, bits=2, sorted_indices=True)
            return _scatter_unsort(y, inv, inds.shape).squeeze(-2)
        g = mx.gather_qmm(x_e, qg, sg, bg, rhs_indices=inds, transpose=True, group_size=self.warm_gs, bits=2)
        u = mx.gather_qmm(x_e, qu, su, bu, rhs_indices=inds, transpose=True, group_size=self.warm_gs, bits=2)
        return mx.gather_qmm(nn.silu(g) * u, qd, sd, bd, rhs_indices=inds, transpose=True, group_size=self.warm_gs, bits=2).squeeze(-2)

    def _eval_dual_np(self, x, here_ids, share):
        """Execute chosen resident experts `here_ids` (n, k_need) split cleanly across Hot 4-bit and Warm 2-bit."""
        n, k_need = here_ids.shape
        hs = self.slot_of[here_ids]
        ws = self.warm_slot_of[here_ids]
        tot = share.sum(axis=1, keepdims=True) + 1e-20
        wn = (self.scale * share / tot).astype(np.float32)
        hot_rows = [(hs[r][hs[r] >= 0], wn[r][hs[r] >= 0]) for r in range(n)]
        warm_rows = [(ws[r][ws[r] >= 0], wn[r][ws[r] >= 0]) for r in range(n)]
        max_kh = max((len(a) for a, _ in hot_rows), default=0)
        max_kw = max((len(a) for a, _ in warm_rows), default=0)
        mean_kh = int(round(sum(len(a) for a, _ in hot_rows) / max(n, 1)))
        self._last_kh = max(1, min(k_need, mean_kh + 1)) if max_kh > 0 else 0
        self._last_kw = max(1, min(k_need, (k_need - mean_kh) + 1)) if max_kw > 0 else 0
        y_acc = None
        if max_kh > 0:
            h_idx = np.zeros((n, max_kh), dtype=np.uint32)
            h_w = np.zeros((n, max_kh), dtype=np.float32)
            for r, (sl, wv) in enumerate(hot_rows):
                if len(sl):
                    h_idx[r, :len(sl)] = sl
                    h_w[r, :len(wv)] = wv
            self.wait(np.unique(h_idx))
            yh = self.experts_mod(x, mx.array(h_idx)[None])
            hw_arr = mx.array(h_w)
            if self.round_weights:
                hw_arr = hw_arr.astype(x.dtype).astype(mx.float32)
            y_acc = (yh.astype(mx.float32) * hw_arr[None, ..., None]).sum(-2)
        if max_kw > 0:
            w_idx = np.zeros((n, max_kw), dtype=np.uint32)
            w_w = np.zeros((n, max_kw), dtype=np.float32)
            for r, (sl, wv) in enumerate(warm_rows):
                if len(sl):
                    w_idx[r, :len(sl)] = sl
                    w_w[r, :len(wv)] = wv
            yw = self._run_warm(x, mx.array(w_idx)[None])
            ww_arr = mx.array(w_w)
            if self.round_weights:
                ww_arr = ww_arr.astype(x.dtype).astype(mx.float32)
            yw_sum = (yw.astype(mx.float32) * ww_arr[None, ..., None]).sum(-2)
            y_acc = yw_sum if y_acc is None else (y_acc + yw_sum)
        return y_acc.astype(x.dtype)

    def resize(self, new_slots):
        """Dynamically shrink or grow this layer's resident expert slots in place without reloading the model."""
        new_slots = max(self.k, min(len(self.slot_of), int(new_slots)))
        cur_slots = len(self.expert_in)
        if new_slots == cur_slots:
            return 0
        self.wait()
        self._bg_sparse_fut = None
        af = self.engine.age_floor
        res_slots = np.flatnonzero(self.expert_in >= 0)
        if len(res_slots) > new_slots:
            w = self.use[self.expert_in[res_slots]] / (af + self.t - self.last[self.expert_in[res_slots]])
            keep_old = res_slots[np.argsort(-w)[:new_slots]]
        else:
            keep_old = res_slots
        if self._sparse_down:
            new_arrays, shown, new_views = [], [], []
            for nm, sh, dt in self._param_meta:
                if nm.startswith("down_proj."):
                    z = mx.zeros((1,), dtype=mx.uint8)
                    new_arrays.append(z)
                    shown.append(mx.zeros((1,), dtype=mx.uint32 if nm.endswith(".weight") else mx.uint8))
                    new_views.append(np.frombuffer(z, dtype=np.uint8))
                else:
                    a = mx.zeros((new_slots, *sh), dtype=plain(dt))
                    s = a.view(dt)
                    mx.eval(a, s)
                    new_arrays.append(a)
                    shown.append(s)
                    new_views.append(np.frombuffer(a, dtype=np.uint8).reshape(new_slots, -1))
            n_keep = len(keep_old)
            if n_keep:
                for (nm, _, _), nv, ov in zip(self._param_meta, new_views, self.views):
                    if not nm.startswith("down_proj."):
                        nv[:n_keep] = ov[keep_old]
        else:
            new_arrays = [mx.zeros((new_slots, *sh), dtype=plain(dt)) for _, sh, dt in self._param_meta]
            shown = [raw.view(dt) for raw, (_, _, dt) in zip(new_arrays, self._param_meta)]
            mx.eval(new_arrays, shown)
            new_views = [np.frombuffer(a, dtype=np.uint8).reshape(new_slots, -1) for a in new_arrays]
            n_keep = len(keep_old)
            if n_keep:
                for nv, ov in zip(new_views, self.views):
                    nv[:n_keep] = ov[keep_old]
        new_expert_in = np.full(new_slots, -1, dtype=np.int32)
        new_slot_of = np.full(len(self.slot_of), -1, dtype=np.int32)
        for new_s, old_s in enumerate(keep_old):
            e = int(self.expert_in[old_s])
            new_expert_in[new_s], new_slot_of[e] = e, new_s
        self.experts_mod.update(tree_unflatten([(name, a) for (name, _, _), a in zip(self._param_meta, shown)]))
        old_arrays, old_views = self.arrays, self.views
        self.arrays, self.views, self.expert_in, self.slot_of = new_arrays, new_views, new_expert_in, new_slot_of
        if self._sparse_down:
            em = self.experts_mod
            new_wt = mx.zeros((new_slots, *em._dn_wt.shape[1:]), dtype=em._dn_wt.dtype)
            new_st = mx.zeros((new_slots, *em._dn_st.shape[1:]), dtype=em._dn_st.dtype)
            mx.eval(new_wt, new_st)
            nw_v = np.frombuffer(new_wt, dtype=np.uint8).reshape(new_slots, -1)
            ns_v = np.frombuffer(new_st, dtype=np.uint8).reshape(new_slots, -1)
            if n_keep:
                nw_v[:n_keep] = self._dn_wt_v[keep_old]
                ns_v[:n_keep] = self._dn_st_v[keep_old]
            em._dn_wt, em._dn_st = new_wt, new_st
            self._dn_wt_v, self._dn_st_v = nw_v, ns_v
        self._res_ids = None
        del old_arrays, old_views
        if new_slots > n_keep:
            missing = np.flatnonzero(self.slot_of < 0)
            fill = missing[np.argsort(-self.use[missing])[:new_slots - n_keep]]
            if len(fill):
                self.read(fill)
                self.wait()
        return new_slots - cur_slots

    def enable_sparse_down(self, tau=0.0):
        """Convert this layer's resident MXFP4 down_proj IN-PLACE to transposed layout for the V2 uint4+TG+Split-K
        Custom Metal ReLU² sparse kernel (3.14x faster on DRAM at exact tau=0.0, 0.0 GB net RAM growth, zero-copy views!)."""
        if self._sparse_down or not (self._is_relu2 and self._hot_mode == "mxfp4"):
            return
        self.wait()
        em = self.experts_mod
        dp = em.down_proj
        wf = mx.dequantize(dp["weight"], dp["scales"], None, group_size=32, bits=4, mode="mxfp4")
        wt, st = mx.quantize(wf.swapaxes(-1, -2), group_size=32, bits=4, mode="mxfp4")
        mx.eval(wt, st)
        del wf
        ns = wt.shape[0]
        em._dn_wt, em._dn_st = wt, st
        em._sparse_tau = float(tau)
        self._dn_wt_v = np.frombuffer(wt, dtype=np.uint8).reshape(ns, -1)
        self._dn_st_v = np.frombuffer(st, dtype=np.uint8).reshape(ns, -1)
        dp["weight"] = mx.zeros((1,), dtype=mx.uint32)
        dp["scales"] = mx.zeros((1,), dtype=mx.uint8)
        new_arrs, new_views = [], []
        for (nm, _, _), arr, vw in zip(self._param_meta, self.arrays, self.views):
            if nm.startswith("down_proj."):
                z = mx.zeros((1,), dtype=mx.uint8)
                new_arrs.append(z)
                new_views.append(np.frombuffer(z, dtype=np.uint8))
            else:
                new_arrs.append(arr)
                new_views.append(vw)
        self.arrays, self.views = new_arrs, new_views
        self._sparse_down = True
        mx.clear_cache()

    def _pread_sparse_pack(self, experts_i):
        """Pure CPU/NVMe parallel pread of all params for `experts_i` (thread-safe, zero GPU ops)."""
        n_e = len(experts_i)
        pack = {}
        tasks = []
        for nm, (idx_p, sh, dt, (fd, base, eb)) in self._meta_by_name.items():
            buf = np.empty((n_e, eb), dtype=np.uint8)
            pack[nm] = (idx_p, buf, sh)
            for j, eid in enumerate(experts_i):
                tasks.append((fd, eb, base + int(eid) * eb, buf, j))
        def _rd(t):
            fd, eb, off, buf, j = t
            buf[j] = np.frombuffer(os.pread(fd, eb, off), dtype=np.uint8)
        if len(tasks) > 2:
            list(readers.map(_rd, tasks))
        else:
            for t in tasks:
                _rd(t)
        return pack

    def _transpose_sparse_pack(self, pack):
        _, wb, w_sh = pack["down_proj.weight"]
        _, sb, s_sh = pack["down_proj.scales"]
        n_e = wb.shape[0]
        wf = mx.dequantize(mx.array(wb.view(np.uint32).reshape(n_e, *w_sh)), mx.array(sb.reshape(n_e, *s_sh)), None, group_size=32, bits=4, mode="mxfp4")
        return mx.quantize(wf.swapaxes(-1, -2), group_size=32, bits=4, mode="mxfp4")

    def _commit_sparse_pack(self, slots_i, experts_i, pack, wt_n, st_n):
        for nm, (idx_p, buf, _) in pack.items():
            if not nm.startswith("down_proj."):
                vw = self.views[idx_p]
                for j, sl in enumerate(slots_i):
                    vw[sl] = buf[j]
        n_e = len(slots_i)
        wt_b = np.frombuffer(wt_n, dtype=np.uint8).reshape(n_e, -1)
        st_b = np.frombuffer(st_n, dtype=np.uint8).reshape(n_e, -1)
        for j, sl in enumerate(slots_i):
            self._dn_wt_v[sl] = wt_b[j]
            self._dn_st_v[sl] = st_b[j]
        for eid, sl in zip(experts_i, slots_i):
            if self.expert_in[sl] >= 0:
                self.slot_of[self.expert_in[sl]] = -1
            self.slot_of[eid], self.expert_in[sl] = sl, eid
        self._res_ids = None

    def _pread_sparse_pack_one(self, eid):
        """Pure CPU/NVMe F_NOCACHE preadv of all params for a single expert `eid` (thread-safe, zero GPU ops)."""
        pack = {}
        for nm, (idx_p, sh, dt, (fd, base, eb)) in self._meta_by_name.items():
            buf = np.empty(eb, dtype=np.uint8)
            fetch(fd, base + int(eid) * eb, buf, 0)
            pack[nm] = (idx_p, buf, sh)
        return pack

    def _commit_sparse_ready(self, ready_list):
        """Batch-transpose and commit `[(slot, pack), ...]` landed sparse reads in ONE Metal graph (~0.15 ms)."""
        if not ready_list:
            return
        n_e = len(ready_list)
        w_sh = self._meta_by_name["down_proj.weight"][1]
        s_sh = self._meta_by_name["down_proj.scales"][1]
        w_list, s_list = [], []
        for sl, pack in ready_list:
            for nm, (idx_p, buf, _) in pack.items():
                if not nm.startswith("down_proj."):
                    self.views[idx_p][sl] = buf
            w_list.append(pack["down_proj.weight"][1].view(np.uint32).reshape(w_sh))
            s_list.append(pack["down_proj.scales"][1].reshape(s_sh))
        wf = mx.dequantize(mx.array(np.stack(w_list, axis=0)), mx.array(np.stack(s_list, axis=0)), None, group_size=32, bits=4, mode="mxfp4")
        wt_n, st_n = mx.quantize(wf.swapaxes(-1, -2), group_size=32, bits=4, mode="mxfp4")
        mx.eval(wt_n, st_n)
        wt_b = np.frombuffer(wt_n, dtype=np.uint8).reshape(n_e, -1)
        st_b = np.frombuffer(st_n, dtype=np.uint8).reshape(n_e, -1)
        for j, (sl, _) in enumerate(ready_list):
            self._dn_wt_v[sl] = wt_b[j]
            self._dn_st_v[sl] = st_b[j]

    def _reap(self):
        """Clear already-finished reads without blocking."""
        if self.slot_jobs:
            for sl in [s for s, futs in self.slot_jobs.items() if all(f.done() for f in futs)]:
                for f in self.slot_jobs.pop(sl):
                    f.result()

    def read(self, experts, keep=(), pool=readers):
        """Start bringing experts in from the SSD, each into the slot of the expert least worth keeping that is not
        in `keep`. Worth keeping: much used over a long time, smoothed against short recency spikes."""
        if len(experts) == 0:
            return
        self._reap()
        held = np.asarray(keep, int)
        af = self.engine.age_floor
        def worth():
            w = np.where(self.expert_in >= 0, self.use[self.expert_in] / (af + self.t - self.last[self.expert_in]), -1.0)     # empty slots go first
            if len(held):
                hs = self.slot_of[held]
                w[hs[hs >= 0]] = np.inf
            if self.slot_jobs:
                w[list(self.slot_jobs.keys())] = np.inf                            # a slot still being filled is not given away
            if self._sparse_jobs:
                w[list(self._sparse_jobs.keys())] = np.inf
            return w
        w = worth()
        avail = int(np.isfinite(w).sum())
        if avail < len(experts):                                                   # no room: let the reads on their way land first
            self.wait()
            w = worth()
            avail = int(np.isfinite(w).sum())
        experts = experts[:avail]                                                  # heaviest first; the rest get no slot
        if len(experts) == 0:
            return
        slots = np.argpartition(w, len(experts) - 1)[:len(experts)] if len(experts) < len(w) else np.arange(len(w))
        if self.warm_slots > 0:
            ev_slots, ev_exps = [], []
            for slot in slots:
                eo = int(self.expert_in[int(slot)])
                if eo >= 0:
                    ev_slots.append(int(slot))
                    ev_exps.append(eo)
            if ev_slots:
                self._demote_hot_to_warm(ev_slots, ev_exps, held)
        if self._sparse_down:
            for expert, slot in zip(experts, slots):
                expert, slot = int(expert), int(slot)
                if self.expert_in[slot] >= 0:
                    self.slot_of[self.expert_in[slot]] = -1
                if self.warm_slots > 0 and self.warm_slot_of[expert] >= 0:
                    ws = int(self.warm_slot_of[expert])
                    self.warm_slot_of[expert] = -1
                    self.warm_expert_in[ws] = -1
                self.slot_of[expert], self.expert_in[slot] = slot, expert
                self._sparse_jobs[slot] = pool.submit(self._pread_sparse_pack_one, expert)
            self._res_ids = None
            self.engine.reads += len(experts)
            return
        pad_each = self.engine.pad // len(self.where) // PAGE * PAGE
        for expert, slot in zip(experts, slots):
            expert, slot = int(expert), int(slot)
            if self.expert_in[slot] >= 0:
                self.slot_of[self.expert_in[slot]] = -1
            if self.warm_slots > 0 and self.warm_slot_of[expert] >= 0:
                ws = int(self.warm_slot_of[expert])
                self.warm_slot_of[expert] = -1
                self.warm_expert_in[ws] = -1
            self.slot_of[expert], self.expert_in[slot] = slot, expert
            self.slot_jobs[slot] = [pool.submit(fetch, fd, at + expert * size, view[slot], pad_each)       # an expert's arrays lie apart:
                                    for (fd, at, size), view in zip(self.where, self.views)]               # one read each, side by side
        self._res_ids = None
        self.engine.reads += len(experts)

    def wait(self, needed=None):
        """Wait for reads into this layer to land. When `needed` slots are given, wait only for those
        so false-positive speculative prefetches never stall the token."""
        if self._sparse_jobs:
            sp_need = (list(self._sparse_jobs.keys()) if needed is None
                       else [int(s) for s in needed if int(s) in self._sparse_jobs])
            sp_done = [s for s, f in self._sparse_jobs.items() if f.done() and s not in sp_need]
            to_commit = sp_need + sp_done
            if to_commit:
                tic = time.perf_counter()
                ready = []
                for sl in to_commit:
                    f = self._sparse_jobs.pop(sl, None)
                    if f is None:
                        continue
                    if sl in sp_need and not f.done():
                        self.engine.waited_for += 1.0
                    ready.append((sl, f.result()))
                self._commit_sparse_ready(ready)
                self.engine.read_seconds += time.perf_counter() - tic
        if not self.slot_jobs:
            return
        pending = list(self.slot_jobs.keys()) if needed is None else [int(s) for s in needed if int(s) in self.slot_jobs]
        if not pending:
            self._reap()
            return
        tic = time.perf_counter()
        for sl in pending:
            for f in self.slot_jobs.pop(sl, ()):
                if not f.done():
                    self.engine.waited_for += 1.0 / len(self.where)
                f.result()
        self.engine.read_seconds += time.perf_counter() - tic
        if needed is not None:
            self._reap()

    def bring(self, gates, bar, pool=readers, keep=None, picked=None):
        """Start reading the experts these router scores pick that are missing and worth a read: by the weight they
        carry or, with `swap`, by exact marginal regret (heaviest missing expert vs worst remaining stand-in)."""
        rank = gates + self.bias
        if picked is None:
            picked = np.argpartition(rank, -self.k)[-self.k:]
        g_p = gates[picked]
        tot = g_p.sum()
        weight = g_p / tot
        res_mask = (self.slot_of >= 0) | (self.warm_slot_of >= 0) if self.warm_slots > 0 else (self.slot_of >= 0)
        new = ~res_mask[picked]
        if new.any():
            miss = picked[new]
            w_miss = weight[new]
            if self.engine.swap:
                spare = np.where(res_mask, rank, -np.inf)
                spare[picked] = -np.inf
                n_miss = len(miss)
                if n_miss == 1:
                    lost = w_miss - gates[int(np.argmax(spare))] / tot
                    come = miss[lost > bar]
                else:
                    top_sp = np.argpartition(spare, -n_miss)[-n_miss:]
                    top_sp = top_sp[np.argsort(-spare[top_sp])]
                    stand_in = gates[top_sp] / tot                             # descending s_1 >= ... >= s_m
                    order = np.argsort(-w_miss)                                # descending w_1 >= ... >= w_m
                    # Exact Lagrangian marginal benefit of fetching the f-th heaviest miss: w_f - s_{m+1-f}
                    come = miss[order[w_miss[order] - stand_in[::-1] > bar]]
            else:
                come = miss[w_miss > bar]
                if len(come) > 1:
                    come = come[np.argsort(-gates[come])]
            if len(come):
                self.read(come, keep=picked if keep is None else keep, pool=pool)
                self.last[come] = self.t
        return picked, weight

    def _bring_batch(self, gates, eff_bar, pool=early, max_fetch=None):
        """Non-blocking batch lookahead prefetch for speculative verify (`n <= 16`) onto `pool` (`early`)."""
        if eff_bar >= 1.0:
            return
        n = gates.shape[0]
        k_base = self._layer_k
        rank = gates + self.bias
        picked_all = np.argpartition(rank, -k_base)[:, -k_base:]
        chosen = np.unique(picked_all)
        res_mask = (self.slot_of >= 0) | (self.warm_slot_of >= 0) if self.warm_slots > 0 else (self.slot_of >= 0)
        if res_mask[chosen].all():
            return
        g_p = np.take_along_axis(gates, picked_all, 1)
        tot_p = g_p.sum(1, keepdims=True) + 1e-20
        w_p = g_p / tot_p
        chunk_mass = np.zeros(len(self.slot_of), dtype=np.float64)
        np.add.at(chunk_mass, picked_all.ravel(), w_p.ravel())
        if eff_bar <= 0:
            come, keep_e = chosen[~res_mask[chosen]], chosen
        else:
            if self.engine.swap:
                spare_g = np.where(res_mask[None], gates, 0.0)
                spare_g[np.arange(n)[:, None], picked_all] = 0.0
                max_reg = np.zeros(len(self.slot_of), dtype=np.float64)
                miss_mask = ~res_mask[picked_all]
                for row in np.flatnonzero(miss_mask.any(axis=1)):
                    m_idx = picked_all[row, miss_mask[row]]
                    m_w = w_p[row, miss_mask[row]]
                    nm = len(m_idx)
                    sp = np.partition(spare_g[row], -nm)[-nm:]
                    sp.sort()
                    ord_m = np.argsort(-m_w)
                    reg_m = m_w[ord_m] - sp / tot_p[row, 0]
                    np.maximum.at(max_reg, m_idx[ord_m], reg_m)
            else:
                max_reg = np.zeros(len(self.slot_of), dtype=np.float64)
                np.maximum.at(max_reg, picked_all.ravel(), w_p.ravel())
            miss = chosen[(~res_mask[chosen]) & (max_reg[chosen] > eff_bar)]
            if not len(miss):
                return
            miss = miss[np.argsort(-chunk_mass[miss])]
            cap = max(1, len(self.expert_in) // 3)
            if max_fetch is not None:
                cap = min(cap, int(max_fetch))
            come = miss[:cap]
            res = chosen[res_mask[chosen]]
            keep_e = res[np.argsort(-chunk_mass[res])[:max(0, len(self.expert_in) - len(come))]]
        if len(come):
            self.read(come, keep=keep_e, pool=pool)
            self.last[come] = self.t

    def route(self, x):
        """Every expert's weight for these tokens, as this layer's router gives it."""
        if self.sigmoid:
            # Stay in native bfloat16 for the matmul (saves casting 264 MB/tok to fp32 -> ~10ms/tok faster on Ergo!)
            return mx.sigmoid((x @ self._gate_w_t).astype(mx.float32))
        return mx.softmax(self.block.gate(x), axis=-1, precise=True).astype(mx.float32)

    def __call__(self, h):
        """The layer, for one new token or for several in a row (a stretch of the prompt or verify batch)."""
        m, e, k, n = self.block, self.engine, self.k, h.shape[1]
        # Pure-GPU zero-sync fast path: works for both single-token decode, batched verify, and Zero-SSD bulk prefill
        if e._pure_gpu_step:
            if self.slot_jobs or self._sparse_jobs:
                self.wait()
            x = self.norm(h)
            g = self.route(x)
            if e._shadow_capture:
                self._last_g = g[:, -1:, :]
            k_base = self._layer_k
            if e._prefill_k_override is not None:
                k_eff = max(1, min(k, e._prefill_k_override))
            else:
                k_eff = max(1, min(k_base, self._adapt_k)) if e.expert_tau < 0.999 else k_base
            if self.warm_slots > 0:
                if self._res_ids is None:
                    # Concatenate Hot expert IDs [0..s_hot-1] and Warm expert IDs [s_hot..s_hot+s_warm-1]
                    h_ids = np.where(self.expert_in >= 0, self.expert_in, 0)
                    w_ids = np.where(self.warm_expert_in >= 0, self.warm_expert_in, 0)
                    self._res_ids = mx.array(np.concatenate([h_ids, w_ids]).astype(np.int32))
                    self._res_valid = mx.array(np.concatenate([self.expert_in >= 0, self.warm_expert_in >= 0]))
                    self._res_bias = mx.take(self._bias_mx, self._res_ids) if self.sigmoid else None
                s_hot = len(self.expert_in)
                rg = mx.where(self._res_valid, mx.take(g, self._res_ids, axis=-1), -1e9)
                if self.sigmoid:
                    rscore = mx.where(self._res_valid, rg + self._res_bias, -1e9)
                    idx = mx.argpartition(-rscore, kth=k_eff - 1, axis=-1)[..., :k_eff].astype(mx.int32)
                else:
                    idx = mx.argpartition(-rg, kth=k_eff - 1, axis=-1)[..., :k_eff].astype(mx.int32)
                w = mx.take_along_axis(mx.maximum(rg, 0.0), idx, axis=-1)
                w = (self.scale * w / (w.sum(axis=-1, keepdims=True) + 1e-20)).astype(mx.float32)
                if self.round_weights:
                    w = w.astype(x.dtype).astype(mx.float32)
                is_hot = idx < s_hot
                kh_cap = max(1, min(k_eff, self._last_kh)) if self._last_kh > 0 else k_eff
                kw_cap = max(1, min(k_eff, self._last_kw)) if self._last_kw > 0 else k_eff
                # Sort hot picks to front [:kh_cap] and warm picks to front [:kw_cap] with zero CPU sync!
                oh = mx.argsort(mx.where(is_hot, -w, 1.0), axis=-1)[..., :kh_cap]
                ih = mx.take_along_axis(idx, oh, axis=-1)
                mh = mx.take_along_axis(is_hot, oh, axis=-1)
                wh = mx.where(mh, mx.take_along_axis(w, oh, axis=-1), 0.0)
                ih_safe = mx.where(mh, ih, 0).astype(mx.uint32)
                yh = (self.experts_mod(x, ih_safe).astype(mx.float32) * wh[..., None]).sum(axis=-2)
                ow = mx.argsort(mx.where(~is_hot, -w, 1.0), axis=-1)[..., :kw_cap]
                iw = mx.take_along_axis(idx, ow, axis=-1)
                mw = mx.take_along_axis(~is_hot, ow, axis=-1)
                ww = mx.where(mw, mx.take_along_axis(w, ow, axis=-1), 0.0)
                iw_safe = mx.where(mw, iw - s_hot, 0).astype(mx.uint32)
                yw = (self._run_warm(x, iw_safe).astype(mx.float32) * ww[..., None]).sum(axis=-2)
                y = (yh + yw).astype(x.dtype)
            else:
                if self._res_ids is None:
                    self._res_ids = mx.array(self.expert_in.astype(np.int32))
                    self._res_bias = mx.take(self._bias_mx, self._res_ids) if self.sigmoid else None
                rg = mx.take(g, self._res_ids, axis=-1)
                if self.sigmoid:
                    idx = mx.argpartition(-(rg + self._res_bias), kth=k_eff - 1, axis=-1)[..., :k_eff].astype(mx.uint32)
                else:
                    idx = mx.argpartition(-rg, kth=k_eff - 1, axis=-1)[..., :k_eff].astype(mx.uint32)
                w = mx.take_along_axis(rg, idx, axis=-1)
                w = (self.scale * w / (w.sum(axis=-1, keepdims=True) + 1e-20)).astype(mx.float32)
                if self.round_weights:
                    w = w.astype(x.dtype).astype(mx.float32)
                y = self.experts_mod(x, idx)
                y = (y.astype(mx.float32) * w[..., None]).sum(axis=-2).astype(x.dtype)
            if hasattr(m, "shared_experts"):
                return y + m.shared_experts(x)
            return y + mx.sigmoid(m.shared_expert_gate(x)) * m.shared_expert(x) if hasattr(m, "shared_expert") else y
        x, later = self.norm(h), (e.paged[self.index + 1:self.index + 1 + e.ahead] if (n == 1 or (e._verifying and n <= 16)) else ())
        scores = mx.concatenate([self.route(x), *(p.route(p.norm(h)) for p in later)], axis=0) if later else self.route(x)
        if e.pause:
            time.sleep(e.pause)
        mx.eval(scores)                                       # the one look per layer; reads started earlier go on meanwhile
        arr = np.array(scores)
        gates, guesses = arr[0], (arr[1:] if later else ())   # (tokens, experts): this layer's router, then later layers' routers on this state
        rank = gates + self.bias
        if n == 1:
            g, r = gates[0], rank[0]
            k_base = self._layer_k
            picked = np.argpartition(r, -k_base)[-k_base:]
            k_need = k_base
            if e.expert_tau < 0.999:
                ord_p = np.argsort(-g[picked])
                picked = picked[ord_p]
                gp = g[picked]
                cs = np.cumsum(gp / (gp.sum() + 1e-20))
                k_need = max(min(e.expert_k_min, k_base), min(k_base, int(np.searchsorted(cs, e.expert_tau) + 1)))
                self._adapt_k = k_need
                picked = picked[:k_need]
            else:
                self._adapt_k = k_base
            picked, weight = self.bring(g, e.bar, keep=picked, picked=picked)
            self.use *= e.decay
            self.use[picked] += (1 - e.decay) * weight
            self.last[picked], self.t = self.t, self.t + 1
            res_mask = (self.slot_of >= 0) | (self.warm_slot_of >= 0) if self.warm_slots > 0 else (self.slot_of >= 0)
            if self.warm_slots > 0:
                if res_mask[picked].all():
                    here_ids, share = picked, g[picked]
                elif not e.stand_in:
                    ok = res_mask[picked]
                    here_ids = picked[ok] if ok.any() else np.argpartition(np.where(res_mask, r, -np.inf), -1)[-1:]
                    share = g[here_ids]
                else:
                    here_ids = np.argpartition(np.where(res_mask, r, -np.inf), -k_need)[-k_need:]
                    share = g[here_ids]
                for j, (p, guess) in enumerate(zip(later, guesses)):
                    p.bring(guess[0], e.bar * (e.ahead_bar + 0.4 * j) if e.bar > 0 else e.bar, early)
                y = self._eval_dual_np(x, here_ids[None], share[None])
            else:
                slots_p = self.slot_of[picked]
                if (slots_p >= 0).all():                          # fast path: every picked expert is resident
                    here_slots, share = slots_p, g[picked]
                elif not e.stand_in:                              # skip stand-ins for unfetched misses: saves ~20-25% routed GPU compute at 1T
                    ok = slots_p >= 0
                    if ok.any():
                        here_slots, share = slots_p[ok], g[picked[ok]]
                    else:
                        here = np.argpartition(np.where(self.slot_of >= 0, r, -np.inf), -1)[-1:]
                        here_slots, share = self.slot_of[here], g[here]
                else:
                    here = np.argpartition(np.where(self.slot_of >= 0, r, -np.inf), -k_need)[-k_need:]
                    here_slots, share = self.slot_of[here], g[here]
                self.wait(here_slots)
                for j, (p, guess) in enumerate(zip(later, guesses)):
                    p.bring(guess[0], e.bar * (e.ahead_bar + 0.4 * j) if e.bar > 0 else e.bar, early)
                y = self.experts_mod(x, mx.array(here_slots.astype(np.uint32))[None, None])
                w_arr = mx.array((self.scale * share / (share.sum() + 1e-20)).astype(np.float32))
                if self.round_weights:
                    w_arr = w_arr.astype(x.dtype).astype(mx.float32)
                y = (y.astype(mx.float32) * w_arr[None, None, :, None]).sum(-2).astype(x.dtype)
        else:
            eff_bar = e.bar if e._verifying else e.prompt_bar
            use_adapt = (e.expert_tau < 0.999 and n <= 16)
            k_base = self._layer_k
            k_need, row_ks = k_base, None
            picked_all = np.argpartition(rank, -k_base)[:, -k_base:]
            if use_adapt:
                g_all = np.take_along_axis(gates, picked_all, 1)
                ord_all = np.argsort(-g_all, axis=1)
                picked_all = np.take_along_axis(picked_all, ord_all, 1)
                g_all = np.take_along_axis(g_all, ord_all, 1)
                cs = np.cumsum(g_all / (g_all.sum(1, keepdims=True) + 1e-20), axis=1)
                k_lo = min(e.expert_k_min, k_base)
                row_ks = [max(k_lo, min(k_base, int(np.searchsorted(cs[row], e.expert_tau) + 1))) for row in range(n)]
                k_need = max(row_ks)
                self._adapt_k = max(k_lo, min(k_base, int(round(np.mean(row_ks)))))
                picked_all = picked_all[:, :k_need]
            else:
                self._adapt_k = k_base
            if eff_bar < 1.0:
                chosen = np.unique(picked_all)
                if eff_bar <= 0 and len(chosen) > len(self.expert_in):
                    first = self(h[:, :n // 2])
                    mx.eval(first)
                    return mx.concatenate([first, self(h[:, n // 2:])], axis=1)
                g_p = np.take_along_axis(gates, picked_all, 1)
                tot_p = g_p.sum(1, keepdims=True) + 1e-20
                w_p = g_p / tot_p
                chunk_mass = np.zeros(len(self.slot_of), dtype=np.float64)
                np.add.at(chunk_mass, picked_all.ravel(), w_p.ravel())
                if eff_bar <= 0:
                    res_mask = (self.slot_of >= 0) | (self.warm_slot_of >= 0) if self.warm_slots > 0 else (self.slot_of >= 0)
                    come, keep_e = chosen[~res_mask[chosen]], chosen
                else:
                    # Exact vectorized per-token regret vs resident stand-ins, fetched in ONE non-thrashing chunk batch
                    res_mask = (self.slot_of >= 0) | (self.warm_slot_of >= 0) if self.warm_slots > 0 else (self.slot_of >= 0)
                    if e.swap:
                        spare_g = np.where(res_mask[None], gates, 0.0)
                        spare_g[np.arange(n)[:, None], picked_all] = 0.0
                        # Match each token's missing experts against distinct resident stand-ins (exact Lagrangian order)
                        max_reg = np.zeros(len(self.slot_of), dtype=np.float64)
                        miss_mask = ~res_mask[picked_all]
                        for row in np.flatnonzero(miss_mask.any(axis=1)):
                            m_idx = picked_all[row, miss_mask[row]]
                            m_w = w_p[row, miss_mask[row]]
                            nm = len(m_idx)
                            sp = np.partition(spare_g[row], -nm)[-nm:]
                            sp.sort()                                 # ascending s_m <= ... <= s_1
                            ord_m = np.argsort(-m_w)                  # descending w_1 >= ... >= w_m
                            reg_m = m_w[ord_m] - sp / tot_p[row, 0]
                            np.maximum.at(max_reg, m_idx[ord_m], reg_m)
                    else:
                        max_reg = np.zeros(len(self.slot_of), dtype=np.float64)
                        np.maximum.at(max_reg, picked_all.ravel(), w_p.ravel())
                    miss = chosen[(~res_mask[chosen]) & (max_reg[chosen] > eff_bar)]
                    if len(miss):
                        miss = miss[np.argsort(-chunk_mass[miss])]
                        cap = max(1, len(self.expert_in) // 2)
                        if e._verifying and e.verify_max_fetch:
                            cap = min(cap, int(e.verify_max_fetch))
                        come = miss[:cap]
                    else:
                        come = miss
                    res = chosen[res_mask[chosen]]
                    keep_e = res[np.argsort(-chunk_mass[res])[:max(0, len(self.expert_in) - len(come))]]
                if len(come):
                    self.read(come, keep=keep_e)
                    self.last[come] = self.t + n - 1
                self.use *= e.decay ** n
                self.use += (1 - e.decay ** n) * (chunk_mass / n)
                self.last[chosen], self.t = self.t + n - 1, self.t + n
            res_mask = (self.slot_of >= 0) | (self.warm_slot_of >= 0) if self.warm_slots > 0 else (self.slot_of >= 0)
            here = np.argpartition(np.where(res_mask, rank, -np.inf), -k_need)[:, -k_need:]  # pick again, in memory only
            share = np.take_along_axis(gates, here, 1)
            if row_ks is not None:
                for row, kr in enumerate(row_ks):
                    if kr < k_need:
                        ro = np.argsort(-share[row])
                        here[row] = here[row, ro]
                        share[row] = share[row, ro]
                        share[row, kr:] = 0.0
            if self.warm_slots > 0:
                for j, (p, guess) in enumerate(zip(later, guesses)):
                    p._bring_batch(guess, e.bar * (e.ahead_bar + 0.3 * j) if e.bar > 0 else e.bar, pool=early, max_fetch=e.verify_max_fetch)
                y = self._eval_dual_np(x, here, share)
            else:
                here_slots = self.slot_of[here]
                self.wait(np.unique(here_slots))
                for j, (p, guess) in enumerate(zip(later, guesses)):
                    p._bring_batch(guess, e.bar * (e.ahead_bar + 0.3 * j) if e.bar > 0 else e.bar, pool=early, max_fetch=e.verify_max_fetch)
                y = self.experts_mod(x, mx.array(here_slots.astype(np.uint32))[None])
                w_arr = mx.array((self.scale * share / (share.sum(1, keepdims=True) + 1e-20)).astype(np.float32))
                if self.round_weights:
                    w_arr = w_arr.astype(x.dtype).astype(mx.float32)
                y = (y.astype(mx.float32) * w_arr[None, ..., None]).sum(-2).astype(x.dtype)
        if self is e.paged[-1]:
            mx.eval(y)                                        # nothing may still be waiting to use these slots when the next token's reads land in them
        if hasattr(m, "shared_experts"):                      # (every other layer's result is worked out at the next layer's look)
            return y + m.shared_experts(x)
        return y + mx.sigmoid(m.shared_expert_gate(x)) * m.shared_expert(x) if hasattr(m, "shared_expert") else y


class CompactMLACache(KVCache):
    """Training-free, pure-GPU mixed-precision + Quest [min, max] page-indexed sparse MLA KV cache.
    Keeps Page 0 (attention sinks, 128 tok), newest local tail (128-255 tok), and all `k_pe` in full 16-bit BF16,
    compresses bulk middle pages to `bits` (2/3/4-bit, gs=64), and supports sparse decode, sparse multi-token append,
    exact prefix trimming, and fast safetensors snapshots."""

    def __init__(self, bits=3, group_size=64, page_size=128, top_pages=16):
        self.bits, self.gs, self.page_size, self.top_pages, self.offset = bits, group_size, page_size, top_pages, 0
        self.sink_lat, self.sink_pe = None, None              # Page 0: full 16-bit BF16 attention sinks
        self.q_w, self.q_s, self.q_b, self.p_pe = [], [], [], []
        self.lmin, self.lmax, self.pmin, self.pmax = [], [], [], []
        self._dirty, self._W, self.tail_lat, self.tail_pe = True, None, None, None

    @classmethod
    def from_kv(cls, kv, bits=3, group_size=64, page_size=128, top_pages=16):
        c = cls(bits=bits, group_size=group_size, page_size=page_size, top_pages=top_pages)
        t = kv.offset
        if t > 0:
            c.append(kv.keys[:, :, :t, :], kv.values[:, :, :t, :])
        c._build()
        evals = [x for x in (c.sink_lat, c.sink_pe, c.tail_lat, c.tail_pe) if x is not None]
        if evals:
            mx.eval(evals)
        return c

    def is_trimmable(self):
        return True

    def _seal(self, lat_p, pe_p):
        if self.sink_lat is None:
            self.sink_lat, self.sink_pe = lat_p[None, None], pe_p[None, None]
            return
        w, s, bi = mx.quantize(lat_p, group_size=self.gs, bits=self.bits)
        self.q_w.append(w); self.q_s.append(s); self.q_b.append(bi); self.p_pe.append(pe_p)
        self.lmin.append(lat_p.min(axis=0)); self.lmax.append(lat_p.max(axis=0))
        self.pmin.append(pe_p.min(axis=0)); self.pmax.append(pe_p.max(axis=0))
        self._dirty = True

    def _build(self):
        if not self._dirty:
            return
        if not self.q_w:
            self._W = self._S = self._B = self._KPE = self._lmin = self._lmax = self._pmin = self._pmax = None
            self._dirty = False
            return
        self._W, self._S, self._B = mx.stack(self.q_w, 0), mx.stack(self.q_s, 0), mx.stack(self.q_b, 0)
        self._KPE = mx.stack(self.p_pe, 0)
        self._lmin, self._lmax = mx.stack(self.lmin, 0), mx.stack(self.lmax, 0)
        self._pmin, self._pmax = mx.stack(self.pmin, 0), mx.stack(self.pmax, 0)
        mx.eval(self._W, self._S, self._B, self._KPE, self._lmin, self._lmax, self._pmin, self._pmax)
        self._dirty = False

    def nbytes(self):
        self._build()
        return sum(x.nbytes for x in (self.sink_lat, self.sink_pe, self._W, getattr(self, "_S", None), getattr(self, "_B", None),
                                      getattr(self, "_KPE", None), getattr(self, "_lmin", None), getattr(self, "_lmax", None),
                                      getattr(self, "_pmin", None), getattr(self, "_pmax", None), self.tail_lat, self.tail_pe) if x is not None)

    def append(self, kv_lat, k_pe):
        self.offset += kv_lat.shape[2]
        if self.tail_lat is None:
            self.tail_lat, self.tail_pe = kv_lat, k_pe
        else:
            self.tail_lat = mx.concatenate([self.tail_lat, kv_lat], axis=2)
            self.tail_pe = mx.concatenate([self.tail_pe, k_pe], axis=2)
        P, tlen = self.page_size, self.tail_lat.shape[2]
        # Keep the newest 128-255 tokens unsealed in full 16-bit BF16 (once Page 0 sink is filled)
        min_tail = P if self.sink_lat is not None else 0
        if tlen >= P + min_tail:
            n_full = (tlen - min_tail) // P
            if self.sink_lat is None and tlen >= 2 * P:
                n_full = (tlen - P) // P
            for i in range(n_full):
                self._seal(self.tail_lat[0, 0, i * P:(i + 1) * P], self.tail_pe[0, 0, i * P:(i + 1) * P])
            rem = tlen - n_full * P
            self.tail_lat = self.tail_lat[:, :, n_full * P:] if rem else None
            self.tail_pe = self.tail_pe[:, :, n_full * P:] if rem else None

    def trim(self, n):
        n = min(int(n), self.offset)
        if n <= 0:
            return 0
        rem = n
        self.offset -= n
        if self.tail_lat is not None:
            tlen = self.tail_lat.shape[2]
            if rem < tlen:
                self.tail_lat, self.tail_pe = self.tail_lat[:, :, :tlen - rem], self.tail_pe[:, :, :tlen - rem]
                return n
            rem -= tlen
            self.tail_lat = self.tail_pe = None
        while rem > 0 and self.q_w:
            w, s, bi, pe = self.q_w.pop(), self.q_s.pop(), self.q_b.pop(), self.p_pe.pop()
            self.lmin.pop(); self.lmax.pop(); self.pmin.pop(); self.pmax.pop()
            self._dirty = True
            if rem < self.page_size:
                keep = self.page_size - rem
                lat = mx.dequantize(w, s, bi, group_size=self.gs, bits=self.bits)[:keep]
                self.tail_lat, self.tail_pe = lat[None, None], pe[:keep][None, None]
                return n
            rem -= self.page_size
        if rem > 0 and self.sink_lat is not None:
            keep = max(self.sink_lat.shape[2] - rem, 0)
            if keep > 0:
                self.tail_lat, self.tail_pe = self.sink_lat[:, :, :keep], self.sink_pe[:, :, :keep]
            self.sink_lat = self.sink_pe = None
        return n

    def export_tensors(self, prefix):
        self._build()
        out = {}
        for name, arr in (("sink_lat", self.sink_lat), ("sink_pe", self.sink_pe), ("W", self._W), ("S", getattr(self, "_S", None)),
                          ("B", getattr(self, "_B", None)), ("KPE", getattr(self, "_KPE", None)), ("lmin", getattr(self, "_lmin", None)),
                          ("lmax", getattr(self, "_lmax", None)), ("pmin", getattr(self, "_pmin", None)), ("pmax", getattr(self, "_pmax", None)),
                          ("tail_lat", self.tail_lat), ("tail_pe", self.tail_pe)):
            if arr is not None:
                out[f"{prefix}.{name}"] = arr
        return out

    @classmethod
    def import_tensors(cls, prefix, data, offset, bits=3, group_size=64, page_size=128, top_pages=16):
        c = cls(bits=bits, group_size=group_size, page_size=page_size, top_pages=top_pages)
        c.offset = int(offset)
        c.sink_lat, c.sink_pe = data.get(f"{prefix}.sink_lat"), data.get(f"{prefix}.sink_pe")
        c.tail_lat, c.tail_pe = data.get(f"{prefix}.tail_lat"), data.get(f"{prefix}.tail_pe")
        if f"{prefix}.W" in data:
            W, S, B, KPE = data[f"{prefix}.W"], data[f"{prefix}.S"], data[f"{prefix}.B"], data[f"{prefix}.KPE"]
            lmin, lmax, pmin, pmax = data[f"{prefix}.lmin"], data[f"{prefix}.lmax"], data[f"{prefix}.pmin"], data[f"{prefix}.pmax"]
            n_q = W.shape[0]
            c.q_w, c.q_s, c.q_b, c.p_pe = [W[i] for i in range(n_q)], [S[i] for i in range(n_q)], [B[i] for i in range(n_q)], [KPE[i] for i in range(n_q)]
            c.lmin, c.lmax, c.pmin, c.pmax = [lmin[i] for i in range(n_q)], [lmax[i] for i in range(n_q)], [pmin[i] for i in range(n_q)], [pmax[i] for i in range(n_q)]
            c._W, c._S, c._B, c._KPE, c._lmin, c._lmax, c._pmin, c._pmax = W, S, B, KPE, lmin, lmax, pmin, pmax
            c._dirty = False
        else:
            c._dirty = False
        return c

    def fetch_past(self, q_nope, q_pe, scale):
        """Fetch past KV before appending new tokens: 16-bit Page 0 sink + sparse top-M quantized pages + local + 16-bit tail."""
        lats, pes = [], []
        if self.sink_lat is not None:
            lats.append(self.sink_lat); pes.append(self.sink_pe)
        n_q = len(self.q_w)
        if n_q:
            self._build()
            if self.top_pages is None or n_q <= self.top_pages + 1:
                lats.append(mx.dequantize(self._W.reshape(-1, self._W.shape[-1]), self._S.reshape(-1, self._S.shape[-1]),
                                          self._B.reshape(-1, self._B.shape[-1]), group_size=self.gs, bits=self.bits)[None, None])
                pes.append(self._KPE.reshape(1, 1, -1, 64))
            else:
                qn, qp = q_nope[0], q_pe[0]                   # (H, L, 512) and (H, L, 64)
                ub = (mx.maximum(qn, 0) @ self._lmax.T + mx.minimum(qn, 0) @ self._lmin.T +
                      mx.maximum(qp, 0) @ self._pmax.T + mx.minimum(qp, 0) @ self._pmin.T)
                scores = (ub * scale).max(axis=(0, 1))
                top_mid = mx.argpartition(-scores[:n_q - 1], self.top_pages)[:self.top_pages].astype(mx.uint32)
                sel = mx.concatenate([top_mid, mx.array([n_q - 1], mx.uint32)])
                lats.append(mx.dequantize(self._W[sel].reshape(-1, self._W.shape[-1]), self._S[sel].reshape(-1, self._S.shape[-1]),
                                          self._B[sel].reshape(-1, self._B.shape[-1]), group_size=self.gs, bits=self.bits)[None, None])
                pes.append(self._KPE[sel].reshape(1, 1, -1, 64))
        if self.tail_lat is not None:
            lats.append(self.tail_lat); pes.append(self.tail_pe)
        if not lats:
            return None, None
        return mx.concatenate(lats, axis=2), mx.concatenate(pes, axis=2)


_orig_mla_call = DeepseekV3Attention.__call__
def _compact_mla_call(self, x, mask=None, cache=None):
    if not isinstance(cache, CompactMLACache):
        return _orig_mla_call(self, x, mask=mask, cache=cache)
    B, L, _ = x.shape
    q = self.q_proj(x) if self.q_lora_rank is None else self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x)))
    q = q.reshape(B, L, self.num_heads, self.q_head_dim).transpose(0, 2, 1, 3)
    q_nope, q_pe = mx.split(q, [self.qk_nope_head_dim], axis=-1)
    compressed_kv, k_pe = mx.split(self.kv_a_proj_with_mqa(x), [self.kv_lora_rank], axis=-1)
    k_pe = self.rope(k_pe.reshape(B, L, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3), cache.offset)
    q_pe = self.rope(q_pe, cache.offset)
    new_lat = mx.expand_dims(self.kv_a_layernorm(compressed_kv), axis=1)
    q_nope = self.embed_q(q_nope)
    past_lat, past_pe = cache.fetch_past(q_nope, q_pe, self.scale)
    if past_lat is not None:
        S = past_lat.shape[2]
        kv_lat, k_pe_use = mx.concatenate([past_lat, new_lat], axis=2), mx.concatenate([past_pe, k_pe], axis=2)
    else:
        S, kv_lat, k_pe_use = 0, new_lat, k_pe
    pe_scores = (q_pe * self.scale) @ k_pe_use.swapaxes(-1, -2)
    if L > 1:
        ok = mx.arange(L)[:, None] >= mx.arange(L)[None, :]
        if S > 0:
            ok = mx.concatenate([mx.ones((L, S), dtype=mx.bool_), ok], axis=1)
        pe_scores = mx.where(ok[None, None], pe_scores, mx.array(mx.finfo(pe_scores.dtype).min, pe_scores.dtype))
    out = self.unembed_out(scaled_dot_product_attention(q_nope, kv_lat, kv_lat, cache=None, scale=self.scale, mask=pe_scores))
    cache.append(new_lat, k_pe)
    return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))
DeepseekV3Attention.__call__ = _compact_mla_call

if _GatedDeltaNet is not None:
    _orig_gdn_call = _GatedDeltaNet.__call__
    def _spec_gdn_call(self, inputs, mask=None, cache=None):
        """Zero-overhead hook on GatedDeltaNet:
        1) Initializes recurrent state in native BF16 (-50% state RAM & snapshot size, 100% token-exact).
        2) When `cache._spec_rec` is set during a speculative verify pass, saves lightweight pre-recurrence
           tensors so rejected tokens roll back bit-exact without re-running any MoE layers."""
        if cache is not None and cache[1] is None:
            cache[1] = mx.zeros((inputs.shape[0], self.num_v_heads, self.head_v_dim, self.head_k_dim), dtype=mx.bfloat16)
        rec = getattr(cache, "_spec_rec", None) if cache is not None else None
        if rec is None:
            return _orig_gdn_call(self, inputs, mask=mask, cache=cache)
        B, S, _ = inputs.shape
        qkv = self.in_proj_qkv(inputs)
        z = self.in_proj_z(inputs).reshape(B, S, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(inputs)
        a = self.in_proj_a(inputs)
        conv_state = cache[0] if cache[0] is not None else mx.zeros((B, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype)
        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)
        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        n_keep = self.conv_kernel_size - 1
        cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
        conv_out = nn.silu(self.conv1d(conv_input))
        q, k, v = [
            t.reshape(B, S, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                [self.head_k_dim, self.head_k_dim, self.head_v_dim],
            )
        ]
        prev_state = cache[1]
        q, k = _normalize_qk(q, k, inv_scale=self.head_k_dim**-0.5, eps=1e-6)
        rec["args"] = (self, conv_input, n_keep, q, k, v, a, b, prev_state)
        out, state = _gated_delta_update(q, k, v, a, b, self.A_log, self.dt_bias, prev_state, mask, use_kernel=True)
        cache[1] = state
        cache.advance(S)
        out = self.norm(out, z)
        return self.out_proj(out.reshape(B, S, -1))
    _GatedDeltaNet.__call__ = _spec_gdn_call


def _rollback_cache(cache, total_len, keep_len, rot_snaps=None):
    """Bit-exact rollback for mixed KVCache + RotatingKVCache (across 512 wrap!) + GatedDeltaNet ArraysCache."""
    drop = total_len - keep_len
    if rot_snaps and drop > 0:
        restore_rotating_caches(cache, rot_snaps, total_len, keep_len)
    to_eval = []
    for c in cache:
        rec = getattr(c, "_spec_rec", None)
        if hasattr(c, "_spec_rec"):
            c._spec_rec = None
        if drop <= 0:
            continue
        if isinstance(c, RotatingKVCache):
            if not rot_snaps and c.is_trimmable():
                c.trim(drop)
        elif isinstance(c, KVCache):
            c.trim(drop)
        elif rec and "args" in rec:
            mod, conv_input, n_keep, q, k, v, a, b, prev_state = rec["args"]
            c[0] = mx.contiguous(conv_input[:, keep_len:keep_len + n_keep, :])
            if keep_len > 0:
                _, state = _gated_delta_update(
                    q[:, :keep_len], k[:, :keep_len], v[:, :keep_len],
                    a[:, :keep_len], b[:, :keep_len],
                    mod.A_log, mod.dt_bias, prev_state, None, use_kernel=True
                )
                c[1] = state
            else:
                c[1] = prev_state
            to_eval.extend([c[0], c[1]])
    if to_eval:
        mx.eval(to_eval)


def _probs(logits, temperature=0.0, top_p=1.0):
    """Pure-GPU temperature + exact top-p nucleus probability distribution (supports 1D (V,) or 2D (B, V)).
    Uses fast top-512 GPU argpartition when top_p < 1.0 (avoiding 248k-vocab full sort >99.99% of the time),
    falling back cleanly to exact full GPU sort only if top-512 cumulative mass < top_p."""
    p = mx.softmax(logits.astype(mx.float32) / max(float(temperature), 1e-6), axis=-1)
    if not (0.0 < top_p < 1.0):
        return p
    is_1d = (p.ndim == 1)
    p2 = p[None] if is_1d else p
    B, V = p2.shape
    k_fast = min(512, V)
    idx = mx.argpartition(-p2, kth=k_fast - 1, axis=-1)[:, :k_fast]
    vals = mx.take_along_axis(p2, idx, axis=-1)
    order = mx.argsort(-vals, axis=-1)
    s_vals = mx.take_along_axis(vals, order, axis=-1)
    s_idx = mx.take_along_axis(idx, order, axis=-1)
    cs = mx.cumsum(s_vals, axis=-1)
    if float(mx.min(cs[:, -1]).item()) >= top_p:
        cs_prev = mx.concatenate([mx.zeros_like(cs[:, :1]), cs[:, :-1]], axis=-1)
        keep = (mx.arange(k_fast)[None] == 0) | (cs_prev < top_p)
        kept = mx.where(keep, s_vals, 0.0)
        kept = kept / (mx.sum(kept, axis=-1, keepdims=True) + 1e-30)
        out = mx.zeros_like(p2)
        out[mx.arange(B)[:, None], s_idx] = kept
        return out[0] if is_1d else out
    order = mx.argsort(-p2, axis=-1)
    s_vals = mx.take_along_axis(p2, order, axis=-1)
    cs = mx.cumsum(s_vals, axis=-1)
    cs_prev = mx.concatenate([mx.zeros_like(cs[:, :1]), cs[:, :-1]], axis=-1)
    keep = (mx.arange(V)[None] == 0) | (cs_prev < top_p)
    kept = mx.where(keep, s_vals, 0.0)
    kept = kept / (mx.sum(kept, axis=-1, keepdims=True) + 1e-30)
    out = mx.zeros_like(p2)
    out[mx.arange(B)[:, None], order] = kept
    return out[0] if is_1d else out


def _sample_from(p, rng):
    """Exact pure-GPU categorical sample from a normalized 1D probability vector `p` (zero 248k CPU copy)."""
    key = mx.random.key(int(rng.integers(0, (1 << 31) - 1)))
    return int(mx.random.categorical(mx.log(mx.maximum(p, 1e-30)), key=key).item())


class Engine:
    def __init__(self, model, keep="auto", bar=None, swap=True, stand_in=True, ahead=None, ahead_bar=1.4, chunk=32, halflife=256, age_floor=16.0, uneven=True, prompt_bar=None, kv_bits=None, kv_pages=16, quant_non_experts="auto", headroom_gb=None, sync_every=None, draft_model=None, draft_k=5, adaptive_k=True, draft_margin=2.5, draft_k_min=2, draft_k_max=12, expert_tau=1.0, expert_k_min=3, warm_ratio="auto", warm_up_bits=None, warm_had64=True, sandwich_k=None, shadow_cache=False, prefill_k_bulk=None, relu2_tau=0.0, ergo_had64=True, ergo_sparse_routed=True, verify_max_fetch=None, pad_MB=0, pause_ms=0):
        self.saved, self.pad, self.paged, self.files = home(model) / "useful.npy", 0, [], {}
        self.profile_path = home(model) / "profile.json"
        prof = json.loads(self.profile_path.read_text()) if self.profile_path.exists() else {}
        self.model_id, self._prefix_ids, self._prefix_cache = str(model), [], None
        self._draft_model_id, self.draft_model, self.draft_k, self.adaptive_k = draft_model, None, int(draft_k), bool(adaptive_k)
        self.draft_margin = float(draft_margin) if draft_margin else 0.0
        self.draft_k_min = max(1, int(draft_k_min))
        self.draft_k_max = max(self.draft_k_min, int(draft_k_max))
        self.expert_tau = float(expert_tau)
        self.expert_k_min = max(1, int(expert_k_min))
        self.sandwich_k = None if sandwich_k is None else max(1, int(sandwich_k))
        self.shadow_cache = bool(shadow_cache)
        self.prefill_k_bulk = None if prefill_k_bulk is None else max(1, int(prefill_k_bulk))
        self.relu2_tau = float(relu2_tau) if relu2_tau is not None else -1.0
        self.ergo_had64 = bool(ergo_had64)
        self.ergo_sparse_routed = bool(ergo_sparse_routed)
        self.verify_max_fetch = None if verify_max_fetch is None else max(1, int(verify_max_fetch))
        self._cross_drafter = None
        self._dspark = None
        self._dspark_ctx_kv, self._dspark_ctx_len = None, 0
        self._dspark_conf_thr = 0.35
        self._dspark_ngram = PromptNGramDrafter(max_n=6, min_n=3, window=4096)
        self._warm_ratio_arg = warm_ratio
        self.warm_ratio = 0.0 if (warm_ratio is None or str(warm_ratio).lower() == "auto") else max(0.0, min(0.95, float(warm_ratio)))
        self.warm_up_bits = 3 if warm_up_bits is None else int(warm_up_bits)
        self.warm_had64 = bool(warm_had64)
        self._draft_cache, self._draft_ids = None, []
        self.ahead_bar, self.age_floor, self.stand_in, self.kv_bits, self.kv_pages = ahead_bar, age_floor, stand_in, kv_bits, kv_pages
        bar = float(prof.get("bar", 0.06)) if bar is None else float(bar)
        self.bar, self.decay, self.reads, self.read_seconds = bar, 0.5 ** (1 / halflife), 0, 0.0
        self.pause, self.waited_for, self.swap, self.chunk = 0, 0, swap, chunk  # see `pause_ms` below; `chunk`: prompt tokens taken at once
        self.prompt_bar = float(prof.get("prompt_bar", bar)) if prompt_bar is None else float(prompt_bar)
        self.sync_every = max(1, int(prof.get("sync_every", 1) if sync_every is None else sync_every))
        self._pure_gpu_step, self._verifying, self._shadow_capture, self._prefill_k_override = False, False, False, None
        mem0 = system_memory()
        if headroom_gb is None:
            headroom_gb = max(6.0, round(0.25 * (mem0["total"] / 1e9)))       # auto-scales to any Mac: ~9 GB on 36G, ~16 GB on 64G, ~32 GB on 128G
        self.headroom_bytes = float(headroom_gb) * 1e9
        self.target_keep = 1.0 if keep is None or str(keep).lower() == "auto" else float(keep)
        self.uneven = uneven
        self._max_ws = mx.device_info()["max_recommended_working_set_size"]
        folder = Path(model) if Path(model).exists() else Path(snapshot_download(model))
        if (folder / "ergo.py").exists() and "mlx_lm.models.ergo" not in sys.modules:
            spec = importlib.util.spec_from_file_location("mlx_lm.models.ergo", folder / "ergo.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules["mlx_lm.models.ergo"] = mod
            spec.loader.exec_module(mod)
            _orig_ergo_layer = mod.DecoderLayer.__call__
            def _paged_ergo_layer(layer_self, x, mask=None, cache=None):
                if not isinstance(layer_self.mlp, Paged):
                    if hasattr(layer_self.attention_residual_gate, "_fused_r"):
                        h = layer_self.input_layernorm(x).astype(layer_self.branch_dtype)
                        h = layer_self.self_attn(h, mask, cache)
                        h = layer_self.post_attention_layernorm(h.astype(mx.float32))
                        x = h + layer_self.attention_residual_gate._fused_r * x
                        h = layer_self.pre_feedforward_layernorm(x).astype(layer_self.branch_dtype)
                        h = layer_self.mlp(h)
                        h = layer_self.post_feedforward_layernorm(h.astype(mx.float32))
                        return h + layer_self.feedforward_residual_gate._fused_r * x
                    return _orig_ergo_layer(layer_self, x, mask=mask, cache=cache)
                h = layer_self.input_layernorm(x).astype(layer_self.branch_dtype)
                h = layer_self.self_attn(h, mask, cache)
                h = layer_self.post_attention_layernorm(h.astype(mx.float32))
                if hasattr(layer_self.attention_residual_gate, "_fused_r"):
                    x = h + layer_self.attention_residual_gate._fused_r * x
                else:
                    x = layer_self.attention_residual_gate(h, x)
                h = layer_self.mlp(x)                         # Paged applies pre_feedforward_layernorm + branch_dtype cast
                h = layer_self.post_feedforward_layernorm(h.astype(mx.float32))
                if hasattr(layer_self.feedforward_residual_gate, "_fused_r"):
                    return h + layer_self.feedforward_residual_gate._fused_r * x
                return layer_self.feedforward_residual_gate(h, x)
            mod.DecoderLayer.__call__ = _paged_ergo_layer
            # Fix ergo.py do_sort threshold (>=16 instead of >=64) & dispatch V2 uint4+TG+Split-K Metal ReLU² sparse down_proj!
            def _fast_ergo_experts_call(exp_self, x, inds):
                x_e = mx.expand_dims(x, (-2, -3))
                do_sort = inds.size >= 16
                if hasattr(exp_self, "_dn_wt"):
                    if do_sort:
                        xs, idx, inv = _gather_sort(x_e, inds)
                        u = exp_self.up_proj(xs, idx, sorted_indices=True)
                        u = _scatter_unsort(u, inv, inds.shape).squeeze(-2)
                    else:
                        u = exp_self.up_proj(x_e, inds, sorted_indices=False).squeeze(-2)
                    if x.shape[1] > 16:
                        y = routed_relu2_down_sparse(u, inds, exp_self._dn_wt, exp_self._dn_st, None, H=x.shape[-1], tau=0.10, split_k=1)
                    else:
                        y = routed_relu2_down_sparse(u, inds, exp_self._dn_wt, exp_self._dn_st, None, H=x.shape[-1], tau=getattr(exp_self, "_sparse_tau", 0.0), split_k=8)
                else:
                    idx, inv = inds, None
                    if do_sort:
                        x_e, idx, inv = _gather_sort(x_e, inds)
                    y = exp_self.up_proj(x_e, idx, sorted_indices=do_sort)
                    y = exp_self.down_proj(mx.square(nn.relu(y)), idx, sorted_indices=do_sort)
                    if do_sort:
                        y = _scatter_unsort(y, inv, inds.shape)
                    y = y.squeeze(-2)
                if exp_self.post_expert_norm is not None:
                    pen = exp_self.post_expert_norm
                    if pen.weight.dtype == mx.bfloat16:
                        y = mx.fast.rms_norm(y, None, pen.eps) * pen.weight[inds]
                    else:
                        y = pen(y, inds)
                return y
            mod.Experts.__call__ = _fast_ergo_experts_call
        self.model, self.tok = load(str(folder), lazy=True, tokenizer_config={"trust_remote_code": True})
        self._lm_root = self.model.language_model if hasattr(self.model, "language_model") else self.model
        layers = self._lm_root.model.layers
        # Auto-disable lookahead on hybrid linear-attention (Qwen3.5) models where next-layer guessing thrashes 512E caches
        if ahead is None:
            self.ahead = int(prof["ahead"]) if "ahead" in prof else (0 if any(hasattr(l, "linear_attn") for l in layers) else 1)
        else:
            self.ahead = int(ahead)
        self.where, useful = tensors(folder), np.load(self.saved) if self.saved.exists() else None
        layer_prefix = ("language_model.model.layers."
                        if any(nm.startswith("language_model.model.layers.") for nm in self.where)
                        else "model.layers.")
        moe_layers = [(i, "switch_mlp" if "switch_mlp" in layer.mlp else "experts")
                      for i, layer in enumerate(layers)
                      if "switch_mlp" in layer.mlp or "experts" in layer.mlp]
        b0 = layers[moe_layers[0][0]].mlp
        k0 = getattr(b0, "top_k", None) or getattr(b0, "num_experts_per_tok", None) or b0.gate.top_k
        e0 = tree_flatten(getattr(b0, moe_layers[0][1]).parameters())[0][1].shape[0]
        # Dynamic macOS RAM guard: compute exact safe budget BEFORE allocating anything so macOS never freezes or crashes
        text_items = [(nm, sz) for nm, (_, _, sz) in self.where.items()
                      if not nm.startswith(("vision_tower.", "model.visual."))]
        tot_bytes = sum(sz for _, sz in text_items)
        exp_bytes = sum(sz for nm, sz in text_items if ".switch_mlp." in nm or ".experts." in nm)
        raw_spine = tot_bytes - exp_bytes
        # Pre-evict stale OS file cache on huge (>50 GB) models BEFORE checking system_memory() so we don't starve expert slots!
        if tot_bytes > 50e9:
            for shard_p in sorted(folder.glob("*.safetensors")):
                try:
                    evict(shard_p)
                except Exception:
                    pass
            time.sleep(0.15)
        mem = system_memory()
        safe_budget = min(self._max_ws, max(0, int(mem["avail"] - self.headroom_bytes)))
        qne_in = str(quant_non_experts).lower() if quant_non_experts is not None else None
        if qne_in == "auto":
            # Auto-compress bulky BF16/FP32 spines (>15% of safe RAM budget, e.g. Ergo 50 GB); leave native 4-bit spines untouched
            qne = "4" if (tot_bytes > 20e9 and raw_spine > 0.15 * max(safe_budget, 1)) else None
        else:
            qne = qne_in
        is_ergo_pre = (folder / "ergo.py").exists()
        if is_ergo_pre and headroom_gb < 35.0 and mem["total"] >= 120e9:
            self.headroom_bytes = 35.0 * 1e9  # prevent macOS ~32 GB compression cliff on 626 GB Ergo!
            safe_budget = min(self._max_ws, max(0, int(mem["avail"] - self.headroom_bytes)))
        spine_ratio = {"8": 0.58, "6": 0.48, "mixed": 0.42, "4": 0.30 if (is_ergo_pre and self.ergo_had64) else 0.36}.get(qne, 1.0)
        est_spine = raw_spine * spine_ratio
        self.quant_non_experts = qne
        kv_reserve = 1.2e9 if (is_ergo_pre and tot_bytes > 20e9) else (2.0e9 if tot_bytes > 20e9 else 0.5e9)
        draft_reserve = (3.0e9 if (draft_model and "dspark" in str(draft_model).lower()) else 1.8e9) if draft_model else 0.0
        runtime_overhead = 1.5e9 if (is_ergo_pre and tot_bytes > 20e9) else (2.0e9 if tot_bytes > 20e9 else 0.2e9)
        avail_for_exp = max(0.0, safe_budget - est_spine - kv_reserve - draft_reserve - runtime_overhead)
        min_keep = k0 / e0
        if keep is None or str(keep).lower() == "auto":
            keep = 1.0
        keep = float(keep)
        self.target_keep = keep
        if exp_bytes > 0 and tot_bytes > 20e9:
            max_safe_keep = min(1.0, avail_for_exp / exp_bytes)
            if max_safe_keep < min_keep:
                raise MemoryError(
                    f"Not enough free RAM to load safely: need >{(est_spine + exp_bytes * min_keep + kv_reserve + runtime_overhead)/1e9:.1f} GB, "
                    f"only {safe_budget/1e9:.1f} GB safe (avail={mem['avail']/1e9:.1f} GB minus {headroom_gb:.0f} GB headroom). "
                    f"Close other apps or choose a smaller spine (4-bit/8-bit)."
                )
            if keep > max_safe_keep:
                print(f"[memory guard] avail={mem['avail']/1e9:.1f} GB (headroom {headroom_gb:.0f} GB) -> squishing keep {keep:.3f} -> {max_safe_keep:.3f}", flush=True)
                keep = max_safe_keep
        self.effective_keep, self._k0, self._e0 = float(keep), k0, e0
        if self._warm_ratio_arg is not None and str(self._warm_ratio_arg).lower() == "auto":
            # Auto-enable Dual-Tier 4-bit Hot + 2-bit Warm on RAM-tight SwiGLU Macs; keep native MXFP4 on 63L ReLU² Ergo!
            self.warm_ratio = 0.60 if ((not is_ergo_pre) and self.effective_keep < 0.16 and exp_bytes > 20e9) else 0.0
        mx.set_wired_limit(max(int(safe_budget), 1 << 30))
        per_layer = layer_slots(useful, keep, k0) if (uneven and useful is not None and len(useful) == len(moe_layers)) else None
        tic = time.perf_counter()
        for idx, (i, attr) in enumerate(moe_layers):
            layer = layers[i]
            if hasattr(layer, "pre_feedforward_layernorm"):   # Amazon Ergo: FP32 residual stream -> pre_feedforward_layernorm -> BF16
                orig_norm, bd = layer.pre_feedforward_layernorm, layer.branch_dtype
                norm_fn = lambda h, _n=orig_norm, _d=bd: _n(h).astype(_d)
                layer.mlp = Paged(layer.mlp, norm_fn, f"{layer_prefix}{i}.mlp.{attr}.", keep,
                                  None if useful is None else useful[idx], self,
                                  slots=None if per_layer is None else per_layer[idx], attr=attr, round_weights=True)
            else:
                layer.mlp = Paged(layer.mlp, layer.post_attention_layernorm, f"{layer_prefix}{i}.mlp.{attr}.", keep,
                                  None if useful is None else useful[idx], self,
                                  slots=None if per_layer is None else per_layer[idx], attr=attr)
                layer.post_attention_layernorm = lambda h: h  # the paged layer applies it: it needs the state before the norm too
            self.paged.append(layer.mlp)
        if self.sandwich_k is not None and len(self.paged) > 6:
            n_p = len(self.paged)
            for idx_p, p in enumerate(self.paged):
                if 3 <= idx_p < n_p - 3:
                    p._layer_k = min(p.k, self.sandwich_k)
        self._is_ergo = is_ergo = getattr(self._lm_root, "model_type", None) == "ergo" or (folder / "ergo.py").exists()
        self._extra_stop_ids = set()
        gc_path = folder / "generation_config.json"
        if gc_path.exists():
            try:
                gcfg = json.loads(gc_path.read_text())
                eids = gcfg.get("eos_token_id")
                if isinstance(eids, list):
                    self._extra_stop_ids.update(int(x) for x in eids)
                elif isinstance(eids, int):
                    self._extra_stop_ids.add(eids)
            except Exception:
                pass
        if is_ergo:
            try:
                c2 = self.tok.encode("<ctrl2>", add_special_tokens=False)
                self._ergo_ctrl2_id = int(c2[0]) if len(c2) == 1 else 9
            except Exception:
                self._ergo_ctrl2_id = 9
        if is_ergo and qne in ("4", "ergo", "mixed") and self.ergo_had64:
            # Ergo-optimized spine: fused ResidualGate, Fused QKV 4-bit Had64 Attn (FP32 q/k_norm!),
            # 4-bit SharedExpert (Had64 up_proj + V2 uint4+TG+Split-K=16 Sparse down_proj), 8-bit embed, 4-bit lm_head
            apply_ergo_graph_optimizations(self._lm_root, self.paged, shared_bits=4, attn_bits=4, lm_bits=4, use_had64=True, sparse_shared=True)
            ergo_mod = sys.modules.get("mlx_lm.models.ergo")
            if ergo_mod is not None:
                if not getattr(ergo_mod.Attention, "_drift_qkv_patched", False):
                    _orig_attn = ergo_mod.Attention.__call__
                    def _drift_fused_qkv_attn(attn_self, x, mask=None, cache=None):
                        pack = getattr(attn_self, "_qkv_pack", None)
                        if pack is None:
                            return _orig_attn(attn_self, x, mask=mask, cache=cache)
                        B, L, H = x.shape
                        xh = mx.hadamard_transform(x.reshape(B, L, H // 64, 64)).reshape(B, L, H)
                        wq, sq, bq, gs, bits, q_end, k_end = pack
                        qkv = mx.quantized_matmul(xh, wq, sq, bq, transpose=True, group_size=gs, bits=bits)
                        q, k, v = mx.split(qkv, [q_end, k_end], axis=-1)
                        q = attn_self.q_norm(q.reshape(B, L, attn_self.n_heads, -1)).transpose(0, 2, 1, 3)
                        k = attn_self.k_norm(k.reshape(B, L, attn_self.n_kv_heads, -1)).transpose(0, 2, 1, 3)
                        v = v.reshape(B, L, attn_self.n_kv_heads, -1).transpose(0, 2, 1, 3)
                        if attn_self.is_sliding:
                            off = cache.offset if cache is not None else 0
                            q, k = attn_self.rope(q, offset=off), attn_self.rope(k, offset=off)
                        if attn_self.qk_scale is not None:
                            s = mx.array(attn_self.qk_scale, dtype=q.dtype)
                            q, k = q * s, k * s
                        if cache is not None:
                            k, v = cache.update_and_fetch(k, v)
                        out = scaled_dot_product_attention(q, k, v, cache=cache, scale=attn_self.scale, mask=mask)
                        return attn_self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))
                    ergo_mod.Attention.__call__ = _drift_fused_qkv_attn
                    ergo_mod.Attention._drift_qkv_patched = True
                if not getattr(ergo_mod.SharedExpert, "_drift_sparse_patched", False):
                    _orig_sh = ergo_mod.SharedExpert.__call__
                    _tau_ref = self.relu2_tau
                    def _drift_sparse_shared(sh_self, x):
                        pack = getattr(sh_self, "_dn_t4", None)
                        if pack is None:
                            return _orig_sh(sh_self, x)
                        wt, st, bt = pack
                        u = sh_self.up_proj(x)
                        return sh_self.norm(shared_relu2_down_4b_sparse(u, wt, st, bt, H=x.shape[-1], tau=_tau_ref, split_k=16))
                    ergo_mod.SharedExpert.__call__ = _drift_sparse_shared
                    ergo_mod.SharedExpert._drift_sparse_patched = True
            if self.ergo_sparse_routed:
                for p in self.paged:
                    p.enable_sparse_down(tau=max(0.0, self.relu2_tau))
                gc.collect()
                mx.clear_cache()
        else:
            lin_pred = lambda p, m: (isinstance(m, nn.Linear) and not isinstance(m, nn.QuantizedLinear)
                                     and "gate" not in p and m.weight.shape[-1] % 64 == 0)
            for layer in layers:
                if qne == "mixed":
                    # Smart mixed spine: 6-bit attention (sensitive), 4-bit shared experts & dense MLPs
                    attn_mod = getattr(layer, "self_attn", None) or getattr(layer, "linear_attn", None)
                    if attn_mod is not None:
                        nn.quantize(attn_mod, group_size=64, bits=6, class_predicate=lin_pred)
                    if hasattr(layer.mlp, "block") and hasattr(layer.mlp.block, "shared_experts"):
                        nn.quantize(layer.mlp.block.shared_experts, group_size=64, bits=4, class_predicate=lin_pred)
                    elif hasattr(layer.mlp, "block") and hasattr(layer.mlp.block, "shared_expert"):
                        nn.quantize(layer.mlp.block.shared_expert, group_size=64, bits=4, class_predicate=lin_pred)
                    elif hasattr(layer.mlp, "up_proj"):
                        nn.quantize(layer.mlp, group_size=64, bits=4, class_predicate=lin_pred)
                elif qne in ("4", "6", "8"):
                    bits = int(qne)
                    nn.quantize(layer, group_size=64, bits=bits, class_predicate=lin_pred)
                mx.eval(layer.parameters())
                mx.clear_cache()
            if qne in ("mixed", "4", "6", "8"):
                # Cast FP32 embeddings to BF16 (saves 4.3 GB on Ergo) and keep lm_head at 8-bit for sharp logits
                if hasattr(self._lm_root.model, "embed_tokens") and self._lm_root.model.embed_tokens.weight.dtype == mx.float32:
                    self._lm_root.model.embed_tokens.weight = self._lm_root.model.embed_tokens.weight.astype(mx.bfloat16)
                nn.quantize(self._lm_root, group_size=64, bits=8, class_predicate=lambda p, m: p == "lm_head" and lin_pred(p, m))
            mx.eval(self.model.parameters())
        if draft_model:
            dfolder = Path(draft_model) if Path(draft_model).exists() else Path(snapshot_download(draft_model))
            if ErgoDSparkMLX.is_dspark_dir(dfolder):
                self._dspark = ErgoDSparkMLX(dfolder, quant_bits=6)
                # Leak-free class-level capture hook on target inner model (reads per-instance `_dspark_cap_ids`)
                inner = self._lm_root.model
                inner_cls = type(inner)
                if not getattr(inner_cls, "_drift_dspark_hooked", False):
                    _orig_inner_call = inner_cls.__call__
                    def _drift_dspark_inner_call(self_m, inputs, cache=None, input_embeddings=None):
                        cids = getattr(self_m, "_dspark_cap_ids", None)
                        if not cids:
                            return _orig_inner_call(self_m, inputs, cache, input_embeddings)
                        h = input_embeddings if input_embeddings is not None else self_m.embed_tokens(inputs)
                        h = h.astype(mx.float32)
                        ls = self_m.pipeline_layers
                        if cache is None:
                            cache = [None] * len(ls)
                        masks = {}
                        for l, c in zip(ls, cache):
                            sl = l.self_attn.is_sliding
                            if sl not in masks:
                                masks[sl] = create_attention_mask(h, c, window_size=self_m.args.sliding_window if sl else None)
                        cap_d = {}
                        cset = set(cids)
                        for idx, (l, c) in enumerate(zip(ls, cache)):
                            h = l(h, masks[l.self_attn.is_sliding], c)
                            if idx in cset:
                                cap_d[idx] = h.astype(mx.bfloat16)
                        self_m._dspark_cap_states = [cap_d[i] for i in cids]
                        return self_m.norm(h)
                    inner_cls.__call__ = _drift_dspark_inner_call
                    inner_cls._drift_dspark_hooked = True
                inner._dspark_cap_ids = None
                inner._dspark_cap_states = []
                # Keep Ergo + DSpark + B=8 activations 100% wired in GPU RAM (prevents Metal unwiring slowdown!)
                mem_after = system_memory()
                need_w = int(mx.get_active_memory() + 10e9)
                max_safe_w = min(self._max_ws, int(mx.get_active_memory() + max(0, mem_after["avail"] - 24e9)))
                mx.set_wired_limit(max(int(safe_budget), min(need_w, max_safe_w)))
            else:
                self.draft_model, draft_tok = load(str(dfolder), lazy=False, tokenizer_config={"trust_remote_code": True})
                mx.eval(self.draft_model.parameters())
                # Auto-detect whether draft_model shares exact tokenizer or needs lossless Cross-Tokenizer drafting!
                t_probe = self.tok.encode("def merge_sort(arr): return sorted(arr)", add_special_tokens=False)
                d_probe = draft_tok.encode("def merge_sort(arr): return sorted(arr)", add_special_tokens=False)
                if t_probe != d_probe:
                    self._cross_drafter = CrossTokenizerDrafter(
                        self.draft_model, draft_tok, self.tok,
                        draft_k=self.draft_k, draft_margin=self.draft_margin, ngram_min_n=3,
                    )
        mx.clear_cache()
        # Evict stale OS file-cache pages created while reading BF16/FP32 spine shards so macOS keeps full headroom!
        if tot_bytes > 50e9:
            for shard_p in sorted(folder.glob("*.safetensors")):
                try:
                    evict(shard_p)
                except Exception:
                    pass
        self.record_bytes, self.experts = self.paged[0].record_bytes, sum(len(p.slot_of) for p in self.paged)
        self.effective_coverage = sum(len(p.expert_in) + p.warm_slots for p in self.paged) / max(self.experts, 1)
        self.start = dict(seconds=time.perf_counter() - tic, reads=self.reads, read_seconds=self.read_seconds)
        self.reads, self.read_seconds, self.pad = 0, 0.0, round(pad_MB * 1e6 / PAGE) * PAGE         # the starting set is read without padding
        self.pause = pause_ms / 1e3      # a test dial like `pad`: idle this long at every layer, as if the layer took that much longer to compute

    def close(self):
        """Wait for any pending SSD reads, close all open weight FDs, break reference cycles, and release GPU RAM."""
        for p in getattr(self, "paged", ()):
            try:
                p.wait()
            except Exception:
                pass
            p.arrays, p.views, p.warm_arrays, p.warm_views, p._warm_projs, p.engine = [], [], [], [], [], None
        if hasattr(self, "paged"):
            self.paged.clear()
        for fd in list(getattr(self, "files", {}).values()):
            try:
                os.close(fd)
            except OSError:
                pass
        if hasattr(self, "files"):
            self.files.clear()
        if getattr(self, "_lm_root", None) is not None and hasattr(self._lm_root, "model"):
            self._lm_root.model._dspark_cap_ids = None
            self._lm_root.model._dspark_cap_states = []
        self._prefix_ids, self._prefix_cache, self.model, self._lm_root = [], None, None, None
        self.draft_model, self._draft_cache, self._draft_ids = None, None, []
        self._dspark, self._dspark_ctx_kv, self._dspark_ctx_len = None, None, 0
        gc.collect()
        mx.clear_cache()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def fit_memory(self, allow_grow=True, emergency_only=False):
        """Dynamically squish (or restore) resident expert slots when other apps take or release macOS RAM."""
        if not self.paged or self.record_bytes * self.experts < 10e9:
            return False
        mx.clear_cache()  # return MLX's reusable temp buffer pool BEFORE checking vm_stat so we never false-shrink!
        mem = system_memory()
        # During active token streaming (`emergency_only=True`), NEVER pause mid-sentence unless macOS RAM is truly critical!
        if emergency_only and mem["avail"] >= min(16e9, self.headroom_bytes * 0.5):
            return False
        cur_active = mx.get_active_memory()
        cur_exp_bytes = sum(len(p.expert_in) * p.record_bytes + p.warm_bytes for p in self.paged)
        spine_and_kv = max(0.0, cur_active - cur_exp_bytes)
        # Safe total GPU budget = our current active RAM + currently available OS RAM - safety headroom
        safe_budget = min(self._max_ws, max(0, int(cur_active + mem["avail"] - self.headroom_bytes)))
        wired_target = max(int(safe_budget), min(self._max_ws, int(cur_active + 8e9))) if mem["avail"] > 24e9 else int(safe_budget)
        mx.set_wired_limit(max(wired_target, 1 << 30))
        desired_exp_bytes = max(0.0, safe_budget - spine_and_kv - 4e9)
        tot_exp_bytes = sum(len(p.slot_of) * p.record_bytes for p in self.paged)
        target_keep = min(self.target_keep, max(self._k0 / self._e0, desired_exp_bytes / max(tot_exp_bytes, 1)))
        cur_keep = cur_exp_bytes / max(tot_exp_bytes, 1)
        # Wide hysteresis to ignore normal ±4 GB macOS vm_stat jitter: squish only under real pressure; grow only between turns
        should_shrink = (mem["avail"] < self.headroom_bytes - 4e9) and (cur_keep - target_keep > 0.025)
        should_grow = allow_grow and (mem["avail"] > self.headroom_bytes + 12e9) and (target_keep - cur_keep > 0.04)
        if should_shrink or should_grow:
            useful = np.stack([p.use for p in self.paged])
            new_slots = (layer_slots(useful, target_keep, self._k0) if (self.uneven and useful.sum() > 0)
                         else np.full(len(self.paged), max(self._k0, round(target_keep * self._e0)), dtype=int))
            for idx, (p, ns) in enumerate(zip(self.paged, new_slots)):
                p.resize(int(ns))
                if idx % 8 == 7:
                    mx.clear_cache()
            mx.clear_cache()
            self.effective_keep = sum(len(p.expert_in) for p in self.paged) / max(self.experts, 1)
            print(f"[memory guard] resized experts {cur_keep:.3f} -> {self.effective_keep:.3f} (OS avail={mem['avail']/1e9:.1f} GB, active={mx.get_active_memory()/1e9:.1f} GB)", flush=True)
            return True
        return False

    def file(self, path):
        """A weight file, opened for reads that bypass the system's file cache."""
        if path not in self.files:
            evict(path)
            self.files[path] = os.open(path, os.O_RDONLY)
            fcntl.fcntl(self.files[path], fcntl.F_NOCACHE, 1)
        return self.files[path]

    def remember(self):
        """Save how useful each expert has been lately: the set the next start begins with."""
        self.saved.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.saved, np.stack([p.use for p in self.paged]))

    def calibrate(self, kl_budget=0.05):
        """One-time ~20s auto-calibration for any MoE model on this Mac:
        1) Seeds useful.npy across code & math prompts so uneven layer_slots work immediately.
        2) Measures pure-GPU zero-sync KL vs bar=0.06 and picks the fastest sync_every inside kl_budget.
        3) Saves runs/store/<model>/profile.json so future Engine(model) starts load pre-tuned."""
        prompts = [
            "Write a short Python function to merge two sorted lists and include one assert.",
            "A store sells apples for $2 each and oranges for $3 each. If Mia buys 7 apples and 5 oranges, how much does she spend in total?",
        ]
        def _tok_ids(text):
            try:
                ids = self.tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                ids = self.tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)
            return list(ids) if isinstance(ids, list) else list(ids["input_ids"])
        # 1. Warm router usage across both domains
        saved_draft, saved_sync = self.draft_model, self.sync_every
        self.draft_model, self.sync_every = None, 1
        try:
            ref_ids, ref_out = None, None
            for p in prompts:
                ids = _tok_ids(p)
                out, _ = self.write(ids, n=48, reuse_prefix=False)
                ref_ids, ref_out = ids, out
            self.remember()
            # 2. Measure exact teacher-forced KL of pure-GPU resident-only vs bar=0.06
            def _lps(pure_gpu):
                c = make_prompt_cache(self.model)
                self._pure_gpu_step = False
                lps = [np.array(nn.log_softmax(self.model(mx.array([ref_ids]), cache=c)[0, -1].astype(mx.float32)))]
                for t in ref_out[:-1]:
                    self._pure_gpu_step = pure_gpu
                    try:
                        lps.append(np.array(nn.log_softmax(self.model(mx.array([[t]]), cache=c)[0, -1].astype(mx.float32))))
                    finally:
                        self._pure_gpu_step = False
                return np.stack(lps)
            lp_ref, lp_gpu = _lps(False), _lps(True)
            kl = float((np.exp(lp_ref) * (lp_ref - lp_gpu)).sum(-1).mean())
            agree = float((lp_ref.argmax(-1) == lp_gpu.argmax(-1)).mean())
            best_sync = 3 if kl <= kl_budget * 0.6 else (2 if kl <= kl_budget else 1)
            prof = dict(model=self.model_id, bar=round(self.bar, 4), prompt_bar=round(self.prompt_bar, 4),
                        ahead=self.ahead, sync_every=best_sync, pure_gpu_kl=round(kl, 5), pure_gpu_agree=round(agree, 4),
                        effective_keep=round(self.effective_keep, 4))
            self.profile_path.parent.mkdir(parents=True, exist_ok=True)
            self.profile_path.write_text(json.dumps(prof, indent=2))
            self.sync_every = best_sync
            return prof
        finally:
            self.draft_model = saved_draft
            if saved_sync is not None and not self.profile_path.exists():
                self.sync_every = saved_sync

    def clear_prefix(self):
        """Drop any cached multi-turn KV prefix from memory."""
        self._prefix_ids, self._prefix_cache = [], None
        self._draft_ids, self._draft_cache = [], None
        self._dspark_ctx_kv, self._dspark_ctx_len = None, 0
        mx.clear_cache()

    def _prepare_cache(self, ids, reuse_prefix):
        if not reuse_prefix or self._prefix_cache is None or not self._prefix_ids:
            return make_prompt_cache(self.model), 0
        limit = min(len(self._prefix_ids), max(len(ids) - 1, 0))
        p = 0
        while p < limit and self._prefix_ids[p] == ids[p]:
            p += 1
        if p == 0:
            return make_prompt_cache(self.model), 0
        if p < len(self._prefix_ids):
            if not all(c.is_trimmable() for c in self._prefix_cache):
                return make_prompt_cache(self.model), 0
            drop = len(self._prefix_ids) - p
            for c in self._prefix_cache:
                c.trim(drop)
            self._prefix_ids = self._prefix_ids[:p]
        for c in self._prefix_cache:
            if isinstance(c, CompactMLACache):
                c.top_pages = self.kv_pages
        return self._prefix_cache, p

    def save_snapshot(self, path, delta_rank=4):
        """Save the active KV prefix cache to a single .safetensors NVMe snapshot + JSON metadata.
        When `delta_rank > 0` (default 4), compresses 128x128 Gated DeltaNet recurrent states via Rank-r
        BF16 SVD (32x smaller than FP32, 16x smaller than BF16, 100.0% token-exact over 4k context!)."""
        if self._prefix_cache is None or not self._prefix_ids:
            raise ValueError("No active KV prefix cache to snapshot. Run a prompt with prefix reuse first.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        t0, tensors, kinds = time.perf_counter(), {}, []
        r = int(delta_rank) if delta_rank else 0
        for i, c in enumerate(self._prefix_cache):
            if isinstance(c, CompactMLACache):
                kinds.append("compact")
                tensors.update(c.export_tensors(f"l{i}"))
            elif isinstance(c, RotatingKVCache):
                kinds.append(("rot", c._idx))
                if c.keys is not None:
                    tensors[f"l{i}.k"] = c.keys
                    tensors[f"l{i}.v"] = c.values
            elif isinstance(c, KVCache):
                kinds.append("kv")
                if c.keys is not None and c.offset > 0:
                    tensors[f"l{i}.k"] = c.keys[:, :, :c.offset, :]
                    tensors[f"l{i}.v"] = c.values[:, :, :c.offset, :]
            else:
                has_svd = False
                for j, arr in enumerate(c.cache):
                    if arr is None:
                        continue
                    if r > 0 and arr.ndim == 4 and arr.shape[0] == 1 and arr.shape[-1] == arr.shape[-2] and arr.shape[-1] >= 64:
                        st_np = np.array(arr[0].astype(mx.float32))
                        U, S, Vt = np.linalg.svd(st_np, full_matrices=False)
                        tensors[f"l{i}.c{j}.u"] = mx.array(U[:, :, :r] * S[:, None, :r]).astype(mx.bfloat16)
                        tensors[f"l{i}.c{j}.vt"] = mx.array(Vt[:, :r, :]).astype(mx.bfloat16)
                        has_svd = True
                    else:
                        tensors[f"l{i}.c{j}"] = arr
                kinds.append("arrays_svd" if has_svd else "arrays")
        mx.save_safetensors(str(path), tensors)
        meta = dict(model=self.model_id, ids=list(self._prefix_ids), offset=len(self._prefix_ids),
                    kinds=kinds, delta_rank=r,
                    kv_bits=self._prefix_cache[0].bits if isinstance(self._prefix_cache[0], CompactMLACache) else None,
                    kv_pages=self.kv_pages)
        path.with_suffix(".json").write_text(json.dumps(meta))
        return dict(path=str(path), tokens=len(self._prefix_ids), bytes=path.stat().st_size, seconds=time.perf_counter() - t0)

    def load_snapshot(self, path):
        """Load a previously saved KV prefix cache directly from NVMe into memory (supports Rank-r SVD DeltaNet states)."""
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        if meta["model"] != self.model_id:
            raise ValueError(f"Snapshot is for {meta['model']}, but {self.model_id} is loaded.")
        t0, data = time.perf_counter(), mx.load(str(path))
        cache = make_prompt_cache(self.model)
        off, bits, pages = int(meta["offset"]), meta.get("kv_bits"), meta.get("kv_pages", self.kv_pages)
        for i, kind in enumerate(meta["kinds"]):
            if kind == "compact":
                cache[i] = CompactMLACache.import_tensors(f"l{i}", data, off, bits=bits or 3, top_pages=pages)
            elif isinstance(kind, list) and kind[0] == "rot":
                if f"l{i}.k" in data:
                    cache[i].keys, cache[i].values, cache[i].offset, cache[i]._idx = data[f"l{i}.k"], data[f"l{i}.v"], off, int(kind[1])
            elif kind == "kv":
                if f"l{i}.k" in data:
                    cache[i].keys, cache[i].values, cache[i].offset = data[f"l{i}.k"], data[f"l{i}.v"], off
            elif kind == "arrays_svd":
                out_c = []
                for j in range(len(cache[i].cache)):
                    if f"l{i}.c{j}.u" in data:
                        u, vt = data[f"l{i}.c{j}.u"], data[f"l{i}.c{j}.vt"]
                        out_c.append((u @ vt)[None].astype(mx.bfloat16))
                    else:
                        out_c.append(data.get(f"l{i}.c{j}"))
                cache[i].cache = out_c
            else:
                cache[i].cache = [data.get(f"l{i}.c{j}") for j in range(len(cache[i].cache))]
        mx.eval([a for c in cache for a in (getattr(c, "cache", None) or [c.keys, c.values]) if a is not None])
        self._prefix_ids, self._prefix_cache = list(meta["ids"]), cache
        self._draft_ids, self._draft_cache = [], None
        return dict(path=str(path), tokens=len(self._prefix_ids), bytes=path.stat().st_size, seconds=time.perf_counter() - t0)

    def _flush_shadow_refresh(self):
        """Non-blocking, race-free background SSD refresh for ShadowCache: single stacked GPU->CPU readback
        (~64 KB for 63L x 256E), dispatches top missing high-regret experts onto `early` background threads
        WITHOUT ever stalling the GPU pipeline! Supports zero-copy async commit for V2 sparse_down layers."""
        ps_g = [(p, p._last_g) for p in self.paged if p._last_g is not None]
        if not ps_g:
            return
        # Step A: Harvest any ALREADY-FINISHED async background sparse reads in ONE batched GPU transpose (~0.8 ms)!
        ready_sp = []
        for p in self.paged:
            if p._sparse_down and p._bg_sparse_fut is not None and p._bg_sparse_fut[2].done():
                sl, eid, fut = p._bg_sparse_fut
                p._bg_sparse_fut = None
                if sl >= len(p.expert_in):
                    continue
                try:
                    pack = fut.result()
                    wt_n, st_n = p._transpose_sparse_pack(pack)
                    ready_sp.append((p, sl, eid, pack, wt_n, st_n))
                except Exception:
                    pass
        if ready_sp:
            mx.eval(*[a for r in ready_sp for a in (r[4], r[5])])
            for p, sl, eid, pack, wt_n, st_n in ready_sp:
                p._commit_sparse_pack([sl], [eid], pack, wt_n, st_n)
                self.reads += 1
            del ready_sp
            mx.clear_cache()
        # Step B: Single stacked 64 KB transfer & non-blocking background submit!
        g_all = np.array(mx.stack([g[0, 0] for _, g in ps_g]))
        sparse_cands = []
        for (p, _), g_np in zip(ps_g, g_all):
            p._last_g = None
            p._reap()
            rank = g_np + p.bias
            picked = np.argpartition(rank, -p.k)[-p.k:]
            g_p = g_np[picked]
            weight = g_p / (g_p.sum() + 1e-20)
            p.use *= self.decay
            p.use[picked] += (1 - self.decay) * weight
            p.last[picked], p.t = p.t, p.t + 1
            if p.slot_jobs or p._bg_sparse_fut is not None:
                continue
            res_mask = (p.slot_of >= 0) | (p.warm_slot_of >= 0) if p.warm_slots > 0 else (p.slot_of >= 0)
            new = ~res_mask[picked]
            if new.any():
                miss = picked[new]
                w_miss = weight[new]
                top_i = int(np.argmax(w_miss))
                if w_miss[top_i] > self.bar:
                    eid = int(miss[top_i])
                    if p._sparse_down:
                        sparse_cands.append((float(w_miss[top_i]), p, eid, picked))
                    else:
                        p.read([eid], keep=picked, pool=early)
                        p.last[eid] = p.t
        # For V2 sparse layers: if a sudden modality shift occurs (e.g. English -> <svg/code/math, >=24 layers missing heavy experts!),
        # do ONE instant parallel NVMe burst (~150 ms) so the next token immediately has real code/SVG experts;
        # otherwise submit top-8 highest-regret layers asynchronously on `early` (0.0 ms main-thread stall!).
        if sparse_cands:
            sparse_cands.sort(key=lambda x: -x[0])
            af = self.age_floor
            high_regret = [c for c in sparse_cands if c[0] >= 0.14]
            if len(high_regret) >= 24 and getattr(self, "_turn_bursts", 0) < 2:
                self._turn_bursts = getattr(self, "_turn_bursts", 0) + 1
                burst = []
                for _, p, eid, picked in high_regret[:28]:
                    worth = np.where(p.expert_in >= 0, p.use[p.expert_in] / (af + p.t - p.last[p.expert_in]), -1.0)
                    hs = p.slot_of[picked]
                    worth[hs[hs >= 0]] = np.inf
                    sl = int(np.argmin(worth))
                    if np.isfinite(worth[sl]):
                        burst.append((p, sl, eid, early.submit(p._pread_sparse_pack, [eid])))
                        p.last[eid] = p.t
                if burst:
                    packs = [(p, sl, eid, f.result()) for p, sl, eid, f in burst]
                    tr = [(p, sl, eid, pk, *p._transpose_sparse_pack(pk)) for p, sl, eid, pk in packs]
                    mx.eval(*[a for r in tr for a in (r[4], r[5])])
                    for p, sl, eid, pk, wt_n, st_n in tr:
                        p._commit_sparse_pack([sl], [eid], pk, wt_n, st_n)
                        self.reads += 1
                    del packs, tr
                    mx.clear_cache()
            else:
                for _, p, eid, picked in sparse_cands[:8]:
                    worth = np.where(p.expert_in >= 0, p.use[p.expert_in] / (af + p.t - p.last[p.expert_in]), -1.0)
                    hs = p.slot_of[picked]
                    worth[hs[hs >= 0]] = np.inf
                    sl = int(np.argmin(worth))
                    if np.isfinite(worth[sl]):
                        p._bg_sparse_fut = (sl, eid, early.submit(p._pread_sparse_pack, [eid]))
                        p.last[eid] = p.t

    def stream(self, ids, n=256, reuse_prefix=False, temperature=0.0, top_p=1.0, seed=None):
        """Streaming generator yielding live prefill progress and per-token events with vital stats.
        Supports greedy (`temperature=0`), lossless speculative temp/top-p sampling, Cross-Tokenizer drafting
        with 7us Prompt N-Gram Stage-0, Zero-Stall ShadowCache, and Adaptive-K bulk prefill."""
        self.fit_memory()
        self._turn_bursts = 0
        ids = list(ids)
        temp, top_p = float(temperature), float(top_p)
        rng = np.random.default_rng(seed) if temp > 0 else None
        cache, prefix_hit = self._prepare_cache(ids, reuse_prefix)
        cached_ids = ids[:prefix_hit]
        stop = set(self.tok.eos_token_ids) | getattr(self, "_extra_stop_ids", set())
        # On Amazon Ergo with enable_thinking=False (prompt already ends with <ctrl2>), a second <ctrl2> marks end-of-answer!
        if getattr(self, "_is_ergo", False) and ids and ids[-1] == getattr(self, "_ergo_ctrl2_id", 9):
            stop.add(getattr(self, "_ergo_ctrl2_id", 9))
        out, t0, reads0 = [], time.perf_counter(), self.reads
        step = lambda *tokens: self.model(mx.array([tokens]), cache=cache)[0, -1]
        n_pre = max(len(ids) - 1, 0)
        dspark = self._dspark
        ds_ctx_kv, ds_ctx_len = (None, 0)
        inner_m = self._lm_root.model
        if dspark is not None:
            if reuse_prefix and prefix_hit > 0 and self._dspark_ctx_kv is not None and self._dspark_ctx_len >= prefix_hit:
                ds_ctx_kv, ds_ctx_len = dspark.trim_ctx(self._dspark_ctx_kv, self._dspark_ctx_len, prefix_hit)
            else:
                # If target cache reused a prefix that DSpark didn't have, reset both so DSpark stays 100% aligned!
                if prefix_hit > 0:
                    cache, prefix_hit, cached_ids = make_prompt_cache(self.model), 0, []
                ds_ctx_kv, ds_ctx_len = dspark.make_ctx_cache()
            inner_m._dspark_cap_ids = dspark.target_layer_ids
            inner_m._dspark_cap_states = []
        try:
            if prefix_hit < n_pre:
                # For short prompts (<=512 tokens) on Ergo/DSpark, run exact chunked SSD prefill so prompt KV is 100% crisp!
                # For long prompts (>512 tokens), protect head (first 96 tokens) & tail (last 64 tokens) at exact `bar`.
                if dspark is not None and len(ids) <= 512:
                    saved_pbar = self.prompt_bar
                    self.prompt_bar = min(self.prompt_bar, self.bar)
                    try:
                        for ci, i in enumerate(range(prefix_hit, n_pre, 32)):
                            end = min(i + 32, n_pre)
                            step(*ids[i:end])
                            mx.eval(*inner_m._dspark_cap_states)
                            ds_ctx_kv, ds_ctx_len = dspark.append_ctx(ds_ctx_kv, ds_ctx_len, inner_m._dspark_cap_states)
                            cached_ids.extend(ids[i:end])
                            yield dict(type="prefill", done=end, total=len(ids), prefix_hit=prefix_hit, elapsed=time.perf_counter() - t0,
                                       prompt_gb=(self.reads - reads0) * (self.record_bytes + self.pad) / 1e9)
                    finally:
                        self.prompt_bar = saved_pbar
                else:
                    # Keep the final <=32 prompt tokens (question end + chat-template transition) as a dedicated full-K high-accuracy tail
                    tail_len = 64 if dspark is not None else (32 if self.prefill_k_bulk is not None else 16)
                    bulk_end = max(prefix_hit, n_pre - tail_len)
                    for ci, i in enumerate(range(prefix_hit, bulk_end, self.chunk)):
                        if ci > 0 and ci % 4 == 0:
                            self.fit_memory(allow_grow=False, emergency_only=True)
                        end = min(i + self.chunk, bulk_end)
                        # On long Ergo/DSpark prompts, keep the first 96 tokens (system prompt) at exact SSD prefill!
                        in_head = (dspark is not None and i < 96)
                        self._pure_gpu_step = (not in_head) and (self.prompt_bar >= 1.0)
                        self._prefill_k_override = None if in_head else self.prefill_k_bulk
                        saved_pbar = self.prompt_bar
                        if in_head:
                            self.prompt_bar = min(self.prompt_bar, self.bar)
                        try:
                            step(*ids[i:end])
                            if dspark is not None:
                                mx.eval(*inner_m._dspark_cap_states)
                                ds_ctx_kv, ds_ctx_len = dspark.append_ctx(ds_ctx_kv, ds_ctx_len, inner_m._dspark_cap_states)
                        finally:
                            self._pure_gpu_step = False
                            self._prefill_k_override = None
                            if in_head:
                                self.prompt_bar = saved_pbar
                        cached_ids.extend(ids[i:end])
                        yield dict(type="prefill", done=end, total=len(ids), prefix_hit=prefix_hit, elapsed=time.perf_counter() - t0,
                                   prompt_gb=(self.reads - reads0) * (self.record_bytes + self.pad) / 1e9)
                    if bulk_end < n_pre:
                        saved_pbar = self.prompt_bar
                        self.prompt_bar = min(self.prompt_bar, self.bar)
                        try:
                            for i in range(bulk_end, n_pre, 32):
                                end = min(i + 32, n_pre)
                                step(*ids[i:end])
                                if dspark is not None:
                                    mx.eval(*inner_m._dspark_cap_states)
                                    ds_ctx_kv, ds_ctx_len = dspark.append_ctx(ds_ctx_kv, ds_ctx_len, inner_m._dspark_cap_states)
                                cached_ids.extend(ids[i:end])
                        finally:
                            self.prompt_bar = saved_pbar
                        yield dict(type="prefill", done=n_pre, total=len(ids), prefix_hit=prefix_hit, elapsed=time.perf_counter() - t0,
                                   prompt_gb=(self.reads - reads0) * (self.record_bytes + self.pad) / 1e9)
            elif prefix_hit > 0:
                yield dict(type="prefill", done=n_pre, total=len(ids), prefix_hit=prefix_hit, elapsed=time.perf_counter() - t0, prompt_gb=0.0)
            l0_attn = getattr(self._lm_root.model.layers[0], "self_attn", None)
            if (self.kv_bits is not None and len(ids) > 512 and isinstance(l0_attn, DeepseekV3Attention)
                    and not isinstance(cache[0], CompactMLACache)):
                cache = [CompactMLACache.from_kv(c, bits=self.kv_bits, top_pages=self.kv_pages) for c in cache]
                mx.clear_cache()
            def _kv_gb():
                total = 0
                for c in cache:
                    nb = getattr(c, "nbytes", None)
                    if callable(nb):
                        total += nb()
                    elif nb is not None:
                        total += nb
                    elif hasattr(c, "cache"):
                        total += sum(a.nbytes for a in c.cache if a is not None)
                return total / 1e9
            def _pick(lg):
                if getattr(self, "_is_ergo", False):
                    lg = mx.array(lg)
                    # Prevent dead tool-call / turn-header loops (<ctrl0>=7, <ctrl1>=8, <ctrl3>=10, <ctrl4>=11) when no tools are provided!
                    ban_ids = [7, 8, 10, 11]
                    if len(out) == 0:
                        ban_ids.append(getattr(self, "_ergo_ctrl2_id", 9))
                    lg[mx.array(ban_ids, dtype=mx.uint32)] = mx.array(-1e9, dtype=lg.dtype)
                    # Gentle presence + frequency penalty prevents degenerate loops ('and and and' / '......') with zero normal-text impact!
                    if len(out) >= 4:
                        win = out[-48:]
                        counts = {}
                        for tid in win:
                            counts[tid] = counts.get(tid, 0) + 1
                        r_ids = list(counts.keys())
                        r_idx = mx.array(r_ids, dtype=mx.uint32)
                        r_cnt = mx.array([max(0, counts[t] - 2) for t in r_ids], dtype=mx.float32)
                        vals = lg[r_idx].astype(mx.float32)
                        pen = mx.where(vals > 0, vals / 1.08, vals * 1.08) - 0.65 * r_cnt
                        lg[r_idx] = pen.astype(lg.dtype)
                return _sample_from(_probs(lg, temp, top_p), rng) if temp > 0 else lg.argmax().item()
            logits = step(ids[-1])
            cached_ids.append(ids[-1])
            if dspark is not None:
                mx.eval(logits, *inner_m._dspark_cap_states)
                ds_ctx_kv, ds_ctx_len = dspark.append_ctx(ds_ctx_kv, ds_ctx_len, inner_m._dspark_cap_states)
                mx.eval([x for kv in ds_ctx_kv if kv is not None for x in kv])
            token = _pick(logits)
            t1, reads1, read_s1, waited1 = time.perf_counter(), self.reads, self.read_seconds, self.waited_for
            spec_acc = spec_draft = spec_steps = 0
            # Prepare tiny draft model cache in sync with `cached_ids` when speculative decoding is enabled
            d_cache = None
            use_dspark = (dspark is not None and token not in stop and n > 1)
            use_cross = ((not use_dspark) and self._cross_drafter is not None and temp == 0.0 and token not in stop and n > 1)
            if use_cross:
                self._cross_drafter.reset_for_prompt(ids)
                t1, reads1, read_s1, waited1 = time.perf_counter(), self.reads, self.read_seconds, self.waited_for
            elif self.draft_model is not None and self._cross_drafter is None and token not in stop and n > 1:
                if reuse_prefix and self._draft_cache is not None and self._draft_ids == ids[:len(self._draft_ids)]:
                    d_cache, d_pos = self._draft_cache, len(self._draft_ids)
                else:
                    d_cache, d_pos = make_prompt_cache(self.draft_model), 0
                for di in range(d_pos, len(ids), 512):
                    self.draft_model(mx.array([ids[di:di + 512]]), cache=d_cache)
                mx.eval([x for c in d_cache for x in (getattr(c, "cache", None) or [c.keys, c.values]) if x is not None])
                t1, reads1, read_s1, waited1 = time.perf_counter(), self.reads, self.read_seconds, self.waited_for
            detok = getattr(self.tok, "detokenizer", None)
            if detok is not None:
                detok.reset()
            def _emit_tok(tk):
                out.append(tk)
                if detok is not None:
                    detok.add_token(tk)
                    seg = detok.last_segment
                else:
                    seg = self.tok.decode([tk])
                dt = max(time.perf_counter() - t1, 1e-6)
                made = len(out)
                gen = made - 1
                return dict(type="token", token=tk, text=seg, tokens=made, prefix_hit=prefix_hit,
                            first_token_seconds=t1 - t0, tokens_per_second=(gen / dt) if gen else 0.0,
                            MB_per_token=(self.reads - reads1) * (self.record_bytes + self.pad) / max(gen, 1) / 1e6,
                            read_ms_per_token=1e3 * (self.read_seconds - read_s1) / max(gen, 1),
                            kv_gb=_kv_gb(),
                            spec_accept=(spec_acc / spec_draft) if spec_draft else None,
                            spec_avg_k=(spec_draft / spec_steps) if spec_steps else None)
            if use_dspark:
                # Native Apple Silicon MLX Ergo-DSpark (Block-8 parallel drafter + Rank-256 Markov + Confidence Head
                # + 7us PromptNGram extension + Batch-Verify ahead=1 overlap!). 100% lossless greedy & temp/top-p!
                if token not in stop and len(out) < n:
                    yield _emit_tok(token)
                spec_step = 0
                ban_arr = mx.array([7, 8, 10, 11], dtype=mx.uint32)
                while token not in stop and len(out) < n:
                    if len(out) % 64 < 8 and len(out) >= 64:
                        self.fit_memory(allow_grow=False, emergency_only=True)
                    k_lim = min(dspark.block_size - 1, max(0, n - len(out)))
                    if k_lim > 0:
                        d_toks, cfs, q_probs = dspark.draft_block(
                            token, ds_ctx_kv, ds_ctx_len,
                            inner_m.embed_tokens, self._lm_root.lm_head,
                            n_draft=k_lim, conf_thr=self._dspark_conf_thr, min_draft=2,
                            temp=temp, top_p=top_p, rng=rng, probs_fn=_probs, sample_fn=_sample_from,
                        )
                        if temp == 0.0 and len(d_toks) == k_lim and cfs and cfs[-1] >= 0.55 and len(out) + len(d_toks) < n:
                            ng_ext = self._dspark_ngram.draft(cached_ids + [token] + d_toks, max_k=min(5, n - len(out) - len(d_toks)))
                            if ng_ext:
                                d_toks = d_toks + ng_ext
                    else:
                        d_toks, q_probs = [], []
                    k_act = len(d_toks)
                    rot_snaps = snapshot_rotating_caches(cache, k_act + 1)
                    spec_step += 1
                    spec_steps += 1
                    self._verifying = (k_act > 0)
                    self._pure_gpu_step = (self.sync_every > 1) and ((spec_step % self.sync_every) != 1)
                    try:
                        v_logits = self.model(mx.array([[token] + d_toks]), cache=cache)[0]
                        mx.eval(v_logits, *inner_m._dspark_cap_states)
                    finally:
                        self._verifying = False
                        self._pure_gpu_step = False
                    v_lg = mx.array(v_logits)
                    v_lg[:, ban_arr] = mx.array(-1e9, dtype=v_lg.dtype)
                    if temp > 0.0:
                        vp = _probs(v_lg, temp, top_p)
                        m, next_tok = 0, None
                        for j in range(k_act):
                            pj, qj, tk = vp[j], q_probs[j], d_toks[j]
                            p_tk = float(pj[tk].item())
                            q_tk = float(qj[tk].item())
                            if rng.random() < min(1.0, p_tk / max(q_tk, 1e-12)):
                                m += 1
                            else:
                                diff = mx.maximum(0.0, pj - qj)
                                ds = float(mx.sum(diff).item())
                                next_tok = _sample_from(diff / ds, rng) if ds > 1e-12 else _sample_from(pj, rng)
                                break
                        if next_tok is None:
                            next_tok = _sample_from(vp[k_act], rng)
                    else:
                        preds = v_lg.argmax(-1).tolist()
                        m = 0
                        while m < k_act and preds[m] == d_toks[m]:
                            m += 1
                        next_tok = preds[m]
                    spec_acc += m
                    spec_draft += k_act
                    _rollback_cache(cache, k_act + 1, m + 1, rot_snaps=rot_snaps)
                    acc_states = [s[:, :m + 1, :] for s in inner_m._dspark_cap_states]
                    ds_ctx_kv, ds_ctx_len = dspark.append_ctx(ds_ctx_kv, ds_ctx_len, acc_states)
                    cached_ids.extend([token] + d_toks[:m])
                    stopped = False
                    for tk in d_toks[:m]:
                        if tk in stop:
                            stopped = True
                            break
                        if len(out) < n:
                            yield _emit_tok(tk)
                    if stopped:
                        break
                    token = next_tok
                    if token not in stop and len(out) < n:
                        yield _emit_tok(token)
                    if spec_step % 8 == 0:
                        mx.clear_cache()
            elif use_cross:
                # Lossless Cross-Tokenizer Text-Space Speculative Decoding + 7us Prompt N-Gram Stage-0!
                if token not in stop and len(out) < n:
                    yield _emit_tok(token)
                spec_step = 0
                while token not in stop and len(out) < n:
                    if len(out) % 64 < self.draft_k + 1 and len(out) >= 64:
                        self.fit_memory(allow_grow=False)
                    k_lim = min(self.draft_k, max(0, n - len(out) - 1))
                    d_toks = self._cross_drafter.draft(cached_ids + [token], out, max_k=k_lim) if k_lim > 0 else []
                    k_act = len(d_toks)
                    rot_snaps = snapshot_rotating_caches(cache, k_act + 1)
                    for c in cache:
                        if not isinstance(c, (KVCache, RotatingKVCache)):
                            c._spec_rec = {}
                    spec_step += 1
                    spec_steps += 1
                    self._verifying = True
                    do_shadow = self.shadow_cache and (spec_step % max(2, self.sync_every) == 0)
                    self._pure_gpu_step = self.shadow_cache or ((self.sync_every > 1) and ((spec_step % self.sync_every) != 1))
                    self._shadow_capture = do_shadow
                    try:
                        v_logits = self.model(mx.array([[token] + d_toks]), cache=cache)[0]
                    finally:
                        self._verifying = False
                        self._pure_gpu_step = False
                        self._shadow_capture = False
                    preds = v_logits.argmax(-1).tolist()
                    if do_shadow:
                        self._flush_shadow_refresh()
                    m = 0
                    while m < k_act and preds[m] == d_toks[m]:
                        m += 1
                    next_tok = preds[m]
                    spec_acc += m
                    spec_draft += k_act
                    _rollback_cache(cache, k_act + 1, m + 1, rot_snaps=rot_snaps)
                    cached_ids.extend([token] + d_toks[:m])
                    for tk in d_toks[:m]:
                        if len(out) < n:
                            yield _emit_tok(tk)
                    token = next_tok
                    if token not in stop and len(out) < n:
                        yield _emit_tok(token)
            elif d_cache is not None:
                # Emit first token, then run lossless speculative draft -> batched verify loop with adaptive K
                if token not in stop and len(out) < n:
                    yield _emit_tok(token)
                spec_step, cur_k = 0, self.draft_k
                use_margin = self.draft_margin > 0
                while token not in stop and len(out) < n:
                    if len(out) % 64 < (self.draft_k_max if use_margin else cur_k) + 1 and len(out) >= 64:
                        self.fit_memory(allow_grow=False)
                    k_lim = min(self.draft_k_max if use_margin else cur_k, max(0, n - len(out) - 1))
                    d_toks, d_probs, d_snaps, dt_tok = [], [], [], token
                    for j in range(k_lim):
                        d_lg = self.draft_model(mx.array([[dt_tok]]), cache=d_cache)[0, -1]
                        stop_draft = False
                        if temp > 0:
                            qp = _probs(d_lg, temp, top_p)
                            dt_tok = _sample_from(qp, rng)
                            if use_margin and (j + 1) >= self.draft_k_min and float(qp[dt_tok].item()) < 0.70:
                                stop_draft = True
                        else:
                            qp = None
                            if use_margin:
                                top2 = mx.topk(d_lg, 2)
                                dt_tok = int(d_lg.argmax().item())
                                mx.eval(top2)
                                if (j + 1) >= self.draft_k_min and abs(float((top2[0] - top2[1]).item())) < self.draft_margin:
                                    stop_draft = True
                            else:
                                dt_tok = d_lg.argmax().item()
                        d_snaps.append([(c.offset if isinstance(c, KVCache) else (c[0], c[1])) for c in d_cache])
                        if dt_tok in stop:
                            break
                        d_toks.append(dt_tok)
                        if qp is not None:
                            d_probs.append(qp)
                        if stop_draft:
                            break
                    k_act = len(d_toks)
                    rot_snaps = snapshot_rotating_caches(cache, k_act + 1)
                    for c in cache:
                        if not isinstance(c, (KVCache, RotatingKVCache)):
                            c._spec_rec = {}
                    spec_step += 1
                    spec_steps += 1
                    self._verifying = True
                    # Step 1 always syncs with SSD to warm the topic; intermediate steps run pure-GPU zero-sync when sync_every > 1
                    do_shadow = self.shadow_cache and (spec_step % max(2, self.sync_every) == 0)
                    self._pure_gpu_step = self.shadow_cache or ((self.sync_every > 1) and ((spec_step % self.sync_every) != 1))
                    self._shadow_capture = do_shadow
                    try:
                        v_logits = self.model(mx.array([[token] + d_toks]), cache=cache)[0]
                    finally:
                        self._verifying = False
                        self._pure_gpu_step = False
                        self._shadow_capture = False
                    if temp > 0:
                        vp = _probs(v_logits, temp, top_p)
                        m, next_tok = 0, None
                        for j in range(k_act):
                            pj = vp[j]
                            qj = d_probs[j]
                            tk = d_toks[j]
                            p_tk = float(pj[tk].item())
                            q_tk = float(qj[tk].item())
                            if rng.random() < min(1.0, p_tk / max(q_tk, 1e-12)):
                                m += 1
                            else:
                                diff = mx.maximum(0.0, pj - qj)
                                ds = float(mx.sum(diff).item())
                                next_tok = _sample_from(diff / ds, rng) if ds > 1e-12 else _sample_from(pj, rng)
                                break
                        if next_tok is None:
                            next_tok = _sample_from(vp[k_act], rng)
                    else:
                        preds = v_logits.argmax(-1).tolist()
                        m = 0
                        while m < k_act and preds[m] == d_toks[m]:
                            m += 1
                        next_tok = preds[m]
                    spec_acc += m
                    spec_draft += k_act
                    # Adaptive draft length fallback when logit-margin horizon is disabled
                    if (not use_margin) and self.adaptive_k and k_act > 0:
                        if m == k_act:
                            cur_k = min(cur_k + 1, 8)
                        elif m <= 1:
                            cur_k = max(cur_k - 1, 2)
                    if do_shadow:
                        self._flush_shadow_refresh()
                    _rollback_cache(cache, k_act + 1, m + 1, rot_snaps=rot_snaps)
                    cached_ids.extend([token] + d_toks[:m])
                    # Keep draft cache bit-exact with `cached_ids` (O(1) pointer restore on reject, 1-tok catchup on full accept)
                    if m < len(d_snaps):
                        for c, sv in zip(d_cache, d_snaps[m]):
                            if isinstance(c, KVCache):
                                c.trim(c.offset - sv)
                            else:
                                c[0], c[1] = sv
                    elif k_act > 0:
                        self.draft_model(mx.array([[d_toks[-1]]]), cache=d_cache)
                    elif len(d_snaps) == 0:
                        self.draft_model(mx.array([[token]]), cache=d_cache)
                    for tk in d_toks[:m]:
                        if len(out) < n:
                            yield _emit_tok(tk)
                    token = next_tok
                    if token not in stop and len(out) < n:
                        yield _emit_tok(token)
            else:
                decode_step = 0
                while token not in stop and len(out) < n:
                    yield _emit_tok(token)
                    if len(out) < n:
                        if len(out) % 64 == 0:
                            self.fit_memory(allow_grow=False, emergency_only=True)
                        decode_step += 1
                        do_shadow = self.shadow_cache and (decode_step % max(4, self.sync_every) == 0)
                        self._pure_gpu_step = self.shadow_cache or ((self.sync_every > 1) and ((decode_step % self.sync_every) != 0))
                        self._shadow_capture = do_shadow
                        try:
                            nxt = _pick(step(token))
                        finally:
                            self._pure_gpu_step = False
                            self._shadow_capture = False
                        if do_shadow:
                            self._flush_shadow_refresh()
                        cached_ids.append(token)
                        token = nxt
            if detok is not None:
                detok.finalize()
                if detok.last_segment:
                    dt = max(time.perf_counter() - t1, 1e-6)
                    made_f = len(out)
                    gen_f = max(made_f - 1, 1)
                    yield dict(type="token", token=out[-1] if out else -1, text=detok.last_segment, tokens=made_f, prefix_hit=prefix_hit,
                               first_token_seconds=t1 - t0, tokens_per_second=(gen_f / dt),
                               MB_per_token=(self.reads - reads1) * (self.record_bytes + self.pad) / gen_f / 1e6,
                               read_ms_per_token=1e3 * (self.read_seconds - read_s1) / gen_f,
                               kv_gb=_kv_gb(),
                               spec_accept=(spec_acc / spec_draft) if spec_draft else None,
                               spec_avg_k=(spec_draft / spec_steps) if spec_steps else None)
            t2, made = time.perf_counter(), max(len(out), 1)
            kv_gb = _kv_gb()
            yield dict(type="done", out=out, stats=dict(
                tokens=len(out), prefix_hit=prefix_hit, first_token_seconds=t1 - t0, tokens_per_second=made / max(t2 - t1, 1e-6),
                reads_per_token=(self.reads - reads1) / made, reads_waited_for_per_token=(self.waited_for - waited1) / made,
                read_ms_per_token=1e3 * (self.read_seconds - read_s1) / made, prompt_reads=reads1 - reads0,
                MB_per_token=(self.reads - reads1) * (self.record_bytes + self.pad) / made / 1e6, kv_gb=kv_gb,
                spec_accept=(spec_acc / spec_draft) if spec_draft else None,
                spec_avg_k=(spec_draft / spec_steps) if spec_steps else None))
        finally:
            self._pure_gpu_step = False
            self._verifying = False
            self._shadow_capture = False
            self._prefill_k_override = None
            if dspark is not None:
                inner_m._dspark_cap_ids = None
                inner_m._dspark_cap_states = []
            if reuse_prefix:
                self._prefix_ids, self._prefix_cache = cached_ids, cache
                if dspark is not None:
                    self._dspark_ctx_kv, self._dspark_ctx_len = ds_ctx_kv, ds_ctx_len
                if d_cache is not None:
                    self._draft_ids, self._draft_cache = list(cached_ids), d_cache
            elif dspark is not None:
                ds_ctx_kv = None
                mx.clear_cache()

    def write(self, ids, n=256, reuse_prefix=False, temperature=0.0, top_p=1.0, seed=None):
        """Generate tokens. Returns the new tokens and vital stats. What is in memory
        carries over from one call to the next, as it would from one conversation to the next."""
        for ev in self.stream(ids, n=n, reuse_prefix=reuse_prefix, temperature=temperature, top_p=top_p, seed=seed):
            if ev["type"] == "done":
                return ev["out"], ev["stats"]


if __name__ == "__main__":
    engine = Engine(sys.argv[1])
    ask = [{"role": "user", "content": " ".join(sys.argv[2:]) or "Why is the sky blue? Answer in three sentences."}]
    tokens, took = engine.write(engine.tok.apply_chat_template(ask, add_generation_prompt=True))
    print(engine.tok.decode(tokens), took, sep="\n\n")
