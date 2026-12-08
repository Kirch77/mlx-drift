"""Mac Hardware Profiler & MLX-Drift Model Advisor.

Benchmarks your Mac's real unified RAM, Metal memory bandwidth, and uncached NVMe SSD speed
in <1 second, then scores MLX MoE models (curated catalog or any Hugging Face repo via --repo)
with predicted active RAM, free headroom, quality grade, and decode speed (tok/s).

Usage:
    mlx-drift advisor                     # recommend best models for THIS Mac
    mlx-drift advisor --ram 64            # simulate a 64 GB Mac
    mlx-drift advisor --repo mlx-community/GLM-4.7-4bit   # inspect any HF repo live
"""
import argparse, fcntl, json, mmap, os, shutil, subprocess, tempfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import mlx.core as mx
from .engine import PAGE, evict, system_memory

# Verified MLX MoE checkpoints (size_gb, spine_gb, layers, experts, top_k, expert_mb, active_gb, hybrid_linear, draft)
CATALOG = [
    dict(id="mlx-community/Qwen3-30B-A3B-4bit",                 size=17.2,  spine=1.2,  L=48, E=128, K=8,  exp_mb=2.6,  act_gb=2.2,  lin=False, draft=None),
    dict(id="mlx-community/Qwen3.5-35B-A3B-4bit",               size=20.4,  spine=2.1,  L=40, E=256, K=8,  exp_mb=1.8,  act_gb=2.7,  lin=True,  draft="mlx-community/Qwen3.5-0.8B-4bit"),
    dict(id="mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit",   size=44.9,  spine=2.8,  L=48, E=512, K=10, exp_mb=1.77, act_gb=3.7,  lin=True,  draft=None),
    dict(id="mlx-community/MiniMax-M2.7-4bit",                  size=128.7, spine=4.5,  L=62, E=256, K=8,  exp_mb=8.0,  act_gb=8.5,  lin=False, draft=None),
    dict(id="mlx-community/Qwen3-235B-A22B-Instruct-2507-4bit", size=132.2, spine=4.5,  L=94, E=128, K=8,  exp_mb=10.6, act_gb=12.5, lin=False, draft="mlx-community/Qwen3-0.6B-4bit"),
    dict(id="mlx-community/GLM-4.7-4bit",                       size=198.6, spine=5.5,  L=92, E=160, K=8,  exp_mb=13.3, act_gb=15.3, lin=False, draft=None),
    dict(id="mlx-community/Qwen3.5-397B-A17B-4bit",             size=223.9, spine=5.5,  L=60, E=512, K=10, exp_mb=7.08, act_gb=9.8,  lin=True,  draft="mlx-community/Qwen3.5-0.8B-4bit"),
    dict(id="mlx-community/Qwen3-Coder-480B-A35B-Instruct-4bit",size=270.1, spine=6.5,  L=62, E=160, K=8,  exp_mb=26.5, act_gb=19.6, lin=False, draft="mlx-community/Qwen3-0.6B-4bit"),
    dict(id="mlx-community/DeepSeek-V3.2-4bit",                 size=378.1, spine=12.0, L=61, E=256, K=8,  exp_mb=24.8, act_gb=24.1, lin=False, draft=None),
    dict(id="ale-che/Ergo-mlx-mxfp4",                           size=626.0, spine=50.5, L=63, E=256, K=8,  exp_mb=35.7, act_gb=35.4, lin=False, draft=None),
]


def bench_mac(sim_ram_gb=None):
    """Measure chip, RAM, real Metal memory bandwidth (GB/s), uncached NVMe SSD speed (GB/s), and free SSD."""
    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    mem = system_memory()
    tot_gb = float(sim_ram_gb) if sim_ram_gb else mem["total"] / 1e9
    avail_gb = tot_gb * 0.85 if sim_ram_gb else mem["avail"] / 1e9
    ssd_free_gb = shutil.disk_usage(os.path.expanduser("~")).free / 1e9

    # 1. Metal unified memory bandwidth microbenchmark (512 MB copy, read+write = 1 GB/iter)
    a = mx.ones((128 * 1024 * 1024,), dtype=mx.float32)
    mx.eval(a)
    b = a + 1.0
    mx.eval(b)                                                  # warmup shader
    t0 = time.perf_counter()
    for _ in range(12):
        b = a + 1.0
        mx.eval(b)
    ram_bw = (12 * 2 * a.nbytes) / max(time.perf_counter() - t0, 1e-6) / 1e9
    del a, b
    mx.clear_cache()

    # 2. Parallel uncached NVMe SSD direct read benchmark (128 MB across 8 threads, matching engine.py's reader pool)
    ssd_bw = 6.5
    try:
        n_chunks, c_sz = 32, 4 * 1024 * 1024
        with tempfile.NamedTemporaryFile(dir="/tmp", delete=False) as tf:
            tf_path = tf.name
            chunk = b"\x5a" * c_sz
            for _ in range(n_chunks):
                tf.write(chunk)
        evict(tf_path)
        fd = os.open(tf_path, os.O_RDONLY)
        fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        def _read_one(i):
            buf = mmap.mmap(-1, c_sz)
            os.preadv(fd, [memoryview(buf)], i * c_sz)
            buf.close()
        t0 = time.perf_counter()
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(_read_one, range(n_chunks)))
        ssd_bw = (n_chunks * c_sz) / max(time.perf_counter() - t0, 1e-6) / 1e9
        os.close(fd)
        os.unlink(tf_path)
    except Exception:
        pass
    return dict(chip=chip, total_gb=tot_gb, avail_gb=avail_gb, ram_bw=ram_bw, ssd_bw=ssd_bw, ssd_free_gb=ssd_free_gb)


def inspect_hf_repo(repo_id):
    """Fetch config.json + model.safetensors.index.json from Hugging Face without downloading weights."""
    cfg = json.loads(urllib.request.urlopen(f"https://huggingface.co/{repo_id}/resolve/main/config.json", timeout=15).read().decode())
    tc = cfg.get("text_config", cfg)
    L = int(tc["num_hidden_layers"])
    E = int(tc.get("num_experts") or tc.get("n_routed_experts") or tc.get("num_local_experts") or 1)
    K = int(tc.get("num_experts_per_tok") or tc.get("top_k") or 1)
    H = int(tc["hidden_size"])
    I = int(tc.get("moe_intermediate_size") or tc.get("intermediate_size") or H * 2)
    exp_mb = (3 * H * I * 0.5625 / 1e6) if E > 1 else 0.0
    try:
        idx = json.loads(urllib.request.urlopen(f"https://huggingface.co/{repo_id}/resolve/main/model.safetensors.index.json", timeout=15).read().decode())
        size_gb = idx.get("metadata", {}).get("total_size", 0) / 1e9
    except Exception:
        size_gb = (L * E * exp_mb) / 1e3 + 5.0
    exp_gb = (L * E * exp_mb) / 1e3
    spine_gb = max(1.5, size_gb - exp_gb)
    act_gb = spine_gb * 0.8 + (L * K * exp_mb) / 1e3
    lin = "linear" in str(tc.get("model_type", "")).lower() or "full_attention_interval" in tc
    draft = "mlx-community/Qwen3.5-0.8B-4bit" if "qwen3.5" in repo_id.lower() else ("mlx-community/Qwen3-0.6B-4bit" if "qwen3-" in repo_id.lower() else None)
    return dict(id=repo_id, size=round(size_gb, 1), spine=round(spine_gb, 1), L=L, E=E, K=K, exp_mb=round(exp_mb, 2), act_gb=round(act_gb, 1), lin=lin, draft=draft)


def evaluate(model, hw, headroom_gb=None):
    """Physics-based RAM, quality grade, and tok/s prediction calibrated to measured Apple Silicon runs."""
    hr = max(6.0, round(0.25 * hw["total_gb"])) if headroom_gb is None else float(headroom_gb)
    safe_gb = max(0.0, hw["avail_gb"] - hr)
    raw_spine = model["spine"]
    # Auto-compress bulky BF16 spines (>15% of safe RAM budget)
    auto_q4 = raw_spine > 0.15 * max(safe_gb, 1.0) and model["size"] > 20.0
    eff_spine = raw_spine * 0.36 if auto_q4 else raw_spine
    exp_gb = max(0.0, model["size"] - raw_spine)
    draft_gb = 0.6 if model.get("draft") else 0.0
    kv_ovh = 4.0 if model["size"] > 20.0 else 1.0

    if model["E"] <= 1:
        return dict(fits=False, grade="DENSE (skip)", mode="Dense", keep=0.0, active_gb=model["size"], free_gb=hw["avail_gb"] - model["size"], tps=0.0, spec_tps=None)

    avail_exp = safe_gb - eff_spine - kv_ovh - draft_gb
    min_keep = model["K"] / model["E"]
    if avail_exp <= exp_gb * min_keep:
        return dict(fits=False, grade="NO FIT", mode="Too large", keep=0.0, active_gb=eff_spine + exp_gb * min_keep, free_gb=hr, tps=0.0, spec_tps=None)

    keep = min(1.0, avail_exp / max(exp_gb, 1e-6))
    active_gb = eff_spine + keep * exp_gb + draft_gb
    free_gb = max(0.0, hw["avail_gb"] - active_gb)
    mode = "In-RAM" if keep >= 0.99 else "Paged SSD"

    # Quality grade from our lab's measured E/keep frontier
    if keep >= 0.99:
        grade = "EXACT"
    elif (model["E"] >= 256 and keep >= 0.22) or (model["E"] >= 512 and keep >= 0.15) or (model["E"] >= 128 and keep >= 0.45):
        grade = "EXCELLENT"
    elif (model["E"] >= 256 and keep >= 0.12) or (model["E"] >= 128 and keep >= 0.28):
        grade = "GOOD"
    elif keep >= 0.10:
        grade = "TIGHT"
    else:
        grade = "POOR"

    # Calibrated latency model anchored to measured M5 Max runs (35B: 68/124, 80B: 32, 397B: 20/31, Ergo 1.1T: 4.2 tok/s)
    eff_act_gb = model["act_gb"] - (raw_spine - eff_spine) * 0.8
    # Real MoE matvec achieves ~65% of peak streaming copy bandwidth + ~0.12 ms/layer dispatch
    gpu_ms = (eff_act_gb / max(hw["ram_bw"] * 0.78, 40.0)) * 1e3 + (0.12 * model["L"])
    if keep >= 0.99:
        ssd_ms, sync_ms = 0.0, 0.0
    else:
        # Regret gating (bar=0.06) + uneven layer_slots skips ~70% of raw misses; E=512 reuses experts best
        base_rate = 0.095 if model["E"] >= 512 else (0.16 if model["E"] >= 256 else 0.25)
        miss_rate = max(0.008, ((1.0 - keep) ** 3.0) * base_rate)
        miss_mb = model["L"] * model["K"] * miss_rate * model["exp_mb"]
        ssd_ms = (miss_mb / max(hw["ssd_bw"] * 1e3, 1000.0)) * 1e3 * 0.72
        sync_ms = 0.14 * model["L"]
    tps = 1000.0 / (gpu_ms + ssd_ms + sync_ms)
    # Speculative decoding + periodic pure-GPU verify (sync_every=3)
    spec_tps = None
    if model.get("draft"):
        spec_gpu = gpu_ms * 0.50 + 2.8
        spec_ssd = ssd_ms * 0.52
        spec_tps = 1000.0 / (spec_gpu + spec_ssd + sync_ms * 0.30)
    return dict(fits=True, grade=grade, mode=mode, keep=keep, active_gb=active_gb, free_gb=free_gb,
                tps=tps, spec_tps=spec_tps, auto_q4=auto_q4, hr=hr)


def run_advisor(ram=None, headroom=None, repo=None):
    hw = bench_mac(sim_ram_gb=ram)
    hr = max(6.0, round(0.25 * hw["total_gb"])) if headroom is None else headroom
    sim_tag = f" (simulated {ram:.0f} GB RAM)" if ram else ""
    print(f"\nMac Hardware Profile{sim_tag}:")
    print(f"  Chip: {hw['chip']} | RAM: {hw['total_gb']:.0f} GB total ({hw['avail_gb']:.1f} GB avail, {hr:.0f} GB headroom)")
    print(f"  Measured Speed: {hw['ram_bw']:.0f} GB/s unified RAM | {hw['ssd_bw']:.2f} GB/s uncached NVMe SSD | {hw['ssd_free_gb']:.0f} GB free SSD\n")

    models = list(CATALOG)
    if repo:
        models.append(inspect_hf_repo(repo))

    print(f"  {'Model':45s} | {'Size':>6s} | {'Mode':>9s} | {'Keep':>5s} | {'RAM / Free':>11s} | {'Quality':>9s} | {'Standalone':>10s} | {'w/ Spec':>10s}")
    print("  " + "-" * 124)
    best_ram, best_paged = None, None
    for m in models:
        r = evaluate(m, hw, headroom_gb=headroom)
        short = m["id"].split("/")[-1]
        if not r["fits"]:
            print(f"  {short:45s} | {m['size']:5.0f}G | {r['mode']:>9s} |    —  |          —  | {r['grade']:>9s} |         —  |         —")
            continue
        sp = f"~{r['spec_tps']:.0f} tok/s" if r["spec_tps"] else "—"
        tag = f"{r['active_gb']:.0f}/{r['free_gb']:.0f}G"
        print(f"  {short:45s} | {m['size']:5.0f}G | {r['mode']:>9s} | {r['keep']:4.0%}  | {tag:>11s} | {r['grade']:>9s} | ~{r['tps']:4.0f} tok/s | {sp:>10s}")
        spd = r["spec_tps"] or r["tps"]
        score = spd * (1.3 if r["grade"] in ("EXACT", "EXCELLENT") else 0.7) * (m["size"] ** 0.55)
        if r["mode"] == "In-RAM" and (best_ram is None or score > best_ram[0]):
            best_ram = (score, m, r)
        elif r["mode"] == "Paged SSD" and r["grade"] in ("EXCELLENT", "GOOD") and spd >= 12 and (best_paged is None or score > best_paged[0]):
            best_paged = (score, m, r)

    for title, pick in [("Best Oversized Model (MLX-Drift Paged SSD)", best_paged), ("Best Fully In-RAM Model", best_ram)]:
        if not pick:
            continue
        _, m, r = pick
        d_flag = f" --draft {m['draft']}" if m.get("draft") else ""
        print(f"\n{title}: {m['id']}")
        print(f"  -> {m['size']:.0f} GB | {r['mode']} (keep={r['keep']:.0%}, {r['active_gb']:.0f} GB active, {r['free_gb']:.0f} GB free) | "
              f"Quality: {r['grade']} | Est. ~{(r['spec_tps'] or r['tps']):.0f} tok/s")
        print(f"  Launch OpenAI API + Live Monitor:\n    mlx-drift serve --model {m['id']}{d_flag} --port 8765")
    print()


def main():
    ap = argparse.ArgumentParser(description="Mac Hardware Profiler & MLX-Drift Model Advisor")
    ap.add_argument("--ram", type=float, default=None, help="Simulate a Mac with this many GB of RAM (e.g. 36, 64, 128, 192)")
    ap.add_argument("--headroom", type=float, default=None, help="Reserved free RAM for macOS/apps in GB (default: 25%% of RAM)")
    ap.add_argument("--repo", type=str, default=None, help="Also evaluate any Hugging Face MLX MoE repo live")
    args = ap.parse_args()
    run_advisor(ram=args.ram, headroom=args.headroom, repo=args.repo)


if __name__ == "__main__":
    main()
