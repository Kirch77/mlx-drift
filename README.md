# MLX-Drift

**Run 200B–1T+ Mixture-of-Experts (MoE) LLMs directly from your Apple Silicon Mac’s NVMe SSD — at `34–45+ tok/s`, full 4-bit precision, zero weight conversion, and `35–40+ GB` of RAM left free for your other apps.**

Built as a lightweight (~1,100-line) Python/MLX layer on top of `mlx-lm` with an OpenAI-compatible `/v1/chat/completions` endpoint, a live localhost monitor, and a built-in Mac hardware advisor.

---

## Measured Results (Single 128 GB Apple M5 Max MacBook)

| Model | 4-bit Size | Fits in 128 GB? | Active RAM / OS Free | Decode Speed | Prefill (4k) | Quality |
|---|---:|---|---:|---:|---:|---|
| **`Qwen3.5-397B-A17B-4bit`** *(lossless `draft_margin=2.5`, `sync=3`)* | **224 GB** | **No** (~2× RAM) | **`64 GB` / `38 GB` free** | **`26.4 – 40.3 tok/s`** (`34.2` mean) | **`247 tok/s`** (`18 s`) | `100% lossless spec` · `4/4` Needle |
| **`Qwen3.5-397B-A17B-4bit`** *(+ Adaptive Top-$K$ `tau=0.72–0.80`)* | **224 GB** | **No** (~2× RAM) | **`64 GB` / `38 GB` free** | **`31.0 – 45.6 tok/s`** (`38.3` mean) | **`247 tok/s`** (`18 s`) | `KL = 0.03–0.07` · GSM8K parity |
| **`Qwen3.5-397B-A17B-4bit`** *(64 GB Mac mode: `keep=0.12`, Dual-Tier `warm=0.65`)* | **224 GB** | **No** (~4× RAM) | **`31.8 GB` active** | **`13.2 – 25.3 tok/s`** (`20.8` mean) | — | `-38%` SSD reads · `-34%` KL vs all-4b |
| **`Amazon Ergo 1.11T`** *(v0.4.0 V2 Metal `uint4` ReLU² Sparse, `B=1` Full `K=8`, `tau=0.0` exact)* | **626 GB** | **No** (~5× RAM) | **`74 GB` / `38+ GB` free** | **`18.2 – 18.9 tok/s`** (`8.1×` vs baseline) | **`210.4 tok/s`** (`3.24×`) | Zero activation loss · exact `AMBER-7492` |
| **`Amazon Ergo 1.11T`** *(v0.4.0 `SandK=6` + V2 Metal Sparse + `7 µs` Prompt N-Gram)* | **626 GB** | **No** (~5× RAM) | **`74 GB` / `38+ GB` free** | **`19.7 – 24.0 tok/s`** (`31.9` peak) | **`210.4 tok/s`** (`3.24×`) | Crisp code/prose · exact `AMBER-7492` |

- **Load time (`Qwen3.5-397B`):** **`7.6 seconds`** directly from standard Hugging Face `.safetensors` (no repacking, no custom weight format).
- **NVMe KV Snapshots (Rank-4 BF16 SVD DeltaNet):** Save a 4,096-token document state with **32× smaller Gated DeltaNet states**, reload in **`5.5 ms`** (`100.0%` exact follow-up match), and run multi-turn follow-ups at **`0.87–1.06 s` TTFT** (`99.1%` prefix hit).
- **Zero-crash Dynamic RAM Guard:** Continuously monitors macOS `vm_stat`, enforces a configurable safety headroom (default: 25% of RAM), and dynamically squishes resident experts live (`0.00000` KL exact) if you open heavy apps mid-session.

---

## Quickstart

### 1. Install (Apple Silicon Mac, Python 3.10+)

```bash
git clone https://github.com/Kirch77/mlx-drift.git
cd mlx-drift
pip install -e .
```

### 2. Check Which Models Fit Your Mac (<1 second)

Benchmarks your Mac’s real unified RAM, Metal memory bandwidth, and uncached NVMe SSD speed, then recommends the best MLX MoE models with predicted `tok/s`:

```bash
mlx-drift advisor
mlx-drift advisor --ram 64                          # simulate a 64 GB Mac
mlx-drift advisor --repo mlx-community/GLM-4.7-4bit # check any HF repo before downloading
```

### 3. Start the OpenAI API Server + Live Monitor

```bash
# Run 626 GB Amazon Ergo 1.11T with V2 Metal ReLU² Sparse + ShadowCache
mlx-drift serve --model ergo --port 8765

# Or run Qwen3.5-397B with lossless speculative drafting
mlx-drift serve \
  --model mlx-community/Qwen3.5-397B-A17B-4bit \
  --draft mlx-community/Qwen3.5-0.8B-4bit \
  --port 8765
```

- **Live Monitor UI:** `http://127.0.0.1:8765`
- **OpenAI-Compatible Endpoint:** `http://127.0.0.1:8765/v1`

*(Optional: click **Calibrate (20s)** in the UI — or run `mlx-drift calibrate <model>` — on a brand-new model to auto-generate its router profile `useful.npy` and optimal `profile.json` under `~/.cache/mlx-drift/`.)*

### 4. Use From Any OpenAI Client (Cursor, Open WebUI, Continue, Python)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local")
stream = client.chat.completions.create(
    model="mlx-community/Qwen3.5-397B-A17B-4bit",
    messages=[{"role": "user", "content": "Write a concise Python merge_intervals function."}],
    temperature=0.6,
    top_p=0.9,
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

---

## How It Works (Core Techniques)

1. **V2 Custom Apple Metal `uint4 + TG-Cache + Split-K` `ReLU²` Sparse Kernels (`ergo_ops.py`):** Exploits the measured **88.3% exact zeros** in Ergo routed experts and **83.0% exact zeros** in `SharedExpert` at `tau = 0.0` (zero approximation!). Uses 128-bit `uint4` loads (1 exact MXFP4 block per thread), threadgroup-cached active indices, dynamic `Split-K=8/16`, and FP32 accumulation to achieve **`3.14×–4.21×` real-DRAM speedup** over dense MLX `gather_qmm` (`-22.6 ms/tok` saved at `tau=0.0`).
2. **Zero-Stall `ShadowCache` + Zero-Copy Unified-Memory Views:** Keeps decode 100% pure-GPU while warming topic experts on the `≤ 32`-token prefill tail and refreshing asynchronously via `np.frombuffer` unified-memory views (`0.04 ms/slot` without cloning 31 GB MLX tensors).
3. **Block-64 Hadamard Rotation + `α=0.5` RMSNorm Fold + Fused QKV (`Had64QuantizedLinear`):** Cuts 4-bit Attention quantization error 26–33% on outlier-heavy models while keeping `q_norm`/`k_norm` in `float32`, precomputing exact fused `ResidualGate+RMSNorm` (`2.43×` faster), and keeping `embed_tokens` at 8-bit & `SharedExpert` at 4-bit.
4. **Marginal-Regret SSD Gating (`bar`):** Before fetching a missing expert from NVMe, compare its router weight against the best backup expert *already in RAM*. If the gap is smaller than `bar` (e.g. `0.06`), skip the SSD read completely — cutting NVMe traffic 2×–5× with near-zero KL loss.
5. **Uneven Per-Layer Slot Budgets (`useful.npy` + `layer_slots`):** Steals cache slots from peaked (“easy”) layers and gives them to heavy-tailed (“picky”) layers — same total RAM, far fewer SSD misses.
6. **Bit-Exact Speculative Decoding + `7 µs` Prompt N-Gram + Cross-Tokenizer Rollback:** Supports `GatedDeltaNet` rollback, `RotatingKVCache` wrap-around rollback, zero-softmax logit-margin horizon (`draft_margin=2.5`), lossless `7 µs` `PromptNGramDrafter`, and `CrossTokenizerDrafter`.
7. **Zero-Sync Adaptive Top-$K$ (`--expert-tau`) & Layer-Sandwich `K` (`--sandwich-k 6`):** Dynamically drops low-weight tail experts or preserves full `K=8` on boundary layers (`L0..2`, `L60..62`) while running `K=6` on middle layers.
8. **Dynamic macOS RAM Guard & Live Expert Squishing (`Paged.resize` + `fit_memory`):** Reads directly out of standard Hugging Face safetensors (`F_NOCACHE` page-aligned `preadv`) with zero conversion, enforces configurable OS/app headroom (`≥ 35 GB` on 626 GB Ergo to avoid macOS compression), and resizes expert slots live if memory tightens.
9. **Dual-Tier Precision Cache (`warm_ratio="auto"`) & Rank-4 SVD DeltaNet Snapshots:** Packs **+53% more resident experts in identical RAM** on SwiGLU models (`31.8 GB` for 397B!) and compresses DeltaNet KV snapshots `32×` (`5.5 ms` reload, `100.0%` exact follow-up match).

---

## CLI Reference

| Command | What It Does |
|---|---|
| `mlx-drift advisor [--ram GB] [--repo ID]` | Profiles this Mac and ranks the best MLX MoE models with predicted `tok/s` |
| `mlx-drift serve [--model ID] [--draft ID] [--port 8765]` | Launches the OpenAI `/v1` API server + live browser monitor |
| `mlx-drift calibrate <model>` | Runs ~20s auto-calibration and saves `useful.npy` + `profile.json` |
| `mlx-drift run <model> "prompt"` | Runs a quick one-shot prompt from the terminal |

All profiles and KV snapshots are stored in `~/.cache/mlx-drift/` (override with `MLX_DRIFT_HOME`).

## License

MIT
