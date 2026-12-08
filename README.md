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
| **`Amazon Ergo 1.11T`** *(MXFP4 + 4-bit spine)* | **626 GB** | **No** (~5× RAM) | **`89 GB` / `13+ GB` free** | **`4.23 tok/s`** | `65 tok/s` (`64 s`) | `4/4` GSM8K · `4/4` Needle |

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

## How It Works (7 Core Ideas)

1. **Marginal-Regret SSD Gating (`bar`):** Before fetching a missing expert from NVMe, compare its router weight against the best backup expert *already in RAM*. If the gap is smaller than `bar` (e.g. `0.06`), skip the SSD read completely — cutting NVMe traffic 2×–5× with near-zero KL loss.
2. **Uneven Per-Layer Slot Budgets (`useful.npy` + `layer_slots`):** Steals cache slots from peaked (“easy”) layers and gives them to heavy-tailed (“picky”) layers — same total RAM, far fewer SSD misses.
3. **Bit-Exact Zero-MoE-Replay Speculative Decoding for Hybrid DeltaNet:** Hooks `GatedDeltaNet` to save tiny pre-recurrence tensors during each verify batch so rejected draft tokens roll back bit-for-bit exact (`64/64` exact match) without re-running any MoE layers — plus lossless rejection sampling for `temperature > 0`.
4. **Zero-Softmax Logit-Margin Speculative Horizon (`draft_margin=2.5`, 100% Lossless):** Dynamically drafts up to `K=12` on high-confidence streaks and stops early (`K=2`) when draft `|top1 − top2| < 2.5` — slashing wasted MoE verify experts and NVMe reads by 31–40% for a **+23.5% lossless speedup** on 397B.
5. **Zero-Sync EMA Router-Entropy Adaptive Top-$K$ (`--expert-tau 0.80` / `0.72`):** Dynamically drops low-weight tail experts once cumulative router mass crosses `tau`, replaying per-layer EMA `k` zero-sync on pure-GPU steps — cutting standalone SSD reads by **50%** (`19.6 → 24.5 tok/s`) and pushing stacked 397B speed to **`45.6 tok/s`**.
6. **Pure-GPU Zero-Sync Batched Verification (`sync_every`):** Eliminates the 60× per-layer GPU→CPU barrier on intermediate verify batches while re-syncing to SSD periodically (`KL = 0.001–0.021 nats`), dropping SSD wait to `~7–8 ms/tok`.
7. **Dynamic macOS RAM Guard & Live Expert Squishing (`Paged.resize` + `fit_memory`):** Reads directly out of standard Hugging Face safetensors (`F_NOCACHE` page-aligned `preadv`) with zero conversion, reserves configurable OS/app headroom, and resizes expert slots live if macOS memory tightens.
8. **Dual-Tier Precision Cache (`warm_ratio="auto"` / `--warm-ratio 0.65`):** Splits RAM into a Hot 4-bit Tier + Warm 2-bit Tier with lazy on-eviction `4b → 2b` demotion (`0.24 ms/expert`). Auto-activates on tight-RAM Macs (`keep < 0.16`), packing **+53% more resident experts in identical RAM** (`31.8 GB` for 397B!), slashing SSD reads **-38%**, and cutting KL **-34% to -51%**.
9. **Native BF16 + Rank-4 SVD Gated DeltaNet States:** Initializes DeltaNet recurrent states in native `BF16` (`-50%` RAM, `100.0%` token-exact) and compresses snapshots to Rank-4 SVD (`32×` smaller DeltaNet state, `5.5 ms` reload, `100.0%` follow-up match).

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
