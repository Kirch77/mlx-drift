"""Single-file localhost OpenAI-compatible API server (`/v1/chat/completions`, `/v1/models`) AND live monitor
for engine.py: stream tokens in real time with tok/s, prefill progress, prefix KV cache hits, NVMe KV snapshots,
SSD MB/tok, live macOS RAM guard, and one-click calibration.

    ../venv/bin/python dashboard.py [port=8765]
    ../venv/bin/python dashboard.py --model mlx-community/Qwen3.5-397B-A17B-4bit --draft mlx-community/Qwen3.5-0.8B-4bit --port 8765
"""
import argparse, gc, json, queue, re, resource, sys, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import mlx.core as mx
from .engine import Engine, RUNS, system_memory

ASK = "\n\nShow your steps briefly and end with: Answer: <number>"


def right(text, gold):
    m = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return bool(m) and m[-1].replace(",", "").rstrip(".") == str(gold).replace(",", "").strip()


BUILTIN_MATH = [
    {"question": "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?", "answer": "#### 18"},
    {"question": "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?", "answer": "#### 3"},
    {"question": "Josh decides to try flipping a house. He buys a house for $80,000 and then puts in $50,000 in repairs. This increased the value of the house by 150%. How much profit did he make?", "answer": "#### 70000"},
    {"question": "James decides to run 3 sprints 3 times a week. He runs 60 meters each sprint. How many total meters does he run a week?", "answer": "#### 540"},
]

MODELS = {
    "ergo": "ale-che/Ergo-mlx-mxfp4",
    "qwen397b": "mlx-community/Qwen3.5-397B-A17B-4bit",
    "80b": "mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit",
    "35b": "mlx-community/Qwen3.5-35B-A3B-4bit",
}
DRAFTS = {
    "auto": "auto",
    "dspark": "Amazon-FMR/Ergo-dspark",
    "0.8b": "mlx-community/Qwen3.5-0.8B-4bit",
    "2b": "mlx-community/Qwen3.5-2B-4bit",
}
DEFAULTS = dict(model="ergo", draft="auto", sync=2, keep=1.0, headroom=37.0, bar=0.09, prompt_bar=0.08, chunk=128, stand_in=True, think=False, expert_tau=1.0, draft_margin=2.5, warm_ratio="auto", sandwich_k=None)
SNAPS = RUNS / "snapshots"
MLX = ThreadPoolExecutor(max_workers=1)     # keep all MLX/Metal GPU ops on one consistent thread
STATE = dict(eng=None, cfg=None, stop=False, msgs=[], api_msgs=[])
GSM = [json.loads(l) for l in (RUNS / "gsm8k_test.jsonl").read_text().splitlines()] if (RUNS / "gsm8k_test.jsonl").exists() else BUILTIN_MATH


def resolve_model(name):
    if not name or name == "default":
        return MODELS.get(DEFAULTS["model"], DEFAULTS["model"])
    return MODELS.get(name, name)


def resolve_draft(name, model_id):
    if not name or str(name).lower() == "none":
        return None
    low_m = model_id.lower()
    if name == "auto":
        if "ergo" in low_m:
            return DRAFTS["dspark"]
        if "qwen3.5" in low_m:
            return DRAFTS["0.8b"]
        return None
    if name == "dspark":
        return DRAFTS["dspark"] if "ergo" in low_m else None
    if name in DRAFTS:
        # Pair Qwen3.5 drafts with Qwen3.5 models; auto-upgrade default "0.8b" to Ergo-dspark on Ergo
        if "qwen3.5" in low_m:
            return DRAFTS[name]
        if "ergo" in low_m and name == "0.8b":
            return DRAFTS["dspark"]
        return None
    return name


def normalize_messages(raw_msgs):
    out = []
    for m in raw_msgs or []:
        c = m.get("content", "")
        if isinstance(c, list):
            c = "".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") in ("text", "input_text"))
        out.append({"role": m.get("role", "user"), "content": str(c)})
    return out


def make_haystack(tok, target_tokens):
    blocks = [
        "In distributed storage engines, write amplification occurs when log-structured merge trees compact immutable SSTables across levels aligned to flash erase boundaries.",
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] < target: lo = mid + 1\n        else: hi = mid\n    return lo\n",
        "The Pacific Northwest marine layer forms when warm continental air moves over cold coastal currents, creating a stratus deck below 600 meters.",
        "2026-11-14T08:14:22Z WARN scheduler.pool worker-17 queue_depth=42 p99_latency_ms=18.4 shard=west-3b",
        "SELECT region, COUNT(*) AS orders, SUM(net_cents)/100.0 AS rev FROM ledger_events WHERE status='settled' GROUP BY region ORDER BY rev DESC LIMIT 20;",
    ]
    n1 = "\n[CRITICAL RECORD ALPHA] The verification code for Vault North is 4829 and its stored weight is 137 kg.\n"
    n2 = "\n[CRITICAL RECORD BETA] The verification code for Vault Central is 7391 and its stored weight is 245 kg.\n"
    n3 = "\n[CRITICAL RECORD GAMMA] The verification code for Vault South is 6154 and its stored weight is 318 kg.\n"
    chunks, i = [], 0
    while True:
        chunks.append(f"[Section {i+1}] " + blocks[i % len(blocks)])
        i += 1
        if i % 8 == 0 and len(tok.encode("\n".join(chunks), add_special_tokens=False)) >= target_tokens - 160:
            break
    n = len(chunks)
    chunks.insert(max(1, int(n * 0.10)), n1)
    chunks.insert(max(2, int(n * 0.50)), n2)
    chunks.insert(max(3, int(n * 0.90)), n3)
    q = "\n\nBased strictly on the records above:\n1. List the exact 4-digit verification codes for Vault North, Vault Central, and Vault South.\n2. Compute the exact total stored weight (in kg) across all three vaults (show the addition step by step).\nBe concise."
    return "\n".join(chunks) + q


def get_engine(cfg):
    """Load or reuse engine if model/keep/qne/draft matches; update lightweight runtime dials in place."""
    model_id = resolve_model(cfg["model"])
    draft_id = resolve_draft(cfg["draft"], model_id)
    is_ergo = "ergo" in model_id.lower()
    key = (model_id, cfg["keep"], cfg["qne"], draft_id, cfg["warm_ratio"])
    if STATE["eng"] is None or STATE["cfg"] != key:
        if STATE["eng"] is not None:
            STATE["eng"].close()
            STATE["eng"] = None
            STATE["cfg"] = None
            gc.collect()
            mx.clear_cache()
        if is_ergo:
            ergo_sync = min(2, max(1, int(cfg.get("sync", 2))))
            STATE["eng"] = Engine(
                model_id, keep=cfg["keep"], bar=0.09 if ergo_sync > 1 else 0.08, prompt_bar=0.08, stand_in=True,
                chunk=32, kv_bits=cfg["kv_bits"], kv_pages=cfg["kv_pages"],
                quant_non_experts="4" if cfg["qne"] == "auto" else cfg["qne"],
                headroom_gb=max(37.0, float(cfg["headroom"])), sync_every=ergo_sync,
                draft_model=draft_id, draft_k=7, draft_margin=cfg["draft_margin"],
                expert_tau=cfg["expert_tau"], warm_ratio=0.0,
                shadow_cache=False, sandwich_k=cfg.get("sandwich_k"), prefill_k_bulk=None,
                relu2_tau=0.0, ergo_had64=True, ergo_sparse_routed=False, ahead=1, verify_max_fetch=3,
            )
        else:
            STATE["eng"] = Engine(model_id, keep=cfg["keep"], bar=cfg["bar"], prompt_bar=cfg["prompt_bar"],
                                  stand_in=cfg["stand_in"], chunk=cfg["chunk"], kv_bits=cfg["kv_bits"], kv_pages=cfg["kv_pages"],
                                  quant_non_experts=cfg["qne"], headroom_gb=cfg["headroom"], sync_every=cfg["sync"],
                                  draft_model=draft_id, draft_k=5, draft_margin=cfg["draft_margin"],
                                  expert_tau=cfg["expert_tau"], warm_ratio=cfg["warm_ratio"])
        STATE["cfg"] = key
        STATE["msgs"] = []
        STATE["api_msgs"] = []
    eng = STATE["eng"]
    if is_ergo:
        eng.sync_every = min(2, max(1, int(cfg.get("sync", 2))))
        eng.bar = 0.09 if eng.sync_every > 1 else 0.08
        sk = cfg.get("sandwich_k")
        n_p = len(eng.paged)
        for idx_p, p in enumerate(eng.paged):
            p._layer_k = p.k if (sk is None or idx_p < 3 or idx_p >= n_p - 3) else min(p.k, int(sk))
    else:
        eng.bar, eng.prompt_bar, eng.stand_in = cfg["bar"], cfg["prompt_bar"], cfg["stand_in"]
        eng.chunk, eng.kv_bits, eng.kv_pages = cfg["chunk"], cfg["kv_bits"], cfg["kv_pages"]
        eng.headroom_bytes = float(cfg["headroom"]) * 1e9
        eng.sync_every = int(cfg["sync"])
    eng.expert_tau = float(cfg["expert_tau"])
    eng.draft_margin = float(cfg["draft_margin"])
    return eng


def _apply_chat(tok, msgs, add_generation_prompt=True, think=False):
    try:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=add_generation_prompt, enable_thinking=think)
    except TypeError:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=add_generation_prompt)
    return list(ids) if isinstance(ids, list) else list(ids["input_ids"])


def build_turn_ids(tok, msgs, text_in, prefix_ids, cont, think=False):
    """Build prompt tokens, preserving exact cached prefix tokens on follow-ups (including DeltaNet/Qwen3.5
    where chat templates strip `<think>` blocks from earlier turns)."""
    if cont and prefix_ids:
        sentinel = "___ASSISTANT_END_MARK___"
        probe_b = _apply_chat(tok, [{"role": "user", "content": "X"}, {"role": "assistant", "content": sentinel},
                                    {"role": "user", "content": text_in}],
                              add_generation_prompt=True, think=think)
        s_tok = tok.encode(sentinel, add_special_tokens=False)
        for i in range(len(probe_b) - len(s_tok), -1, -1):
            if probe_b[i:i + len(s_tok)] == s_tok:
                return list(prefix_ids) + probe_b[i + len(s_tok):]
    return _apply_chat(tok, msgs, add_generation_prompt=True, think=think)


def list_snapshots():
    if not SNAPS.exists():
        return []
    out = []
    for p in sorted(SNAPS.glob("*.safetensors")):
        mp = p.with_suffix(".json")
        if mp.exists():
            m = json.loads(mp.read_text())
            out.append(dict(name=p.stem, model=m.get("model", "").split("/")[-1], tokens=m.get("offset", 0),
                            gb=round(p.stat().st_size / 1e9, 3), bits=m.get("kv_bits")))
    return out


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>mlx-drift</title>
<style>
  :root{
    --bg:#09090b; --card:#111114; --card2:#18181d;
    --border:rgba(255,255,255,.08); --border2:rgba(255,255,255,.15);
    --tx:#f4f4f5; --tx2:#a1a1aa; --mut:#63636e;
    --acc:#38bdf8; --ok:#34d399; --warn:#fbbf24; --bad:#f87171;
    --mono:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Monaco,Consolas,monospace;
    --sans:-apple-system,BlinkMacSystemFont,"SF Pro Text","Inter",Segoe UI,sans-serif;
  }
  *{box-sizing:border-box}
  html,body{height:100%;margin:0;background:var(--bg);color:var(--tx);font:15px/1.6 var(--sans);-webkit-font-smoothing:antialiased;overflow:hidden}
  .app{display:flex;flex-direction:column;height:100vh;background:radial-gradient(900px 360px at 50% -160px,rgba(56,189,248,.08),transparent 70%),var(--bg)}

  /* Minimal Top Bar */
  header{
    height:54px;flex:0 0 auto;display:flex;align-items:center;justify-content:space-between;gap:12px;
    padding:0 22px;border-bottom:1px solid var(--border);background:rgba(9,9,11,.85);backdrop-filter:blur(14px);z-index:20
  }
  .brand{display:flex;align-items:center;gap:10px}
  .logo{
    width:26px;height:26px;border-radius:7px;display:grid;place-items:center;
    background:linear-gradient(135deg,#38bdf8,#34d399);flex:0 0 auto
  }
  .brand-name{font-weight:700;font-size:14.5px;letter-spacing:-.02em}
  .sep{color:rgba(255,255,255,.16);font-weight:300}
  .model-pick{
    appearance:none;background:transparent;color:var(--tx2);border:1px solid transparent;border-radius:7px;
    padding:4px 24px 4px 8px;font:500 13px var(--sans);cursor:pointer;outline:none;
    background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='11' height='11' fill='%2371717a' viewBox='0 0 16 16'%3E%3Cpath d='M4.5 6l3.5 4 3.5-4z'/%3E%3C/svg%3E");
    background-repeat:no-repeat;background-position:right 7px center;transition:all .15s
  }
  .model-pick:hover{color:var(--tx);background-color:var(--card);border-color:var(--border)}
  .hdr-right{display:flex;align-items:center;gap:8px}
  .st{display:inline-flex;align-items:center;gap:7px;font:500 12px var(--mono);color:var(--tx2);margin-right:4px}
  .dot{width:7px;height:7px;border-radius:50%;background:var(--ok)}
  .dot.busy{background:var(--acc);box-shadow:0 0 10px var(--acc);animation:pulse 1s infinite}
  .dot.warn{background:var(--warn)}
  @keyframes pulse{0%,100%{opacity:1}50%{opacity:.35}}
  .ibtn{
    display:inline-flex;align-items:center;gap:6px;background:transparent;color:var(--tx2);border:1px solid var(--border);
    border-radius:8px;padding:5px 10px;font:500 12.5px var(--sans);cursor:pointer;transition:all .15s
  }
  .ibtn:hover{color:var(--tx);background:var(--card2);border-color:var(--border2)}
  .ibtn.active{color:var(--acc);border-color:rgba(56,189,248,.4);background:rgba(56,189,248,.08)}

  /* Single Clean Labeled Telemetry Strip */
  .strip-wrap{flex:0 0 auto;border-bottom:1px solid var(--border);background:rgba(13,13,17,.82);position:relative}
  .strip{
    max-width:960px;margin:0 auto;min-height:60px;padding:9px 22px;
    display:grid;grid-template-columns:1.25fr 1.35fr 1.05fr .9fr .95fr;gap:14px;align-items:center
  }
  .stat{display:flex;flex-direction:column;gap:3px;min-width:0;padding-left:14px;border-left:1px solid var(--border)}
  .stat:first-child{padding-left:0;border-left:0}
  .slbl{display:flex;align-items:center;justify-content:space-between;gap:6px;font:600 10px var(--mono);letter-spacing:.07em;text-transform:uppercase;color:var(--mut)}
  .srow{display:flex;align-items:center;justify-content:space-between;gap:8px}
  .m-val{font:700 18px/1.1 var(--sans);letter-spacing:-.025em;font-variant-numeric:tabular-nums;color:var(--tx);white-space:nowrap}
  .m-val.hero{font-size:21px;color:var(--acc)}
  .m-u{font:500 11.5px var(--mono);color:var(--tx2);margin-left:3px}
  .m-quiet{font:500 11px var(--mono);color:var(--tx2);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .spark{width:76px;height:24px;flex:0 0 auto}
  .mbar{width:100%;height:4px;border-radius:99px;background:rgba(255,255,255,.08);overflow:hidden;display:flex;margin-top:2px}
  .mbar-u{height:100%;background:linear-gradient(90deg,#38bdf8,#818cf8);transition:width .3s}
  .mbar-f{height:100%;background:rgba(52,211,153,.55);transition:width .3s}
  .pill-ok{font:600 10px var(--mono);padding:1px 6px;border-radius:99px;background:rgba(52,211,153,.14);color:var(--ok);border:1px solid rgba(52,211,153,.3)}
  .pill-bad{font:600 10px var(--mono);padding:1px 6px;border-radius:99px;background:rgba(248,113,113,.14);color:var(--bad);border:1px solid rgba(248,113,113,.3)}
  .prog-track{position:absolute;left:0;right:0;bottom:0;height:2px;background:transparent}
  .prog-fill{height:100%;width:0%;background:linear-gradient(90deg,var(--acc),var(--ok));transition:width .16s ease}

  /* Chat Column */
  main{flex:1 1 auto;overflow-y:auto;padding:28px 20px 20px;scroll-behavior:smooth}
  main::-webkit-scrollbar{width:6px}
  main::-webkit-scrollbar-thumb{background:rgba(255,255,255,.09);border-radius:99px}
  .chat-col{max-width:760px;margin:0 auto;display:flex;flex-direction:column;gap:24px;min-height:100%}

  /* Ultra-Calm Welcome State */
  .welcome{margin:auto;text-align:center;padding:20px 0 40px;max-width:560px}
  .welcome h2{margin:0;font-size:30px;font-weight:700;letter-spacing:-.04em;color:#fff}
  .welcome p{margin:8px 0 26px;font-size:14px;color:var(--tx2)}
  .pills{display:flex;flex-wrap:wrap;justify-content:center;gap:8px}
  .pchip{
    background:var(--card);border:1px solid var(--border);border-radius:99px;padding:8px 15px;
    font:500 13px var(--sans);color:var(--tx2);cursor:pointer;transition:all .15s
  }
  .pchip:hover{color:var(--tx);background:var(--card2);border-color:var(--border2);transform:translateY(-1px)}

  /* Messages */
  .msg{display:flex;flex-direction:column;gap:6px;animation:fadeUp .16s ease}
  @keyframes fadeUp{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:none}}
  .msg.user{align-items:flex-end}
  .user-bubble{
    max-width:80%;background:#1b1b22;border:1px solid var(--border2);border-radius:18px 18px 4px 18px;
    padding:10px 16px;color:var(--tx);font-size:15px;white-space:pre-wrap;word-break:break-word
  }
  .msg.asst{align-items:flex-start}
  .asst-top{width:100%;display:flex;align-items:center;justify-content:space-between;font:500 12px var(--mono);color:var(--mut);margin-bottom:2px}
  .asst-body{width:100%;font-size:15.5px;line-height:1.72;color:#ececf0;word-break:break-word}
  .asst-body p{margin:0 0 11px} .asst-body p:last-child{margin-bottom:0}
  .asst-body ul,.asst-body ol{margin:6px 0 12px;padding-left:22px}
  .asst-body li{margin:5px 0}
  .asst-body li strong{color:#fff}
  .asst-body h1,.asst-body h2,.asst-body h3,.asst-body h4{margin:16px 0 7px;font-weight:700;letter-spacing:-.02em;color:#fff;line-height:1.3}
  .asst-body h1{font-size:20px} .asst-body h2{font-size:17.5px} .asst-body h3{font-size:15.5px} .asst-body h4{font-size:14.5px;color:#d4d4d8}
  .asst-body blockquote{margin:10px 0 12px;padding:8px 14px;border-left:3px solid var(--acc);background:rgba(56,189,248,.06);border-radius:0 8px 8px 0;color:#d4d4d8}
  .asst-body hr{border:0;border-top:1px solid var(--border2);margin:16px 0}
  .asst-body table{width:100%;border-collapse:collapse;margin:12px 0 14px;font-size:13.5px;border:1px solid var(--border);border-radius:8px;overflow:hidden}
  .asst-body th,.asst-body td{padding:8px 11px;text-align:left;border-bottom:1px solid var(--border)}
  .asst-body th{background:var(--card2);color:#fff;font-weight:600;font-size:12px;letter-spacing:.02em}
  .asst-body tr:last-child td{border-bottom:0}
  .asst-body code.inl{font:500 13.5px var(--mono);background:rgba(255,255,255,.08);padding:1.5px 6px;border-radius:5px;color:#7dd3fc}
  .math-box{display:inline-block;font:700 15px var(--mono);color:var(--ok);background:rgba(52,211,153,.12);border:1px solid rgba(52,211,153,.35);padding:1px 8px;border-radius:6px}
  .math-inl{font:500 14px var(--mono);color:#e0f2fe}
  .code-wrap{margin:12px 0 14px;border-radius:11px;border:1px solid var(--border2);background:#0c0c10;overflow:hidden}
  .code-top{display:flex;align-items:center;justify-content:space-between;padding:6px 12px;background:#131318;border-bottom:1px solid var(--border);font:500 11.5px var(--mono);color:var(--mut)}
  .copy-btn{background:transparent;color:var(--tx2);border:1px solid var(--border);border-radius:6px;padding:2px 8px;font:500 11px var(--sans);cursor:pointer}
  .copy-btn:hover{color:#fff;border-color:var(--border2)}
  .code-wrap pre{margin:0;padding:13px 15px;overflow-x:auto;font:13.5px/1.55 var(--mono);color:#e4e4e7}
  .hl-k{color:#c084fc} .hl-s{color:#86efac} .hl-c{color:#71717a;font-style:italic} .hl-n{color:#fbbf24} .hl-f{color:#38bdf8}
  .caret{display:inline-block;width:7px;height:16px;background:var(--acc);border-radius:2px;margin-left:3px;vertical-align:-2px;animation:blink .85s infinite}
  @keyframes blink{0%,49%{opacity:1}50%,100%{opacity:0}}
  .sys-note{font:500 12px var(--mono);color:var(--tx2);background:var(--card);border:1px solid var(--border);border-radius:10px;padding:9px 13px}

  /* Pure Minimal Composer */
  .comp-wrap{flex:0 0 auto;padding:8px 20px 22px;background:linear-gradient(180deg,transparent,var(--bg) 32%)}
  .comp{
    max-width:760px;margin:0 auto;display:flex;align-items:flex-end;gap:10px;
    background:var(--card);border:1px solid var(--border2);border-radius:22px;
    padding:9px 10px 9px 18px;box-shadow:0 14px 40px rgba(0,0,0,.45);transition:border-color .15s
  }
  .comp:focus-within{border-color:rgba(56,189,248,.5)}
  #prompt{
    flex:1 1 auto;min-height:26px;max-height:160px;background:transparent;border:0;outline:none;resize:none;
    color:var(--tx);font:15px/1.5 var(--sans);padding:3px 0
  }
  #prompt::placeholder{color:var(--mut)}
  .send-btn{
    width:34px;height:34px;border-radius:50%;border:0;background:#f4f4f5;color:#09090b;flex:0 0 auto;
    display:grid;place-items:center;cursor:pointer;transition:all .15s
  }
  .send-btn:hover{background:#fff;transform:scale(1.04)}
  .send-btn.stop{background:var(--bad);color:#fff}

  /* Slide-Over Controls Drawer */
  .backdrop{position:fixed;inset:0;background:rgba(0,0,0,.55);backdrop-filter:blur(4px);opacity:0;pointer-events:none;transition:opacity .2s;z-index:40}
  .backdrop.open{opacity:1;pointer-events:auto}
  .drawer{
    position:fixed;top:0;right:0;bottom:0;width:390px;max-width:92vw;background:#0e0e12;border-left:1px solid var(--border2);
    transform:translateX(100%);transition:transform .22s cubic-bezier(.16,1,.3,1);z-index:50;display:flex;flex-direction:column
  }
  .drawer.open{transform:none}
  .dr-hdr{display:flex;align-items:center;justify-content:space-between;padding:16px 18px;border-bottom:1px solid var(--border)}
  .dr-hdr h3{margin:0;font-size:15px;font-weight:700}
  .dr-body{flex:1 1 auto;overflow-y:auto;padding:16px 18px;display:flex;flex-direction:column;gap:16px}
  .sec-title{font:600 10.5px var(--mono);text-transform:uppercase;letter-spacing:.07em;color:var(--mut);margin-bottom:8px}
  .fgrid{display:grid;grid-template-columns:1fr 1fr;gap:9px}
  .fld{display:flex;flex-direction:column;gap:4px;font-size:11.5px;color:var(--tx2)}
  .fld select,.fld input{background:var(--card);color:var(--tx);border:1px solid var(--border);border-radius:8px;padding:6px 8px;font:12.5px var(--mono);outline:none}
  .fld select:focus,.fld input:focus{border-color:rgba(56,189,248,.5)}
  .btn-row{display:flex;flex-wrap:wrap;gap:7px}
  .dbtn{flex:1 1 auto;background:var(--card2);color:var(--tx);border:1px solid var(--border);border-radius:8px;padding:7px 10px;font:600 12px var(--sans);cursor:pointer}
  .dbtn:hover{border-color:var(--border2);background:#22222a}
  .dbtn.ok{color:var(--ok);border-color:rgba(52,211,153,.3);background:rgba(52,211,153,.09)}
  .dbtn.bad{color:var(--bad);border-color:rgba(248,113,113,.3);background:rgba(248,113,113,.08)}
  .api-box{font:11.5px/1.5 var(--mono);color:var(--tx2);background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:9px 11px;word-break:break-all}
  @media (max-width:780px){.strip{grid-template-columns:repeat(2,1fr);gap:10px}.stat{border-left:0;padding-left:0}.spark{display:none}}
</style></head><body>
<div class="app">
  <header>
    <div class="brand">
      <div class="logo">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#04121d" stroke-width="2.7" stroke-linecap="round" stroke-linejoin="round"><path d="M2 12c3-5 6-5 9 0s6 5 11 0"/><path d="M2 17c3-5 6-5 9 0s6 5 11 0" opacity=".55"/></svg>
      </div>
      <span class="brand-name">mlx-drift</span>
      <span class="sep">/</span>
      <select class="model-pick" id="model" onchange="syncTitle()">
        <option value="ergo" selected>Amazon Ergo-1.11T · 626 GB</option>
        <option value="qwen397b">Qwen3.5-397B · 224 GB</option>
        <option value="80b">Qwen3-Next-80B · 45 GB</option>
        <option value="35b">Qwen3.5-35B · 20 GB</option>
      </select>
    </div>
    <div class="hdr-right">
      <span id="verdict"></span>
      <span class="st"><span class="dot" id="sdot"></span><span id="status">Ready</span></span>
      <button class="ibtn" onclick="clearKV()">New</button>
      <button class="ibtn" id="gearBtn" onclick="toggleDrawer()">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6"/></svg>
        Controls
      </button>
    </div>
  </header>

  <div class="strip-wrap">
    <div class="strip">
      <div class="stat">
        <div class="slbl"><span>Decode Speed</span><span id="tokCnt">0 tok</span></div>
        <div class="srow">
          <div><span class="m-val hero" id="tps">—</span><span class="m-u">tok/s</span></div>
          <svg class="spark" viewBox="0 0 76 24" preserveAspectRatio="none">
            <defs><linearGradient id="sg" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#38bdf8" stop-opacity=".35"/><stop offset="100%" stop-color="#38bdf8" stop-opacity="0"/></linearGradient></defs>
            <path id="sparkArea" d="" fill="url(#sg)"/>
            <path id="sparkLine" d="" fill="none" stroke="#38bdf8" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
          </svg>
        </div>
      </div>

      <div class="stat">
        <div class="slbl"><span id="ramLbl">RAM · 224 GB Model</span><span id="freeTxt" style="color:var(--ok)">— GB free</span></div>
        <div class="srow">
          <div><span class="m-val" id="ram">—</span><span class="m-u" id="ramTot">/ 128 GB</span></div>
        </div>
        <div class="mbar"><div class="mbar-u" id="memUsed" style="width:0%"></div><div class="mbar-f" id="memFree" style="width:70%"></div></div>
      </div>

      <div class="stat">
        <div class="slbl"><span>NVMe SSD Wait</span><span id="covTxt">—</span></div>
        <div class="srow">
          <div><span class="m-val" id="ssdms">—</span><span class="m-u">ms/tok</span></div>
        </div>
        <div class="m-quiet" id="mbTxt">0 MB/tok from SSD</div>
      </div>

      <div class="stat">
        <div class="slbl"><span>First Token</span><span class="pill-ok" id="phitPill" style="display:none">KV Hit</span></div>
        <div class="srow">
          <div><span class="m-val" id="ttft">—</span><span class="m-u">s</span></div>
        </div>
        <div class="m-quiet" id="ctxTxt">0 ctx tok</div>
      </div>

      <div class="stat">
        <div class="slbl"><span>Speculative</span><span id="draftLbl">0.8B draft</span></div>
        <div class="srow">
          <div><span class="m-val" id="specAcc" style="color:var(--ok)">—</span><span class="m-u">accept</span></div>
        </div>
        <div class="m-quiet" id="specSub">lossless margin 2.5</div>
      </div>
    </div>
    <div class="prog-track"><div class="prog-fill" id="barfill"></div></div>
  </div>

  <main id="scroller">
    <div class="chat-col" id="chat">
      <div class="welcome" id="welcome">
        <h2 id="wTitle">Amazon Ergo-1.11T, locally.</h2>
        <p id="wSub">626 GB MXFP4 · V2 Metal ReLU² Sparse · streamed directly from your MacBook's SSD</p>
        <div class="pills">
          <button class="pchip" onclick="quickAsk('Write a clean, well-typed Python function merge_intervals(intervals) with O(n log n) complexity and 3 concise assert tests.')">Python: merge_intervals</button>
          <button class="pchip" onclick="quickAsk('Explain in 4 crisp sentences how NVMe-paged Mixture-of-Experts lets a 224 GB frontier model run smoothly on a 128 GB MacBook.')">Explain NVMe MoE paging</button>
          <button class="pchip" onclick="start('gsm', false)">GSM8K math test</button>
          <button class="pchip" onclick="start('needle4k', false)">4k needle haystack</button>
        </div>
      </div>
    </div>
  </main>

  <div class="comp-wrap">
    <div class="comp">
      <textarea id="prompt" rows="1" placeholder="Ask anything..."></textarea>
      <button class="send-btn" id="sendBtn" onclick="sendOrStop()" title="Send (Enter)">
        <svg id="sendIco" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 19V5M5 12l7-7 7 7"/></svg>
      </button>
    </div>
  </div>
</div>

<!-- Slide-over Engine Controls -->
<div class="backdrop" id="backdrop" onclick="toggleDrawer(false)"></div>
<aside class="drawer" id="drawer">
  <div class="dr-hdr">
    <h3>Engine Controls</h3>
    <button class="ibtn" onclick="toggleDrawer(false)">Close</button>
  </div>
  <div class="dr-body">
    <div>
      <div class="sec-title">Speed &amp; Sampling</div>
      <div class="fgrid">
        <label class="fld">Spec Draft<select id="draft" onchange="syncTitle()"><option value="auto" selected>Auto (DSpark / 0.8B)</option><option value="dspark">Ergo-DSpark (3.24B)</option><option value="0.8b">Qwen3.5-0.8B</option><option value="2b">Qwen3.5-2B</option><option value="">Off</option></select></label>
        <label class="fld">Adaptive Top-K<select id="tau"><option value="1.0" selected>1.00 (Exact)</option><option value="0.80">0.80 (Fast)</option><option value="0.72">0.72 (Turbo)</option></select></label>
        <label class="fld">Temperature<select id="temp"><option value="0.6" selected>0.6 (Natural)</option><option value="0.0">0.0 (Greedy)</option><option value="0.8">0.8 (Creative)</option></select></label>
        <label class="fld">Spec Margin<input id="margin" type="number" step="0.5" value="2.5"></label>
        <label class="fld">Dual-Tier 2-bit<select id="warm"><option value="auto" selected>Auto</option><option value="0.0">Off (All 4b)</option><option value="0.50">50% Warm 2b</option><option value="0.65">65% Warm 2b</option></select></label>
        <label class="fld">Sandwich-K<select id="sandk"><option value="" selected>Off (Full K=8)</option><option value="6">6 (20+ tok/s)</option><option value="5">5 (Turbo)</option></select></label>
        <label class="fld">Max Tokens<input id="ntok" type="number" value="384"></label>
      </div>
    </div>

    <div>
      <div class="sec-title">Paging &amp; Memory Guard</div>
      <div class="fgrid">
        <label class="fld">SSD Sync<select id="sync"><option value="3" selected>Every 3rd (fastest)</option><option value="2">Every 2nd</option><option value="1">Every step (strict)</option></select></label>
        <label class="fld">Keep RAM<select id="keep"><option value="1.0" selected>Auto (max safe)</option><option value="0.50">50% cap</option><option value="0.35">35% cap</option><option value="0.25">25% cap</option><option value="0.20">20% cap</option><option value="0.12">12% (64G sim)</option></select></label>
        <label class="fld">OS Headroom<select id="hr"><option value="32" selected>32 GB</option><option value="22">22 GB (max speed)</option><option value="48">48 GB (light)</option></select></label>
        <label class="fld">Regret Bar<input id="bar" type="number" step="0.005" value="0.06"></label>
        <label class="fld">Prompt Bar<input id="pbar" type="number" step="0.05" value="0.15"></label>
        <label class="fld">Prefill Chunk<select id="chunk"><option value="128" selected>128</option><option value="256">256</option><option value="512">512</option></select></label>
        <label class="fld">Stand-In<select id="si"><option value="1" selected>On (accurate)</option><option value="0">Off</option></select></label>
        <label class="fld">Thinking<select id="think"><option value="0" selected>Off (direct)</option><option value="1">On</option></select></label>
        <label class="fld">Spine Quant<select id="qne"><option value="" selected>Auto</option><option value="4">4-bit</option><option value="8">8-bit</option></select></label>
        <label class="fld">MLA KV<select id="kv"><option value="">Native KV</option><option value="4">4-bit Sparse</option><option value="3">3-bit Sparse</option></select></label>
      </div>
    </div>

    <div>
      <div class="sec-title">Benchmarks &amp; Maintenance</div>
      <div class="btn-row">
        <button class="dbtn" onclick="toggleDrawer(false);start('gsm',false)">GSM8K</button>
        <button class="dbtn" onclick="toggleDrawer(false);start('needle4k',false)">4k Needle</button>
        <button class="dbtn" onclick="toggleDrawer(false);start('needle16k',false)">16k Needle</button>
        <button class="dbtn ok" onclick="calibrateModel()">Calibrate (20s)</button>
        <button class="dbtn bad" onclick="unloadModel()">Unload RAM</button>
      </div>
    </div>

    <div>
      <div class="sec-title">Rank-4 SVD NVMe Snapshots</div>
      <div class="fgrid" style="margin-bottom:8px">
        <label class="fld">Name<input id="snapName" value="session-1"></label>
        <label class="fld">Saved<select id="snapList"></select></label>
      </div>
      <div class="btn-row">
        <button class="dbtn" onclick="saveSnap()">Save</button>
        <button class="dbtn ok" onclick="loadSnap()">Load</button>
      </div>
      <div class="m-quiet" id="snapMsg" style="margin-top:8px;white-space:normal"></div>
    </div>

    <div>
      <div class="sec-title">OpenAI API</div>
      <div class="api-box">http://127.0.0.1:8765/v1</div>
    </div>
  </div>
</aside>

<script>
let es=null, hist=[], gsmIdx=0, hasTurns=false, curBody=null, curMeta=null, curRaw="";
const $=id=>document.getElementById(id);
const ICO_SEND='<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 19V5M5 12l7-7 7 7"/></svg>';
const ICO_STOP='<svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor"><rect x="4" y="4" width="16" height="16" rx="3"/></svg>';

function syncTitle(){
  const mVal=$("model").value;
  const txt=$("model").options[$("model").selectedIndex].text;
  const [name, sz] = txt.split(" · ");
  if($("wTitle")) $("wTitle").textContent = name + ", locally.";
  if($("wSub")) $("wSub").textContent = mVal==="ergo"
    ? "626 GB MXFP4 · V2 Metal ReLU² Sparse · streamed directly from your MacBook's SSD"
    : (sz ? sz + " 4-bit · " : "") + "streamed directly from your MacBook's SSD";
  if($("ramLbl")) $("ramLbl").textContent = sz ? `RAM · ${sz} Model` : "Unified RAM";
  const d=$("draft").value;
  if($("draftLbl")) $("draftLbl").textContent = mVal==="ergo" ? "V2 Metal Sparse" : (d ? `${d.toUpperCase()} draft` : "Off");
}
function toggleDrawer(force){
  const open = force!==undefined ? force : !$("drawer").classList.contains("open");
  $("drawer").classList.toggle("open", open);
  $("backdrop").classList.toggle("open", open);
  $("gearBtn").classList.toggle("active", open);
}
function setStatus(txt, state="ok"){
  $("status").textContent = txt;
  $("sdot").className = "dot" + (state==="busy" ? " busy" : state==="warn" ? " warn" : "");
}
function drawSpark(){
  if(hist.length<2){ $("sparkLine").setAttribute("d",""); $("sparkArea").setAttribute("d",""); return; }
  const pts = hist.slice(-50);
  const mx = Math.max(15, ...pts)*1.12, W=76, H=22;
  let d="";
  pts.forEach((v,i)=>{
    const x=(i/(pts.length-1))*W, y=H-(v/mx)*(H-4)-2;
    d += (i?" L":"M")+x.toFixed(1)+","+y.toFixed(1);
  });
  $("sparkLine").setAttribute("d", d);
  $("sparkArea").setAttribute("d", d+` L${W},${H} L0,${H} Z`);
}
function esc(s){ return s.replace(/[&<>]/g, c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c])); }
function highlightCode(raw){
  // Lightweight zero-dep syntax highlighting for Python/JS/SQL/Bash
  const tokRe = /(#[^\n]*|\/\/[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b(?:def|class|return|if|elif|else|for|while|in|import|from|as|try|except|finally|with|lambda|yield|async|await|True|False|None|assert|const|let|var|function|export|SELECT|FROM|WHERE|GROUP|ORDER|BY|LIMIT|AND|OR|NOT)\b|\b\d+(?:\.\d+)?\b)/g;
  let out="", last=0, m;
  while((m=tokRe.exec(raw))!==null){
    if(m.index>last) out+=esc(raw.slice(last,m.index));
    const t=m[0];
    if(t.startsWith("#")||t.startsWith("//")) out+=`<span class="hl-c">${esc(t)}</span>`;
    else if(t.startsWith('"')||t.startsWith("'")) out+=`<span class="hl-s">${esc(t)}</span>`;
    else if(/^\d/.test(t)) out+=`<span class="hl-n">${esc(t)}</span>`;
    else out+=`<span class="hl-k">${esc(t)}</span>`;
    last=m.index+t.length;
  }
  if(last<raw.length) out+=esc(raw.slice(last));
  return out;
}
function cleanMath(s){
  return s
    .replace(/\\boxed\{([^}]+)\}/g, '<span class="math-box">$1</span>')
    .replace(/\\frac\{([^}]+)\}\{([^}]+)\}/g, '($1 / $2)')
    .replace(/\\times/g, "×").replace(/\\div/g, "÷").replace(/\\cdot/g, "·")
    .replace(/\\approx/g, "≈").replace(/\\le/g, "≤").replace(/\\ge/g, "≥").replace(/\\neq/g, "≠")
    .replace(/\\pm/g, "±").replace(/\\infty/g, "∞").replace(/\\rightarrow|\\to/g, "→")
    .replace(/\\text\{([^}]+)\}/g, "$1").replace(/\\,/g, " ");
}
function renderInline(txt){
  // Protect inline code spans first so markdown/math inside backticks stays literal
  const codes=[];
  let s = txt.replace(/`([^`\n]+)`/g, (_,c)=>{ codes.push(`<code class="inl">${esc(c)}</code>`); return `\x00C${codes.length-1}\x00`; });
  s = esc(s);
  // Clean display/inline LaTeX math ($...$, $$...$$, \(...\), \[...\])
  s = s.replace(/\$\$([\s\S]+?)\$\$/g, (_,m)=>`<span class="math-inl">${cleanMath(m.trim())}</span>`);
  s = s.replace(/\\\[([\s\S]+?)\\\]/g, (_,m)=>`<span class="math-inl">${cleanMath(m.trim())}</span>`);
  s = s.replace(/\\\((.+?)\\\)/g, (_,m)=>`<span class="math-inl">${cleanMath(m.trim())}</span>`);
  s = s.replace(/\$([^$\n]+?)\$/g, (_,m)=>`<span class="math-inl">${cleanMath(m.trim())}</span>`);
  s = cleanMath(s);
  // Bold + italic, bold, italic
  s = s.replace(/\*\*\*(.+?)\*\*\*/g, "<strong><em>$1</em></strong>");
  s = s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/(^|[\s(])\*([^*\n]+?)\*(?=[\s).,!?:;]|$)/g, "$1<em>$2</em>");
  s = s.replace(/\x00C(\d+)\x00/g, (_,i)=>codes[+i]);
  return s;
}
function renderMD(src, streaming){
  const parts = src.split(/(```[\s\S]*?```)/g);
  let html="";
  parts.forEach(p=>{
    if(p.startsWith("```")){
      const m=p.match(/^```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```$/);
      const lang=(m&&m[1])?m[1]:"code", code=(m?m[2]:p.slice(3)).replace(/\n$/,'');
      html+=`<div class="code-wrap"><div class="code-top"><span>${esc(lang)}</span><button class="copy-btn" onclick="copyCode(this)">Copy</button></div><pre><code>${highlightCode(code)}</code></pre></div>`;
    } else if(p.includes("```") && streaming){
      const i=p.indexOf("```"), before=p.slice(0,i), rest=p.slice(i+3), nl=rest.indexOf("\n");
      const lang=nl>=0?rest.slice(0,nl).trim()||"code":"code", code=nl>=0?rest.slice(nl+1):"";
      if(before) html+=renderBlock(before);
      html+=`<div class="code-wrap"><div class="code-top"><span>${esc(lang)}</span></div><pre><code>${highlightCode(code)}<span class="caret"></span></code></pre></div>`;
    } else if(p){ html+=renderBlock(p); }
  });
  if(streaming && (src.split("```").length%2===1) && !html.includes('class="caret"')){
    if(html.endsWith("</p>")) html=html.slice(0,-4)+'<span class="caret"></span></p>';
    else if(html.endsWith("</li></ul>")) html=html.slice(0,-10)+'<span class="caret"></span></li></ul>';
    else if(html.endsWith("</li></ol>")) html=html.slice(0,-10)+'<span class="caret"></span></li></ol>';
    else html+='<span class="caret"></span>';
  }
  return html;
}
function renderBlock(txt){
  const lines = txt.split("\n");
  let out="", listType=null, tblRows=[], para=[];
  const flushPara = () => { if(para.length){ out += `<p>${renderInline(para.join("<br>"))}</p>`; para=[]; } };
  const flushList = () => { if(listType){ out += `</${listType}>`; listType=null; } };
  const flushTbl = () => {
    if(!tblRows.length) return;
    out += "<table>";
    tblRows.forEach((cells, idx)=>{
      const tag = idx===0 ? "th" : "td";
      out += "<tr>" + cells.map(c=>`<${tag}>${renderInline(c.trim())}</${tag}>`).join("") + "</tr>";
    });
    out += "</table>";
    tblRows=[];
  };
  for(let i=0; i<lines.length; i++){
    const ln = lines[i], tr = ln.trim();
    if(!tr){ flushPara(); flushList(); flushTbl(); continue; }
    // Markdown Table row
    if(tr.startsWith("|") && tr.endsWith("|") && tr.length>2){
      flushPara(); flushList();
      if(/^\|[\s:|-]+\|$/.test(tr)) continue; // separator row
      tblRows.push(tr.slice(1,-1).split("|"));
      continue;
    } else { flushTbl(); }
    // Horizontal rule
    if(/^([-*_])\1{2,}$/.test(tr)){ flushPara(); flushList(); out+="<hr>"; continue; }
    // Headings
    const hm = tr.match(/^(#{1,4})\s+(.+)$/);
    if(hm){ flushPara(); flushList(); const lvl=hm[1].length; out+=`<h${lvl}>${renderInline(hm[2])}</h${lvl}>`; continue; }
    // Blockquote
    const bq = tr.match(/^>\s?(.*)$/);
    if(bq){ flushPara(); flushList(); out+=`<blockquote>${renderInline(bq[1])}</blockquote>`; continue; }
    // Unordered list
    const um = ln.match(/^\s*[-*•]\s+(.+)$/);
    if(um){ flushPara(); if(listType!=="ul"){ flushList(); out+="<ul>"; listType="ul"; } out+=`<li>${renderInline(um[1])}</li>`; continue; }
    // Ordered list
    const om = ln.match(/^\s*\d+[.)]\s+(.+)$/);
    if(om){ flushPara(); if(listType!=="ol"){ flushList(); out+="<ol>"; listType="ol"; } out+=`<li>${renderInline(om[1])}</li>`; continue; }
    flushList();
    para.push(ln);
  }
  flushPara(); flushList(); flushTbl();
  return out;
}
function copyCode(btn){
  navigator.clipboard.writeText(btn.closest(".code-wrap").querySelector("code").textContent);
  btn.textContent="Copied"; setTimeout(()=>btn.textContent="Copy",1200);
}
function hideWelcome(){ const w=$("welcome"); if(w) w.style.display="none"; }
function addUserMsg(txt){
  hideWelcome();
  const el=document.createElement("div"); el.className="msg user";
  el.innerHTML=`<div class="user-bubble">${esc(txt)}</div>`;
  $("chat").appendChild(el); scrollBottom();
}
function addAsstMsg(){
  hideWelcome();
  const mName=$("model").options[$("model").selectedIndex].text.split(" · ")[0];
  const el=document.createElement("div"); el.className="msg asst";
  el.innerHTML=`<div class="asst-top"><span>${esc(mName)}</span><span class="asst-meta"></span></div><div class="asst-body"><span class="caret"></span></div>`;
  $("chat").appendChild(el); scrollBottom();
  curBody=el.querySelector(".asst-body"); curMeta=el.querySelector(".asst-meta"); curRaw="";
}
function addSysNote(txt){
  hideWelcome();
  const el=document.createElement("div"); el.className="sys-note"; el.textContent=txt;
  $("chat").appendChild(el); scrollBottom();
}
function scrollBottom(){ const s=$("scroller"); s.scrollTop=s.scrollHeight; }

function updateMemUI(activeGb, availGb, totalGb){
  const tot=totalGb||128;
  $("ramTot").textContent=`/ ${Math.round(tot)} GB`;
  if(activeGb!=null && activeGb>0) $("ram").textContent=activeGb.toFixed(1);
  if(availGb!=null){
    $("freeTxt").textContent=`${availGb.toFixed(0)} GB free`;
    const uPct=Math.min(100,Math.max(0,100*(activeGb||0)/tot));
    const fPct=Math.min(100-uPct,Math.max(0,100*availGb/tot));
    $("memUsed").style.width=uPct.toFixed(1)+"%";
    $("memFree").style.width=fPct.toFixed(1)+"%";
  }
}

async function refreshSnaps(){
  try{
    const r=await (await fetch("/snapshots")).json();
    const sel=$("snapList"); sel.innerHTML="";
    (r.snapshots||[]).forEach(s=>{ const o=document.createElement("option"); o.value=s.name; o.textContent=`${s.name} (${s.tokens} tok)`; sel.appendChild(o); });
    hasTurns=(r.turns||0)>0||(r.kv_tokens||0)>0;
    updateMemUI(r.active_gb, r.os_avail_gb, r.os_total_gb);
    $("ctxTxt").textContent = `${(r.kv_tokens||0).toLocaleString()} ctx · ${r.turns||0} turns`;
    if(r.eff_cov) $("covTxt").textContent = `${(r.eff_cov*100).toFixed(0)}%${r.warm_slots>0?" Dual":" in RAM"}`;
    else if(r.eff_keep) $("covTxt").textContent = `${(r.eff_keep*100).toFixed(0)}% in RAM`;
  }catch(_){}
}
async function clearKV(){
  if(es) stopRun();
  await fetch("/clear",{method:"POST"});
  hasTurns=false; hist=[]; drawSpark();
  $("verdict").innerHTML=""; $("phitPill").style.display="none";
  $("tps").textContent="—"; $("ssdms").textContent="—"; $("ttft").textContent="—"; $("specAcc").textContent="—";
  $("tokCnt").textContent="0 tok"; $("mbTxt").textContent="0 MB/tok from SSD"; $("ctxTxt").textContent="0 ctx tok";
  $("barfill").style.width="0%";
  const w=$("welcome"); $("chat").innerHTML="";
  if(w){ w.style.display=""; $("chat").appendChild(w); syncTitle(); }
  setStatus("Ready","ok"); refreshSnaps();
}
async function unloadModel(){
  setStatus("Unloading...","warn");
  await fetch("/unload",{method:"POST"});
  $("ram").textContent="—"; $("snapMsg").textContent="Unloaded and RAM returned to macOS.";
  setStatus("Idle","ok"); refreshSnaps();
}
async function calibrateModel(){
  setStatus("Calibrating...","busy");
  const q=new URLSearchParams({model:$("model").value,draft:$("draft").value,sync:$("sync").value,keep:$("keep").value,hr:$("hr").value,qne:$("qne").value,bar:$("bar").value,pbar:$("pbar").value,chunk:$("chunk").value,si:$("si").value});
  const r=await (await fetch("/calibrate?"+q.toString(),{method:"POST"})).json();
  $("snapMsg").textContent=r.ok?`Calibrated: sync=${r.sync_every} (KL=${r.pure_gpu_kl})`:("Error: "+r.error);
  if(r.ok && r.sync_every) $("sync").value=String(r.sync_every);
  setStatus("Ready","ok"); refreshSnaps();
}
async function saveSnap(){
  const name=$("snapName").value.trim()||"session-1";
  const r=await (await fetch("/snapshot/save?name="+encodeURIComponent(name),{method:"POST"})).json();
  $("snapMsg").textContent=r.ok?`Saved '${name}' (${(r.bytes/1e6).toFixed(1)} MB)`:("Error: "+r.error);
  refreshSnaps();
}
async function loadSnap(){
  const name=$("snapList").value; if(!name) return;
  const q=new URLSearchParams({name,model:$("model").value,draft:$("draft").value,sync:$("sync").value,keep:$("keep").value,hr:$("hr").value,qne:$("qne").value,bar:$("bar").value,pbar:$("pbar").value,chunk:$("chunk").value,si:$("si").value,think:$("think").value,kv:$("kv").value,tau:$("tau").value,margin:$("margin").value,warm:$("warm").value});
  const r=await (await fetch("/snapshot/load?"+q.toString(),{method:"POST"})).json();
  if(r.ok){ hasTurns=true; toggleDrawer(false); addSysNote(`Restored snapshot '${name}' (${r.tokens.toLocaleString()} tok in ${(r.seconds*1000).toFixed(1)} ms).`); }
  else $("snapMsg").textContent="Error: "+r.error;
  refreshSnaps();
}
function quickAsk(txt){ $("prompt").value=txt; start("custom", hasTurns); }
function sendOrStop(){ if(es) stopRun(); else start("custom", hasTurns); }
function stopRun(){
  fetch("/stop",{method:"POST"});
  if(es){es.close();es=null;}
  if(curBody) curBody.innerHTML=renderMD(curRaw,false);
  finishUI("Stopped");
}
function finishUI(msg){
  setStatus(msg,"ok");
  $("sendBtn").classList.remove("stop");
  $("sendBtn").innerHTML=ICO_SEND;
  $("barfill").style.width="0%";
  refreshSnaps();
}
function start(mode, cont){
  const pTxt=$("prompt").value.trim();
  if(mode==="custom" && !pTxt) return;
  if(es) es.close();
  hist=[]; drawSpark(); $("verdict").innerHTML="";
  if(mode==="custom"){ addUserMsg(pTxt); $("prompt").value=""; autoGrow(); }
  addAsstMsg();
  $("barfill").style.width="0%";
  $("sendBtn").classList.add("stop"); $("sendBtn").innerHTML=ICO_STOP;
  setStatus("Loading...","busy");
  const q=new URLSearchParams({
    mode, cont:(mode==="custom"&&cont)?"1":"0",
    model:$("model").value,draft:$("draft").value,sync:$("sync").value,keep:$("keep").value,
    hr:$("hr").value,qne:$("qne").value,bar:$("bar").value,pbar:$("pbar").value,
    chunk:$("chunk").value,si:$("si").value,think:$("think").value,kv:$("kv").value,
    tau:$("tau").value,margin:$("margin").value,warm:$("warm").value,temp:$("temp").value,sandk:$("sandk").value,
    n:$("ntok").value,gsm_idx:mode==="gsm"?(gsmIdx++):0,prompt:mode==="custom"?pTxt:""
  });
  es=new EventSource("/stream?"+q.toString());
  es.onmessage=e=>{
    const d=JSON.parse(e.data);
    if(d.type==="info"){
      setStatus(d.msg,"busy");
      if(d.active_gb!=null) updateMemUI(d.active_gb,d.os_avail_gb,d.os_total_gb);
      if(d.eff_cov) $("covTxt").textContent=`${(d.eff_cov*100).toFixed(0)}%${d.warm_slots>0?" Dual":" in RAM"}`;
      if(d.ctx) $("ctxTxt").textContent=`${d.ctx.toLocaleString()} prompt tok`;
      if(d.prompt_preview){
        const prev=document.createElement("div"); prev.className="sys-note"; prev.textContent=d.prompt_preview;
        $("chat").insertBefore(prev, curBody.parentElement);
      }
    }
    else if(d.type==="prefill"){
      const pct=Math.round(100*d.done/Math.max(d.total,1));
      const newDone=Math.max(d.done-(d.prefix_hit||0),0);
      const pTps=(newDone/Math.max(d.elapsed,.01)).toFixed(0);
      $("barfill").style.width=pct+"%";
      setStatus(`Prefilling ${pct}%`,"busy");
      $("ctxTxt").textContent=`${d.done.toLocaleString()} / ${d.total.toLocaleString()} · ${pTps} t/s`;
      if(d.prefix_hit>0){
        $("phitPill").style.display="inline-block";
        $("phitPill").textContent=`${(100*d.prefix_hit/Math.max(d.total,1)).toFixed(0)}% KV hit`;
      } else { $("phitPill").style.display="none"; }
    }
    else if(d.type==="token"){
      $("barfill").style.width="100%"; setStatus("Streaming","busy");
      curRaw+=d.text; curBody.innerHTML=renderMD(curRaw,true); scrollBottom();
      $("tokCnt").textContent=`${d.tokens} tok`;
      $("ttft").textContent=d.first_token_seconds.toFixed(2);
      if(d.tokens_per_second>0){
        $("tps").textContent=d.tokens_per_second.toFixed(1);
        hist.push(d.tokens_per_second); drawSpark();
      }
      if(d.tokens>1){
        $("ssdms").textContent=d.read_ms_per_token.toFixed(1);
        $("mbTxt").textContent=`${d.MB_per_token.toFixed(0)} MB/tok from SSD`;
      }
      if(d.spec_accept!=null){
        $("specAcc").textContent=(100*d.spec_accept).toFixed(0)+"%";
        if(d.spec_avg_k) $("specSub").textContent=`avg K=${d.spec_avg_k.toFixed(1)} · lossless`;
      }
      if(d.active_gb!=null) updateMemUI(d.active_gb,d.os_avail_gb,d.os_total_gb);
    }
    else if(d.type==="done"){
      curBody.innerHTML=renderMD(curRaw,false);
      const st=d.stats||{}, parts=[];
      if(st.tokens_per_second) parts.push(`${st.tokens_per_second.toFixed(1)} tok/s`);
      if(st.spec_accept!=null){
        const sp=(100*st.spec_accept).toFixed(0)+"%";
        $("specAcc").textContent=sp;
        if(st.spec_avg_k) $("specSub").textContent=`avg K=${st.spec_avg_k.toFixed(1)} · lossless`;
        parts.push(`${sp} spec`);
      } else { $("specAcc").textContent="Off"; }
      if(st.first_token_seconds!=null) parts.push(`${st.first_token_seconds.toFixed(2)}s TTFT`);
      curMeta.textContent=parts.join(" · ");
      if(d.verdict) $("verdict").innerHTML=`<span class="${d.pass?'pill-ok':'pill-bad'}">${esc(d.verdict)}</span>`;
      hasTurns=true; es.close(); es=null; finishUI("Ready");
    }
    else if(d.type==="error"){
      curRaw+="\n\n**Error:** "+d.msg; curBody.innerHTML=renderMD(curRaw,false);
      es.close(); es=null; finishUI("Error");
    }
  };
  es.onerror=()=>{ if(es){es.close();es=null;} if(curBody) curBody.innerHTML=renderMD(curRaw,false); finishUI("Disconnected"); };
}

function autoGrow(){ const el=$("prompt"); el.style.height="auto"; el.style.height=Math.min(160,Math.max(26,el.scrollHeight))+"px"; }
$("prompt").addEventListener("input", autoGrow);
$("prompt").addEventListener("keydown", e=>{ if(e.key==="Enter" && !e.shiftKey){ e.preventDefault(); if(!es) start("custom", hasTurns); } });
syncTitle(); refreshSnaps();
setInterval(()=>{ if(!es) refreshSnaps(); }, 5000);
</script></body></html>"""


def cfg_from_q(q):
    model = q.get("model", DEFAULTS["model"])
    qne_raw = q.get("qne", "")
    draft_raw = q.get("draft", DEFAULTS["draft"])
    return dict(
        model=model, draft=draft_raw,
        sync=max(1, int(q.get("sync", DEFAULTS["sync"]))),
        keep=float(q.get("keep", DEFAULTS["keep"])), headroom=float(q.get("hr", DEFAULTS["headroom"])), bar=float(q.get("bar", DEFAULTS["bar"])),
        prompt_bar=float(q.get("pbar", DEFAULTS["prompt_bar"])), chunk=int(q.get("chunk", DEFAULTS["chunk"])),
        stand_in=q.get("si", "1" if DEFAULTS["stand_in"] else "0") == "1", think=q.get("think", "1" if DEFAULTS["think"] else "0") == "1",
        kv_bits=int(q["kv"]) if q.get("kv") else None, kv_pages=16,
        qne=(qne_raw if qne_raw in ("mixed", "auto") else int(qne_raw)) if qne_raw else "auto",
        expert_tau=float(q.get("tau", DEFAULTS["expert_tau"])),
        draft_margin=float(q.get("margin", DEFAULTS["draft_margin"])),
        warm_ratio=(q.get("warm", DEFAULTS["warm_ratio"]) if str(q.get("warm", DEFAULTS["warm_ratio"])).lower() == "auto" else float(q.get("warm", DEFAULTS["warm_ratio"]))),
        sandwich_k=(int(q["sandk"]) if q.get("sandk") else (None if "sandk" in q else DEFAULTS.get("sandwich_k"))),
    )


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def do_OPTIONS(self):
        self.send_response(204); self._cors(); self.end_headers()

    def _json(self, obj, code=200):
        self.send_response(code); self._cors(); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps(obj).encode())

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.end_headers()
            self.wfile.write(HTML.encode())
            return
        if u.path in ("/v1/models", "/models"):
            ids = list(dict.fromkeys([resolve_model(DEFAULTS["model"]), *MODELS.values(),
                                      *([STATE["eng"].model_id] if STATE["eng"] is not None else [])]))
            self._json(dict(object="list", data=[dict(id=m, object="model", created=int(time.time()), owned_by="mlx-drift") for m in ids]))
            return
        if u.path == "/snapshots":
            kv_tok = len(STATE["eng"]._prefix_ids) if STATE["eng"] is not None else 0
            eff_k = round(STATE["eng"].effective_keep, 4) if STATE["eng"] is not None else None
            eff_cov = round(getattr(STATE["eng"], "effective_coverage", eff_k or 0.0), 4) if STATE["eng"] is not None else None
            warm_sl = STATE["eng"].paged[0].warm_slots if (STATE["eng"] is not None and STATE["eng"].paged) else 0
            mem = system_memory()
            os_av = round(mem["avail"] / (1024 ** 3), 1)
            os_tot = round(mem["total"] / (1024 ** 3), 0)
            act_gb = round(mx.get_active_memory() / (1024 ** 3), 1) if STATE["eng"] is not None else 0.0
            self._json(dict(snapshots=list_snapshots(), turns=len(STATE["msgs"]) // 2, kv_tokens=kv_tok,
                            eff_keep=eff_k, eff_cov=eff_cov, warm_slots=warm_sl,
                            active_gb=act_gb, os_avail_gb=os_av, os_total_gb=os_tot))
            return
        if u.path == "/stream":
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-cache"); self.end_headers()
            emit = lambda obj: (self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode()), self.wfile.flush())
            cfg, n_max, mode, cont = cfg_from_q(q), int(q.get("n", 200)), q.get("mode", "custom"), q.get("cont", "0") == "1"
            STATE["stop"] = False
            evq = queue.Queue()

            def run_job():
                try:
                    evq.put(dict(type="info", msg=f"Loading {resolve_model(cfg['model']).split('/')[-1]}..."))
                    eng = get_engine(cfg)
                    ram_s = lambda: f"{mx.get_active_memory()/1e9:.1f}/{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9:.1f} GB"
                    gold, preview = None, None
                    if not cont:
                        STATE["msgs"] = []
                    if mode == "gsm" and GSM:
                        item = GSM[int(q.get("gsm_idx", 0)) % len(GSM)]
                        text_in = item["question"] + ASK
                        gold = item["answer"].split("####")[-1].strip().replace(",", "")
                        preview = f"GSM8K #{int(q.get('gsm_idx', 0)) % len(GSM)} (expected: {gold}): {item['question']}"
                    elif mode in ("needle4k", "needle16k"):
                        tgt = 4096 if mode == "needle4k" else 16384
                        text_in = make_haystack(eng.tok, tgt)
                        preview = f"{tgt//1024}k Needle Haystack (buried codes 4829, 7391, 6154; expected sum 700)"
                    else:
                        text_in = q.get("prompt", "Why is the sky blue?")
                    msgs = list(STATE["msgs"]) + [{"role": "user", "content": text_in}]
                    ids = build_turn_ids(eng.tok, msgs, text_in, eng._prefix_ids, cont, think=cfg["think"])
                    kv_mode = "3:1 Sliding-512 + Global KV · V2 Sparse" if "ergo" in resolve_model(cfg["model"]).lower() else ("3:1 DeltaNet BF16 + KV" if cfg["model"] in ("qwen397b", "35b", "80b") else "Native KV")
                    mem0 = system_memory()
                    evq.put(dict(type="info", msg="Prefilling...", ram=ram_s(), ctx=len(ids), kv_mode=kv_mode, prompt_preview=preview,
                                 active_gb=round(mx.get_active_memory() / (1024 ** 3), 1),
                                 os_avail_gb=round(mem0["avail"] / (1024 ** 3), 1),
                                 os_total_gb=round(mem0["total"] / (1024 ** 3), 0),
                                 eff_cov=round(getattr(eng, "effective_coverage", eng.effective_keep), 4),
                                 warm_slots=eng.paged[0].warm_slots if eng.paged else 0))
                    full_text = ""
                    temp_v = float(q.get("temp", 0.0))
                    top_p_v = 0.9 if temp_v > 0 else 1.0
                    for ev in eng.stream(ids, n=n_max, reuse_prefix=True, temperature=temp_v, top_p=top_p_v):
                        if STATE["stop"]:
                            break
                        if ev["type"] == "prefill":
                            evq.put(ev)
                        elif ev["type"] == "token":
                            if "<ctrl" in ev["text"]:
                                ev["text"] = re.sub(r"<ctrl\d+>", "", ev["text"])
                            full_text += ev["text"]
                            ev["ram"] = ram_s()
                            if ev["tokens"] == 1 or ev["tokens"] % 8 == 0:
                                m_now = system_memory()
                                ev["active_gb"] = round(mx.get_active_memory() / (1024 ** 3), 1)
                                ev["os_avail_gb"] = round(m_now["avail"] / (1024 ** 3), 1)
                                ev["os_total_gb"] = round(m_now["total"] / (1024 ** 3), 0)
                            evq.put(ev)
                        elif ev["type"] == "done":
                            STATE["msgs"] = msgs + [{"role": "assistant", "content": full_text}]
                            verdict, passed = None, True
                            if gold is not None:
                                passed = right(full_text, gold)
                                verdict = f"GSM8K {'PASS' if passed else 'FAIL'} (expected {gold})"
                            elif mode in ("needle4k", "needle16k"):
                                hits = [k for k in ("4829", "7391", "6154", "700") if k in full_text]
                                passed = len(hits) == 4
                                verdict = f"NEEDLES {len(hits)}/4 ({', '.join(hits) or 'none'})"
                            evq.put(dict(type="done", stats=ev["stats"], verdict=verdict, **{"pass": passed}))
                    mx.clear_cache()
                except Exception as exc:
                    evq.put(dict(type="error", msg=str(exc)))
                finally:
                    evq.put(None)

            MLX.submit(run_job)
            while True:
                item = evq.get()
                if item is None:
                    break
                emit(item)
            return
        self.send_response(404); self.end_headers()

    def do_POST(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path in ("/v1/chat/completions", "/chat/completions"):
            n_bytes = int(self.headers.get("Content-Length", "0"))
            try:
                body = json.loads(self.rfile.read(n_bytes).decode() or "{}")
            except Exception as exc:
                self._json(dict(error=dict(message=f"Invalid JSON: {exc}", type="invalid_request_error")), 400)
                return
            msgs = normalize_messages(body.get("messages"))
            if not msgs:
                self._json(dict(error=dict(message="`messages` must be a non-empty list", type="invalid_request_error")), 400)
                return
            req_model = body.get("model") or DEFAULTS["model"]
            cfg = cfg_from_q({"model": req_model})
            max_tok = int(body.get("max_completion_tokens") or body.get("max_tokens") or 512)
            temp = float(body.get("temperature", 0.0) or 0.0)
            top_p = float(body.get("top_p", 1.0) if body.get("top_p") is not None else 1.0)
            do_stream = bool(body.get("stream", False))
            raw_stop = body.get("stop")
            stop_strs = [raw_stop] if isinstance(raw_stop, str) else list(raw_stop or [])
            think = bool(body.get("enable_thinking", DEFAULTS["think"]))
            cid, created = f"chatcmpl-{uuid.uuid4().hex[:12]}", int(time.time())
            evq = queue.Queue()

            def _run_api():
                try:
                    eng = get_engine(cfg)
                    # Automatic multi-turn KV prefix reuse when client appends a user message onto the previous conversation
                    cont = (bool(STATE["api_msgs"]) and len(msgs) == len(STATE["api_msgs"]) + 1
                            and msgs[:-1] == STATE["api_msgs"] and msgs[-1]["role"] == "user" and bool(eng._prefix_ids))
                    ids = build_turn_ids(eng.tok, msgs, msgs[-1]["content"], eng._prefix_ids, cont, think=think)
                    full_text, stats, finish_reason = "", {}, "stop"
                    for ev in eng.stream(ids, n=max_tok, reuse_prefix=True, temperature=temp, top_p=top_p):
                        if ev["type"] == "token":
                            txt = ev["text"]
                            full_text += txt
                            hit_stop = next((s for s in stop_strs if s and s in full_text), None)
                            if hit_stop is not None:
                                trim_txt = full_text[:full_text.index(hit_stop)]
                                emit_delta = trim_txt[len(full_text) - len(txt):]
                                if emit_delta:
                                    evq.put(("delta", emit_delta))
                                full_text = trim_txt
                                break
                            evq.put(("delta", txt))
                        elif ev["type"] == "done":
                            stats = ev["stats"]
                            if stats.get("tokens", 0) >= max_tok:
                                finish_reason = "length"
                    STATE["api_msgs"] = list(msgs) + [{"role": "assistant", "content": full_text}]
                    mx.clear_cache()
                    evq.put(("done", dict(text=full_text, prompt_tokens=len(ids), model=eng.model_id,
                                          finish_reason=finish_reason, stats=stats,
                                          ram_gb=round(mx.get_active_memory() / 1e9, 2),
                                          os_avail_gb=round(system_memory()["avail"] / 1e9, 1))))
                except Exception as exc:
                    evq.put(("error", str(exc)))
                finally:
                    evq.put(None)

            MLX.submit(_run_api)
            if do_stream:
                self.send_response(200); self._cors()
                self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-cache"); self.end_headers()
                model_name = resolve_model(req_model)
                while True:
                    item = evq.get()
                    if item is None:
                        break
                    kind, val = item
                    if kind == "delta":
                        chunk = dict(id=cid, object="chat.completion.chunk", created=created, model=model_name,
                                     choices=[dict(index=0, delta=dict(content=val), finish_reason=None)])
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode()); self.wfile.flush()
                    elif kind == "done":
                        st = val["stats"]
                        fin = dict(id=cid, object="chat.completion.chunk", created=created, model=val["model"],
                                   choices=[dict(index=0, delta={}, finish_reason=val["finish_reason"])],
                                   usage=dict(prompt_tokens=val["prompt_tokens"], completion_tokens=st.get("tokens", 0),
                                              total_tokens=val["prompt_tokens"] + st.get("tokens", 0)))
                        self.wfile.write(f"data: {json.dumps(fin)}\n\ndata: [DONE]\n\n".encode()); self.wfile.flush()
                    elif kind == "error":
                        self.wfile.write(f"data: {json.dumps(dict(error=dict(message=val)))}\n\n".encode()); self.wfile.flush()
                return
            done_val, err_val = None, None
            while True:
                item = evq.get()
                if item is None:
                    break
                if item[0] == "done":
                    done_val = item[1]
                elif item[0] == "error":
                    err_val = item[1]
            if err_val is not None:
                self._json(dict(error=dict(message=err_val, type="server_error")), 500)
                return
            st = done_val["stats"]
            self._json(dict(
                id=cid, object="chat.completion", created=created, model=done_val["model"],
                choices=[dict(index=0, message=dict(role="assistant", content=done_val["text"]), finish_reason=done_val["finish_reason"])],
                usage=dict(prompt_tokens=done_val["prompt_tokens"], completion_tokens=st.get("tokens", 0),
                           total_tokens=done_val["prompt_tokens"] + st.get("tokens", 0)),
                x_mlx_drift=dict(tokens_per_second=round(st.get("tokens_per_second", 0.0), 2),
                                   ttft_seconds=round(st.get("first_token_seconds", 0.0), 3),
                                   prefix_hit=st.get("prefix_hit", 0),
                                   ssd_ms_per_token=round(st.get("read_ms_per_token", 0.0), 2),
                                   spec_accept=round(st["spec_accept"], 3) if st.get("spec_accept") is not None else None,
                                   ram_gb=done_val["ram_gb"], os_avail_gb=done_val["os_avail_gb"]),
            ))
            return
        if u.path == "/stop":
            STATE["stop"] = True
            self._json(dict(ok=True)); return
        if u.path == "/clear":
            def _clear():
                STATE["msgs"] = []
                STATE["api_msgs"] = []
                if STATE["eng"] is not None:
                    STATE["eng"].clear_prefix()
            MLX.submit(_clear).result()
            self._json(dict(ok=True)); return
        if u.path == "/calibrate":
            def _cal():
                eng = get_engine(cfg_from_q(q))
                return eng.calibrate()
            try:
                self._json(dict(ok=True, **MLX.submit(_cal).result()))
            except Exception as exc:
                self._json(dict(ok=False, error=str(exc)), 400)
            return
        if u.path == "/unload":
            def _unload():
                STATE["msgs"] = []
                STATE["api_msgs"] = []
                STATE["cfg"] = None
                if STATE["eng"] is not None:
                    STATE["eng"].close()
                    STATE["eng"] = None
                    gc.collect()
                    mx.clear_cache()
            MLX.submit(_unload).result()
            self._json(dict(ok=True)); return
        if u.path == "/snapshot/save":
            name = re.sub(r"[^A-Za-z0-9._-]", "_", q.get("name", "session-1")) or "session-1"
            def _save():
                if STATE["eng"] is None:
                    raise ValueError("Load a model and run a prompt first.")
                info = STATE["eng"].save_snapshot(SNAPS / f"{name}.safetensors")
                (SNAPS / f"{name}.msgs.json").write_text(json.dumps(STATE["msgs"]))
                return info
            try:
                self._json(dict(ok=True, **MLX.submit(_save).result()))
            except Exception as exc:
                self._json(dict(ok=False, error=str(exc)), 400)
            return
        if u.path == "/snapshot/load":
            name = re.sub(r"[^A-Za-z0-9._-]", "_", q.get("name", ""))
            def _load():
                eng = get_engine(cfg_from_q(q))
                info = eng.load_snapshot(SNAPS / f"{name}.safetensors")
                mp = SNAPS / f"{name}.msgs.json"
                STATE["msgs"] = json.loads(mp.read_text()) if mp.exists() else []
                return info
            try:
                self._json(dict(ok=True, **MLX.submit(_load).result()))
            except Exception as exc:
                self._json(dict(ok=False, error=str(exc)), 400)
            return
        self.send_response(404); self.end_headers()


def run_server(host="127.0.0.1", port=8765, model=None, draft=None, headroom=None, sync=None, expert_tau=None, draft_margin=None, warm_ratio=None, sandwich_k=None):
    global HTML
    if model:
        DEFAULTS["model"] = model
        if model in MODELS:
            for alias in MODELS:
                HTML = HTML.replace(f'<option value="{alias}" selected>', f'<option value="{alias}">')
            HTML = HTML.replace(f'<option value="{model}">', f'<option value="{model}" selected>')
        else:
            MODELS["custom"] = model
            HTML = HTML.replace('<option value="ergo" selected>', f'<option value="custom" selected>{model.split("/")[-1]}</option><option value="ergo">')
    if sandwich_k is not None:
        DEFAULTS["sandwich_k"] = None if str(sandwich_k).lower() in ("none", "0", "") else int(sandwich_k)
    if draft is not None:
        DEFAULTS["draft"] = draft
    if headroom is not None:
        DEFAULTS["headroom"] = headroom
    if sync is not None:
        DEFAULTS["sync"] = sync
    if expert_tau is not None:
        DEFAULTS["expert_tau"] = float(expert_tau)
    if draft_margin is not None:
        DEFAULTS["draft_margin"] = float(draft_margin)
    if warm_ratio is not None:
        DEFAULTS["warm_ratio"] = "auto" if str(warm_ratio).lower() == "auto" else float(warm_ratio)
    print(f"Live monitor running at http://{host}:{port}", flush=True)
    print(f"OpenAI API endpoint ready at http://{host}:{port}/v1/chat/completions", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="MLX-Drift OpenAI-compatible API server + Live Monitor")
    ap.add_argument("port_pos", nargs="?", type=int, default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--draft", type=str, default=None)
    ap.add_argument("--headroom", type=float, default=None)
    ap.add_argument("--sync", type=int, default=None)
    args = ap.parse_args()
    run_server(host=args.host, port=args.port or args.port_pos or 8765, model=args.model, draft=args.draft, headroom=args.headroom, sync=args.sync)
