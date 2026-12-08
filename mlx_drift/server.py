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
    "qwen397b": "mlx-community/Qwen3.5-397B-A17B-4bit",
    "80b": "mlx-community/Qwen3-Next-80B-A3B-Instruct-4bit",
    "35b": "mlx-community/Qwen3.5-35B-A3B-4bit",
}
DRAFTS = {
    "0.8b": "mlx-community/Qwen3.5-0.8B-4bit",
    "2b": "mlx-community/Qwen3.5-2B-4bit",
}
DEFAULTS = dict(model="qwen397b", draft="0.8b", sync=3, keep=1.0, headroom=32.0, bar=0.06, prompt_bar=0.15, chunk=128, stand_in=True, think=False, expert_tau=1.0, draft_margin=2.5, warm_ratio="auto")
SNAPS = RUNS / "snapshots"
MLX = ThreadPoolExecutor(max_workers=1)     # keep all MLX/Metal GPU ops on one consistent thread
STATE = dict(eng=None, cfg=None, stop=False, msgs=[], api_msgs=[])
GSM = [json.loads(l) for l in (RUNS / "gsm8k_test.jsonl").read_text().splitlines()] if (RUNS / "gsm8k_test.jsonl").exists() else BUILTIN_MATH


def resolve_model(name):
    if not name or name == "default":
        return MODELS.get(DEFAULTS["model"], DEFAULTS["model"])
    return MODELS.get(name, name)


def resolve_draft(name, model_id):
    if not name:
        return None
    if name in DRAFTS:
        # Only pair Qwen3.5 drafts with Qwen3.5 models (matching tokenizer)
        return DRAFTS[name] if "qwen3.5" in model_id.lower() else None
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
    key = (model_id, cfg["keep"], cfg["qne"], draft_id, cfg["warm_ratio"])
    if STATE["eng"] is None or STATE["cfg"] != key:
        if STATE["eng"] is not None:
            STATE["eng"].close()
            STATE["eng"] = None
            STATE["cfg"] = None
            gc.collect()
            mx.clear_cache()
        STATE["eng"] = Engine(model_id, keep=cfg["keep"], bar=cfg["bar"], prompt_bar=cfg["prompt_bar"],
                              stand_in=cfg["stand_in"], chunk=cfg["chunk"], kv_bits=cfg["kv_bits"], kv_pages=cfg["kv_pages"],
                              quant_non_experts=cfg["qne"], headroom_gb=cfg["headroom"], sync_every=cfg["sync"],
                              draft_model=draft_id, draft_k=5, draft_margin=cfg["draft_margin"],
                              expert_tau=cfg["expert_tau"], warm_ratio=cfg["warm_ratio"])
        STATE["cfg"] = key
        STATE["msgs"] = []
        STATE["api_msgs"] = []
    eng = STATE["eng"]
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
<title>mlx-drift · Local Frontier MoE</title>
<style>
  :root{
    --bg:#09090b; --bg2:#0e0e12; --card:#121216; --card2:#18181d;
    --border:rgba(255,255,255,.08); --border2:rgba(255,255,255,.14);
    --tx:#f4f4f5; --tx2:#a1a1aa; --mut:#71717a;
    --acc:#38bdf8; --ok:#34d399; --warn:#fbbf24; --bad:#f87171; --vio:#a78bfa;
    --mono:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Monaco,Consolas,monospace;
    --sans:-apple-system,BlinkMacSystemFont,"SF Pro Text","Inter",Segoe UI,sans-serif;
  }
  *{box-sizing:border-box}
  html,body{height:100%;margin:0;background:var(--bg);color:var(--tx);font:14px/1.55 var(--sans);-webkit-font-smoothing:antialiased;overflow:hidden}
  .app{display:flex;flex-direction:column;height:100vh;background:radial-gradient(1200px 420px at 50% -180px, rgba(56,189,248,.09), transparent 65%), var(--bg)}

  /* Top Bar */
  header{
    height:56px;flex:0 0 auto;display:flex;align-items:center;justify-content:space-between;gap:12px;
    padding:0 20px;border-bottom:1px solid var(--border);background:rgba(9,9,11,.82);backdrop-filter:blur(14px);z-index:20
  }
  .brand{display:flex;align-items:center;gap:10px;min-width:0}
  .logo{
    width:28px;height:28px;border-radius:8px;display:grid;place-items:center;
    background:linear-gradient(135deg,#0ea5e9,#10b981);box-shadow:0 0 20px rgba(56,189,248,.28);flex:0 0 auto
  }
  .brand-name{font-weight:700;font-size:15px;letter-spacing:-.02em}
  .ver{font:600 11px var(--mono);color:var(--tx2);background:var(--card2);border:1px solid var(--border);padding:2px 7px;border-radius:99px}
  .model-pick{
    appearance:none;background:var(--card2);color:var(--tx);border:1px solid var(--border);border-radius:8px;
    padding:5px 28px 5px 10px;font:500 12.5px var(--sans);cursor:pointer;outline:none;
    background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' fill='%23a1a1aa' viewBox='0 0 16 16'%3E%3Cpath d='M4.5 6l3.5 4 3.5-4z'/%3E%3C/svg%3E");
    background-repeat:no-repeat;background-position:right 9px center;max-width:290px
  }
  .model-pick:hover{border-color:var(--border2)}
  .hdr-right{display:flex;align-items:center;gap:8px}
  .status-pill{
    display:inline-flex;align-items:center;gap:7px;font:500 12px var(--mono);color:var(--tx2);
    background:var(--card);border:1px solid var(--border);padding:5px 11px;border-radius:99px;white-space:nowrap
  }
  .dot{width:7px;height:7px;border-radius:50%;background:var(--ok);box-shadow:0 0 8px var(--ok)}
  .dot.busy{background:var(--acc);box-shadow:0 0 10px var(--acc);animation:pulse 1.1s infinite}
  .dot.warn{background:var(--warn);box-shadow:0 0 8px var(--warn)}
  @keyframes pulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.45;transform:scale(.85)}}
  .hbtn{
    display:inline-flex;align-items:center;gap:6px;background:var(--card);color:var(--tx);border:1px solid var(--border);
    border-radius:8px;padding:6px 11px;font:500 12.5px var(--sans);cursor:pointer;transition:all .15s
  }
  .hbtn:hover{background:var(--card2);border-color:var(--border2)}
  .hbtn.active{border-color:rgba(56,189,248,.45);color:var(--acc);background:rgba(56,189,248,.08)}

  /* Telemetry Ribbon */
  .tele-wrap{flex:0 0 auto;border-bottom:1px solid var(--border);background:rgba(14,14,18,.72);position:relative}
  .tele{
    max-width:1120px;margin:0 auto;padding:12px 20px;
    display:grid;grid-template-columns:1.35fr 1.15fr 1fr 1fr;gap:10px
  }
  .tcard{
    background:linear-gradient(180deg,rgba(24,24,29,.78),rgba(16,16,20,.92));
    border:1px solid var(--border);border-radius:11px;padding:10px 13px;position:relative;overflow:hidden;min-width:0
  }
  .tcard.hero{border-color:rgba(56,189,248,.22);box-shadow:inset 0 1px 0 rgba(56,189,248,.12)}
  .tk{display:flex;align-items:center;justify-content:space-between;font:600 10.5px var(--mono);color:var(--mut);letter-spacing:.06em;text-transform:uppercase}
  .tv-row{display:flex;align-items:baseline;justify-content:space-between;gap:8px;margin-top:3px}
  .tv{font:700 22px/1.15 var(--sans);letter-spacing:-.03em;font-variant-numeric:tabular-nums;color:var(--tx);white-space:nowrap}
  .tv.acc{color:var(--acc)} .tv.ok{color:var(--ok)}
  .tu{font:500 12px var(--mono);color:var(--tx2);margin-left:3px}
  .tsub{font:500 11px var(--mono);color:var(--tx2);margin-top:4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .spark-box{width:118px;height:30px;flex:0 0 auto}
  .mem-bar{height:5px;border-radius:99px;background:rgba(255,255,255,.07);overflow:hidden;margin-top:6px;display:flex;gap:1px}
  .mem-used{height:100%;background:linear-gradient(90deg,#38bdf8,#818cf8);transition:width .3s ease}
  .mem-free{height:100%;background:rgba(52,211,153,.55);transition:width .3s ease}
  .tag{font:600 10px var(--mono);padding:1px 6px;border-radius:99px;background:rgba(52,211,153,.13);color:var(--ok);border:1px solid rgba(52,211,153,.28)}
  .tag.cyan{background:rgba(56,189,248,.12);color:var(--acc);border-color:rgba(56,189,248,.28)}
  .tag.bad{background:rgba(248,113,113,.13);color:var(--bad);border-color:rgba(248,113,113,.3)}
  .prog-track{position:absolute;left:0;right:0;bottom:0;height:2px;background:transparent;overflow:hidden}
  .prog-fill{height:100%;width:0%;background:linear-gradient(90deg,var(--acc),var(--ok));transition:width .16s ease;box-shadow:0 0 10px var(--acc)}

  /* Chat Area */
  main{flex:1 1 auto;overflow-y:auto;padding:24px 20px 18px;scroll-behavior:smooth}
  main::-webkit-scrollbar{width:6px}
  main::-webkit-scrollbar-thumb{background:rgba(255,255,255,.1);border-radius:99px}
  .chat-col{max-width:840px;margin:0 auto;display:flex;flex-direction:column;gap:20px}

  /* Empty Welcome State */
  .welcome{margin:auto;padding:42px 0 18px;text-align:center;max-width:700px}
  .w-badge{
    display:inline-flex;align-items:center;gap:7px;font:600 11.5px var(--mono);color:var(--ok);
    background:rgba(52,211,153,.09);border:1px solid rgba(52,211,153,.22);padding:4px 12px;border-radius:99px;margin-bottom:14px
  }
  .welcome h2{margin:0;font-size:28px;font-weight:700;letter-spacing:-.035em;background:linear-gradient(180deg,#fff,#a1a1aa);-webkit-background-clip:text;-webkit-text-fill-color:transparent}
  .welcome p{margin:8px 0 26px;color:var(--tx2);font-size:14.5px}
  .chips{display:grid;grid-template-columns:repeat(2,1fr);gap:10px;text-align:left}
  .chip{
    background:var(--card);border:1px solid var(--border);border-radius:12px;padding:12px 14px;cursor:pointer;
    transition:all .16s;display:flex;flex-direction:column;gap:3px
  }
  .chip:hover{background:var(--card2);border-color:rgba(56,189,248,.35);transform:translateY(-1px)}
  .chip-t{font-weight:600;font-size:13px;color:var(--tx);display:flex;align-items:center;justify-content:space-between}
  .chip-s{font-size:12px;color:var(--mut)}

  /* Chat Messages */
  .msg{display:flex;flex-direction:column;gap:6px;animation:fadeUp .18s ease}
  @keyframes fadeUp{from{opacity:0;transform:translateY(5px)}to{opacity:1;transform:none}}
  .msg.user{align-items:flex-end}
  .user-bubble{
    max-width:82%;background:#1e1e26;border:1px solid var(--border2);border-radius:16px 16px 4px 16px;
    padding:11px 16px;color:var(--tx);font-size:14.5px;white-space:pre-wrap;word-break:break-word
  }
  .msg.asst{align-items:flex-start}
  .asst-hdr{display:flex;align-items:center;gap:8px;font:600 12px var(--sans);color:var(--tx2)}
  .asst-dot{width:18px;height:18px;border-radius:6px;background:linear-gradient(135deg,#0ea5e9,#10b981);display:grid;place-items:center;font:700 10px var(--mono);color:#04121d}
  .asst-meta{font:500 11px var(--mono);color:var(--mut)}
  .asst-body{
    width:100%;padding:2px 0 0 26px;font-size:15px;line-height:1.68;color:#ececf0;word-break:break-word
  }
  .asst-body p{margin:0 0 11px} .asst-body p:last-child{margin-bottom:0}
  .asst-body ul,.asst-body ol{margin:6px 0 12px;padding-left:20px}
  .asst-body li{margin:4px 0}
  .asst-body h1,.asst-body h2,.asst-body h3{margin:14px 0 6px;font-weight:700;letter-spacing:-.02em;color:#fff}
  .asst-body h3{font-size:15.5px} .asst-body h2{font-size:17px}
  .asst-body code.inl{font:500 13px var(--mono);background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.08);padding:1px 5px;border-radius:5px;color:#7dd3fc}
  .code-wrap{margin:10px 0 14px;border-radius:10px;border:1px solid var(--border2);background:#0c0c10;overflow:hidden}
  .code-top{display:flex;align-items:center;justify-content:space-between;padding:6px 12px;background:#141419;border-bottom:1px solid var(--border);font:600 11px var(--mono);color:var(--tx2)}
  .copy-btn{background:transparent;color:var(--tx2);border:1px solid var(--border);border-radius:6px;padding:2px 8px;font:500 11px var(--sans);cursor:pointer}
  .copy-btn:hover{color:#fff;border-color:var(--border2)}
  .code-wrap pre{margin:0;padding:12px 14px;overflow-x:auto;font:13px/1.55 var(--mono);color:#e4e4e7}
  .caret{display:inline-block;width:7px;height:15px;background:var(--acc);border-radius:2px;margin-left:3px;vertical-align:-2px;animation:blink .85s infinite}
  @keyframes blink{0%,49%{opacity:1}50%,100%{opacity:0}}
  .sys-note{
    font:500 12px var(--mono);color:var(--tx2);background:var(--card);border:1px solid var(--border);
    border-radius:10px;padding:9px 13px;align-self:stretch
  }

  /* Composer */
  .comp-wrap{flex:0 0 auto;padding:10px 20px 18px;background:linear-gradient(180deg,transparent,var(--bg) 28%)}
  .comp{
    max-width:840px;margin:0 auto;background:var(--card);border:1px solid var(--border2);border-radius:16px;
    padding:10px 12px 9px;box-shadow:0 12px 40px rgba(0,0,0,.45);transition:border-color .15s
  }
  .comp:focus-within{border-color:rgba(56,189,248,.5)}
  #prompt{
    width:100%;min-height:26px;max-height:170px;background:transparent;border:0;outline:none;resize:none;
    color:var(--tx);font:15px/1.5 var(--sans);padding:2px 4px
  }
  #prompt::placeholder{color:var(--mut)}
  .comp-bar{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-top:8px;padding-top:8px;border-top:1px solid rgba(255,255,255,.06)}
  .quick-dials{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
  .qchip{
    display:inline-flex;align-items:center;gap:5px;background:var(--bg2);border:1px solid var(--border);border-radius:8px;
    padding:3px 8px;font:500 11.5px var(--mono);color:var(--tx2)
  }
  .qchip select{background:transparent;color:var(--tx);border:0;outline:none;font:600 11.5px var(--mono);cursor:pointer;padding:0}
  .comp-actions{display:flex;align-items:center;gap:8px}
  .send-btn{
    display:inline-flex;align-items:center;gap:6px;background:#f4f4f5;color:#09090b;border:0;border-radius:10px;
    padding:7px 14px;font:700 13px var(--sans);cursor:pointer;transition:all .15s
  }
  .send-btn:hover{background:#fff;transform:translateY(-1px)}
  .send-btn:disabled{opacity:.4;cursor:not-allowed;transform:none}
  .send-btn.stop{background:var(--bad);color:#fff}

  /* Slide-Over Engine Controls Drawer */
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
  .fld select,.fld input{
    background:var(--card);color:var(--tx);border:1px solid var(--border);border-radius:8px;padding:6px 8px;font:12.5px var(--mono);outline:none
  }
  .fld select:focus,.fld input:focus{border-color:rgba(56,189,248,.5)}
  .btn-row{display:flex;flex-wrap:wrap;gap:7px}
  .dbtn{
    flex:1 1 auto;background:var(--card2);color:var(--tx);border:1px solid var(--border);border-radius:8px;
    padding:7px 10px;font:600 12px var(--sans);cursor:pointer;text-align:center
  }
  .dbtn:hover{border-color:var(--border2);background:#202027}
  .dbtn.ok{color:var(--ok);border-color:rgba(52,211,153,.3);background:rgba(52,211,153,.09)}
  .dbtn.bad{color:var(--bad);border-color:rgba(248,113,113,.3);background:rgba(248,113,113,.08)}
  .api-box{font:11.5px/1.5 var(--mono);color:var(--tx2);background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:9px 11px;word-break:break-all}
  @media (max-width:860px){.tele{grid-template-columns:repeat(2,1fr)}.chips{grid-template-columns:1fr}}
</style></head><body>
<div class="app">
  <header>
    <div class="brand">
      <div class="logo">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#04121d" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><path d="M2 12c3-5 6-5 9 0s6 5 11 0"/><path d="M2 17c3-5 6-5 9 0s6 5 11 0" opacity=".55"/></svg>
      </div>
      <span class="brand-name">mlx-drift</span>
      <span class="ver">v0.3.1</span>
      <select class="model-pick" id="model" title="Active Model">
        <option value="qwen397b" selected>Qwen3.5-397B-A17B (224 GB)</option>
        <option value="80b">Qwen3-Next-80B (45 GB)</option>
        <option value="35b">Qwen3.5-35B-A3B (20 GB)</option>
      </select>
    </div>
    <div class="hdr-right">
      <span id="verdict"></span>
      <div class="status-pill"><span class="dot" id="sdot"></span><span id="status">Ready</span></div>
      <button class="hbtn" onclick="clearKV()" title="Clear conversation & KV cache">New Chat</button>
      <button class="hbtn" id="gearBtn" onclick="toggleDrawer()">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6"/></svg>
        Controls
      </button>
    </div>
  </header>

  <div class="tele-wrap">
    <div class="tele">
      <div class="tcard hero">
        <div class="tk"><span>Decode Speed</span><span class="tag cyan" id="specPill">Spec 0.8B</span></div>
        <div class="tv-row">
          <div><span class="tv acc" id="tps">—</span><span class="tu">tok/s</span></div>
          <svg class="spark-box" id="sparkSvg" viewBox="0 0 120 30" preserveAspectRatio="none">
            <defs><linearGradient id="sg" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#38bdf8" stop-opacity=".35"/><stop offset="100%" stop-color="#38bdf8" stop-opacity="0"/></linearGradient></defs>
            <path id="sparkArea" d="" fill="url(#sg)"/>
            <path id="sparkLine" d="" fill="none" stroke="#38bdf8" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
          </svg>
        </div>
        <div class="tsub" id="toks">0 tokens · idle</div>
      </div>

      <div class="tcard">
        <div class="tk"><span>Unified Memory</span><span class="tag" id="freePill">OS — GB free</span></div>
        <div class="tv-row">
          <div><span class="tv" id="ram">—</span><span class="tu" id="ramTot">/ 128 GB</span></div>
        </div>
        <div class="mem-bar"><div class="mem-used" id="memUsed" style="width:0%"></div><div class="mem-free" id="memFree" style="width:70%"></div></div>
        <div class="tsub" id="ramSub">224 GB model · dynamic RAM guard</div>
      </div>

      <div class="tcard">
        <div class="tk"><span>NVMe Paging</span><span class="tag cyan" id="covPill">Auto RAM</span></div>
        <div class="tv-row">
          <div><span class="tv" id="ssdms">—</span><span class="tu">ms/tok</span></div>
        </div>
        <div class="tsub" id="mb">SSD wait · 0 MB/tok</div>
      </div>

      <div class="tcard">
        <div class="tk"><span>Context &amp; TTFT</span><span class="tag" id="phitPill" style="display:none">KV Hit</span></div>
        <div class="tv-row">
          <div><span class="tv" id="ttft">—</span><span class="tu">s</span></div>
        </div>
        <div class="tsub" id="ctxSub">0 KV tok · 0 turns</div>
      </div>
    </div>
    <div class="prog-track"><div class="prog-fill" id="barfill"></div></div>
  </div>

  <main id="scroller">
    <div class="chat-col" id="chat">
      <div class="welcome" id="welcome">
        <div class="w-badge">Apple Silicon · Direct NVMe Streaming · OpenAI /v1 Ready</div>
        <h2>Frontier MoE, running locally.</h2>
        <p>Stream 224 GB <strong>Qwen3.5-397B-A17B</strong> directly off your MacBook's SSD at full 4-bit precision with live speculative decoding, BF16 Gated DeltaNet states, and dynamic RAM protection.</p>
        <div class="chips">
          <div class="chip" onclick="quickAsk('Write a clean, well-typed Python function merge_intervals(intervals) with O(n log n) complexity and 3 concise assert tests.')">
            <div class="chip-t"><span>Python Coding</span><span class="tag cyan">40+ tok/s</span></div>
            <div class="chip-s">Implement merge_intervals with unit assertions</div>
          </div>
          <div class="chip" onclick="quickAsk('Explain in 4 crisp sentences how NVMe-paged Mixture-of-Experts lets a 224 GB frontier model run smoothly on a 128 GB MacBook.')">
            <div class="chip-t"><span>Systems Explanation</span><span class="tag">Concise</span></div>
            <div class="chip-s">How NVMe expert paging works on Apple Silicon</div>
          </div>
          <div class="chip" onclick="start('gsm', false)">
            <div class="chip-t"><span>GSM8K Math Benchmark</span><span class="tag">Auto-Graded</span></div>
            <div class="chip-s">Step-by-step math reasoning with live pass/fail badge</div>
          </div>
          <div class="chip" onclick="start('needle4k', false)">
            <div class="chip-t"><span>4,096-Token Needle Test</span><span class="tag cyan">247 tok/s Prefill</span></div>
            <div class="chip-s">Retrieve 3 buried vault codes + sum across 4k context</div>
          </div>
        </div>
      </div>
    </div>
  </main>

  <div class="comp-wrap">
    <div class="comp">
      <textarea id="prompt" rows="1" placeholder="Message Qwen3.5-397B locally... (Enter to send, Shift+Enter for newline)"></textarea>
      <div class="comp-bar">
        <div class="quick-dials">
          <span class="qchip">Draft <select id="draft" onchange="syncPills()"><option value="0.8b" selected>0.8B</option><option value="2b">2B</option><option value="">Off</option></select></span>
          <span class="qchip">Adaptive-K <select id="tau"><option value="1.0" selected>1.00 (Exact)</option><option value="0.80">0.80 (Fast)</option><option value="0.72">0.72 (Turbo)</option></select></span>
          <span class="qchip">Temp <select id="temp"><option value="0.0" selected>0.0</option><option value="0.6">0.6</option><option value="0.8">0.8</option></select></span>
          <span class="qchip">Dual-Tier <select id="warm"><option value="auto" selected>Auto</option><option value="0.0">Off (4b)</option><option value="0.50">50% 2b</option><option value="0.65">65% 2b</option></select></span>
        </div>
        <div class="comp-actions">
          <button class="send-btn" id="sendBtn" onclick="sendOrStop()">
            <span id="sendTxt">Send</span>
            <svg id="sendIco" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14M13 5l7 7-7 7"/></svg>
          </button>
        </div>
      </div>
    </div>
  </div>
</div>

<!-- Slide-over Engine Controls -->
<div class="backdrop" id="backdrop" onclick="toggleDrawer(false)"></div>
<aside class="drawer" id="drawer">
  <div class="dr-hdr">
    <h3>Engine Controls</h3>
    <button class="hbtn" onclick="toggleDrawer(false)">Close</button>
  </div>
  <div class="dr-body">
    <div>
      <div class="sec-title">Paging &amp; Memory Guard</div>
      <div class="fgrid">
        <label class="fld">SSD Sync<select id="sync"><option value="3" selected>Every 3rd (fastest)</option><option value="2">Every 2nd</option><option value="1">Every step (strict)</option></select></label>
        <label class="fld">Keep RAM<select id="keep"><option value="1.0" selected>Auto (max safe)</option><option value="0.50">50% cap</option><option value="0.35">35% cap</option><option value="0.25">25% cap</option><option value="0.20">20% cap</option><option value="0.12">12% (64G sim)</option></select></label>
        <label class="fld">OS Headroom<select id="hr"><option value="32" selected>32 GB</option><option value="22">22 GB (max speed)</option><option value="48">48 GB (light)</option></select></label>
        <label class="fld">Spec Margin<input id="margin" type="number" step="0.5" value="2.5"></label>
        <label class="fld">Regret Bar<input id="bar" type="number" step="0.005" value="0.06"></label>
        <label class="fld">Prompt Bar<input id="pbar" type="number" step="0.05" value="0.15"></label>
        <label class="fld">Prefill Chunk<select id="chunk"><option value="128" selected>128</option><option value="256">256</option><option value="512">512</option></select></label>
        <label class="fld">Max Tokens<input id="ntok" type="number" value="384"></label>
        <label class="fld">Stand-In<select id="si"><option value="1" selected>On (accurate)</option><option value="0">Off</option></select></label>
        <label class="fld">Thinking<select id="think"><option value="0" selected>Off (direct)</option><option value="1">On</option></select></label>
        <label class="fld">Spine Quant<select id="qne"><option value="" selected>Auto</option><option value="4">4-bit</option><option value="8">8-bit</option></select></label>
        <label class="fld">MLA KV<select id="kv"><option value="">Native KV</option><option value="4">4-bit Sparse</option><option value="3">3-bit Sparse</option></select></label>
      </div>
    </div>

    <div>
      <div class="sec-title">Benchmarks &amp; Maintenance</div>
      <div class="btn-row">
        <button class="dbtn" onclick="toggleDrawer(false);start('gsm',false)">GSM8K Math</button>
        <button class="dbtn" onclick="toggleDrawer(false);start('needle4k',false)">4k Needle</button>
        <button class="dbtn" onclick="toggleDrawer(false);start('needle16k',false)">16k Needle</button>
        <button class="dbtn ok" onclick="calibrateModel()">Calibrate (20s)</button>
        <button class="dbtn bad" onclick="unloadModel()">Unload &amp; Free RAM</button>
      </div>
    </div>

    <div>
      <div class="sec-title">Rank-4 SVD NVMe Snapshots (32× DeltaNet)</div>
      <div class="fgrid" style="margin-bottom:8px">
        <label class="fld">Snapshot Name<input id="snapName" value="session-1"></label>
        <label class="fld">Saved Snapshots<select id="snapList"></select></label>
      </div>
      <div class="btn-row">
        <button class="dbtn" onclick="saveSnap()">Save Snapshot</button>
        <button class="dbtn ok" onclick="loadSnap()">Load Snapshot</button>
      </div>
      <div class="tsub" id="snapMsg" style="margin-top:8px;white-space:normal">Save prefilled context to NVMe and reload in ~5.5 ms.</div>
    </div>

    <div>
      <div class="sec-title">OpenAI-Compatible Endpoint</div>
      <div class="api-box">base_url = "http://127.0.0.1:8765/v1"<br>model = "mlx-community/Qwen3.5-397B-A17B-4bit"</div>
    </div>
  </div>
</aside>

<script>
let es=null, hist=[], t0=0, gsmIdx=0, hasTurns=false, curBody=null, curMeta=null, curRaw="";
const $=id=>document.getElementById(id);

function toggleDrawer(force){
  const open = force!==undefined ? force : !$("drawer").classList.contains("open");
  $("drawer").classList.toggle("open", open);
  $("backdrop").classList.toggle("open", open);
  $("gearBtn").classList.toggle("active", open);
}
function syncPills(){
  const d=$("draft").value;
  $("specPill").textContent = d ? `Spec ${d.toUpperCase()}` : "Single Model";
}
function setStatus(txt, state="ok"){
  $("status").textContent = txt;
  const d=$("sdot");
  d.className = "dot" + (state==="busy" ? " busy" : state==="warn" ? " warn" : "");
}
function drawSpark(){
  if(hist.length<2){ $("sparkLine").setAttribute("d",""); $("sparkArea").setAttribute("d",""); return; }
  const pts = hist.slice(-60);
  const mx = Math.max(15, ...pts)*1.12;
  const W=120, H=30;
  let d="";
  pts.forEach((v,i)=>{
    const x = (i/(pts.length-1))*W;
    const y = H - (v/mx)*(H-5) - 2.5;
    d += (i ? " L" : "M") + x.toFixed(1) + "," + y.toFixed(1);
  });
  $("sparkLine").setAttribute("d", d);
  $("sparkArea").setAttribute("d", d + ` L${W},${H} L0,${H} Z`);
}
function esc(s){ return s.replace(/[&<>]/g, c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c])); }
function renderMD(src, streaming){
  const parts = src.split(/(```[\s\S]*?```)/g);
  let html = "";
  parts.forEach((p, idx)=>{
    if(p.startsWith("```")){
      const m = p.match(/^```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```$/);
      const lang = (m && m[1]) ? m[1] : "code";
      const code = m ? m[2] : p.slice(3);
      const cid = "c_" + idx + "_" + Math.random().toString(36).slice(2,6);
      html += `<div class="code-wrap"><div class="code-top"><span>${esc(lang)}</span><button class="copy-btn" onclick="copyCode(this)">Copy</button></div><pre><code>${esc(code.replace(/\n$/,''))}</code></pre></div>`;
    } else if(p.includes("```") && streaming){
      const i = p.indexOf("```");
      const before = p.slice(0, i);
      const rest = p.slice(i+3);
      const nl = rest.indexOf("\n");
      const lang = nl>=0 ? rest.slice(0,nl).trim()||"code" : "code";
      const code = nl>=0 ? rest.slice(nl+1) : "";
      if(before) html += renderInlineBlock(before);
      html += `<div class="code-wrap"><div class="code-top"><span>${esc(lang)}</span></div><pre><code>${esc(code)}<span class="caret"></span></code></pre></div>`;
    } else if(p){
      html += renderInlineBlock(p);
    }
  });
  if(streaming && (src.split("```").length % 2 === 1) && !html.includes('class="caret"')){
    if(html.endsWith("</p>")) html = html.slice(0,-4) + '<span class="caret"></span></p>';
    else html += '<span class="caret"></span>';
  }
  return html;
}
function renderInlineBlock(txt){
  let s = esc(txt);
  s = s.replace(/^### (.+)$/gm, "<h3>$1</h3>").replace(/^## (.+)$/gm, "<h2>$1</h2>").replace(/^# (.+)$/gm, "<h1>$1</h1>");
  s = s.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/`([^`\n]+)`/g, '<code class="inl">$1</code>');
  const lines = s.split("\n");
  let out="", inUl=false;
  for(const ln of lines){
    const bm = ln.match(/^\s*[-*]\s+(.+)$/);
    if(bm){
      if(!inUl){ out+="<ul>"; inUl=true; }
      out += `<li>${bm[1]}</li>`;
    } else {
      if(inUl){ out+="</ul>"; inUl=false; }
      if(ln.startsWith("<h")) out += ln;
      else if(ln.trim()==="") out += "<p></p>";
      else out += `<p>${ln}</p>`;
    }
  }
  if(inUl) out+="</ul>";
  return out;
}
function copyCode(btn){
  const txt = btn.closest(".code-wrap").querySelector("code").textContent;
  navigator.clipboard.writeText(txt);
  btn.textContent="Copied!"; setTimeout(()=>btn.textContent="Copy", 1200);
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
  const mName = $("model").options[$("model").selectedIndex].text.split(" (")[0];
  const el=document.createElement("div"); el.className="msg asst";
  el.innerHTML=`<div class="asst-hdr"><span class="asst-dot">D</span><span>${esc(mName)}</span><span class="asst-meta"></span></div><div class="asst-body"><span class="caret"></span></div>`;
  $("chat").appendChild(el); scrollBottom();
  curBody = el.querySelector(".asst-body");
  curMeta = el.querySelector(".asst-meta");
  curRaw = "";
}
function addSysNote(txt){
  hideWelcome();
  const el=document.createElement("div"); el.className="sys-note"; el.textContent=txt;
  $("chat").appendChild(el); scrollBottom();
}
function scrollBottom(){ const s=$("scroller"); s.scrollTop = s.scrollHeight; }

function updateMemUI(activeGb, availGb, totalGb){
  const tot = totalGb || 128;
  $("ramTot").textContent = `/ ${Math.round(tot)} GB`;
  if(activeGb!=null && activeGb>0) $("ram").textContent = activeGb.toFixed(1) + " GB";
  if(availGb!=null){
    $("freePill").textContent = `OS ${availGb.toFixed(1)} GB free`;
    const uPct = Math.min(100, Math.max(0, 100*(activeGb||0)/tot));
    const fPct = Math.min(100-uPct, Math.max(0, 100*availGb/tot));
    $("memUsed").style.width = uPct.toFixed(1)+"%";
    $("memFree").style.width = fPct.toFixed(1)+"%";
  }
}

async function refreshSnaps(){
  try{
    const r = await (await fetch("/snapshots")).json();
    const sel=$("snapList"); sel.innerHTML="";
    (r.snapshots||[]).forEach(s=>{ const o=document.createElement("option"); o.value=s.name; o.textContent=`${s.name} (${s.tokens} tok · ${s.gb} GB)`; sel.appendChild(o); });
    hasTurns = (r.turns||0) > 0 || (r.kv_tokens||0) > 0;
    $("ctxSub").textContent = `${(r.kv_tokens||0).toLocaleString()} KV tok · ${r.turns||0} turns`;
    updateMemUI(r.active_gb, r.os_avail_gb, r.os_total_gb);
    if(r.eff_cov){
      const dual = (r.warm_slots||0) > 0 ? " Dual 4b+2b" : " in RAM";
      $("covPill").textContent = `${(r.eff_cov*100).toFixed(1)}%${dual}`;
    } else if(r.eff_keep){
      $("covPill").textContent = `${(r.eff_keep*100).toFixed(1)}% in RAM`;
    }
  }catch(_){}
}
async function clearKV(){
  if(es) stopRun();
  await fetch("/clear",{method:"POST"});
  hasTurns=false; hist=[]; drawSpark();
  $("verdict").innerHTML=""; $("phitPill").style.display="none";
  $("tps").textContent="—"; $("ttft").textContent="—"; $("ssdms").textContent="—";
  $("toks").textContent="0 tokens · idle"; $("mb").textContent="SSD wait · 0 MB/tok";
  $("barfill").style.width="0%";
  const w=$("welcome");
  $("chat").innerHTML="";
  if(w){ w.style.display=""; $("chat").appendChild(w); }
  setStatus("Ready","ok");
  refreshSnaps();
}
async function unloadModel(){
  setStatus("Unloading...","warn");
  await fetch("/unload",{method:"POST"});
  $("ram").textContent="—"; $("covPill").textContent="Unloaded";
  $("snapMsg").textContent="Model unloaded and GPU RAM returned to macOS.";
  setStatus("Idle","ok");
  refreshSnaps();
}
async function calibrateModel(){
  setStatus("Calibrating (~20s)...","busy");
  $("snapMsg").textContent="Auto-calibrating router profile (useful.npy + profile.json)...";
  const q=new URLSearchParams({model:$("model").value, draft:$("draft").value, sync:$("sync").value, keep:$("keep").value, hr:$("hr").value, qne:$("qne").value, bar:$("bar").value, pbar:$("pbar").value, chunk:$("chunk").value, si:$("si").value});
  const r=await (await fetch("/calibrate?"+q.toString(),{method:"POST"})).json();
  $("snapMsg").textContent=r.ok ? `Calibrated! KL=${r.pure_gpu_kl} (${(100*r.pure_gpu_agree).toFixed(1)}% agree) -> sync=${r.sync_every}` : ("Error: "+r.error);
  if(r.ok && r.sync_every) $("sync").value=String(r.sync_every);
  setStatus("Ready","ok"); refreshSnaps();
}
async function saveSnap(){
  const name=$("snapName").value.trim()||"session-1";
  $("snapMsg").textContent="Compressing Rank-4 SVD DeltaNet + KV snapshot...";
  const r=await (await fetch("/snapshot/save?name="+encodeURIComponent(name),{method:"POST"})).json();
  $("snapMsg").textContent=r.ok ? `Saved '${name}': ${r.tokens} tok (${(r.bytes/1e6).toFixed(1)} MB) in ${r.seconds.toFixed(2)}s` : ("Error: "+r.error);
  refreshSnaps();
}
async function loadSnap(){
  const name=$("snapList").value; if(!name) return;
  $("snapMsg").textContent="Reloading snapshot from NVMe...";
  const q=new URLSearchParams({name, model:$("model").value, draft:$("draft").value, sync:$("sync").value, keep:$("keep").value, hr:$("hr").value, qne:$("qne").value, bar:$("bar").value, pbar:$("pbar").value, chunk:$("chunk").value, si:$("si").value, think:$("think").value, kv:$("kv").value, tau:$("tau").value, margin:$("margin").value, warm:$("warm").value});
  const r=await (await fetch("/snapshot/load?"+q.toString(),{method:"POST"})).json();
  $("snapMsg").textContent=r.ok ? `Loaded '${name}' (${r.tokens} tok) in ${(r.seconds*1000).toFixed(1)} ms!` : ("Error: "+r.error);
  if(r.ok){
    hasTurns=true; toggleDrawer(false);
    addSysNote(`Loaded NVMe snapshot '${name}' (${r.tokens.toLocaleString()} tokens restored in ${(r.seconds*1000).toFixed(1)} ms). Ask any follow-up question below.`);
  }
  refreshSnaps();
}
function quickAsk(txt){ $("prompt").value = txt; start("custom", hasTurns); }
function sendOrStop(){ if(es) stopRun(); else start("custom", hasTurns); }
function stopRun(){
  fetch("/stop",{method:"POST"});
  if(es){ es.close(); es=null; }
  if(curBody) curBody.innerHTML = renderMD(curRaw, false);
  finishUI("Stopped");
}
function finishUI(msg){
  setStatus(msg, "ok");
  $("sendBtn").classList.remove("stop");
  $("sendTxt").textContent="Send";
  refreshSnaps();
}
function start(mode, cont){
  const pTxt = $("prompt").value.trim();
  if(mode==="custom" && !pTxt) return;
  if(es) es.close();
  hist=[]; drawSpark(); $("verdict").innerHTML="";
  if(mode==="custom"){
    addUserMsg(pTxt);
    $("prompt").value=""; autoGrow();
  }
  addAsstMsg();
  $("barfill").style.width="0%";
  $("sendBtn").classList.add("stop"); $("sendTxt").textContent="Stop";
  setStatus("Loading model...","busy");
  t0=performance.now();
  const q=new URLSearchParams({
    mode, cont: (mode==="custom" && cont) ? "1" : "0",
    model:$("model").value, draft:$("draft").value, sync:$("sync").value, keep:$("keep").value,
    hr:$("hr").value, qne:$("qne").value, bar:$("bar").value, pbar:$("pbar").value,
    chunk:$("chunk").value, si:$("si").value, think:$("think").value, kv:$("kv").value,
    tau:$("tau").value, margin:$("margin").value, warm:$("warm").value, temp:$("temp").value,
    n:$("ntok").value, gsm_idx: mode==="gsm" ? (gsmIdx++) : 0, prompt: mode==="custom" ? pTxt : ""
  });
  es = new EventSource("/stream?"+q.toString());
  es.onmessage = e => {
    const d = JSON.parse(e.data);
    if(d.type==="info"){
      setStatus(d.msg, "busy");
      if(d.active_gb!=null) updateMemUI(d.active_gb, d.os_avail_gb, d.os_total_gb);
      if(d.eff_cov) $("covPill").textContent = `${(d.eff_cov*100).toFixed(1)}%${d.warm_slots>0?" Dual 4b+2b":" in RAM"}`;
      if(d.ctx) $("ctxSub").textContent = `${d.ctx.toLocaleString()} prompt tok · ${d.kv_mode||"Hybrid KV"}`;
      if(d.prompt_preview){
        const prev = document.createElement("div"); prev.className="sys-note"; prev.textContent=d.prompt_preview;
        $("chat").insertBefore(prev, curBody.parentElement);
      }
    }
    else if(d.type==="prefill"){
      const pct = Math.round(100*d.done/Math.max(d.total,1));
      const newDone = Math.max(d.done-(d.prefix_hit||0), 0);
      const pTps = (newDone/Math.max(d.elapsed,.01)).toFixed(0);
      $("barfill").style.width = pct+"%";
      setStatus(`Prefilling ${pct}% (${pTps} tok/s)`, "busy");
      $("ctxSub").textContent = `${d.done.toLocaleString()} / ${d.total.toLocaleString()} tok · ${pTps} tok/s`;
      if(d.prefix_hit>0){
        $("phitPill").style.display="inline-block";
        $("phitPill").textContent=`${(100*d.prefix_hit/Math.max(d.total,1)).toFixed(0)}% KV Hit`;
      } else { $("phitPill").style.display="none"; }
    }
    else if(d.type==="token"){
      $("barfill").style.width="100%";
      setStatus("Streaming","busy");
      curRaw += d.text;
      curBody.innerHTML = renderMD(curRaw, true);
      scrollBottom();
      if(d.tokens_per_second>0){
        $("tps").textContent = d.tokens_per_second.toFixed(1);
        hist.push(d.tokens_per_second); drawSpark();
      }
      $("toks").textContent = `${d.tokens} tokens · ${((performance.now()-t0)/1000).toFixed(1)}s`;
      $("ttft").textContent = d.first_token_seconds.toFixed(2);
      if(d.tokens>1){
        $("ssdms").textContent = d.read_ms_per_token.toFixed(1);
        $("mb").textContent = `${d.MB_per_token.toFixed(0)} MB/tok · KV ${d.kv_gb.toFixed(2)} GB`;
      }
      if(d.active_gb!=null) updateMemUI(d.active_gb, d.os_avail_gb, d.os_total_gb);
    }
    else if(d.type==="done"){
      curBody.innerHTML = renderMD(curRaw, false);
      const st = d.stats||{};
      const parts = [];
      if(st.tokens_per_second) parts.push(`${st.tokens_per_second.toFixed(1)} tok/s`);
      if(st.spec_accept!=null) parts.push(`${(100*st.spec_accept).toFixed(0)}% spec`);
      if(st.first_token_seconds!=null) parts.push(`${st.first_token_seconds.toFixed(2)}s TTFT`);
      curMeta.textContent = parts.join(" · ");
      if(st.spec_accept!=null) $("toks").textContent = `${st.tokens} tokens · ${(100*st.spec_accept).toFixed(0)}% spec accept`;
      if(d.verdict) $("verdict").innerHTML = `<span class="tag ${d.pass?'':'bad'}">${esc(d.verdict)}</span>`;
      hasTurns = true;
      es.close(); es=null; finishUI("Ready");
    }
    else if(d.type==="error"){
      curRaw += "\n\n**Error:** " + d.msg;
      curBody.innerHTML = renderMD(curRaw, false);
      es.close(); es=null; finishUI("Error");
    }
  };
  es.onerror = () => { if(es){es.close();es=null;} if(curBody) curBody.innerHTML=renderMD(curRaw,false); finishUI("Disconnected"); };
}

function autoGrow(){
  const el=$("prompt"); el.style.height="auto"; el.style.height=Math.min(170, Math.max(26, el.scrollHeight))+"px";
}
$("prompt").addEventListener("input", autoGrow);
$("prompt").addEventListener("keydown", e=>{
  if(e.key==="Enter" && !e.shiftKey){ e.preventDefault(); if(!es) start("custom", hasTurns); }
});
syncPills();
refreshSnaps();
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
                    kv_mode = "3:1 DeltaNet BF16 + KV" if cfg["model"] in ("qwen397b", "35b", "80b") else "Native KV"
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


def run_server(host="127.0.0.1", port=8765, model=None, draft=None, headroom=None, sync=None, expert_tau=None, draft_margin=None, warm_ratio=None):
    global HTML
    if model:
        DEFAULTS["model"] = model
        if model not in MODELS:
            MODELS["custom"] = model
            HTML = HTML.replace('<option value="qwen397b" selected>', f'<option value="custom" selected>{model.split("/")[-1]}</option><option value="qwen397b">')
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
