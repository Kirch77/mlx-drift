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
<html><head><meta charset="utf-8"><title>1T MLX-Drift Live Monitor</title>
<style>
  :root{--bg:#0b0f14;--card:#131a22;--b:#233040;--tx:#e6edf3;--mut:#8b9bb0;--acc:#4cc2ff;--ok:#3fb950;--warn:#d29922;--bad:#f85149}
  *{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--tx);font:14px/1.5 -apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;padding:20px;max-width:1200px;margin:auto}
  h1{margin:0 0 12px;font-size:20px;display:flex;align-items:center;gap:10px;flex-wrap:wrap}
  .pill{font-size:11px;padding:2px 8px;border-radius:99px;background:#1c2734;color:var(--acc);border:1px solid var(--b)}
  .pill.hit{background:#122d1b;color:var(--ok);border-color:#245733}
  .grid{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin:14px 0}
  .card{background:var(--card);border:1px solid var(--b);border-radius:10px;padding:12px}
  .k{font-size:11px;color:var(--mut);text-transform:uppercase;letter-spacing:.4px}
  .v{font-size:21px;font-weight:700;margin-top:2px;font-variant-numeric:tabular-nums}
  .sub{font-size:11px;color:var(--mut);margin-top:2px}
  .row{display:flex;flex-wrap:wrap;gap:10px;align-items:end;background:var(--card);border:1px solid var(--b);border-radius:10px;padding:12px}
  label{display:flex;flex-direction:column;gap:4px;font-size:11px;color:var(--mut)}
  select,input,textarea{background:#0b1017;color:var(--tx);border:1px solid var(--b);border-radius:6px;padding:6px 8px;font:13px inherit}
  textarea{width:100%;min-height:66px;resize:vertical;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
  button{background:var(--acc);color:#04121d;border:0;border-radius:6px;padding:7px 13px;font-weight:700;cursor:pointer}
  button.sec{background:#1c2734;color:var(--tx);border:1px solid var(--b)}
  button.ok{background:#122d1b;color:var(--ok);border:1px solid #245733}
  button.stop{background:var(--bad);color:#fff}
  button:disabled{opacity:.45;cursor:not-allowed}
  .barwrap{height:8px;background:#0b1017;border-radius:99px;overflow:hidden;border:1px solid var(--b);margin:10px 0 4px}
  .barfill{height:100%;width:0%;background:linear-gradient(90deg,var(--acc),var(--ok));transition:width .15s}
  #out{background:#090d12;border:1px solid var(--b);border-radius:10px;padding:16px;min-height:240px;max-height:460px;overflow:auto;white-space:pre-wrap;font:14px/1.6 ui-monospace,SFMono-Regular,Menlo,monospace}
  .badge{display:inline-block;padding:3px 9px;border-radius:6px;font-weight:700;font-size:12px;margin-left:6px}
  .pass{background:#122d1b;color:var(--ok);border:1px solid #245733}
  .fail{background:#321416;color:var(--bad);border:1px solid #6b2429}
  canvas{width:100%;height:70px;display:block;margin-top:8px}
</style></head><body>
<h1>MLX-Drift Live Monitor <span class="pill" id="status">Idle</span><span class="pill" id="sess">Session: 0 turns · 0 KV tok</span><span class="pill hit" id="apiPill">OpenAI API: /v1/chat/completions</span><span id="verdict"></span></h1>
<div class="row">
  <label>Model<select id="model"><option value="qwen397b" selected>Qwen3.5-397B-A17B (224 GB 4-bit)</option><option value="80b">Qwen3-Next-80B (45 GB)</option><option value="35b">Qwen3.5-35B-A3B (20 GB)</option></select></label>
  <label>Draft (Spec)<select id="draft"><option value="0.8b" selected>Qwen3.5-0.8B (30+ tok/s)</option><option value="2b">Qwen3.5-2B (high accept)</option><option value="">Off (single model)</option></select></label>
  <label>SSD Sync<select id="sync"><option value="3" selected>Every 3rd (fastest)</option><option value="2">Every 2nd (balanced)</option><option value="1">Every step (strict)</option></select></label>
  <label>Keep RAM<select id="keep"><option value="1.0" selected>Auto (max safe)</option><option value="0.50">50% cap</option><option value="0.35">35% cap</option><option value="0.25">25% cap</option><option value="0.20">20% cap</option></select></label>
  <label>Headroom<select id="hr"><option value="32" selected>32 GB (apps + KV)</option><option value="22">22 GB (max speed)</option><option value="48">48 GB (lightweight)</option></select></label>
  <label>Spine<select id="qne"><option value="" selected>Native</option><option value="4">4-bit</option><option value="8">8-bit</option></select></label>
  <label>Bar<input id="bar" type="number" step="0.005" value="0.06" style="width:72px"></label>
  <label>Prompt Bar<input id="pbar" type="number" step="0.05" value="0.15" style="width:72px"></label>
  <label>Chunk<select id="chunk"><option value="128" selected>128</option><option value="256">256</option><option value="512">512</option></select></label>
  <label>Stand-in<select id="si"><option value="1" selected>On (accurate)</option><option value="0">Off (drop_miss)</option></select></label>
  <label>Thinking<select id="think"><option value="0" selected>Off (direct)</option><option value="1">On (reasoning)</option></select></label>
  <label>MLA KV<select id="kv"><option value="">Native KV</option><option value="4">4-bit Sparse</option><option value="3">3-bit Sparse</option><option value="2">2-bit Sparse</option></select></label>
  <label>Max Tok<input id="ntok" type="number" value="256" style="width:72px"></label>
</div>
<div class="row" style="margin-top:10px">
  <div style="flex:1 1 100%"><textarea id="prompt" placeholder="Type any prompt or follow-up question...">Explain in 4 concise sentences how an NVMe SSD caches and serves weights for a 1-trillion-parameter MoE model on a 128 GB Mac.</textarea></div>
  <button id="runBtn" onclick="start('custom', false)">New Prompt</button>
  <button class="ok" id="contBtn" onclick="start('custom', true)">Follow-Up (Reuse KV)</button>
  <button class="sec" onclick="start('gsm', false)">Test: GSM8K</button>
  <button class="sec" onclick="start('needle4k', false)">Test: 4k Needle</button>
  <button class="sec" onclick="start('needle16k', false)">Test: 16k Needle</button>
  <button class="sec" onclick="clearKV()">Clear KV</button>
  <button class="sec" onclick="calibrateModel()">Calibrate (20s)</button>
  <button class="sec" onclick="unloadModel()">Unload Model</button>
  <button class="stop" id="stopBtn" onclick="stopRun()" disabled>Stop</button>
</div>
<div class="row" style="margin-top:10px">
  <label>NVMe Snapshot Name<input id="snapName" value="session-1" style="width:150px"></label>
  <button class="sec" onclick="saveSnap()">Save KV Snapshot</button>
  <label>Saved Snapshots<select id="snapList" style="min-width:240px"></select></label>
  <button class="ok" onclick="loadSnap()">Load KV Snapshot</button>
  <span class="sub" id="snapMsg" style="margin-left:6px">Save any prefilled doc to NVMe and resume in milliseconds.</span>
</div>
<div class="grid">
  <div class="card"><div class="k">Decode Speed</div><div class="v" id="tps">—</div><div class="sub" id="toks">0 tokens</div></div>
  <div class="card"><div class="k">First Token</div><div class="v" id="ttft">—</div><div class="sub" id="preinfo">prefill —</div></div>
  <div class="card"><div class="k">Prefix KV Hit</div><div class="v" id="phit">—</div><div class="sub" id="psub">reused / total</div></div>
  <div class="card"><div class="k">SSD Read / Tok</div><div class="v" id="mb">—</div><div class="sub" id="ssdms">wait —</div></div>
  <div class="card"><div class="k">KV Cache</div><div class="v" id="kvgb">—</div><div class="sub" id="kvsub">Mixed MLA pages</div></div>
  <div class="card"><div class="k">Memory / Elapsed</div><div class="v" id="ram">—</div><div class="sub" id="elap">0.0s</div></div>
</div>
<div class="card" style="margin-bottom:12px">
  <div class="k" style="display:flex;justify-content:space-between"><span>Prefill Progress & Live tok/s Sparkline</span><span id="pretxt">0 / 0</span></div>
  <div class="barwrap"><div class="barfill" id="barfill"></div></div>
  <canvas id="spark" width="1100" height="70"></canvas>
</div>
<div id="out"></div>
<script>
let es=null, hist=[], t0=0, timer=null, gsmIdx=0;
const $=id=>document.getElementById(id);
function drawSpark(){
  const c=$("spark"), g=c.getContext("2d"); g.clearRect(0,0,c.width,c.height);
  if(hist.length<2) return;
  const mx=Math.max(12, ...hist)*1.1;
  g.strokeStyle="#4cc2ff"; g.lineWidth=2; g.beginPath();
  hist.forEach((v,i)=>{ const x=i/(hist.length-1)*c.width, y=c.height-(v/mx)*(c.height-10)-5; i?g.lineTo(x,y):g.moveTo(x,y); });
  g.stroke();
}
async function refreshSnaps(){
  const r=await (await fetch("/snapshots")).json();
  const sel=$("snapList"); sel.innerHTML="";
  (r.snapshots||[]).forEach(s=>{ const o=document.createElement("option"); o.value=s.name; o.textContent=`${s.name} (${s.tokens} tok · ${s.gb} GB · ${s.model})`; sel.appendChild(o); });
  $("sess").textContent=`Session: ${r.turns} turns · ${r.kv_tokens} KV tok · OS avail ${r.os_avail_gb} GB` + (r.eff_keep ? ` · keep ${(r.eff_keep*100).toFixed(1)}%` : "");
}
async function clearKV(){
  await fetch("/clear",{method:"POST"});
  $("out").textContent=""; $("verdict").innerHTML=""; $("phit").textContent="—"; $("snapMsg").textContent="KV cache & conversation cleared.";
  refreshSnaps();
}
async function unloadModel(){
  $("status").textContent="Unloading...";
  await fetch("/unload",{method:"POST"});
  $("ram").textContent="—"; $("kvgb").textContent="—"; $("phit").textContent="—";
  $("snapMsg").textContent="Model unloaded and RAM returned to macOS.";
  $("status").textContent="Idle";
  refreshSnaps();
}
async function calibrateModel(){
  $("status").textContent="Calibrating (~20s)..."; $("snapMsg").textContent="Running 2-prompt auto-calibration (useful.npy + profile.json)...";
  const q=new URLSearchParams({model:$("model").value, draft:$("draft").value, sync:$("sync").value, keep:$("keep").value, hr:$("hr").value, qne:$("qne").value, bar:$("bar").value, pbar:$("pbar").value, chunk:$("chunk").value, si:$("si").value});
  const r=await (await fetch("/calibrate?"+q.toString(),{method:"POST"})).json();
  $("snapMsg").textContent=r.ok ? `Calibrated! KL=${r.pure_gpu_kl} (${(100*r.pure_gpu_agree).toFixed(1)}% agree) -> sync_every=${r.sync_every}, keep=${(100*r.effective_keep).toFixed(1)}% saved.` : ("Error: "+r.error);
  if(r.ok && r.sync_every) $("sync").value=String(r.sync_every);
  $("status").textContent="Idle"; refreshSnaps();
}
async function saveSnap(){
  const name=$("snapName").value.trim()||"session-1";
  $("snapMsg").textContent="Saving KV snapshot to NVMe...";
  const r=await (await fetch("/snapshot/save?name="+encodeURIComponent(name),{method:"POST"})).json();
  $("snapMsg").textContent=r.ok ? `Saved '${name}': ${r.tokens} tok (${(r.bytes/1e9).toFixed(3)} GB) in ${r.seconds.toFixed(2)}s` : ("Error: "+r.error);
  refreshSnaps();
}
async function loadSnap(){
  const name=$("snapList").value; if(!name) return;
  $("snapMsg").textContent="Loading KV snapshot from NVMe...";
  const q=new URLSearchParams({name, model:$("model").value, draft:$("draft").value, sync:$("sync").value, keep:$("keep").value, hr:$("hr").value, qne:$("qne").value, bar:$("bar").value, pbar:$("pbar").value, chunk:$("chunk").value, si:$("si").value, think:$("think").value, kv:$("kv").value});
  const r=await (await fetch("/snapshot/load?"+q.toString(),{method:"POST"})).json();
  $("snapMsg").textContent=r.ok ? `Loaded '${name}': ${r.tokens} tok (${(r.bytes/1e9).toFixed(3)} GB) in ${(r.seconds*1000).toFixed(0)} ms — ready for Follow-Up!` : ("Error: "+r.error);
  if(r.ok){ $("out").textContent=`[LOADED SNAPSHOT '${name}': ${r.tokens} tokens cached in RAM in ${(r.seconds*1000).toFixed(0)} ms. Type a follow-up question and click 'Follow-Up (Reuse KV)'.]\n`; }
  refreshSnaps();
}
function stopRun(){ fetch("/stop",{method:"POST"}); if(es){es.close();es=null;} finishUI("Stopped"); }
function finishUI(msg){ $("status").textContent=msg; $("runBtn").disabled=false; $("contBtn").disabled=false; $("stopBtn").disabled=true; clearInterval(timer); refreshSnaps(); }
function start(mode, cont){
  if(es) es.close();
  hist=[]; drawSpark(); $("verdict").innerHTML="";
  if(!cont) $("out").textContent="";
  else $("out").textContent+="\n\n--- FOLLOW-UP ---\n> "+$("prompt").value+"\n\n";
  $("barfill").style.width="0%"; $("tps").textContent="—"; $("ttft").textContent="—";
  $("mb").textContent="—"; $("kvgb").textContent="—"; $("toks").textContent="0 tokens"; $("phit").textContent="—";
  $("status").textContent="Loading / starting..."; $("runBtn").disabled=true; $("contBtn").disabled=true; $("stopBtn").disabled=false;
  t0=performance.now(); timer=setInterval(()=>$("elap").textContent=((performance.now()-t0)/1000).toFixed(1)+"s", 100);
  const q=new URLSearchParams({
    mode, cont: cont?"1":"0", model:$("model").value, draft:$("draft").value, sync:$("sync").value, keep:$("keep").value, hr:$("hr").value, qne:$("qne").value, bar:$("bar").value, pbar:$("pbar").value,
    chunk:$("chunk").value, si:$("si").value, think:$("think").value, kv:$("kv").value, n:$("ntok").value,
    gsm_idx: mode==="gsm" ? (gsmIdx++) : 0, prompt: mode==="custom" ? $("prompt").value : ""
  });
  es=new EventSource("/stream?"+q.toString());
  es.onmessage=e=>{
    const d=JSON.parse(e.data);
    if(d.type==="info"){
      $("status").textContent=d.msg; if(d.ram) $("ram").textContent=d.ram;
      if(d.kv_mode) $("kvsub").textContent=d.kv_mode;
      if(d.prompt_preview) $("out").textContent="[TEST] "+d.prompt_preview+"\n\n--- LIVE OUTPUT ---\n";
    }
    else if(d.type==="prefill"){
      const pct=Math.round(100*d.done/Math.max(d.total,1));
      const newDone=Math.max(d.done - (d.prefix_hit||0), 0);
      $("barfill").style.width=pct+"%";
      $("pretxt").textContent=`${d.done} / ${d.total} tok (prefix hit ${d.prefix_hit||0} · new ${(newDone/Math.max(d.elapsed,.01)).toFixed(1)} tok/s · ${d.prompt_gb.toFixed(2)} GB SSD)`;
      $("preinfo").textContent=d.prefix_hit>0 ? `delta ${(newDone/Math.max(d.elapsed,.01)).toFixed(1)} tok/s` : `${(d.done/Math.max(d.elapsed,.01)).toFixed(1)} tok/s`;
      $("phit").textContent=d.prefix_hit>0 ? `${d.prefix_hit} tok` : "0 tok";
      $("psub").textContent=`${(100*(d.prefix_hit||0)/Math.max(d.total,1)).toFixed(1)}% skipped (${d.total} total)`;
      $("status").textContent=d.prefix_hit>0 ? "Incremental prefill "+pct+"%" : "Prefilling "+pct+"%";
    }
    else if(d.type==="token"){
      $("barfill").style.width="100%"; $("status").textContent="Generating...";
      $("out").textContent+=d.text; $("out").scrollTop=$("out").scrollHeight;
      $("tps").textContent=d.tokens_per_second>0 ? d.tokens_per_second.toFixed(2)+" tok/s" : "—";
      $("toks").textContent=d.tokens+" tokens";
      $("ttft").textContent=d.first_token_seconds.toFixed(2)+" s";
      $("mb").textContent=d.tokens>1 ? d.MB_per_token.toFixed(0)+" MB" : "—";
      $("ssdms").textContent=d.tokens>1 ? "wait "+d.read_ms_per_token.toFixed(1)+" ms/tok" : "prefilled";
      $("kvgb").textContent=d.kv_gb.toFixed(2)+" GB";
      $("ram").textContent=d.ram;
      if(d.tokens_per_second>0){ hist.push(d.tokens_per_second); drawSpark(); }
    }
    else if(d.type==="done"){
      if(d.stats && d.stats.spec_accept!=null) $("toks").textContent=`${d.stats.tokens} tokens · ${(100*d.stats.spec_accept).toFixed(0)}% spec accept`;
      if(d.verdict) $("verdict").innerHTML=`<span class="badge ${d.pass?'pass':'fail'}">${d.verdict}</span>`;
      es.close(); es=null; finishUI("Done");
    }
    else if(d.type==="error"){ $("out").textContent+="\nERROR: "+d.msg; es.close(); es=null; finishUI("Error"); }
  };
  es.onerror=()=>{ if(es){es.close();es=null;} finishUI("Disconnected"); };
}
refreshSnaps();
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
            os_av = round(system_memory()["avail"] / 1e9, 1)
            self._json(dict(snapshots=list_snapshots(), turns=len(STATE["msgs"]) // 2, kv_tokens=kv_tok, eff_keep=eff_k, os_avail_gb=os_av))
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
                    kv_mode = "3:1 DeltaNet + Full KV" if cfg["model"] in ("qwen397b", "35b", "80b") else "Native KV"
                    evq.put(dict(type="info", msg="Prefilling...", ram=ram_s(), ctx=len(ids), kv_mode=kv_mode, prompt_preview=preview))
                    full_text = ""
                    for ev in eng.stream(ids, n=n_max, reuse_prefix=True):
                        if STATE["stop"]:
                            break
                        if ev["type"] == "prefill":
                            evq.put(ev)
                        elif ev["type"] == "token":
                            full_text += ev["text"]
                            ev["ram"] = ram_s()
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
