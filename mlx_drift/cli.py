"""Unified CLI for mlx-drift:

    mlx-drift advisor [--ram 64] [--repo <hf_repo>]
    mlx-drift serve [--model <hf_repo>] [--draft <hf_repo>] [--port 8765] [--headroom 32] [--sync 3]
    mlx-drift calibrate <hf_repo> [--headroom 32]
    mlx-drift run <hf_repo> ["prompt"]
"""
import argparse, json, sys


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="mlx-drift",
        description="Run oversized MoE LLMs directly from Apple Silicon NVMe SSD with dynamic RAM safety.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # advisor
    p_adv = sub.add_parser("advisor", help="Benchmark this Mac and recommend the best MLX MoE models")
    p_adv.add_argument("--ram", type=float, default=None, help="Simulate a Mac with this many GB of RAM (e.g. 36, 64, 128)")
    p_adv.add_argument("--headroom", type=float, default=None, help="Reserved free RAM for macOS/apps in GB (default: 25%% of RAM)")
    p_adv.add_argument("--repo", type=str, default=None, help="Evaluate any Hugging Face MLX MoE repo live")

    # serve
    p_srv = sub.add_parser("serve", help="Start OpenAI-compatible /v1 API server + Live Monitor")
    p_srv.add_argument("--model", type=str, default=None, help="Default HF repo ID or alias (ergo, qwen397b, 80b, 35b)")
    p_srv.add_argument("--draft", type=str, default=None, help="Optional speculative draft HF repo ID or alias (0.8b, 2b, '')")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.add_argument("--host", type=str, default="127.0.0.1")
    p_srv.add_argument("--headroom", type=float, default=None, help="Reserved OS/app RAM headroom in GB")
    p_srv.add_argument("--sync", type=int, default=None, help="SSD sync cadence (1=strict, 2=balanced, 3=fastest)")
    p_srv.add_argument("--expert-tau", type=float, default=None, help="Router-entropy Adaptive Top-K threshold (1.0=exact, 0.80=fast, 0.72=turbo)")
    p_srv.add_argument("--draft-margin", type=float, default=None, help="Speculative draft logit-margin cutoff (default 2.5; 0=fixed K)")
    p_srv.add_argument("--warm-ratio", type=str, default=None, help="Dual-Tier Warm 2-bit RAM fraction ('auto', 0.0=all 4-bit, 0.5-0.65=Dual-Tier)")
    p_srv.add_argument("--sandwich-k", type=str, default=None, help="Layer-Sandwich middle-layer K (e.g. 6 for Ergo 20+ tok/s, or 'none' for full K)")

    # calibrate
    p_cal = sub.add_parser("calibrate", help="Run 20s auto-calibration (saves useful.npy + profile.json)")
    p_cal.add_argument("model", help="Hugging Face MLX MoE repo ID")
    p_cal.add_argument("--headroom", type=float, default=None, help="Reserved OS/app RAM headroom in GB")
    p_cal.add_argument("--kl-budget", type=float, default=0.05, help="Max pure-GPU KL budget in nats (default 0.05)")

    # run (quick one-shot prompt)
    p_run = sub.add_parser("run", help="Run a single quick prompt from the terminal")
    p_run.add_argument("model", help="Hugging Face MLX MoE repo ID")
    p_run.add_argument("prompt", nargs="*", help="Prompt text")
    p_run.add_argument("--draft", type=str, default=None, help="Optional speculative draft HF repo ID")
    p_run.add_argument("--max-tokens", type=int, default=256)
    p_run.add_argument("--headroom", type=float, default=None)
    p_run.add_argument("--temperature", type=float, default=0.0)
    p_run.add_argument("--expert-tau", type=float, default=1.0, help="Router-entropy Adaptive Top-K threshold (1.0=exact, 0.80=fast, 0.72=turbo)")
    p_run.add_argument("--draft-margin", type=float, default=2.5, help="Speculative draft logit-margin cutoff (default 2.5; 0=fixed K)")
    p_run.add_argument("--warm-ratio", type=str, default="auto", help="Dual-Tier Warm 2-bit RAM fraction ('auto', 0.0=all 4-bit, 0.5-0.65=Dual-Tier)")
    p_run.add_argument("--sandwich-k", type=int, default=None, help="Layer-Sandwich middle-layer K (e.g. 6 for Ergo 20+ tok/s)")
    p_run.add_argument("--shadow-cache", action="store_true", help="Enable Zero-Stall ShadowCache pure-GPU decode")
    p_run.add_argument("--relu2-tau", type=float, default=0.0, help="ReLU² Metal sparse threshold (0.0=bit-exact zeros)")

    args = ap.parse_args(argv)

    if args.cmd == "advisor":
        from .advisor import run_advisor
        run_advisor(ram=args.ram, headroom=args.headroom, repo=args.repo)
    elif args.cmd == "serve":
        from .server import run_server
        run_server(host=args.host, port=args.port, model=args.model, draft=args.draft, headroom=args.headroom, sync=args.sync,
                   expert_tau=args.expert_tau, draft_margin=args.draft_margin, warm_ratio=args.warm_ratio, sandwich_k=args.sandwich_k)
    elif args.cmd == "calibrate":
        from .engine import Engine
        eng = Engine(args.model, headroom_gb=args.headroom)
        try:
            prof = eng.calibrate(kl_budget=args.kl_budget)
            print(json.dumps(prof, indent=2))
        finally:
            eng.close()
    elif args.cmd == "run":
        from .engine import Engine
        from .server import resolve_model, resolve_draft
        m_id = resolve_model(args.model)
        is_ergo = "ergo" in m_id.lower()
        d_id = resolve_draft(args.draft if args.draft is not None else ("auto" if is_ergo else None), m_id)
        eng = Engine(
            m_id,
            headroom_gb=args.headroom or (37.0 if is_ergo else None),
            draft_model=d_id,
            expert_tau=args.expert_tau,
            draft_margin=args.draft_margin,
            warm_ratio=0.0 if is_ergo else args.warm_ratio,
            shadow_cache=args.shadow_cache,
            sync_every=2 if is_ergo else None,
            bar=0.09 if is_ergo else None,
            prompt_bar=0.08 if is_ergo else None,
            chunk=32 if is_ergo else 32,
            prefill_k_bulk=None,
            sandwich_k=args.sandwich_k,
            relu2_tau=args.relu2_tau,
            ergo_sparse_routed=False if is_ergo else True,
            ahead=1 if is_ergo else None,
            verify_max_fetch=3 if is_ergo else None,
        )
        try:
            text = " ".join(args.prompt) or "Why is the sky blue? Answer in three sentences."
            try:
                ids = eng.tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                ids = eng.tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)
            if not isinstance(ids, list):
                ids = list(ids["input_ids"])
            out, stats = eng.write(ids, n=args.max_tokens, temperature=args.temperature)
            print(eng.tok.decode(out))
            print(f"\n[{stats['tokens']} tok | {stats['tokens_per_second']:.2f} tok/s | TTFT {stats['first_token_seconds']:.2f}s | SSD {stats['read_ms_per_token']:.1f} ms/tok]", file=sys.stderr)
        finally:
            eng.close()


if __name__ == "__main__":
    main()
