"""Measure local CPU inference for an Ollama model: time per SVG, tokens per second, peak RAM, valid rate."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import threading
import time
from pathlib import Path

from ollama_client import chat
from svg_utils import extract_svg, validate_svg


def ollama_rss_bytes():
    """Total resident memory of all running ollama processes (server and model runner)."""
    out = subprocess.run(["ps", "-C", "ollama,llama-server", "-o", "rss="], capture_output=True, text=True).stdout
    return sum(int(x) for x in out.split()) * 1024


def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="motifforge")
    parser.add_argument("--prompts", type=Path, default=Path(__file__).with_name("eval_prompts_motifs.jsonl"))
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=1800)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--out", type=Path, default=Path("outputs/benchmark-local.json"))
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.prompts.read_text().splitlines() if line.strip()][: args.limit]
    peak = {"rss": 0}
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            peak["rss"] = max(peak["rss"], ollama_rss_bytes())
            time.sleep(0.25)

    chat(args.base_url, args.model, "A small blue circle.", max_new_tokens=64)  # load the model once
    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    results = []
    for row in rows:
        prompt = next(m["content"] for m in row["messages"] if m["role"] == "user")
        text, seconds, payload = chat(args.base_url, args.model, prompt, max_new_tokens=args.max_new_tokens)
        svg = extract_svg(text)
        valid = bool(svg) and validate_svg(svg)[0]
        tokens = payload.get("eval_count", 0)
        tps = tokens / (payload.get("eval_duration", 0) / 1e9) if payload.get("eval_duration") else None
        results.append({"prompt": prompt, "seconds": round(seconds, 2), "tokens": tokens,
                        "tokens_per_second": round(tps, 2) if tps else None, "valid": valid, "svg": svg or text})
        print(f"{seconds:6.1f}s  {tokens:5d} tok  {tps or 0:5.1f} tok/s  valid={valid}  {prompt[:60]}")
    stop.set()
    sampler.join()

    summary = {
        "model": args.model,
        "cpu": cpu_name(),
        "os": platform.platform(),
        "n": len(results),
        "median_seconds_per_svg": statistics.median(r["seconds"] for r in results),
        "median_tokens_per_second": statistics.median(r["tokens_per_second"] for r in results if r["tokens_per_second"]),
        "valid_rate": round(sum(r["valid"] for r in results) / len(results), 3),
        "peak_ollama_rss_gb": round(peak["rss"] / 1e9, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "results": results}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
