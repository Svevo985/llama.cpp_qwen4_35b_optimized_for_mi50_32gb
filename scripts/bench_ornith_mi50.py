#!/usr/bin/env python3
"""
Synthetic parity & benchmark harness for Ornith 1.5 35B-A3B BigBang MTP on MI50.
Supports: 0k_greedy, 0k_sample, 49k, 49k_small_inc_43, 128k, parity validation against --ref-json.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def read_gpu_telemetry():
    out = {}
    try:
        with open("/sys/class/drm/card1/device/pp_dpm_sclk", "r") as f:
            for line in f:
                if "*" in line:
                    out["sclk"] = line.strip()
                    break
    except Exception:
        pass
    try:
        with open("/sys/class/hwmon/hwmon5/temp1_input", "r") as f:
            out["edge_c"] = round(int(f.read().strip()) / 1000.0, 1)
        with open("/sys/class/hwmon/hwmon5/temp2_input", "r") as f:
            out["junc_c"] = round(int(f.read().strip()) / 1000.0, 1)
        with open("/sys/class/hwmon/hwmon5/power1_average", "r") as f:
            out["power_w"] = round(int(f.read().strip()) / 1_000_000.0, 1)
    except Exception:
        pass
    try:
        with open("/sys/class/drm/card1/device/mem_info_vram_used", "r") as f:
            used = int(f.read().strip())
        with open("/sys/class/drm/card1/device/mem_info_vram_total", "r") as f:
            tot = int(f.read().strip())
        out["vram_mib"] = round(used / (1024 * 1024), 1)
        out["vram_pct"] = round(100.0 * used / tot, 1)
    except Exception:
        pass
    return out


def wait_health(port: int, timeout_s: int = 240):
    url = f"http://127.0.0.1:{port}/health"
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return True
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"llama-server on port {port} not healthy after {timeout_s}s")


def post_json(url: str, payload: dict, timeout_s: int = 900) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_metrics(port: int) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as resp:
        text = resp.read().decode("utf-8")
    m = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) == 2:
            try:
                m[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return m


def count_toks(port: int, txt: str) -> int:
    res = post_json(f"http://127.0.0.1:{port}/tokenize", {"content": txt})
    return len(res.get("tokens", []))


def build_prompt_for_tokens(port: int, target_tokens: int) -> str:
    """Build a natural code-like prompt sized accurately via /tokenize."""
    seed_block = (
        "public class ServiceRecord {\n"
        "    private final long id;\n"
        "    private final String code;\n"
        "    private final double amount;\n"
        "    public ServiceRecord(long id, String code, double amount) {\n"
        "        this.id = id;\n"
        "        this.code = code;\n"
        "        this.amount = amount;\n"
        "    }\n"
        "    public double computeAdjusted(double factor) {\n"
        "        if (factor <= 0.0) throw new IllegalArgumentException(\"factor\");\n"
        "        return Math.round(this.amount * factor * 100.0) / 100.0;\n"
        "    }\n"
        "}\n"
    )

    unit_toks = count_toks(port, seed_block)
    if target_tokens <= 256:
        return (
            "Write a concise Java 17 implementation of a thread-safe LRU cache with O(1) get/put, "
            "explicit capacity validation, and unit-testable eviction ordering. Include edge cases."
        )

    chunks = []
    est_blocks = max(1, (target_tokens - 80) // unit_toks)
    for i in range(est_blocks):
        chunks.append(
            f"// Module {i:05d} checksum={(i * 7919) % 100003}\n"
            f"public final class ServiceRecord_{i:05d} {{\n"
            f"    private final long id = {i}L;\n"
            f"    private final double rate = {(i % 97) * 0.125 + 1.0:.3f};\n"
            f"    public double eval(int n) {{ return (id + n) * rate; }}\n"
            f"}}\n"
        )
    prefix = "".join(chunks)
    cur_toks = count_toks(port, prefix)
    # Fine-adjust to hit within +-50 tokens of target_tokens
    if cur_toks > target_tokens - 60:
        ratio = (target_tokens - 80) / max(1, cur_toks)
        chunks = chunks[:max(1, int(len(chunks) * ratio))]
        prefix = "".join(chunks)
        cur_toks = count_toks(port, prefix)
    i = len(chunks)
    while cur_toks < target_tokens - 90:
        add_n = max(1, (target_tokens - 70 - cur_toks) // max(1, unit_toks // 2))
        for _ in range(add_n):
            chunks.append(
                f"// Tail {i:05d}\n"
                f"public final class Tail_{i:05d} {{ public int v() {{ return {i % 997}; }} }}\n"
            )
            i += 1
        prefix = "".join(chunks)
        cur_toks = count_toks(port, prefix)

    return prefix + "\nSummarize the formula used in ServiceRecord_00007 and explain what happens when n=10."


def run_completion_chat(port: int, prompt: str, max_tokens: int, temp: float, seed: int = 42, logprobs: bool = False):
    payload = {
        "model": "default",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "seed": seed,
        "stream": False,
        "cache_prompt": True,
    }
    if temp == 0.0:
        payload["top_k"] = 1
    else:
        payload["top_k"] = 20
        payload["top_p"] = 0.95
        payload["min_p"] = 0.05
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 5

    m_before = get_metrics(port)
    t0 = time.monotonic()
    res = post_json(f"http://127.0.0.1:{port}/v1/chat/completions", payload, timeout_s=1200)
    wall = time.monotonic() - t0
    m_after = get_metrics(port)
    telem = read_gpu_telemetry()

    d_draft_toks = m_after.get("llamacpp:spec_decode_num_draft_tokens_total", 0.0) - m_before.get("llamacpp:spec_decode_num_draft_tokens_total", 0.0)
    d_acc_toks = m_after.get("llamacpp:spec_decode_num_accepted_tokens_total", 0.0) - m_before.get("llamacpp:spec_decode_num_accepted_tokens_total", 0.0)
    d_drafts = m_after.get("llamacpp:spec_decode_num_drafts_total", 0.0) - m_before.get("llamacpp:spec_decode_num_drafts_total", 0.0)
    pos_counts = []
    for p in range(8):
        k = f'llamacpp:spec_decode_num_accepted_tokens_per_pos_total{{position="{p}"}}'
        pos_counts.append(int(m_after.get(k, 0.0) - m_before.get(k, 0.0)))

    timings = res.get("timings", {})
    choice = res["choices"][0]
    return {
        "wall_s": round(wall, 3),
        "usage": res.get("usage", {}),
        "timings": timings,
        "spec_drafts": int(d_drafts),
        "spec_draft_tokens": int(d_draft_toks),
        "spec_accepted_tokens": int(d_acc_toks),
        "spec_acc_rate": round(d_acc_toks / d_draft_toks, 4) if d_draft_toks > 0 else 0.0,
        "spec_mean_len": round(1.0 + d_acc_toks / d_drafts, 3) if d_drafts > 0 else 0.0,
        "spec_pos_counts": pos_counts,
        "telemetry": telem,
        "text": choice["message"].get("content", ""),
        "reasoning": choice["message"].get("reasoning_content", ""),
        "logprobs": choice.get("logprobs"),
    }


def start_server(script_path: str, port: int, extra_env: dict, log_file: str):
    env = os.environ.copy()
    env.update(extra_env)
    env["NO_GUI"] = "1"
    env["LOG_FILE"] = log_file
    proc = subprocess.Popen(
        ["bash", script_path, str(port), "131072"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    wait_health(port, timeout_s=240)
    return proc


def stop_server(proc, port: int):
    if proc is not None:
        try:
            proc.terminate()
            proc.wait(timeout=15)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:
                pass
    subprocess.run(["pkill", "-9", "-f", f"llama-server.*{port}"], capture_output=True)
    time.sleep(2)


def check_parity(run_data: dict, ref_data: dict) -> dict:
    parity_report = {}
    for mode in ["0k_greedy", "49k_greedy"]:
        if mode in run_data.get("runs", {}) and mode in ref_data.get("runs", {}):
            run_run = run_data["runs"][mode]
            ref_run = ref_data["runs"][mode]
            run_text = run_run.get("text", "")
            ref_text = ref_run.get("text", "")
            run_reason = run_run.get("reasoning", "")
            ref_reason = ref_run.get("reasoning", "")

            # Check full content + reasoning
            match_full = (run_text == ref_text) and (run_reason == ref_reason)
            # Check logprob tokens if available
            tokens_match = 0
            tokens_total = 0
            run_logprobs = run_run.get("logprobs") or {}
            ref_logprobs = ref_run.get("logprobs") or {}
            run_content = run_logprobs.get("content", [])
            ref_content = ref_logprobs.get("content", [])
            if run_content and ref_content:
                tokens_total = min(len(run_content), len(ref_content))
                for i in range(tokens_total):
                    if run_content[i].get("token") == ref_content[i].get("token"):
                        tokens_match += 1
                    else:
                        break

            parity_report[mode] = {
                "match_full": match_full,
                "tokens_match": tokens_match,
                "tokens_total": tokens_total,
                "run_predicted_per_second": run_run.get("timings", {}).get("predicted_per_second", 0),
                "ref_predicted_per_second": ref_run.get("timings", {}).get("predicted_per_second", 0),
            }
    return parity_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", default="/home/vik985/Scrivania/Ai/run_ornith_bigbang_35b_q5_fast.sh")
    ap.add_argument("--port", type=int, default=8086)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--log-file", required=True)
    ap.add_argument("--modes", default="0k_greedy,0k_sample,49k,49k_small_inc_43,128k")
    ap.add_argument("--ref-json", default=None, help="Path to reference JSON for parity check")
    ap.add_argument("--env", action="append", default=[])
    args = ap.parse_args()

    extra_env = {}
    for kv in args.env:
        if "=" in kv:
            k, v = kv.split("=", 1)
            extra_env[k] = v

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    results = {"script": args.script, "env": extra_env, "runs": {}}

    proc = None
    try:
        print(f"🚀 Avvio server su porta {args.port}...")
        proc = start_server(args.script, args.port, extra_env, args.log_file)
        results["boot_telemetry"] = read_gpu_telemetry()
        print("✅ Server avviato ed Healthy.")

        # Warmup tiny call to warm HIP graphs
        print("🔥 Esecuzione warmup graph...")
        _ = run_completion_chat(args.port, "Reply with OK.", max_tokens=16, temp=0.0, seed=42)

        if "0k_greedy" in modes:
            print("🧪 Esecuzione 0k_greedy (128 token max)...")
            p0 = build_prompt_for_tokens(args.port, 100)
            res0 = run_completion_chat(args.port, p0, max_tokens=128, temp=0.0, seed=42, logprobs=True)
            results["runs"]["0k_greedy"] = res0
            tg0 = res0.get("timings", {}).get("predicted_per_second", 0)
            print(f"   0k_greedy TG: {tg0:.2f} t/s | Acc rate: {res0.get('spec_acc_rate', 0):.2%}")

        if "0k_sample" in modes:
            print("🧪 Esecuzione 0k_sample (256 token max)...")
            p0s = "Explain in detail how Gated Delta Net linear attention interacts with full-attention layers in hybrid MoE transformers, and write C++ pseudocode for recurrent state rollback."
            results["runs"]["0k_sample"] = run_completion_chat(args.port, p0s, max_tokens=256, temp=0.2, seed=42)

        p49_base = None
        if "49k" in modes or "49k_small_inc_43" in modes:
            print("🧪 Generazione prompt 49k (target ~48.8k tokens)...")
            p49_base = build_prompt_for_tokens(args.port, 48800)

        if "49k" in modes and p49_base:
            print("🧪 Esecuzione 49k_greedy (128 token max)...")
            r49 = run_completion_chat(args.port, p49_base, max_tokens=128, temp=0.0, seed=42, logprobs=True)
            results["runs"]["49k_greedy"] = r49
            tg49 = r49.get("timings", {}).get("predicted_per_second", 0)
            pp49 = r49.get("timings", {}).get("prompt_per_second", 0)
            print(f"   49k_greedy PP: {pp49:.2f} t/s | TG: {tg49:.2f} t/s")

            # Test 12s pause + incremental cached follow-up
            print("⏳ Pausa di 12s (simula turno agent maven)...")
            time.sleep(12)
            p49_inc = p49_base + "\nNow also inspect ServiceRecord_00123 and compute eval(5)."
            results["runs"]["49k_post12s_inc"] = run_completion_chat(args.port, p49_inc, max_tokens=256, temp=0.2, seed=42)

        if "49k_small_inc_43" in modes:
            print("🧪 Esecuzione 49k_small_inc_43 (misura latenza turno incrementale 43 token con prompt cache)...")
            if not p49_base:
                p49_base = build_prompt_for_tokens(args.port, 48800)
                # Priming cache
                _ = run_completion_chat(args.port, p49_base, max_tokens=16, temp=0.0, seed=42)

            # Build incremental suffix of ~43 tokens
            suffix_43 = (
                "\n// Quick verification step\n"
                "Review the ServiceRecord interface above. Does computeAdjusted validate negative factor? "
                "Reply concisely in one sentence."
            )
            p_inc43 = p49_base + suffix_43
            r_inc43 = run_completion_chat(args.port, p_inc43, max_tokens=64, temp=0.0, seed=42)
            results["runs"]["49k_small_inc_43"] = r_inc43
            pp_inc = r_inc43.get("timings", {}).get("prompt_per_second", 0)
            pp_ms = r_inc43.get("timings", {}).get("prompt_ms", 0)
            tg_inc = r_inc43.get("timings", {}).get("predicted_per_second", 0)
            print(f"   49k_small_inc_43 Prompt: {pp_ms:.1f}ms ({pp_inc:.1f} t/s) | TG: {tg_inc:.2f} t/s")

        if "128k" in modes:
            print("🧪 Generazione prompt 128k (target ~128.3k tokens)...")
            p128 = build_prompt_for_tokens(args.port, 128381)
            print("🧪 Esecuzione 128k (128 token max)...")
            r128 = run_completion_chat(args.port, p128, max_tokens=128, temp=0.2, seed=42)
            results["runs"]["128k"] = r128
            tg128 = r128.get("timings", {}).get("predicted_per_second", 0)
            pp128 = r128.get("timings", {}).get("prompt_per_second", 0)
            print(f"   128k PP: {pp128:.2f} t/s | TG: {tg128:.2f} t/s")

        if args.ref_json and os.path.exists(args.ref_json):
            try:
                with open(args.ref_json, "r") as f:
                    ref_data = json.load(f)
                parity = check_parity(results, ref_data)
                results["parity_check"] = parity
                print("🎯 [PARITY VERIFICATION]:")
                for k, v in parity.items():
                    status = "✅ MATCH" if v.get("match_full") else f"⚠️ DIFF (tokens: {v.get('tokens_match')}/{v.get('tokens_total')})"
                    print(f"   {k}: {status} | TG run: {v.get('run_predicted_per_second'):.2f} vs ref: {v.get('ref_predicted_per_second'):.2f}")
            except Exception as e:
                print(f"⚠️ Errore durante verifica parity: {e}")

        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"💾 Risultati salvati su {args.out_json}")

    finally:
        print("🧹 Spegnimento server...")
        stop_server(proc, args.port)


if __name__ == "__main__":
    main()
