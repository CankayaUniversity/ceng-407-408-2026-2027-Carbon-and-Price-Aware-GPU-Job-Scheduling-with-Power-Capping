"""Quick benchmark: estimate how long an LLM job will take before running it.

Sends a random sample of the job's requests to llama-server (same request settings as
run_tasks.py), measures them and estimates the whole job's duration at the GPU setting in use,
with an interval. With --setting (the GPU setting in use during the benchmark), it also estimates
every other setting of the job profiler's model (see transfer.py). The job itself is not run; run it
afterwards with run_tasks.py.

Example (from the repository root, llama-server running):
    python src/job_benchmark/run_benchmark.py --task summarize --input test/shelly-plug-test/data/tasks/summarize_test.jsonl --server-url http://127.0.0.1:8080 --setting full
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from estimate import estimate_job  # noqa: E402
from transfer import (JOB_PROFILE, PROFILE_MODEL, estimate_all_settings, job_profiler,  # noqa: E402
                      load_hardware, load_power, run_to_run_sd, settings_of, unavailable_settings)

sys.path.insert(0, str(job_profiler.SHELLY / "scripts"))
from run_tasks import (MAX_TOKENS, REQUEST_DEFAULTS, load_labels, messages_for, read_jsonl,  # noqa: E402
                       request_completion, wait_for_server)


def count_prompt_tokens(session, server_url, messages, timeout):
    """Prompt tokens of one request: the server's chat template, then its tokenizer (no inference)."""
    base = server_url.rstrip("/")
    response = session.post(base + "/apply-template",
                            json={"messages": messages,
                                  "chat_template_kwargs": REQUEST_DEFAULTS["chat_template_kwargs"]},
                            timeout=timeout)
    response.raise_for_status()
    prompt = response.json()["prompt"]
    response = session.post(base + "/tokenize", json={"content": prompt, "add_special": True}, timeout=timeout)
    response.raise_for_status()
    return len(response.json()["tokens"])


def job_prompt_tokens(session, server_url, prompts, sample_counts, timeout):
    """Prompt tokens of every request, corrected by the mean difference seen on the sample.

    The completion endpoint reports the true count for the sampled requests; counting through
    /apply-template and /tokenize can differ by a few tokens (e.g. special tokens), so the
    sample's mean difference is added to every count. Returns None if the server cannot count.
    """
    try:
        counted = {p["id"]: count_prompt_tokens(session, server_url, p["messages"], timeout) for p in prompts}
    except (requests.RequestException, KeyError, ValueError, TypeError) as exc:
        print(f"Could not count prompt tokens ({exc}); using the mean method.", file=sys.stderr)
        return None
    offset = sum(sample_counts[i] - counted[i] for i in sample_counts) / len(sample_counts)
    return [counted[p["id"]] + offset for p in prompts], offset


def checked_completion(session, server_url, payload, timeout):
    """request_completion that stops on a thinking output: the task runs count such outputs as failed,
    so a benchmark made of them would not describe the job."""
    result = request_completion(session, server_url, payload, timeout)
    if "<think>" in result["output"].casefold() or result["reasoning_chars"]:
        raise SystemExit("The server returned thinking (<think> or reasoning_content), which the task runs "
                         "count as failed. Start llama-server so that enable_thinking=false is applied.")
    return result


def benchmark(args):
    items = read_jsonl(args.input)
    labels_path = Path(args.labels) if args.labels else Path(args.input).with_name("labels.json")
    labels = load_labels(labels_path) if args.task == "classify" else None
    prompts = [{"id": item["id"], "messages": messages_for(args.task, item, labels)} for item in items]
    if args.sample_size < 2 or args.sample_size > len(prompts):
        raise SystemExit(f"--sample-size must be between 2 and the number of requests ({len(prompts)})")
    hardware, unavailable = None, {}
    if args.setting:  # checked before any request is sent
        hardware = load_hardware(args.profile_model)
        known = settings_of(hardware)
        if args.setting not in known:
            raise SystemExit(f"--setting must be one of the profile's settings: {', '.join(known)}")
        unavailable = unavailable_settings(hardware, args.setting)
    parameters = {**REQUEST_DEFAULTS, "max_tokens": MAX_TOKENS[args.task]}
    if args.model:
        parameters["model"] = args.model
    if not wait_for_server(args.server_url, args.wait_server):
        raise SystemExit(f"Server at {args.server_url} not ready after {args.wait_server:g} s")

    rng = random.Random(args.seed)
    sample = rng.sample(prompts, args.sample_size)
    rows = []
    started = time.perf_counter()
    with requests.Session() as session:
        for prompt in rng.sample(prompts, args.warmup):  # not measured: first requests are slower
            checked_completion(session, args.server_url, {**parameters, "messages": prompt["messages"]},
                               args.timeout)
        for prompt in sample:
            start = time.perf_counter()
            result = checked_completion(session, args.server_url,
                                        {**parameters, "messages": prompt["messages"]}, args.timeout)
            wall_s = time.perf_counter() - start
            if result["prompt_ms"] == "" or result["predicted_ms"] == "":
                raise SystemExit("The server returned no timings; llama-server is required.")
            rows.append({"id": prompt["id"], "prompt_tokens": result["prompt_tokens"],
                         "output_tokens": result["completion_tokens"],
                         "prompt_s": float(result["prompt_ms"]) / 1000,
                         "output_s": float(result["predicted_ms"]) / 1000, "wall_s": wall_s,
                         "finish_reason": result["finish_reason"]})
        frame = pd.DataFrame(rows)
        counts = None
        if args.method == "tokens":
            counts = job_prompt_tokens(session, args.server_url, prompts,
                                       dict(zip(frame.id, frame.prompt_tokens)), args.timeout)
    elapsed_s = time.perf_counter() - started  # warm-up + measured requests + token counting
    if counts is None:
        method, all_tokens, offset = "mean", [0] * len(prompts), None
    else:
        method, (all_tokens, offset) = "tokens", counts
    estimate = estimate_job(frame, all_tokens, method=method, confidence=args.confidence)
    settings = []
    if args.setting:
        # Without the job's token counts, the ratios use the sample's (reported by the server).
        settings = estimate_all_settings(frame, all_tokens, args.setting, hardware,
                                         run_to_run=run_to_run_sd(list(hardware), args.job_profile),
                                         method=method, confidence=args.confidence,
                                         ratio_prompt_tokens=None if counts else frame.prompt_tokens.tolist(),
                                         power=load_power(args.profile_model))
    return frame, {**estimate, "benchmark_elapsed_s": elapsed_s,
                   "settings": settings, "unavailable_settings": unavailable, "benchmark_setting": args.setting,
                   "task": args.task, "input": str(args.input), "seed": args.seed,
                   "warmup_requests": args.warmup, "token_count_offset": offset,
                   "capped_in_sample": int((frame.finish_reason == "length").sum()),
                   "request_parameters": parameters,
                   "measured_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--task", choices=sorted(MAX_TOKENS), required=True)
    parser.add_argument("--input", type=Path, required=True, help="the job's JSONL file (as for run_tasks.py)")
    parser.add_argument("--labels", help="labels.json for classify (default: next to the input)")
    parser.add_argument("--server-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model")
    parser.add_argument("--sample-size", type=int, default=20, help="requests to measure (default 20)")
    parser.add_argument("--warmup", type=int, default=1, help="unmeasured requests sent first")
    parser.add_argument("--method", choices=["tokens", "mean"], default="tokens")
    parser.add_argument("--confidence", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=0, help="random seed of the sample")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--wait-server", type=float, default=60)
    parser.add_argument("--setting", help="GPU setting during the benchmark (900, 1200, 1500, 1800, 2100 or full); "
                                          "adds estimates for every setting of the profile")
    parser.add_argument("--profile-model", type=Path, default=PROFILE_MODEL)
    parser.add_argument("--job-profile", type=Path, default=JOB_PROFILE, help="for the run-to-run variation")
    parser.add_argument("--out-dir", type=Path, default=HERE / "runs", help="where the result JSON goes (not committed)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    frame, result = benchmark(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = args.out_dir / f"benchmark_{args.task}_{stamp}.json"
    # Numbers only: no input or output text is saved.
    path.write_text(json.dumps({**result, "sample": frame.to_dict("records")}, indent=2) + "\n", encoding="utf-8")
    print(f"{args.task}: {result['requests']} requests; {result['sample_requests']} measured in "
          f"{result['sample_s']:.1f} s ({result['method']} method)")
    print(f"Estimated job duration at the current GPU setting: {result['duration_s']:.0f} s "
          f"({result['duration_s'] / 60:.1f} min); {100 * result['confidence']:.0f}% interval "
          f"{result['low_s']:.0f}-{result['high_s']:.0f} s")
    print(f"The whole benchmark (warm-up, measured requests and token counting) took "
          f"{result['benchmark_elapsed_s']:.1f} s, about {100 * result['benchmark_elapsed_s'] / result['duration_s']:.0f}% "
          f"of the job's estimated duration; its answers are not reused.")
    if result["settings"]:
        print(f"\nAll settings (benchmark at {result['benchmark_setting']}; includes run-to-run variation):")
        for row in result["settings"]:
            line = (f"  {row['setting']:>5}: {row['duration_s']:7.0f} s ({row['low_s']:.0f}-{row['high_s']:.0f})")
            if row.get("energy_wh") is not None:
                line += f"   {row['energy_wh']:6.2f} Wh ({row['energy_low_wh']:.2f}-{row['energy_high_wh']:.2f})"
                if row["above_idle_wh"] is not None:
                    line += f"   above idle {row['above_idle_wh']:.2f} Wh"
            else:
                line += "   energy: no measured power at this setting"
            print(line)
        print(f"  ({100 * result['confidence']:.0f}% intervals; energy = duration x the profile's mean wall power "
              f"at the setting)")
    for setting, reason in result["unavailable_settings"].items():
        print(f"  {setting:>5}: not available ({reason})")
    single = [row["setting"] for row in result["settings"] if row["ratio_tasks"] == 1]
    if single:
        print(f"  Note: {', '.join(single)} rest on one profile task; their intervals do not include "
              f"the uncertainty of the speed ratio.")
    if result["capped_in_sample"]:
        print(f"Note: {result['capped_in_sample']} sampled answers reached the output limit.")
    print(f"Saved: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
