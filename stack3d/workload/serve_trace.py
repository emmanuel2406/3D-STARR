#!/usr/bin/env python3
"""Step 4a: run a multi-turn workload through vLLM and log KV traffic.

  serve_trace.py --workload workload.jsonl --out run_dir/ [--model google/gemma-2-2b-it]

The workload comes from sessions.py. Requests are served on a SIMULATED clock:
each engine step advances it by the step's measured GPU time, a follow-up turn
arrives `think_s` after the previous answer finishes, and when nothing is
running the clock jumps to the next arrival. Think times therefore cost no
real time but show up in the idle times.

Outputs in --out:
  traffic.csv   one row per engine step (and per idle gap): simulated time,
                GPU time, phase, bytes of weights / local KV / global KV read,
                KV bytes written, block counts, attention token pairs, and the
                GPU energy NVML measured for the step (for the power model)
  kv_idle.csv   one row per group of KV blocks that sat unread for more than
                one step, with how the gap ended (reread | evicted | end)
  meta.json     model, KV cache groups, weight bytes, totals

KV read bytes are an estimate from token counts (engine_tap.kv_step_bytes): a
step reads the KV of every live token, the ones it writes included; local
(sliding-window) layers read it twice, global layers once. That matches two
traced A100 decode steps to the byte (see check_trace.py); prefill steps are
assumed to follow the same rule. Weights are counted once per step that runs
the model.
"""
import argparse
import csv
import heapq
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import sessions as sess  # noqa: E402
from kv_tracker import BlockTracker  # noqa: E402


def write_csv(path, fields, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def run(engine, tap, sessions, vocab_ids, bos, max_len, max_steps=None, log_every=200):
    """Drive the engine through the workload. Returns per-run counters."""
    from vllm_setup import sampling_params

    user_msgs = {s.session_id: sess.session_tokens(s, vocab_ids) for s in sessions}
    by_id = {s.session_id: s for s in sessions}
    history = {s.session_id: list(bos) for s in sessions}
    arrivals = [(s.start_s, i, s.session_id, 0) for i, s in enumerate(sessions)]
    heapq.heapify(arrivals)
    seq = len(arrivals)
    in_flight = {}   # request id (ours and vLLM's) -> (session id, turn index)
    stats = {"requests": 0, "turns_dropped": 0, "prompt_tokens": 0, "output_tokens": 0}
    stalled = 0
    wall0 = time.time()

    while arrivals or engine.has_unfinished_requests():
        while arrivals and arrivals[0][0] <= tap.now:
            _, _, sid, k = heapq.heappop(arrivals)
            turn = by_id[sid].turns[k]
            prompt = history[sid] + user_msgs[sid][k]
            if len(prompt) + turn.output_tokens > max_len:
                stats["turns_dropped"] += len(by_id[sid].turns) - k
                continue
            history[sid] = prompt
            rid = f"{sid}.t{k}"
            internal = engine.add_request(rid, {"prompt_token_ids": prompt},
                                          sampling_params(turn.output_tokens))
            in_flight[rid] = in_flight[internal] = (sid, k)
            stats["requests"] += 1
            stats["prompt_tokens"] += len(prompt)

        if not engine.has_unfinished_requests():
            if arrivals:
                tap.idle_until(arrivals[0][0])
            continue

        n_rows = len(tap.rows)
        outputs = engine.step()
        stalled = 0 if len(tap.rows) > n_rows else stalled + 1
        if stalled > 1000:
            raise RuntimeError("engine made no progress for 1000 steps")

        for out in outputs:
            if not out.finished or out.request_id not in in_flight:
                continue
            sid, k = in_flight[out.request_id]
            tokens = list(out.outputs[0].token_ids)
            history[sid] = history[sid] + tokens
            stats["output_tokens"] += len(tokens)
            if k + 1 < len(by_id[sid].turns):
                think = by_id[sid].turns[k + 1].think_s
                heapq.heappush(arrivals, (tap.now + think, seq, sid, k + 1))
                seq += 1

        if log_every and tap.step_idx % log_every == 0 and len(tap.rows) > n_rows:
            r = tap.rows[-1]
            print(f"[step {r['step']}] sim {tap.now:.2f}s wall {time.time() - wall0:.0f}s "
                  f"{r['phase']} reqs={r['n_reqs']} kv={r['kv_usage']:.3f} "
                  f"pending={len(arrivals)}", flush=True)
        if max_steps and tap.step_idx + 1 >= max_steps:
            print(f"stopping at --max-steps {max_steps}", flush=True)
            break

    tap.close()
    stats["sim_seconds"] = round(tap.now, 6)
    stats["wall_seconds"] = round(time.time() - wall0, 1)
    return stats


def summarize(rows, idle_rows):
    steps = [r for r in rows if r["phase"] not in ("idle", "empty")]
    busy = sum(r["dt_s"] for r in steps)
    out = {
        "steps": len(steps),
        "busy_s": round(busy, 4),
        "idle_s": round(sum(r["dt_s"] for r in rows if r["phase"] == "idle"), 4),
        "steps_by_phase": {},
        "idle_bytes_by_end": {},
    }
    for r in steps:
        out["steps_by_phase"][r["phase"]] = out["steps_by_phase"].get(r["phase"], 0) + 1
    for k in ("weights_read_bytes", "local_kv_read_bytes", "global_kv_read_bytes",
              "local_kv_write_bytes", "global_kv_write_bytes"):
        out[k] = sum(r[k] for r in steps)
    for r in idle_rows:
        key = f"{r['class']}:{r['ended_by']}"
        out["idle_bytes_by_end"][key] = out["idle_bytes_by_end"].get(key, 0) + r["bytes"]
    return out


def main(argv=None):
    from vllm_setup import add_engine_args, bos_ids, build_engine, plain_vocab_ids, weights_info

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workload", required=True, help="JSONL from sessions.py")
    p.add_argument("--out", required=True)
    p.add_argument("--time-scale", type=float, default=1.0,
                   help="simulated seconds per measured GPU second")
    p.add_argument("--max-steps", type=int)
    add_engine_args(p)
    a = p.parse_args(argv)

    sessions = sess.read_jsonl(a.workload)
    os.makedirs(a.out, exist_ok=True)

    engine = build_engine(a)
    from engine_tap import TRAFFIC_FIELDS, EngineTap, kv_reads_per_class, model_dims
    _, wbytes = weights_info(engine)
    tap = EngineTap(engine, weights_bytes=wbytes, time_scale=a.time_scale)
    gpu_idle_w = tap.gpu.idle_watts(2.0)   # model loaded, nothing running
    if gpu_idle_w is None:
        print("WARNING: no GPU energy counter (is pynvml / nvidia-ml-py installed?): "
              "gpu_energy_j will be empty and power_model.py calibrate cannot use this run",
              file=sys.stderr, flush=True)
    tok = engine.get_tokenizer()
    max_len = engine.model_config.max_model_len

    stats = run(engine, tap, sessions, plain_vocab_ids(tok), bos_ids(tok), max_len,
                max_steps=a.max_steps)

    idle_rows = tap.tracker.idle_rows()
    write_csv(os.path.join(a.out, "traffic.csv"), TRAFFIC_FIELDS, tap.rows)
    write_csv(os.path.join(a.out, "kv_idle.csv"), BlockTracker.IDLE_FIELDS, idle_rows)
    import vllm
    meta = {
        "model": a.model, "dtype": a.dtype, "quantization": a.quantization,
        "vllm_version": vllm.__version__, "max_model_len": max_len,
        "prefix_caching": not a.no_prefix_caching, "time_scale": a.time_scale,
        "weights_bytes": wbytes,
        "model_dims": engine.collective_rpc(model_dims)[0],
        "gpu_idle_w": None if gpu_idle_w is None else round(gpu_idle_w, 2),
        "kv_pool_blocks": tap.pool.num_gpu_blocks,
        "kv_groups": [vars(g) | {"token_bytes": g.token_bytes} for g in tap.groups],
        "kv_reads_per_step": kv_reads_per_class(tap.groups),
        "workload": sess.summarize(sessions),
        "run": stats,
        "summary": summarize(tap.rows, idle_rows),
    }
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta["summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
