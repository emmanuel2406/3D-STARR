#!/usr/bin/env python3
"""Step 4b: trace ONE decode step with NVBit and dump ranges.csv from the same process.

  # under the Accel-Sim tracer (see stack3d/scripts/trace_decode.sh):
  trace_decode.py --batch 16 --context 4096 --out trace_b16_n4096/

  # without the tracer, to check ranges.csv and the byte counts on any GPU:
  trace_decode.py --batch 2 --context 512 --out dry/ --dry-run

What it does:
  1. Starts `--batch` sequences of `--context` random prompt tokens each.
  2. Runs prefill and `--warmup` decode steps with tracing off.
  3. On the next decode step: writes ranges.csv (weights, and KV blocks classed
     local/global by the group that owns each block right now), switches NVBit
     tracing on, runs the step, switches it off.
  4. Writes step.json with that step's traffic row and the byte totals.

ranges.csv and the trace come from the same process, so their addresses match.
The tracer must already be loaded (CUDA_INJECTION64_PATH) with
NVBIT_INSTRUMENTATION_ENABLED=0; post-process the trace folder afterwards with
Accel-Sim's post-traces-processing.

The whole decode step is traced, all layers plus the final norm and output
layer, so the trace contains the tied embedding matrix (about 23% of Gemma 2
2B's weight bytes). run_trace.py --layer-simulation then simulates one local +
global layer pair and scales by 13. Do NOT add --layer-classes 2: local and
global layers launch different kernels, so the tool already finds the pair as
its repeating block (111 kernels at batch 1, 115 at batch 16) and refuses to
split 13 repeats into 2 classes.
"""
import argparse
import ctypes
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import kv_ranges  # noqa: E402


class NvbitTracer:
    """Switch the Accel-Sim NVBit tracer on and off from Python."""

    def __init__(self, tag="decode_step"):
        path = os.environ.get("CUDA_INJECTION64_PATH")
        if not path:
            raise RuntimeError(
                "CUDA_INJECTION64_PATH is not set: run under the NVBit tracer "
                "(stack3d/scripts/trace_decode.sh) or pass --dry-run")
        self.lib = ctypes.CDLL(path)
        for name in ("enable_nvbit_instrumentation", "disable_nvbit_instrumentation"):
            getattr(self.lib, name).restype = None
        self.lib.set_nvbit_instrumentation_tag.restype = None
        self.lib.set_nvbit_instrumentation_tag.argtypes = [ctypes.c_char_p]
        self.tag = tag.encode("ascii")

    def enable(self):
        self.lib.set_nvbit_instrumentation_tag(ctypes.c_char_p(self.tag))
        self.lib.enable_nvbit_instrumentation()

    def disable(self):
        self.lib.disable_nvbit_instrumentation()


class DryTracer:
    def enable(self):
        pass

    def disable(self):
        pass


def lead_in_plan(batch, context, warmup, max_batched_tokens=None):
    """(scheduler token budget, output tokens per sequence) for the lead-in.

    The budget defaults to batch * context so every sequence prefills in one
    engine step: under NVBit each step costs minutes, and staggered prefills
    delay the first step in which all sequences decode together. A sequence that
    finishes its prefill early keeps decoding while the others are still
    prefilling, so each one gets enough output tokens to still be running when
    the last one joins (its context is then a few tokens longer than `context`).
    """
    if max_batched_tokens is None:
        max_batched_tokens = max(8192, batch * context)
    prefill_steps = -(-batch * context // max_batched_tokens) + 1
    return max_batched_tokens, warmup + 4 + 2 * prefill_steps + batch


def collect_ranges(engine, tap, weight_rows):
    """ranges.csv rows for the current block table."""
    from engine_tap import kv_layout
    lay = engine.collective_rpc(kv_layout)[0]
    for t in lay["tensors"]:
        if t["size"] > lay["buffer_bytes"]:
            raise RuntimeError("KV tensor is larger than the backing buffer")
    if lay["mismatches"]:
        raise RuntimeError(f"KV layout formula disagrees with the tensors: {lay['mismatches']}")
    if not lay["checked_pages"]:
        print("warning: could not cross-check KV page addresses against the tensors",
              file=sys.stderr)
    else:
        print(f"KV layout check: {lay['checked_pages']} pages match", flush=True)
    group_cls = {g.gid: g.cls for g in tap.groups}
    kv = kv_ranges.kv_ranges(
        lay["base"], lay["tensors"], lay["page_bytes"], lay["layer_group"],
        tap.block_groups(), group_cls, lay["num_blocks"])
    lo, hi = lay["base"], lay["base"] + lay["buffer_bytes"]
    for start, end, _, name in kv:
        if start < lo or end > hi:
            raise RuntimeError(f"{name}: range outside the KV buffer")
    return list(weight_rows) + kv


def main(argv=None):
    from vllm_setup import (add_engine_args, bos_ids, build_engine, plain_vocab_ids,
                            random_tokens, sampling_params, weights_info)

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=1, help="sequences decoded together")
    p.add_argument("--context", type=int, default=4096, help="prompt tokens per sequence")
    p.add_argument("--warmup", type=int, default=3, help="untraced decode steps first")
    p.add_argument("--dry-run", action="store_true", help="no NVBit; still write ranges.csv")
    add_engine_args(p)
    a = p.parse_args(argv)
    a.no_prefix_caching = True   # every sequence gets its own KV
    a.max_batched_tokens, n_out = lead_in_plan(a.batch, a.context, a.warmup,
                                               a.max_batched_tokens)
    os.makedirs(a.out, exist_ok=True)

    tracer = DryTracer() if a.dry_run else NvbitTracer()
    engine = build_engine(a)
    from engine_tap import EngineTap, kv_reads_per_class
    weight_rows, wbytes = weights_info(engine)
    tap = EngineTap(engine, weights_bytes=wbytes)
    tok = engine.get_tokenizer()
    vocab, bos = plain_vocab_ids(tok), bos_ids(tok)
    if a.context + n_out > engine.model_config.max_model_len:
        raise SystemExit(f"--context {a.context} + {n_out} output tokens exceeds the "
                         f"model's {engine.model_config.max_model_len}-token limit")

    for i in range(a.batch):
        prompt = bos + random_tokens(a.context - len(bos), vocab, seed=a.seed * 100003 + i)
        engine.add_request(f"seq{i}", {"prompt_token_ids": prompt}, sampling_params(n_out))

    def full_decode_steps():
        return sum(1 for r in tap.rows
                   if r["phase"] == "decode" and r["decode_seqs"] == a.batch)

    while full_decode_steps() < a.warmup:
        if not engine.has_unfinished_requests():
            raise SystemExit("requests finished before all of them were decoding together: "
                             "raise --max-batched-tokens so the prefill takes fewer steps")
        n_rows = len(tap.rows)
        engine.step()
        if len(tap.rows) > n_rows:
            r = tap.rows[-1]
            print(f"[lead-in step {r['step']}] {r['phase']} prefill_tokens={r['prefill_tokens']} "
                  f"decode_seqs={r['decode_seqs']}/{a.batch}", flush=True)

    state = {}

    def before(_out):
        state["rows"] = collect_ranges(engine, tap, weight_rows)
        tracer.enable()

    def after(_out):
        tracer.disable()

    tap.before_execute.append(before)
    tap.after_execute.append(after)
    engine.step()
    tap.before_execute.clear()
    tap.after_execute.clear()

    row = tap.rows[-1]
    if row["phase"] != "decode" or row["decode_seqs"] != a.batch:
        raise SystemExit(f"traced step was not a full decode step: {row}")
    rows = kv_ranges.write_ranges_csv(state["rows"], os.path.join(a.out, "ranges.csv"))
    step = {
        "model": a.model, "dtype": a.dtype, "quantization": a.quantization,
        "batch": a.batch, "context": a.context, "traced": not a.dry_run,
        "traffic_row": row,
        "ranges": len(rows),
        "range_bytes": kv_ranges.class_bytes(rows),
        "kv_groups": [vars(g) | {"token_bytes": g.token_bytes} for g in tap.groups],
        "kv_reads_per_step": kv_reads_per_class(tap.groups),
        "traces_folder": os.environ.get("TRACES_FOLDER", "./traces"),
    }
    with open(os.path.join(a.out, "step.json"), "w") as f:
        json.dump(step, f, indent=2)
    print(json.dumps({k: step[k] for k in ("batch", "context", "traced", "ranges",
                                           "range_bytes")}, indent=2))
    print("traffic:", {k: v for k, v in row.items() if v}, flush=True)

    # Exit normally: the tracer finishes its files (kernelslist, stats.csv) at
    # process exit, so no os._exit here.
    engine.abort_request([f"seq{i}" for i in range(a.batch)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
