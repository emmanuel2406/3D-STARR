"""Shared setup for the step 4 scripts: build an in-process vLLM engine."""
import argparse
import os
import random

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
# The FlashInfer sampler compiles itself on first use (needs ninja). Which
# sampler picks the token does not matter here, so use the built-in one.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

from kv_ranges import weight_ranges  # noqa: E402


def add_engine_args(p: argparse.ArgumentParser):
    p.add_argument("--model", default="google/gemma-2-2b-it")
    p.add_argument("--dtype", default="auto", help="e.g. bfloat16")
    p.add_argument("--quantization", help="e.g. fp8 (to fit a small GPU; changes weight bytes)")
    p.add_argument("--max-model-len", type=int)
    p.add_argument("--gpu-mem", type=float, default=0.9, help="gpu_memory_utilization")
    p.add_argument("--kv-cache-bytes", type=int, help="fix the KV pool size in bytes")
    p.add_argument("--max-num-seqs", type=int)
    p.add_argument("--max-batched-tokens", type=int,
                   help="tokens the scheduler may run per engine step (vLLM default: 8192)")
    p.add_argument("--no-prefix-caching", action="store_true")
    p.add_argument("--seed", type=int, default=0)


def build_engine(a):
    """An LLMEngine in this process: eager mode, synchronous scheduling."""
    from vllm import EngineArgs
    from vllm.v1.engine.llm_engine import LLMEngine

    kw = dict(
        model=a.model, dtype=a.dtype, seed=a.seed,
        enforce_eager=True,             # no CUDA graphs: step boundaries stay visible
        async_scheduling=False,         # schedule -> run -> update, one step at a time
        enable_prefix_caching=not a.no_prefix_caching,
        gpu_memory_utilization=a.gpu_mem,
        disable_log_stats=True,
    )
    for name, val in (("quantization", a.quantization), ("max_model_len", a.max_model_len),
                      ("kv_cache_memory_bytes", a.kv_cache_bytes),
                      ("max_num_seqs", a.max_num_seqs),
                      ("max_num_batched_tokens", getattr(a, "max_batched_tokens", None))):
        if val is not None:
            kw[name] = val
    return LLMEngine.from_engine_args(EngineArgs(**kw), enable_multiprocessing=False)


def plain_vocab_ids(tokenizer, lo=1000, hi=50000):
    """Token ids safe to use as random prompt content (no special tokens)."""
    special = set(getattr(tokenizer, "all_special_ids", []) or [])
    hi = min(hi, len(tokenizer))
    ids = [i for i in range(min(lo, hi // 2), hi) if i not in special]
    if not ids:
        raise RuntimeError("no usable token ids")
    return ids


def bos_ids(tokenizer):
    bos = getattr(tokenizer, "bos_token_id", None)
    return [bos] if bos is not None else []


def random_tokens(n, vocab_ids, seed):
    rng = random.Random(seed)
    return [rng.choice(vocab_ids) for _ in range(n)]


def weights_info(engine):
    """(merged weight ranges, total bytes), tied tensors counted once."""
    from engine_tap import model_weight_tensors
    tensors = engine.collective_rpc(model_weight_tensors)[0]
    rows = weight_ranges(tensors)
    return rows, sum(end - start for start, end, _, _ in rows)


def sampling_params(n_tokens):
    """Generate exactly n_tokens: greedy, never stop early, no detokenizing."""
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    return SamplingParams(temperature=0.0, max_tokens=n_tokens, min_tokens=n_tokens,
                          ignore_eos=True, detokenize=False,
                          output_kind=RequestOutputKind.FINAL_ONLY)
