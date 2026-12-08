"""A small, deterministic stand-in for a step 4a serving run (traffic.csv, kv_idle.csv, meta.json) of Gemma 2 2B,
for tests of the thermal model and the controller. SYNTHETIC: the numbers follow the formats and rules of
stack3d/workload/ (KV bytes per token, local layers read twice, 16-token blocks, a 4096-token window) but no GPU ran it.

    make_run(path, sessions=6, turns=3, think_s=4.0, decode_tokens=150)
"""
import csv
import json
import math
import os

TOKEN_BYTES_PER_LAYER = 2 * 4 * 256 * 2          # K and V, 4 KV heads, head_dim 256, bf16
LAYERS_PER_CLASS = 13                              # Gemma 2 2B: 13 local + 13 global layers
BLOCK_TOKENS = 16
BLOCK_BYTES = BLOCK_TOKENS * TOKEN_BYTES_PER_LAYER * LAYERS_PER_CLASS
WINDOW = 4096
WEIGHTS_BYTES = 5_228_683_776
DIMS = {"n_params": 2_614_341_888, "embed_params": 589_824_000, "vocab_size": 256000, "hidden_size": 2304,
        "num_layers": 26, "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 256}
FIELDS = ("step", "t_start_s", "dt_s", "exec_s", "phase", "n_reqs", "prefill_tokens", "decode_seqs", "weights_read_bytes",
          "local_kv_read_bytes", "global_kv_read_bytes", "local_kv_write_bytes", "global_kv_write_bytes", "attn_pairs",
          "gpu_energy_j", "wall_s", "gpu_energy_total_j", "local_kv_live_blocks", "global_kv_live_blocks", "new_blocks",
          "reread_blocks", "evicted_cached_blocks", "prefix_hit_blocks", "kv_usage", "n_running", "n_waiting")
IDLE_FIELDS = ("step", "t_s", "class", "group", "n_blocks", "bytes", "idle_s", "ended_by", "req_id", "prev_req_id")


def blocks(tokens, cls):
    n = math.ceil(tokens / BLOCK_TOKENS)
    return min(n, WINDOW // BLOCK_TOKENS + 1) if cls == "local_kv" else n


def make_run(path, sessions=6, turns=3, prompt=900, followup=120, decode_tokens=150, think_s=4.0, stagger_s=1.5):
    """Sessions start stagger_s apart; each turn prefills, decodes, then the user thinks think_s before the next turn.
    Everything is batched into one engine step per 20 ms (decode) or 60 ms (a step with any prefill)."""
    st = [{"tokens": 0, "turn": 0, "left": 0, "pending": prompt, "next": i * stagger_s, "last": None} for i in range(sessions)]
    rows, idle, t, step = [], [], 0.0, 0
    while any(s["turn"] < turns for s in st):
        ready = [s for s in st if s["turn"] < turns and s["next"] <= t + 1e-9]
        if not ready:
            gap = min(s["next"] for s in st if s["turn"] < turns) - t
            rows.append(dict.fromkeys(FIELDS, 0) | {"step": step, "t_start_s": round(t, 6), "dt_s": round(gap, 6), "exec_s": 0,
                                                     "phase": "idle", "gpu_energy_j": "", "wall_s": "", "gpu_energy_total_j": ""})
            t += gap; step += 1
            continue
        pre = [s for s in ready if s["pending"] > 0]
        dec = [s for s in ready if s["pending"] == 0]
        dt = 0.06 if pre else 0.02
        r = dict.fromkeys(FIELDS, 0)
        r.update(step=step, t_start_s=round(t, 6), dt_s=dt, exec_s=dt, gpu_energy_j="", wall_s="", gpu_energy_total_j="",
                 phase="mixed" if pre and dec else ("prefill" if pre else "decode"), n_reqs=len(ready), n_running=len(ready),
                 weights_read_bytes=WEIGHTS_BYTES, prefill_tokens=sum(s["pending"] for s in pre), decode_seqs=len(dec))
        for s in ready:
            if s["last"] is not None and t - s["last"] > 0.05:        # parked between turns: read again now
                for k, cls in enumerate(("local_kv", "global_kv")):
                    n = blocks(s["tokens"], cls)
                    idle.append({"step": step, "t_s": round(t, 6), "class": cls, "group": k, "n_blocks": n, "bytes": n * BLOCK_BYTES,
                                 "idle_s": round(t - s["last"], 6), "ended_by": "reread", "req_id": "r%d" % st.index(s), "prev_req_id": ""})
            new = s["pending"] if s["pending"] else 1
            s["tokens"] += new
            for cls, reads in (("local_kv", 2), ("global_kv", 1)):
                n = blocks(s["tokens"], cls)
                r[cls + "_live_blocks"] += n
                r[cls + "_read_bytes"] += reads * min(s["tokens"], n * BLOCK_TOKENS) * TOKEN_BYTES_PER_LAYER * LAYERS_PER_CLASS
                r[cls + "_write_bytes"] += new * TOKEN_BYTES_PER_LAYER * LAYERS_PER_CLASS
            r["attn_pairs"] += LAYERS_PER_CLASS * 2 * new * s["tokens"]
            s["last"] = t + dt
            if s["pending"]:
                s["pending"], s["left"] = 0, decode_tokens
            else:
                s["left"] -= 1
                if s["left"] == 0:
                    s["turn"] += 1; s["pending"] = followup; s["next"] = t + dt + think_s
        rows.append(r); t += dt; step += 1
    for s in st:                                                       # still parked at the end: censored
        for k, cls in enumerate(("local_kv", "global_kv")):
            n = blocks(s["tokens"], cls)
            idle.append({"step": step, "t_s": round(t, 6), "class": cls, "group": k, "n_blocks": n, "bytes": n * BLOCK_BYTES,
                         "idle_s": round(t - s["last"], 6), "ended_by": "end", "req_id": "", "prev_req_id": "r%d" % st.index(s)})
    os.makedirs(path, exist_ok=True)
    for name, fields, data in (("traffic.csv", FIELDS, rows), ("kv_idle.csv", IDLE_FIELDS, idle)):
        with open(os.path.join(path, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(data)
    meta = {"model": "synthetic-gemma-2-2b", "weights_bytes": WEIGHTS_BYTES, "model_dims": DIMS, "time_scale": 1.0, "gpu_idle_w": None,
            "kv_groups": [{"gid": 0, "cls": "local_kv", "n_layers": 13, "block_tokens": BLOCK_TOKENS, "block_bytes": BLOCK_BYTES, "window": WINDOW},
                          {"gid": 1, "cls": "global_kv", "n_layers": 13, "block_tokens": BLOCK_TOKENS, "block_bytes": BLOCK_BYTES, "window": 0}],
            "synthetic": True}
    with open(os.path.join(path, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return path
