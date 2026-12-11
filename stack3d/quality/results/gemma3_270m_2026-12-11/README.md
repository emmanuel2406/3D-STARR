# Step 7 on Gemma 3 270M (2026-12-11)

KV bit-flip quality test (`quality_grid.py`) with `--model google/gemma-3-270m-it`, at the exact
KV bit-error rates step 6 gives each configuration (x1 pessimism, decode phase).

- **Rates:** step 6 run `starr-runs:/controller/cal3_chat_v3` (Gemma 2 2B chat serving run,
  `--seeds 0,1,2`), stacks `N04_kz1p5_h5000` (hot, first DRAM die 111 °C) and `N08_kz3_h10000`
  (100 °C). Same 25 cases as the Gemma 2 run.
- **Configurations:** C, D, E, F, G, `interleaved+per_layer_relaxed`, `all_kv_cold+per_layer_relaxed`,
  `global_kv_hot_local_random_s{0,1,2}`, `local_kv_hot_global_random_s{0,1,2}` (all with the relaxed controller).
- **Test:** 40 WikiText-103 windows (6,144-token prefill + 512 scored tokens), 500 MMLU questions,
  3 seeds, paired bootstrap against the no-flip run. Gemma 3 270M has 15 sliding-window and 3
  full-attention layers.
- `raw/`: no ECC (every flip reaches the model). `ecc64/`: 64-bit ECC (`--ecc 64`: a flip only
  gets through if a second flip hits the same 64-bit word).
- Modal: `starr-runs:/quality/cases_all_g3` and `/quality/cases_all_g3_ecc64`, 8 A100 shards.

| File | What it is |
|---|---|
| `grid.csv`, `pairs.csv` | the cases: one row per configuration with its `p_local`, `p_global` |
| `cells_<i>.csv` | raw results of shard i: one row per (rate pair, seed, metric) |
| `quality_grid.csv` | summary per rate pair: delta, 95 % interval, NaN items, `cases` it belongs to |
| `meta.json` | model, dataset sizes, ECC setting |
| `figs/` | the two step 7 figures and the script that makes them (`python3 figs/make_figs.py`) |
| `run.sh` | the launch script used (cases + 4 shards x 2) |

**Numbers** (no-flip baseline: loss 3.680 nats/token, MMLU 27.2 %):

| Hot 4-high stack, no ECC | loss change | NaN windows | MMLU change |
|---|---|---|---|
| C, E, F, global hot / local random (s0–s2) | +0.0054 [0.0001, 0.0128] | 0 / 40 | −0.07 pts (n.s.) |
| G | +0.0043 [0.00001, 0.0114] | 0 / 40 | −0.13 pts (n.s.) |
| interleaved + KV relaxed | +0.0016 [0, 0.0046] (n.s.) | 0 / 40 | −0.13 pts (n.s.) |
| D, local hot / global random (s0–s2) | +0.0008 (n.s.) | 1 / 40 | −0.07 pts (n.s.) |
| all KV cold | 0 | 0 | 0 |

- 8-high stack (100 °C): every configuration exactly 0.
- With 64-bit ECC: 0 of 78 cells outside noise; every output identical to the no-flip run.
- The three random seeds agree to 4 decimals.
