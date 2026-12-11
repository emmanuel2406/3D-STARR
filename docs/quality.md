# Quality grid (workflow step 7)

`stack3d/quality/` measures how much Gemma 2 2B's output changes when bits of its stored KV cache
flip at the rates step 6 predicts (Eq 6). It needs nothing from steps 8 and 9: the rates come from
step 6 (temperatures from step 3, refresh intervals from the controller, read gaps from the step 4a
serving run), and step 10 joins the two.

**Flip model.** Hugging Face transformers, bf16, eager attention (Gemma 2 has no SDPA path). The
context is prefilled; then every stored bit of K and V flips independently with probability
`p_local` on the 13 sliding-window layers and `p_global` on the 13 full-attention layers (the same
split as `local_kv` / `global_kv` in `ranges.csv`); then the rest of the text is fed through the
flipped cache. KV written after the flip is never flipped (rows that are read get rewritten).
The number of flips is the Poisson(bits × p) inverse CDF at a seeded uniform, and the positions
come from a seeded stream; neither depends on p, so a larger rate flips a superset of the bits a
smaller one does. A flip that makes
a NaN or inf is kept.

| Metric | Data | Per item |
|---|---|---|
| `nll` | WikiText-103 test, 40 windows: 6,144 tokens prefilled (local layers keep the last 4,095), 512 scored | mean NLL per token (nats); `quality_grid.csv` also gives perplexity |
| `mmlu`, `mmlu_nll` | MMLU test, 500 questions (fixed seed), 5-shot from dev; examples + question prefilled, then `Answer:` fed through the flipped cache | right letter most likely (0/1); −log P(right letter) |

**Grid.** `quality_grid.py grid` reads step 6's `error_rates.csv` and `refresh_energy.csv`, keeps
the configurations whose refresh keeps up (the rest are not physical), takes the ×1 to ×10
pessimism rates, and puts 0 plus 6 log-spaced rates on each class axis, from the larger of the
lowest rate and about one expected flip per item (below that, an item sees no flip at all) up to
the highest rate. On both FASRC calibration runs:

| Class | Grid |
|---|---|
| local KV | 0, 5.73e-10, 1.37e-8, 3.25e-7, 7.75e-6, 1.85e-4, 4.40e-3 |
| global KV | 0, 3.82e-10, 1.75e-8, 8.02e-7, 3.68e-5, 1.68e-3, 7.72e-2 |

That range sits almost entirely where outputs are NaN (grid1, below). grid3 therefore uses
`--rates 1e-11,2.5e-11,6.3e-11,1.6e-10,4e-10,1e-9` on both axes, chosen from grid1's measured
share of flips that make an inf or NaN (about 1%) so that every cell is expected to have at
most about 2 NaN items. Above 1e-9, grid1 is the record: `lookup` raises there, and step 10
should count such a configuration as a fail.

**Pass rule.** For every cell, the per-item change against the no-flip run (averaged over 3
flip seeds) gets a paired bootstrap 95% CI; `within_noise` = 1 if it contains 0 and no item
produced NaN. Step 10 maps a configuration's `(p_local, p_global)` to a cell with
`quality_grid.lookup`, which rounds each rate up to the next grid point.

```bash
modal run stack3d/modal_app/starr.py::quality_fetch                       # once: datasets -> starr-hf:/quality
python3 stack3d/quality/quality_grid.py grid --step6 STEADY_CHAT/ STEADY_PREFILL/ --out q/
modal volume put starr-runs q/grid.csv /quality/NAME/grid.csv
modal run stack3d/modal_app/starr.py::gpu --cmd "\$PYTHON stack3d/quality/quality_grid.py check --data /data/hf/quality"
# shards I = 0 ... 3, each its own container; a rerun skips finished cells
modal run --detach stack3d/modal_app/starr.py::quality --name NAME --args "--task_id I --num_tasks 4"
modal run stack3d/modal_app/starr.py::cpu --cmd "python stack3d/quality/quality_grid.py summarize --out /data/runs/quality/NAME"
```

| Output | What it holds |
|---|---|
| `grid.csv`, `grid_meta.json` | the rates and the step 6 files they came from |
| `raw/cells_<task>.csv`, `raw/*.npy` | one row per cell × seed × metric (flipped bits, non-finite KV values, NaN items, seconds), per-item values |
| `quality_grid.csv` | **to step 10**: per cell and metric, baseline, mean, delta, CI, `within_noise`, seed spread, perplexity |
| `meta.json` | model revision, library versions, GPU, dataset SHA-256s, eval sizes |

`check` verifies, on the GPU: the cached path gives the same NLL as one forward pass, the no-flip
score repeats exactly, the bits that differ after flipping equal the reported count (sparse and
dense rates), and a larger rate flips a superset. `test_quality.py` covers the flip math, the grid,
the bootstrap and the lookup without a GPU.

**Results, grid3 (`starr-runs:/quality/grid3`, 2026-12-09).** All 49 cells × 3 seeds on 4 A100
containers. Without flips: NLL 2.2564 (perplexity 9.55) on the 40 windows, MMLU 57.0%. Each cell
shows the change against no flips, or `NaN k` when k items gave NaN; `*` = outside noise.

| NLL: p_local \ p_global | 0 | 1e-11 | 2.5e-11 | 6.3e-11 | 1.6e-10 | 4e-10 | 1e-9 |
|---|---|---|---|---|---|---|---|
| 0, 1e-11 | 0 | 0 | 0 | +0.0002 | +0.0018 | +0.0059 * | +0.0165 * |
| 2.5e-11 | 0.0000 * | 0.0000 * | 0 | +0.0003 | +0.0018 | +0.0060 * | +0.0165 * |
| 6.3e-11 | 0 | 0 | 0 | +0.0003 | +0.0018 | +0.0060 * | +0.0165 * |
| 1.6e-10 | NaN 1/40 * | NaN 1/40 * | NaN 1/40 * | NaN 1/40 * | NaN 1/40 * | NaN 1/40 * | NaN 1/40 * |
| 4e-10, 1e-9 | NaN 2/40 * | NaN 2/40 * | NaN 2/40 * | NaN 2/40 * | NaN 2/40 * | NaN 2/40 * | NaN 2/40 * |

| MMLU: p_local \ p_global | 0 … 1.6e-10 | 4e-10 | 1e-9 |
|---|---|---|---|
| 0 … 1.6e-10 | 0 (accuracy unchanged) | NaN 1/500 * | NaN 3/500 * |
| 4e-10 | NaN 1/500 * | NaN 2/500 * | NaN 4/500 * |
| 1e-9 | NaN 6/500 * | NaN 7/500 * | NaN 9/500 * |

- **Passes on both metrics: p_local ≤ 6.3e-11 and p_global ≤ 1.6e-10.** The exceptions are
  (2.5e-11, 0) and (2.5e-11, 1e-11): NLL moves by less than 1e-4 nats, consistently enough
  that the CI excludes 0. The pass rule flags any consistent change; a tolerance would be
  step 10's call.
- **Of the step 6 configurations that keep up and have a non-zero KV rate, about 60% fall in
  the passing region** (2,488 of 4,007 on the chat run, 2,358 of 4,230 on prefill). The rest
  fail: either inside the grid but outside noise or NaN, or above 1e-9. `N12_kz3_h10000`
  config C (1.1e-9 local, 4.0e-8 global) is above the grid.
- Finite flips cost little: up to p_global = 1e-9 (about 100 flips over the 40 windows), NLL
  rises by 0.0165 and nothing goes NaN. Failure comes from the rare flip that makes an inf or
  NaN (0.69% of the 16,184 flips here). At these rates that is a handful of events, so the NaN
  onset (p_local 1.6e-10 on NLL, p_global 4e-10 on MMLU) does not show that one class is more
  fragile than the other.
- Flips and NaN items never decrease as either rate grows, for every seed (the flip count is
  nested). grid2, run with the earlier count, did not have that property.

**Results, grid1 (`starr-runs:/quality/grid1`), the full step 6 range.** 3.2 A100-hours.

| p_local \ p_global | 0 | 3.8e-10 | 1.8e-8 | 8.0e-7 | ≥ 3.7e-5 |
|---|---|---|---|---|---|
| **NLL** 0 | 0 | NaN 1/40 * | NaN 34/40 * | NaN 40/40 * | NaN 40/40 * |
| 5.7e-10 | +0.0050 * | NaN 1/40 * | NaN 34/40 * | NaN 40/40 * | NaN 40/40 * |
| 1.4e-8 | NaN 13/40 * | NaN 13/40 * | NaN 35/40 * | NaN 40/40 * | NaN 40/40 * |
| ≥ 3.3e-7 | NaN 40/40 * | NaN 40/40 * | NaN 40/40 * | NaN 40/40 * | NaN 40/40 * |
| **MMLU** 0 | 0 | −0.0007 | NaN 79/500 * | NaN 495/500 * | NaN 500/500 * |
| 5.7e-10 | NaN 3/500 * | NaN 3/500 * | NaN 80/500 * | NaN 495/500 * | NaN 500/500 * |
| 1.4e-8 | NaN 59/500 * | NaN 59/500 * | NaN 125/500 * | NaN 495/500 * | NaN 500/500 * |
| 3.3e-7 | NaN 443/500 * | NaN 443/500 * | NaN 448/500 * | NaN 498/500 * | NaN 500/500 * |
| ≥ 7.8e-6 | NaN 500/500 * | NaN 500/500 * | NaN 500/500 * | NaN 500/500 * | NaN 500/500 * |

- **bf16 KV does not degrade gracefully; it fails.** 1.1% of flips (112,157 of 10.1 million in
  the cells below 1e6 flips) make a K or V value inf or NaN, and one such value turns every
  later token of that item into NaN through the attention softmax. The items that go NaN are
  the items that received at least one non-finite value. Flips that stay finite are mostly
  harmless: (0, 3.8e-10) moves MMLU accuracy by −0.0007, within noise, although −log P(answer)
  moves by +0.0009, which is outside it.
- **No grid1 point above zero passes on NLL.** Every non-zero cell is outside noise, from
  5.7e-10 (about 1 flip per window) upward; grid3 resolves the region below. Example:
  `N12_kz3_h10000` config C (1.1e-9 local, 4.0e-8 global) rounds up to (1.4e-8, 8.0e-7):
  every item NaN. Configurations with rate 0 pass: on both calibration runs about 89% of the
  KV rates of configurations that keep up are 0 (for example every configuration of
  `N04_kz10_h10000`), at every stack height.
- The chance that an item fails is about 1 − exp(−0.011 · bits · p): for a 6,144-token
  context (4.3e9 KV bits) that is 50% at p ≈ 1.5e-8. Below the grid, step 10 can use that
  expression instead of the lookup.

## Step 7 from the step 6 rates (cases)

Instead of a grid, `cases` tests each configuration at exactly the rates step 6 gives it
(`error_rates.csv`, feasible rows only, ×1 and ×10 pessimism), and `run --ecc 64` models a
single-error-correcting code over 64-bit words: a word with one flipped bit is corrected on
read, only words with two or more flips reach the model. Without `--ecc` the raw model runs
as before.

```bash
python3 stack3d/quality/quality_grid.py cases --step6 STEADY_CHAT/ \
    --designs '^(N04_kz1p5_h5000|N08_kz3_h10000)$' --phases decode --configs C,D,E,F,G --out q/
modal run --detach stack3d/modal_app/starr.py::quality --name NAME --args "--ecc 64"   # or without
```

`quality_grid.csv` then carries a `cases` column naming the configuration(s) of each cell.

**Results, Gemma 3 270M (2026-12-11).** The full run (40 windows, 500 MMLU questions, 3 seeds; C–G and the
five step 9 placements with per-die rates and relaxed KV, on `N04_kz1p5_h5000` at 111 °C and `N08_kz3_h10000`
at 100 °C, with and without 64-bit ECC) is in
[`stack3d/quality/results/gemma3_270m_2026-12-11/`](../stack3d/quality/results/gemma3_270m_2026-12-11/README.md).

What it does not model:
- Flips land once, evenly over the stored KV. Eq 6 is an average per bit read, and the bits really
  at risk are those of KV that sat idle between turns.
- The model is the instruction-tuned `gemma-2-2b-it`, scored without the chat template, so only
  relative changes are meaningful.
- KV is bf16 only (no INT8 / INT4).
- The grid should be rebuilt once step 6 is rerun with `--gpgpusim-config`: the channel count
  changes power and temperatures slightly.
