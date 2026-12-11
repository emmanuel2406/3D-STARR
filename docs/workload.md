# Workload and traces (workflow step 4)

Code in `stack3d/workload/`, written against vLLM 0.33. It runs the real model in vLLM on a GPU;
prompts are random tokens of chosen lengths, because KV traffic depends on token counts, not on
what the tokens say.

## 4a. Serving run → `traffic.csv`, `kv_idle.csv`

```bash
# 1. A multi-turn workload (no GPU needed). Length defaults are placeholders: sweep them.
python3 stack3d/workload/sessions.py --rate 0.5 --duration 120 --think human-mild \
    --max-context 8192 --out workload.jsonl

# 2. Serve it (any CUDA GPU with vLLM installed).
python3 stack3d/workload/serve_trace.py --workload workload.jsonl --out run_dir/ \
    --model google/gemma-2-2b-it --dtype bfloat16
```

- Think-time presets: `human-mild` N(5 s, 2²), `human-rapid` N(1 s, 0.1²), `agent`
  (10 ms – 2 s, covers gaps below a 64 ms refresh cap), `none`, or a spec like `lognormal:3,1`.
- Requests run on a **simulated clock**: a step advances it by the step's measured GPU time, a
  follow-up turn arrives `think_s` after the previous answer, and idle gaps are skipped. Think
  times cost no real time.
- Follow-up turns resend the whole history, so they hit vLLM's prefix cache. That parked KV is
  what the idle times measure.

| File | One row per | Main columns |
|---|---|---|
| `traffic.csv` | engine step (or idle gap) | `t_start_s`, `dt_s`, `phase`, `prefill_tokens`, `decode_seqs`, `weights_read_bytes`, `{local,global}_kv_read_bytes`, `{local,global}_kv_write_bytes`, live / new / reread / evicted block counts, `attn_pairs`, `gpu_energy_j`, `wall_s`, `gpu_energy_total_j` (NVML) |
| `kv_idle.csv` | group of KV blocks unread for more than one step | `class`, `n_blocks`, `bytes`, `idle_s`, `ended_by` (`reread`, `evicted`, `end`) |
| `meta.json` | run | model, KV groups (class, layers, bytes per token), weight bytes, totals |

Only `reread` gaps can turn a bit flip into a wrong answer; `evicted` data was overwritten
before anyone read it.

KV read bytes are an estimate from token and block counts, not a measurement: a step reads
the KV of every live token, the ones it writes included. Global layers read it once and local
(sliding-window) layers once per query head sharing a KV head (`engine_tap.kv_reads`): twice
for Gemma 2 2B (8 query / 4 KV heads), four times for Gemma 3 270M (4 / 1). FlashAttention 2
folds a KV head's query heads into one pass at decode only when there is no sliding window.
That rule comes from the traced decode steps (the two Gemma 2 ones below and
`starr-traces:/trace_gemma3_270m_b1_c2048`) and matches them to the byte; prefill steps were not
traced and are assumed to follow it. Step 9 measures the
real traffic.

`gpu_energy_j` is the change of the GPU's NVML energy counter over one step. The counter
moves about every 65 ms on an A100, so for a 20 ms step it is usually 0 and sometimes a
whole jump: do not read it per step. `gpu_energy_total_j` is the counter's running total at
the end of each step and `wall_s` the wall-clock time; the power model calibrates on
differences of those over a second or more.

## 4b. Trace run → `kernelslist.g`, `*.tracez`, `ranges.csv`

```bash
# Check ranges.csv and the byte counts on any GPU, without the tracer:
python3 stack3d/workload/trace_decode.py --dry-run --batch 2 --context 512 --out dry/

# Real trace (A100 / H100 / H200; build the NVBit tracer once first):
stack3d/scripts/trace_decode.sh ../3D-STARR-traces/gemma2_b16_n4096 --batch 16 --context 4096

# Check the trace against ranges.csv and the predicted byte counts (needs traceDsm):
python3 stack3d/workload/check_trace.py ../3D-STARR-traces/gemma2_b16_n4096 --jobs 16
```

It warms up, then traces exactly one decode step of all layers and writes `ranges.csv` from
the same process, so the addresses match the trace. Local and global KV share one buffer in
vLLM, so KV ranges are classed per block by the group that owns the block at that step. The
script checks its address arithmetic against vLLM's tensors and aborts on a mismatch.

`check_trace.py` looks up every traced memory instruction in `ranges.csv` and prints, per
class, the bytes touched, read and written next to what `step.json` predicted.

**Measured on an A100 80 GB** (FASRC, driver 610.57, NVBit 1.8, vLLM 0.32.0, Gemma 2 2B
bf16), one decode step each, checked with `check_trace.py`:

| | batch 1, context 512 | batch 16, context 4096 |
|---|---|---|
| kernels in the step | 1,478 | 1,530 |
| memory instructions | 38.9 M | 37.7 M |
| time: traced step / whole job | 20 min / 31 min | 37 min / 52 min |
| `.tracez` size | 2.4 GB | 4.5 GB |
| weights read (predicted 5,228,683,776) | 5,228,688,384 | 5,228,757,504 |
| global KV read / `traffic.csv` estimate | 27,475,968 / 27,475,968 | 3,493,068,800 / 3,493,068,800 |
| local KV read / `traffic.csv` estimate | 54,951,936 / 54,951,936 | 6,986,137,600 / 6,986,137,600 |
| KV written per class / estimate | 53,248 / 53,248 | 851,968 / 851,968 |

Weights are read exactly once per step whatever the batch, and every listed weight byte and
every KV token written so far is touched (97.7% of the live KV blocks at batch 1: the last
block is partly filled). Each layer reads the KV of all live tokens, including the token
written in the same step; global layers read it once and local (sliding-window) layers
**twice**, in both traces. Local layers are not cut at the 4,096-token window: they read
every block vLLM still holds, and vLLM drops a block only once all of it is outside the
window. The `traffic.csv` estimate uses exactly this rule (`engine_tap.kv_step_bytes`), so
it equals the traced bytes at both points; the earlier estimate (earlier tokens only, once,
cut at the window) was 2x low for local KV. At batch 16 / context 4096 a step moves 10.5 GB
of KV against 5.2 GB of weights; at batch 1 / context 512 KV is 1.5% of the traffic.

For batches whose prompts do not fit one engine step, `trace_decode.py` raises the
scheduler's token budget (`--max-batched-tokens`, default batch x context) so all
sequences prefill together and reach a full decode step.

In the simulator, both traces have the same shape: 13 kernels of prologue, one local +
global layer pair repeated 13 times (111 kernels at batch 1, 115 at batch 16), and 22
kernels of epilogue (final norm and output layer). `run_trace.py --layer-simulation`
finds this by itself and simulates 146 or 150 kernels instead of all of them. The traces
were made on an A100 (`-binary version = 80`), which the simulator accepts.

### On a Slurm cluster (FASRC)

`stack3d/scripts/trace_job.sbatch` runs either form as a job. It expects one directory
(`STARR_ROOT`) holding `env/` (Python with vLLM), `hf/` (`HF_HOME` with the model) and
`3D-STARR/` (this repo with the tracer built):

```bash
export STARR_ROOT=/path/to/3d-starr
# once, on a login node (the node has no GPU, so force the CUDA builds):
CONDA_OVERRIDE_CUDA=13.3 mamba create -y -p $STARR_ROOT/env -c conda-forge --override-channels \
  python=3.12 "vllm=0.32.0=cuda130*" "pytorch=*=cuda*" "cuda-version=13.3" pytest pip
mamba remove -y -p $STARR_ROOT/env --force torchaudio   # needs a newer glibc than Rocky 8 has
module load gcc/13.2.0 cuda/13.3.1
(cd $STARR_ROOT/3D-STARR/accel-sim-framework/util/tracer_nvbit && ./install_nvbit.sh && \
  CXX=g++ make -C tracer_tool && make -C tracer_tool/traces-processing && make -C others/traceDsm_tool)

sbatch -A <account> -p gpu -o $STARR_ROOT/logs/%x-%j.out \
  --export=ALL,OUT=$STARR_ROOT/runs/b1_c512,ARGS="--batch 1 --context 512" \
  stack3d/scripts/trace_job.sbatch            # add DRY=1 to skip NVBit
```

Things that bit on FASRC: pip has no `llguidance` wheel for glibc 2.28 (use conda-forge);
conda picks CPU builds of PyTorch on a login node unless `CONDA_OVERRIDE_CUDA` is set;
vLLM's sampler compiles a Triton helper that needs `cuda.h` and `ptxas` (the job loads the
`cuda` module); `others/torch_hook/run.sh` sets `SPINLOCK_HANDLING_MODE=2`, which segfaults
the tracer unless a spinlock-detection pass was run first (`trace_decode.sh` sets it to 0).

Tests: `python3 -m pytest stack3d/tests/py/test_workload.py` (no GPU, no vLLM).
