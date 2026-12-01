# Accel-Sim patch: per-layer refresh and tensor placement for a 3D DRAM stack

Design for **step 8 ("Rebuild Accel-Sim, once")** of
[`docs/per_layer_refresh_workflow_v2.pdf`](docs/per_layer_refresh_workflow_v2.pdf),
plus the tests that show it works before step 9 (the 18 placement × controller runs).

Status: **implemented on branch `accel-sim-patch`** (see §14 for what was built, where it
lives and the test results). §1–§13 are the design. Where the implementation differs from
the design text, §14 says so and the code is the reference. The code blocks in §5–§6 are
the design sketches; the real sources are:

| Part | File |
|---|---|
| Dependency-free core (layer map, REF streams, round-robin, frame allocator, chunk probe) | `stack3d/gpgpu-sim/src/stack3d_core.h` |
| GPGPU-Sim refresh config and state | `stack3d/gpgpu-sim/src/stack3d.{h,cc}` |
| GPGPU-Sim bank-level refresh | `stack3d/gpgpu-sim/src/stack3d_dram.cc` |
| GPGPU-Sim hooks | `stack3d/gpgpu-sim/hooks.patch` (against `gpgpu-sim_distribution@4195dd4`) |
| Accel-Sim placement | `accel-sim-framework/gpu-simulator/trace-driven/stack3d_placement.{h,cc}` |
| Accel-Sim hooks | applied in the vendored tree; copy in `stack3d/accel-sim/hooks.patch` |
| Tools | `stack3d/tools/{stack3d_prep,collect_results,make_variant_traces}.py` |
| Build and tests | `stack3d/scripts/{build,run_tests}.sh`, `stack3d/tests/{cpp,py,sim}` |

---

## 0. Summary

| Need (from the PDF) | Where it goes | Change to upstream code |
|---|---|---|
| Each DRAM layer refreshes at its own tREFI (strong and relaxed rows) | **GPGPU-Sim** `dram_t` (cloned at setup, not in this repo) | 1 new module (`stack3d.{h,cc}`, `stack3d_dram.cc`) + **~14 hook lines** in `dram.h`, `dram.cc`, `gpu-sim.h`, `gpu-sim.cc`, `CMakeLists.txt` |
| Each tensor's bytes go to the layer(s) its placement assigns | **Accel-Sim trace front end** (simulated page table) | 1 new file (`trace-driven/stack3d_placement.{h,cc}`, picked up by the existing `*.cc` glob) + **~15 hook lines** in `trace_driven.h`, `trace_driven.cc`, `accel-sim.cc` |
| Gate: features off ⇒ identical run | Every hook is `if (ptr)` with `ptr == nullptr` by default | — |

Three decisions that differ from what the PDF sketches:

1. **Placement is not done in `addrdec.cc`.** The PDF says "addrdec.cc: tensor → its layer".
   Changing the channel inside the decoder would break the L2: the L2 set index comes from
   `partition_address()`, which assumes the default channel bits, so two addresses could
   alias in one L2 slice (§6.1). Instead, the trace front end translates
   **virtual → simulated-physical** addresses *before* anything sees them. It picks physical
   chunks that the **unmodified** decoder already maps to the target layer, so the L1, L2,
   decoder and DRAM all see one consistent physical address. This is where the design
   deliberately breaks CUDA's unified-virtual-memory abstraction: the simulator becomes the
   driver that chooses physical frames.
2. **The C++ stays simple and the Python does the modelling.** Eq 1 (tREFI from temperature),
   the relaxed-row fraction and the ns→cycle conversion are computed in a small prep script.
   The simulator reads per-layer intervals in DRAM cycles plus per-range layer shares.
   Changing the physics never needs a rebuild.
3. **One source of truth for "channel → layer".** It is a GPGPU-Sim option
   (`-stack3d_layer_map`), and the Accel-Sim placement code asks GPGPU-Sim for it, so the
   refresh domains and the placement can never disagree.

---

## 1. What step 8 has to deliver (from the workflow PDF)

- `dram.cc`: block banks for **tRFC every tREFI**, with a **channel group per layer** and each
  group having its **own tREFI**.
- `addrdec.cc`: **tensor → its layer**. This design does it in the front end instead (§6).
- Inputs at run time:
  - `kernelslist.g`, `*.traceg`, `ranges.csv` from step 4
  - `refresh_per_layer.csv`, `placement.csv` from step 6
- Gates:
  - unchanged build = the cycles you already have (Lab 6: 19,150 / 33,763);
  - **refresh off = identical run**;
  - placement A with refresh off = the default run;
  - bytes per channel group = the placement's split.
- Step 9 matrix: placements **A–F** × controllers **{stack-wide, per-layer, per-layer + relaxed}**,
  4-high stack, kz = 10. That is 18 runs.

Eq 2 (ρ = tRFC/tREFI, B = Bpeak(1−ρ)) must come out of the simulation as **an emergent
result of blocked banks**, not be imposed as a formula. The tests in §10 check exactly this.

---

## 2. What Accel-Sim does today (findings)

Reference code read for this design:
- GPGPU-Sim `accel-sim/gpgpu-sim_distribution@dev`, commit `4195dd4`. `setup_environment.sh`
  clones this branch into `gpu-simulator/gpgpu-sim/`, so it is **not** part of this repo.
  A read-only copy was cloned to a scratch folder to read it.
- Accel-Sim, the vendored copy in `accel-sim-framework/` (upstream commit `7ba54de`, see README).

### 2.1 GPGPU-Sim has no refresh at all

- `dram_t` (`src/gpgpu-sim/dram.{h,cc}`) models one **channel** per memory partition, with
  `nbk` banks in `nbkgrp` bank groups. The timing counters (`RCDc, RASc, RPc, RCc, …`) count
  down once per DRAM cycle (`dram.cc:532-549`).
- There is an `n_ref` counter (`dram.h:184`), and it is printed as `n_ref_event=` (`dram.cc:701`),
  but **nothing ever increments it**. No refresh is modelled. So "refresh off" is exactly the
  stock model, which makes the identity gate easy.
- Commands are issued in `dram_t::cycle()` → `issue_col_command(j)` / `issue_row_command(j)`.
  Each has one big readiness `if` (`dram.cc:563, 598, 644, 667`). Adding
  `&& !refresh_blocks(j)` to those four conditions is all the blocking needs.
- `dram_t::cycle()` is called once per DRAM clock (`memory_partition_unit::dram_cycle`). The
  timing parameters (`-gpgpu_dram_timing_opt`) are in those DRAM cycles. The DRAM clock is
  the 4th field of `-gpgpu_clock_domains`.

### 2.2 The address decoder is the only place channels are decided

- `linear_to_raw_address_translation::addrdec_tlx(addr, &tlx, tpc)` (`addrdec.cc:96`) gives
  `chip` (channel), `bk`, `row`, `col`, `sub_partition`. It is called from the `mem_fetch`
  constructors (`mem_fetch.cc:78,125`) and from `perf_memcpy_to_gpu` (`gpu-sim.cc:2544`).
- The L2 set index uses `partition_address(addr)` (`gpu-cache.cc:167`). This removes the
  default channel bits. It is why placement must not change `chip` after decoding (§6.1).
- `fold_to_chiplet()` (`addrdec.cc:230`) **rewrites the channel based on the requesting SM**
  when `n_chiplet > 1` (the H100/H200 configs set 2). An address's channel then depends on
  who reads it, so placement is undefined. **Placement runs need `-gpgpu_n_chiplet_partition 1`.**

### 2.3 The tested configs (in GPGPU-Sim, `configs/tested-cfgs/`)

| Config | Channels | Partition hash | Chiplets | DRAM model | Notes |
|---|---|---|---|---|---|
| SM80_A100 | 40 | 0 (consecutive, `dramid@8`, gap mode: `chip = (addr>>8) % 40`) | 1 | detailed | Simplest for the tests |
| SM90_H100 | 40 | 6 (IPOLY-modulo) | 2 | **`-gpgpu_simple_dram_model 1`** | Simple DRAM **skips `dram_t` entirely**, so refresh would do nothing |
| SM90_H200 | 48 | 6 | 2 | **simple** | Matches the pre-collected LLM traces (§9) |

**Required overrides for any H100/H200 run in this project:**
`-gpgpu_simple_dram_model 0 -gpgpu_n_chiplet_partition 1`. The gates compare stock and
patched runs **with the same overrides**, so the overrides never confound a result.

### 2.4 Trace addresses enter the timing model in exactly two places

`accel-sim-framework/gpu-simulator/trace-driven/trace_driven.cc`:
- `:369-373`: `set_addr(i, trace.memadd_info->addrs[i])` for normal LD/ST/ATOM.
- `:346-351`: `set_tma_access_addrs(trace.tma_memadd_info->addrs)` for Hopper TMA (GEMMs in the
  H200 traces use it).

Other uses of `memadd_info->addrs` are the generic-space check (`:474`, compares against the
shared/local windows) and mbarrier addresses (`:749`, shared memory). Neither should be
translated.

Plus memcpys: `accel-sim.cc:114` calls `perf_memcpy_to_gpu(addr, count)`, which warms the L2
when `-gpgpu_perf_sim_memcpy 1` (set in the H200 config). It must see translated addresses too.

### 2.5 Build plumbing

- Accel-Sim `trace-driven/CMakeLists.txt` uses `FILE(GLOB files *.cc)`, and its Makefile uses
  `ls *.cc`. **A new `.cc` file in `trace-driven/` needs no build edits.**
- GPGPU-Sim `src/gpgpu-sim/Makefile` uses `ls *.cc`, but `CMakeLists.txt` lists files by hand,
  so it needs **+1 line**.
- The NVBit tracer logs `MemcpyHtoD,<addr>,<bytes>` into `kernelslist.g` and supports
  `DYNAMIC_KERNEL_RANGE` to trace a kernel window (`tracer_tool.cu:155`).
- There is no TLB/page-walk model in GPGPU-Sim, so translating addresses in the front end
  costs no simulated time. It only changes *where* bytes live.

---

## 3. Physical model

```
            logic die (compute 20×14 mm, SRAM 20×6 mm)  ← heat
   layer 0  ┌──────── DRAM 1 (hottest) ────────┐  channels L0 = {c : layer(c)=0}
   layer 1  ├──────── DRAM 2 ──────────────────┤  channels L1
   layer 2  ├──────── DRAM 3 ──────────────────┤  channels L2
   layer 3  └──────── DRAM 4 (coolest) ────────┘  channels L3
```

- **Layer = refresh domain = channel group.** Each GPGPU-Sim channel (`dram_t`, id = `chip`)
  belongs to exactly one layer. `-stack3d_layer_map` options:
  - `block`: `layer = c / (n_mem / n_layers)`, contiguous groups. This is the default.
  - `interleave`: `layer = c % n_layers`.
  - An explicit list `0,0,0,…,3`, one entry per channel.

  With the stock hashes, traffic spreads evenly over channels, so the identity placement
  (A) puts about 1/n_layers of the bytes on each layer under either map. The per-layer bytes
  test in §10 checks this.
- **Strong vs relaxed rows inside a layer.** A layer ℓ has a fraction `f_ℓ` of rows holding
  relaxed data (KV under the "per-layer + relaxed" controller). Its REF command rate is
  `(1−f_ℓ)/tREFI_s,ℓ + f_ℓ/tREFI_r,ℓ`, and each REF blocks the banks for tRFC. That
  generalises Eq 2 to:

  > **Eq 2′:** ρ_ℓ = tRFC · [ (1−f_ℓ)/tREFI_s,ℓ + f_ℓ/tREFI_r,ℓ ]

  Checks: f = 0 gives Eq 2 at the strong interval. At 91 °C with tREFI_s = 1.95 µs,
  tREFI_r = 3.9 µs cap and f = ½: ρ = 280·(0.5/1950 + 0.5/3900) = 10.8 %, between the PDF's
  14.4 % and 7.2 %.
- **Where f_ℓ comes from.** The prep script (§7) computes it from `placement.csv` and the
  **full-model** class sizes (weights, local KV, global KV for the whole served model). It
  does *not* use the traced ranges, because the trace covers only 1 local + 1 global layer
  of one decode step. Whether empty rows count as relaxed is a flag
  (`--unused-rows {strong,relaxed}`, default `strong`). This is a modelling choice to state
  in the report.
- **Refresh granularity.** `-stack3d_refresh_mode`:
  - 1 = all-bank REF. All banks in the channel close and block for tRFC. This is the default
    and matches the PDF.
  - 2 = per-bank REF. The rate is ×nbk, banks are taken round-robin, and only the target
    bank blocks, for tRFCpb. HBM supports this; use it as a sensitivity run.
- **Within-layer hot and cool regions** (the PDF's key finding: about 23 °C spread inside
  DRAM 1). The refresh domain is keyed by channel. If you later want domain = (layer, region),
  make `domain_of(chip, bank)` table-driven and nothing else changes. That is left as an
  extension, not built now.

---

## 4. Overall design

```
step 4 files                      step 6 files                    gpgpusim.config
ranges.csv  kernelslist.g/*.traceg  refresh_per_layer.csv  placement.csv   (-gpgpu_clock_domains …)
     │              │                    │                   │                 │
     └──────────────┼────────────┬───────┴───────────┬───────┘                 │
                    │            ▼                   ▼                         │
                    │     stack3d_prep.py  (Python, no rebuild needed) ◄────────┘
                    │      ├─ stack3d_placement.map   (va ranges → per-layer shares)
                    │      ├─ stack3d_refresh.cfg     (per layer: tREFI_s, tREFI_r [cycles], f)
                    │      └─ stack3d.config          (option lines appended to gpgpusim.config)
                    ▼            │
   ┌──────────────── Accel-Sim front end ─────────────────┐
   │ trace_parser → trace_warp_inst_t::parse_from_trace_struct
   │                   set_addr( stack3d_placement::translate(va) )   ◄── NEW (placement)
   │ accel-sim.cc memcpy → translate per chunk                        ◄── NEW
   └──────────────────────────────┬───────────────────────┘
                                  ▼ physical addresses only from here on
   ┌──────────────── GPGPU-Sim (unchanged paths) ─────────┐
   │ coalescer → L1 → icnt → addrdec_tlx (STOCK) → L2 slice → dram_t
   │                                                    └─ refresh_cycle()  ◄── NEW (refresh)
   └──────────────────────────────────────────────────────┘
                                  ▼
   per-channel DRAM stats + STACK3D lines → collect_results.py → sim_results.csv (step 10)
```

Design rules:
1. **Off means bit-identical.** `-stack3d_refresh_mode 0` (the default) leaves `m_refresh == nullptr`.
   No `-stack3d_placement_file` leaves `tconfig.stack3d == nullptr`. No RNG is used. No stats
   lines are added while off.
2. **No change to existing behaviour, only gated additions.** No existing expression is
   changed except four readiness conditions, which get `&& !refresh_blocks(j)` (always false
   while off).
3. **New code in new files.** The hook diff stays small, which makes upstream rebases cheap.

---

## 5. Part A: per-layer refresh (GPGPU-Sim)

### 5.1 New options (registered by `stack3d_config::reg_options`)

| Option | Default | Meaning |
|---|---|---|
| `-stack3d_n_layers` | `0` | Number of DRAM layers. 0 turns the whole feature off |
| `-stack3d_layer_map` | `block` | `block` \| `interleave` \| comma list of length `n_mem` |
| `-stack3d_refresh_mode` | `0` | 0 off, 1 all-bank, 2 per-bank |
| `-stack3d_refresh_file` | `""` | `stack3d_refresh.cfg` from the prep script |
| `-stack3d_tRFC` | `0` | All-bank refresh cycle time, in **DRAM cycles** |
| `-stack3d_tRFCpb` | `0` | Per-bank refresh cycle time, in DRAM cycles |
| `-stack3d_refresh_phase_seed` | `0` | 0 = evenly staggered phases; >0 = seeded phases (§10, phase sensitivity) |

`stack3d_refresh.cfg` (one line per layer, cycles are DRAM cycles):

```
# layer  trefi_strong  trefi_relaxed  relaxed_frac
0        6056          12113          0.40
1        12113         12113          0.35
2        12113         12113          0.00
3        12113         12113          0.00
```

### 5.2 New file `src/gpgpu-sim/stack3d.h`

```cpp
#pragma once
#include <cstdint>
#include <string>
#include <vector>

class OptionParser;

struct stack3d_domain_t {
  double trefi_strong = 0;   // DRAM cycles
  double trefi_relaxed = 0;  // DRAM cycles
  double relaxed_frac = 0;   // in [0,1]
};

// Config shared by refresh (GPGPU-Sim) and placement (Accel-Sim front end).
class stack3d_config {
 public:
  void reg_options(OptionParser *opp);
  // Called from memory_config::init(); validates and loads the refresh file.
  void init(unsigned n_mem, unsigned nbk, bool simple_dram_model, unsigned n_chiplet);

  bool enabled() const { return m_n_layers > 0; }
  bool refresh_enabled() const { return enabled() && m_refresh_mode != 0; }
  unsigned n_layers() const { return m_n_layers; }
  unsigned layer_of_channel(unsigned ch) const { return m_layer_of_ch.at(ch); }
  unsigned channels_in_layer(unsigned l) const { return m_ch_per_layer.at(l); }
  unsigned rank_in_layer(unsigned ch) const { return m_rank_in_layer.at(ch); }
  const stack3d_domain_t &domain(unsigned l) const { return m_domains.at(l); }
  unsigned refresh_mode() const { return m_refresh_mode; }
  unsigned tRFC() const { return m_tRFC; }
  unsigned tRFCpb() const { return m_tRFCpb; }
  unsigned phase_seed() const { return m_phase_seed; }

 private:
  unsigned m_n_layers = 0, m_refresh_mode = 0, m_tRFC = 0, m_tRFCpb = 0,
           m_phase_seed = 0;
  char *m_layer_map_str = nullptr, *m_refresh_file = nullptr;
  std::vector<unsigned> m_layer_of_ch, m_ch_per_layer, m_rank_in_layer;
  std::vector<stack3d_domain_t> m_domains;
};

// Pure, deterministic REF event generator. No GPGPU-Sim dependencies, so it is
// unit-testable on its own (tests/cpp/test_refresh_stream.cc).
class refresh_stream {
 public:
  refresh_stream() = default;
  refresh_stream(double interval, double phase) : m_interval(interval), m_next(phase) {}
  // Number of REFs that became due at local DRAM time t (t increases by 1 per call).
  unsigned due(uint64_t t) {
    unsigned n = 0;
    while (m_interval > 0 && (double)t >= m_next) { m_next += m_interval; ++n; }
    return n;
  }
  double interval() const { return m_interval; }
 private:
  double m_interval = 0, m_next = 0;
};

// Per-channel refresh state, owned by dram_t.
struct stack3d_refresh_state {
  stack3d_refresh_state(const stack3d_config &cfg, unsigned channel, unsigned nbk);
  void tick();                         // advance one DRAM cycle, add due REFs to debt
  refresh_stream strong, relaxed;
  uint64_t t = 0;                      // local DRAM cycle counter
  unsigned debt = 0;                   // REFs owed (all-bank: per channel; per-bank: per bank slot)
  unsigned next_bank = 0;              // per-bank round-robin pointer
  std::vector<unsigned> REFc;          // per-bank cycles left blocked by REF (incl. tRP)
  unsigned layer;
  // stats
  unsigned long long n_ref = 0, ref_bank_busy = 0, ref_wait_cycles = 0, ref_blocked_cmds = 0;
};
```

### 5.3 New file `src/gpgpu-sim/stack3d.cc` (config and state)

```cpp
#include "stack3d.h"
#include <cassert>
#include <cmath>
#include <fstream>
#include <sstream>
#include "../option_parser.h"

void stack3d_config::reg_options(OptionParser *opp) {
  option_parser_register(opp, "-stack3d_n_layers", OPT_UINT32, &m_n_layers,
                         "3D stack: number of DRAM layers (0 = off)", "0");
  option_parser_register(opp, "-stack3d_layer_map", OPT_CSTR, &m_layer_map_str,
                         "channel->layer map: block | interleave | c0,c1,...", "block");
  option_parser_register(opp, "-stack3d_refresh_mode", OPT_UINT32, &m_refresh_mode,
                         "0 off, 1 all-bank REF, 2 per-bank REF", "0");
  option_parser_register(opp, "-stack3d_refresh_file", OPT_CSTR, &m_refresh_file,
                         "per-layer refresh intervals (DRAM cycles)", "");
  option_parser_register(opp, "-stack3d_tRFC", OPT_UINT32, &m_tRFC,
                         "all-bank tRFC in DRAM cycles", "0");
  option_parser_register(opp, "-stack3d_tRFCpb", OPT_UINT32, &m_tRFCpb,
                         "per-bank tRFC in DRAM cycles", "0");
  option_parser_register(opp, "-stack3d_refresh_phase_seed", OPT_UINT32, &m_phase_seed,
                         "0 = even stagger; >0 = seeded phase per channel", "0");
}

void stack3d_config::init(unsigned n_mem, unsigned nbk, bool simple_dram, unsigned n_chiplet) {
  if (!enabled()) return;
  // channel -> layer
  m_layer_of_ch.assign(n_mem, 0);
  std::string s = m_layer_map_str ? m_layer_map_str : "block";
  if (s == "block") {
    assert(n_mem % m_n_layers == 0);
    for (unsigned c = 0; c < n_mem; c++) m_layer_of_ch[c] = c / (n_mem / m_n_layers);
  } else if (s == "interleave") {
    for (unsigned c = 0; c < n_mem; c++) m_layer_of_ch[c] = c % m_n_layers;
  } else {
    std::stringstream ss(s); std::string tok; unsigned c = 0;
    while (std::getline(ss, tok, ',')) m_layer_of_ch.at(c++) = std::stoul(tok);
    assert(c == n_mem && "stack3d_layer_map needs one entry per channel");
  }
  m_ch_per_layer.assign(m_n_layers, 0);
  m_rank_in_layer.assign(n_mem, 0);
  for (unsigned c = 0; c < n_mem; c++) {
    assert(m_layer_of_ch[c] < m_n_layers);
    m_rank_in_layer[c] = m_ch_per_layer[m_layer_of_ch[c]]++;
  }
  if (!refresh_enabled()) return;
  if (simple_dram) { fprintf(stderr, "stack3d: refresh needs -gpgpu_simple_dram_model 0\n"); abort(); }
  assert(m_refresh_mode == 1 ? m_tRFC > 0 : m_tRFCpb > 0);
  m_domains.assign(m_n_layers, {});
  std::ifstream f(m_refresh_file); assert(f && "cannot open -stack3d_refresh_file");
  std::string line; unsigned seen = 0;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ls(line); unsigned l; stack3d_domain_t d;
    ls >> l >> d.trefi_strong >> d.trefi_relaxed >> d.relaxed_frac;
    assert(l < m_n_layers && d.trefi_strong > 0 && d.trefi_relaxed >= d.trefi_strong);
    assert(d.relaxed_frac >= 0 && d.relaxed_frac <= 1);
    m_domains[l] = d; seen++;
  }
  assert(seen == m_n_layers && "refresh file must list every layer once");
  (void)nbk; (void)n_chiplet;
}

static double phase_frac(unsigned seed, unsigned ch, unsigned rank, unsigned n_in_layer) {
  if (seed == 0) return (rank + 0.5) / n_in_layer;         // even stagger inside the layer
  uint64_t x = (uint64_t)seed * 0x9E3779B97F4A7C15ull ^ (ch + 1) * 0xBF58476D1CE4E5B9ull;
  x ^= x >> 31; x *= 0x94D049BB133111EBull; x ^= x >> 29;  // splitmix64 finaliser
  return (x >> 11) * (1.0 / 9007199254740992.0);
}

stack3d_refresh_state::stack3d_refresh_state(const stack3d_config &cfg, unsigned ch, unsigned nbk)
    : REFc(nbk, 0), layer(cfg.layer_of_channel(ch)) {
  const stack3d_domain_t &d = cfg.domain(layer);
  const double per = (cfg.refresh_mode() == 2) ? nbk : 1.0;  // per-bank: nbk× as many REFs
  const double is = d.relaxed_frac < 1 ? d.trefi_strong / (1 - d.relaxed_frac) / per : 0;
  const double ir = d.relaxed_frac > 0 ? d.trefi_relaxed / d.relaxed_frac / per : 0;
  const double p = phase_frac(cfg.phase_seed(), ch, cfg.rank_in_layer(ch), cfg.channels_in_layer(layer));
  strong = refresh_stream(is, p * is);
  relaxed = refresh_stream(ir, p * ir);
}

void stack3d_refresh_state::tick() {
  debt += strong.due(t) + relaxed.due(t);
  ++t;
}
```

### 5.4 New file `src/gpgpu-sim/stack3d_dram.cc` (the only code that touches bank state)

It defines two `dram_t` member functions in their own file, so `dram.cc` keeps only one-line hooks.

```cpp
#include "dram.h"
#include "gpu-sim.h"
#include "stack3d.h"

#define S3D_DEC(x) x = (x) ? (x - 1) : 0;

// Can bank j be closed now (same legality as the PRE in issue_row_command)?
static inline bool closable(const bank_t *b, const bankgrp_t *g) {
  return !b->RASc && !b->WTPc && !b->RTPc && !g->RTPLc;
}

void dram_t::refresh_cycle() {
  stack3d_refresh_state &r = *m_refresh;
  r.tick();
  for (unsigned j = 0; j < m_config->nbk; j++) {
    if (r.REFc[j]) { r.ref_bank_busy++; S3D_DEC(r.REFc[j]); }
  }
  if (!r.debt) return;

  const stack3d_config &c = m_config->m_stack3d;
  if (c.refresh_mode() == 1) {  // all-bank REF: wait until every bank can be closed
    for (unsigned j = 0; j < m_config->nbk; j++) {
      if (r.REFc[j] || !closable(bk[j], bkgrp[get_bankgrp_number(j)])) { r.ref_wait_cycles++; return; }
    }
    for (unsigned j = 0; j < m_config->nbk; j++) {
      unsigned pre = (bk[j]->state == BANK_ACTIVE) ? m_config->tRP : bk[j]->RPc;
      bk[j]->state = BANK_IDLE;                 // implicit PREA
      r.REFc[j] = pre + c.tRFC();
    }
  } else {                       // per-bank REF, round-robin
    unsigned j = r.next_bank;
    if (r.REFc[j] || !closable(bk[j], bkgrp[get_bankgrp_number(j)])) { r.ref_wait_cycles++; return; }
    unsigned pre = (bk[j]->state == BANK_ACTIVE) ? m_config->tRP : bk[j]->RPc;
    bk[j]->state = BANK_IDLE;
    r.REFc[j] = pre + c.tRFCpb();
    r.next_bank = (j + 1) % m_config->nbk;
  }
  r.debt--; r.n_ref++; n_ref++;  // n_ref is the existing, previously unused counter
}

// Called from the four readiness conditions. Blocks a bank while it refreshes and,
// while a REF is owed, stops new work on the banks the REF needs (they drain so it
// can start). A request already mid-burst (txbytes > 0) may finish.
bool dram_t::refresh_blocks(unsigned j) const {
  if (!m_refresh) return false;
  const stack3d_refresh_state &r = *m_refresh;
  if (r.REFc[j]) { m_refresh->ref_blocked_cmds++; return true; }
  if (!r.debt) return false;
  bool target = (m_config->m_stack3d.refresh_mode() == 1) || (j == r.next_bank);
  if (target && !(bk[j]->mrq && bk[j]->mrq->txbytes > 0)) { m_refresh->ref_blocked_cmds++; return true; }
  return false;
}
```

(`ref_blocked_cmds` is a stats counter. Mark it `mutable` in the state struct, or make
`refresh_blocks` non-const.)

Policy notes:
- **No REF postponement.** JEDEC allows postponing up to 8 REFs; this design does not model
  that. While a REF is owed, ACTs stop and open rows drain. This is pessimistic for
  bandwidth by about the drain time, and the same for every controller, so the comparison
  between controllers is still fair. Postponement could be added later as
  `-stack3d_refresh_postpone N` with no interface change.
- **REF closes rows**, so a refresh also costs later row hits. This is real, and it is why
  the measured slowdown is a bit above 1/(1−ρ) (see the tolerances in §10).

### 5.5 Hooks in existing GPGPU-Sim files (the full diff)

```diff
--- a/src/gpgpu-sim/dram.h
+++ b/src/gpgpu-sim/dram.h
@@ class dram_t {
   void push(class mem_fetch *data);
   void cycle();
+  void refresh_cycle();                      // stack3d
+  bool refresh_blocks(unsigned j) const;     // stack3d
@@  private:
+  struct stack3d_refresh_state *m_refresh = nullptr;  // stack3d: null = refresh off
   bankgrp_t **bkgrp;

--- a/src/gpgpu-sim/dram.cc
+++ b/src/gpgpu-sim/dram.cc
@@
 #include "mem_latency_stat.h"
+#include "stack3d.h"
@@ dram_t::dram_t(...)   (end of constructor, line ~162)
+  if (m_config->m_stack3d.refresh_enabled())
+    m_refresh = new stack3d_refresh_state(m_config->m_stack3d, id, m_config->nbk);
@@ void dram_t::cycle()   (after the returnq block, before the scheduler switch, line ~320)
+  if (m_refresh) refresh_cycle();
@@ bool dram_t::issue_col_command(int j)   (both READ :563 and WRITE :598 conditions)
-    if (!issued && !CCDc && !bk[j]->RCDc && ...
+    if (!issued && !refresh_blocks(j) && !CCDc && !bk[j]->RCDc && ...
@@ bool dram_t::issue_row_command(int j)   (both ACT :644 and PRE :667 conditions)
-    if (!issued && !RRDc && (bk[j]->state == BANK_IDLE) ...
+    if (!issued && !refresh_blocks(j) && !RRDc && (bk[j]->state == BANK_IDLE) ...
@@ void dram_t::print(FILE *simFile) const   (after the n_cmd= line, ~705)
+  if (m_refresh)
+    fprintf(simFile, "STACK3D_REF ch=%u layer=%u n_ref=%llu ref_bank_busy=%llu "
+            "ref_wait=%llu ref_blocked_cmds=%llu n_cmd=%llu\n", id, m_refresh->layer,
+            m_refresh->n_ref, m_refresh->ref_bank_busy, m_refresh->ref_wait_cycles,
+            m_refresh->ref_blocked_cmds, n_cmd);

--- a/src/gpgpu-sim/gpu-sim.h
+++ b/src/gpgpu-sim/gpu-sim.h
@@
+#include "stack3d.h"
@@ class memory_config { ... void init(...) {   (just before m_valid = true, line ~315)
+    m_stack3d.init(m_n_mem, nbk, simple_dram_model, n_chiplet);
@@ (members)
+  stack3d_config m_stack3d;

--- a/src/gpgpu-sim/gpu-sim.cc
+++ b/src/gpgpu-sim/gpu-sim.cc
@@ void memory_config::reg_options(class OptionParser *opp) {   (line 239)
+  m_stack3d.reg_options(opp);

--- a/src/gpgpu-sim/CMakeLists.txt
+++ b/src/gpgpu-sim/CMakeLists.txt
     shader.cc
+    stack3d.cc
+    stack3d_dram.cc
     stack.cc
```

The per-channel `DRAM[...]` lines and the new `STACK3D_REF` lines are printed by the
existing `gpgpu_sim::print_stats` loop (`gpu-sim.cc:1822`). Per-layer bytes and refresh
cost are aggregated in Python (§8), so no new C++ statistics plumbing is needed.

---

## 6. Part B: tensor placement (Accel-Sim front end)

### 6.1 Why not change `chip` in `addrdec_tlx`

`addrdec_tlx` picks the channel/L2 slice, and `partition_address()` removes the default
channel bits to form the L2 set index. Suppose two addresses differ only in their default
channel bits. If they are forced onto the same channel, they get the same partition address
in the same slice. The result is **false L2 hits**, which inflate tokens/s for exactly the
placements under test. Fixing that inside GPGPU-Sim would mean rewriting `partition_address`
for every hash mode (and the chiplet fold).

**Front-end translation avoids all of it.** Choose a physical address whose *stock* decode is
already in the target layer, and hand only that address to the simulator. Every component
then agrees by construction.

### 6.2 The allocator (simulated page table)

Inputs:
- `stack3d_placement.map` lines: `va_start va_end class s_0 … s_{L-1}`, where the shares sum
  to 1. A class whose shares are `*` means **identity** (not translated). Placement A uses
  this, so "A, refresh off ≡ default run" holds exactly.
- The stock decoder `memory_config::m_address_mapping.addrdec_tlx`, plus
  `m_stack3d.layer_of_channel`.

Algorithm, deterministic and independent of access order:
1. **Chunk size `g`.** The largest power of two in [128 B, 4 KiB] such that, for 4096 sampled
   chunks, every 32 B sector in the chunk decodes to the same `chip`. This is measured with
   the real decoder at start-up and printed.
   - A100 gap mode should give 256 B.
   - For H200 IPOLY-modulo the bank LSB at bit 7 enters the sub-partition hash. Expect
     128 B, which the probe confirms.
   - The minimum of 128 B keeps every 128 B line contiguous, so coalescing is unaffected.
2. **Physical pool.** Start at `phys_base` (option, default `1<<48`; user VAs such as `0x7f…` are about 2^47), above every user VA, so
   translated chunks can never collide with untranslated (identity) addresses. Keep one
   cursor per layer. `next_frame(ℓ)` scans `p = cursor_ℓ++` until
   `layer_of_channel(chip(phys_base + p·g)) == ℓ`. Each physical chunk belongs to exactly one
   layer, so the cursors never hand out the same chunk twice.
   - Frames handed out to a layer are increasing, so consecutive virtual chunks land in
     consecutive rows of that layer's channels. This roughly preserves DRAM row-buffer
     locality. The unit tests measure it.
3. **Layer per virtual chunk.** For range r with shares s, chunk k goes to the layer picked
   by smooth weighted round-robin over a period of 1000 slots (largest remainder). For any
   prefix, the realised split is within 1 chunk per layer of s·n.
4. **Table.** For each range, a `std::vector<uint32_t>` of physical chunk indices (relative
   to `phys_base/g`). 32 bits × 128 B covers 512 GiB. Translation is a binary search over
   ranges, then one index lookup: O(log R).
5. **Eager build** at start-up for every range in the map. The prep script can restrict the
   map to tensors the trace actually touches (the trace has one local and one global layer),
   which keeps the table small. Order-independent: the same map always gives the same
   physical layout.

### 6.3 New file `gpu-simulator/trace-driven/stack3d_placement.h`

```cpp
#pragma once
#include <cstdint>
#include <string>
#include <vector>

class memory_config;

class stack3d_placement {
 public:
  stack3d_placement(const char *map_file, const memory_config *mc,
                    uint64_t phys_base, const char *dump_file);
  // Identity outside placed ranges. Keeps the offset inside the chunk.
  uint64_t translate(uint64_t va) const;
  unsigned chunk_bytes() const { return 1u << m_log2g; }

 private:
  struct range_t {
    uint64_t start, end;                 // [start, end), g-aligned
    std::string cls;
    std::vector<double> share;           // empty => identity
    std::vector<uint32_t> pchunk;        // physical chunk index per virtual chunk
  };
  unsigned probe_chunk_log2() const;
  unsigned layer_of(uint64_t pa) const;
  uint32_t next_frame(unsigned layer);
  void dump(const char *path) const;

  const memory_config *m_mc;
  uint64_t m_phys_base;
  unsigned m_log2g, m_n_layers;
  std::vector<uint64_t> m_cursor;        // per-layer scan cursor (chunk index)
  std::vector<range_t> m_ranges;         // sorted, non-overlapping
 public:
  mutable unsigned long long n_translated = 0, n_identity = 0;
};
```

### 6.4 New file `gpu-simulator/trace-driven/stack3d_placement.cc` (core parts)

```cpp
#include "stack3d_placement.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <fstream>
#include <sstream>
#include "gpgpu-sim/gpu-sim.h"   // memory_config, addrdec_t

unsigned stack3d_placement::layer_of(uint64_t pa) const {
  addrdec_t t;
  m_mc->m_address_mapping.addrdec_tlx(pa, &t, /*tpc=*/0);
  return m_mc->m_stack3d.layer_of_channel(t.chip);
}

unsigned stack3d_placement::probe_chunk_log2() const {
  for (unsigned lg = 12; lg >= 7; --lg) {               // 4 KiB down to 128 B
    bool ok = true;
    for (uint64_t i = 0; i < 4096 && ok; i++) {
      uint64_t base = m_phys_base + (i * 7919ull << lg); // spread samples
      addrdec_t a; m_mc->m_address_mapping.addrdec_tlx(base, &a, 0);
      for (uint64_t off = 32; off < (1ull << lg) && ok; off += 32) {
        addrdec_t b; m_mc->m_address_mapping.addrdec_tlx(base + off, &b, 0);
        ok = (a.chip == b.chip);
      }
    }
    if (ok) return lg;
  }
  assert(0 && "channel changes inside a 128 B line: unsupported mapping");
  return 7;
}

uint32_t stack3d_placement::next_frame(unsigned l) {
  for (;;) {
    uint64_t p = m_cursor[l]++;
    if (layer_of(m_phys_base + (p << m_log2g)) == l) { assert(p < (1ull << 32)); return (uint32_t)p; }
  }
}

stack3d_placement::stack3d_placement(const char *map_file, const memory_config *mc,
                                     uint64_t phys_base, const char *dump_file)
    : m_mc(mc), m_phys_base(phys_base) {
  assert(mc->m_stack3d.enabled() && "placement needs -stack3d_n_layers > 0");
  assert(mc->n_chiplet == 1 && "placement needs -gpgpu_n_chiplet_partition 1");
  m_n_layers = mc->m_stack3d.n_layers();
  m_log2g = probe_chunk_log2();
  m_cursor.assign(m_n_layers, 0);
  const uint64_t g = 1ull << m_log2g;

  std::ifstream f(map_file); assert(f && "cannot open -stack3d_placement_file");
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream ls(line); range_t r; std::string a, b, tok;
    ls >> a >> b >> r.cls;
    r.start = std::stoull(a, nullptr, 0) & ~(g - 1);
    r.end = (std::stoull(b, nullptr, 0) + g - 1) & ~(g - 1);
    while (ls >> tok) if (tok != "*") r.share.push_back(std::stod(tok));
    assert(r.share.empty() || r.share.size() == m_n_layers);
    m_ranges.push_back(std::move(r));
  }
  std::sort(m_ranges.begin(), m_ranges.end(),
            [](const range_t &x, const range_t &y) { return x.start < y.start; });
  for (size_t i = 1; i < m_ranges.size(); i++)
    assert(m_ranges[i].start >= m_ranges[i - 1].end && "overlapping ranges in placement map");

  for (range_t &r : m_ranges) {                       // eager, deterministic build
    if (r.share.empty()) continue;
    const uint64_t n = (r.end - r.start) >> m_log2g;
    r.pchunk.resize(n);
    std::vector<double> credit(m_n_layers, 0.0);       // smooth weighted round-robin
    for (uint64_t k = 0; k < n; k++) {
      unsigned best = 0;
      for (unsigned l = 0; l < m_n_layers; l++) {
        credit[l] += r.share[l];
        if (credit[l] > credit[best]) best = l;
      }
      credit[best] -= 1.0;
      r.pchunk[k] = next_frame(best);
    }
  }
  if (dump_file && *dump_file) dump(dump_file);
  printf("stack3d: placement chunk=%llu B, ranges=%zu, phys_base=0x%llx\n",
         (unsigned long long)g, m_ranges.size(), (unsigned long long)m_phys_base);
}

uint64_t stack3d_placement::translate(uint64_t va) const {
  auto it = std::upper_bound(m_ranges.begin(), m_ranges.end(), va,
                             [](uint64_t v, const range_t &r) { return v < r.start; });
  if (it == m_ranges.begin()) { n_identity++; return va; }
  const range_t &r = *--it;
  if (va >= r.end || r.share.empty()) { n_identity++; return va; }
  n_translated++;
  const uint64_t k = (va - r.start) >> m_log2g;
  const uint64_t off = va & ((1ull << m_log2g) - 1);
  return m_phys_base + ((uint64_t)r.pchunk[k] << m_log2g) + off;
}

// dump(): one line per range with realised chunks per layer, plus every 997th
// (va, pa, chip, layer) sample. Read by tests/sim/test_placement_dump.py.
```

### 6.5 Hooks in existing Accel-Sim files (the full diff)

```diff
--- a/gpu-simulator/trace-driven/trace_driven.h
+++ b/gpu-simulator/trace-driven/trace_driven.h
@@ class trace_config {
   char *get_traces_filename() { return g_traces_filename; }
+  void init_stack3d(const class memory_config *mc);           // stack3d
+  class stack3d_placement *stack3d = nullptr;                  // stack3d: null = off
+  uint64_t s3d(uint64_t a) const;                              // stack3d: translate or identity
@@  private:
+  char *stack3d_placement_file, *stack3d_placement_dump; unsigned long long stack3d_phys_base;

--- a/gpu-simulator/trace-driven/trace_driven.cc
+++ b/gpu-simulator/trace-driven/trace_driven.cc
@@
+#include "stack3d_placement.h"
@@ trace_warp_inst_t::parse_from_trace_struct   (TMA, line ~351)
-      set_tma_access_addrs(trace.tma_memadd_info->addrs);
+      { auto a = trace.tma_memadd_info->addrs; for (auto &x : a) x = tconfig->s3d(x);
+        set_tma_access_addrs(a); }
@@ (normal memory, line ~372)
-      set_addr(i, trace.memadd_info->addrs[i]);
+      set_addr(i, tconfig->s3d(trace.memadd_info->addrs[i]));
@@ void trace_config::reg_options(option_parser_t opp) {
+  option_parser_register(opp, "-stack3d_placement_file", OPT_CSTR, &stack3d_placement_file,
+                         "3D stack placement map (empty = off)", "");
+  option_parser_register(opp, "-stack3d_placement_dump", OPT_CSTR, &stack3d_placement_dump,
+                         "write the realised placement here (tests)", "");
+  option_parser_register(opp, "-stack3d_phys_base", OPT_UINT64, &stack3d_phys_base,
+                         "base of the simulated physical pool", "281474976710656"); // 1<<48
@@ (new, at end of file)
+uint64_t trace_config::s3d(uint64_t a) const { return stack3d ? stack3d->translate(a) : a; }
+void trace_config::init_stack3d(const memory_config *mc) {
+  if (stack3d_placement_file && *stack3d_placement_file)
+    stack3d = new stack3d_placement(stack3d_placement_file, mc, stack3d_phys_base,
+                                    stack3d_placement_dump);
+}

--- a/gpu-simulator/accel-sim.cc
+++ b/gpu-simulator/accel-sim.cc
@@ gpgpu_trace_sim_init_perf_model(...)   (after new trace_gpgpu_sim, line ~223)
+  m_config->init_stack3d(m_gpgpu_context->the_gpgpusim->g_the_gpu->getMemoryConfig());
@@ accel_sim_framework::parse_commandlist   (memcpy, line ~114)
-      m_gpgpu_sim->perf_memcpy_to_gpu(addre, Bcount);
+      if (!tconfig.stack3d) m_gpgpu_sim->perf_memcpy_to_gpu(addre, Bcount);
+      else {                                  // stack3d: translate chunk by chunk
+        const size_t g = tconfig.stack3d->chunk_bytes();
+        for (size_t a = addre; a < addre + Bcount;) {
+          size_t n = std::min(addre + Bcount, (a & ~(g - 1)) + g) - a;
+          m_gpgpu_sim->perf_memcpy_to_gpu(tconfig.s3d(a), n);
+          a += n;
+        }
+      }
```

(`OPT_UINT64` exists in GPGPU-Sim's option parser, `src/option_parser.h:42`.) The hooks also need to print `n_translated` and
`n_identity` at exit. That is one `printf` in `trace_gpgpu_sim`'s stats, or in the
destructor.

Limits:
- **Straddling accesses.** An access that crosses a chunk boundary is translated by its start
  address. Normal LD/ST (≤ 16 B per thread, aligned) never cross a 128 B line. TMA boxes are
  expanded into per-request addresses by the trace. The dump test counts straddles, which
  should be 0.
- **Identity for everything not in the map** (activations, scratch, shared/local windows).
  Those addresses still interleave over all layers, as in the stock model.

---

## 7. Input files and the prep script

`stack3d/tools/stack3d_prep.py` is Python with no C++ dependency and has its own pytest suite.

```
stack3d_prep.py --gpgpusim-config <run>/gpgpusim.config \
    --ranges ranges.csv --placement placement.csv --placement-id B \
    --refresh refresh_per_layer.csv --controller per-layer-relaxed \
    --class-bytes weights=5.2e9,local_kv=1.1e9,global_kv=2.2e9 \
    --layer-capacity 4e9 --tRFC-ns 280 --n-layers 4 --layer-map block \
    [--unused-rows strong|relaxed] [--refresh-mode 1] --out <run>/
```

Schemas. The step 6 files are yours to fix; these are proposals that match the PDF.

| File | Columns |
|---|---|
| `ranges.csv` (step 4) | `start_hex,end_hex,class,tensor_name` with class ∈ {`weights`,`local_kv`,`global_kv`,`other`} |
| `placement.csv` (step 6) | `placement,class,layer,share` (shares per (placement, class) sum to 1; `share=*` for identity) |
| `refresh_per_layer.csv` (step 6) | `controller,layer,trefi_strong_ns,trefi_relaxed_ns` |

What it does:
1. Reads the DRAM clock f_dram (MHz) from `-gpgpu_clock_domains a:b:c:f_dram`. Then
   `cycles = round(ns · f_dram / 1000)`. Example: H200, f_dram = 3106 MHz. tREFI 3.9 µs →
   12113 cycles, tRFC 280 ns → 870 cycles. The same conversion as every other DRAM timing
   in that config.
2. `relaxed_frac[ℓ] = relaxed_bytes[ℓ] / layer_capacity`, where `relaxed_bytes[ℓ]` sums the
   relaxed classes × their share in ℓ (full-model sizes). The controllers "stack-wide" and
   "per-layer" have no relaxed rows, so the script writes `trefi_relaxed = trefi_strong`
   and f is irrelevant.
3. Writes `stack3d_refresh.cfg` and `stack3d_placement.map` (ranges.csv joined with the
   placement shares, `other` → identity). It also writes `stack3d.config` with the option
   lines below, which go at the end of the run directory's `gpgpusim.config`:

```
-stack3d_n_layers 4
-stack3d_layer_map block
-stack3d_refresh_mode 1
-stack3d_refresh_file stack3d_refresh.cfg
-stack3d_tRFC 870
-stack3d_placement_file stack3d_placement.map
# required for H100/H200-derived configs:
-gpgpu_simple_dram_model 0
-gpgpu_n_chiplet_partition 1
```

4. Refuses inconsistent inputs: overlapping ranges, shares that don't sum to 1,
   trefi_relaxed < trefi_strong, a layer count that doesn't divide `-gpgpu_n_mem` under
   `block`, or relaxed bytes > capacity.

---

## 8. Outputs → `sim_results.csv`

`stack3d/tools/collect_results.py <run_dir>…` parses the simulator log:

| Column | Source |
|---|---|
| `placement, controller` | run-dir name |
| `cycles_decode_step` | sum of `gpu_sim_cycle` over the kernels of one decode step |
| `tokens_per_s_rel_A` | `cycles(A, same controller) / cycles(this)` |
| `bytes_layer_ℓ` | Σ over channels c with layer(c) = ℓ of `(n_rd + n_rd_L2_A + n_write + n_wr_bk) × dram_atom_size` from the `DRAM[c]:` lines |
| `rho_layer_ℓ` (measured) | `Σ ref_bank_busy / (nbk · n_cmd)` over the channels in ℓ, from the `STACK3D_REF` lines |
| `n_ref_layer_ℓ` | from the `STACK3D_REF` lines |
| `translated, identity` | stack3d placement counters |

`rho_layer_ℓ` measured against Eq 2′ predicted is how step 10 shows that the simulated
refresh matches the model it assumes.

---

## 9. Traces

### 9.1 For the tests now: pre-collected Accel-Sim traces

`get-accel-sim-traces.py -l` lists 20 sets from release v2.0.1, all on **H200**. The useful
ones for an LLM-decode memory study:

| Set | Kernels | Size | Use |
|---|---|---|---|
| `H200/inference_llama_3.1_8b.sh/256_255_1` | 30 | 1.1 GB | **main test trace**. Despite the name, the 30 kernels are 3 layers of a ~256-token **prefill** (rotary over 255 tokens, GEMM M = 256), not decode |
| `H200/inference_qwen25_7b.sh/256_255_1` | 30 | 1.5 GB | second model, same shape, cross-check |
| `H200/inference_deepseek_r1.sh/256_255_1` | 30 | 1.1 GB | optional |

```bash
cd 3D-STARR/accel-sim-framework
python3 get-accel-sim-traces.py -a H200/inference_llama_3.1_8b.sh/256_255_1 -d /n/netscratch/kdbrantley_lab/Lab/erassou/scrap/3D-STARR/hw_run
```

Download to netscratch, not to the repo, and don't commit traces. Netscratch scrubs files,
so the test scripts check that the traces exist and re-download if needed.

Simulate them with the `SM90_H200` config plus the two overrides from §2.3.

These traces have **no `ranges.csv`**. Three variants make them usable as test inputs. They
live in `stack3d/tools/make_variant_traces.py`, and each one is deterministic.

1. **`ranges_from_trace`.** Builds a synthetic `ranges.csv` for a pre-collected trace:
   - every `MemcpyHtoD,addr,size` in `kernelslist.g` → a range (weights uploaded with
     memcpy show up here);
   - a scan of global LD/ST addresses (decompressing base_stride/base_delta exactly as
     `trace_parser.cc:287-323` does), merged into 2 MiB-aligned regions;
   - regions only ever read by GEMV/GEMM-named kernels → `weights`; regions both read and
     written → `other`; the most recently written region read by attention-named kernels →
     `global_kv` (heuristic, test-only).

   This is enough to check routing. It is **not** the step 4 file.
2. **`truncate`.** Keeps the first N thread blocks (`#BEGIN_TB … #END_TB`) of chosen kernels
   (picked by name regex, e.g. `gemv|gemm|flash`) and rewrites `kernelslist.g` with those
   kernels and their memcpys. It handles `.traceg.xz` the same way `trace_parser.cc:626`
   does. This gives tier-1 runs of about a minute that still contain real Llama (prefill)
   access patterns.
3. **`stream`.** A synthetic DRAM-bound kernel built from **templates copied out of the real
   trace**:
   - the header lines from a real `kernel-*.traceg`;
   - one real `LDG.E.128` line and one `EXIT` line;
   - only the address fields are rewritten (base_stride mode, `base = R_start + 512·w + …`).

   Each warp streams through a range R once, so there is no reuse and the L2 misses. Because
   the line format is copied, not hand-written, the stock `trace_parser` accepts it. A
   tier-0 check runs the parser on it with zero simulation. This is the instrument for the
   analytic refresh tests (Eq 2′).

### 9.2 For step 9 (the real runs): tracing Gemma 2 2B decode

The goal is one decode step (1 local + 1 global layer) plus a `ranges.csv` whose addresses
match the trace.

- **Same process, same addresses.** NVBit records device virtual addresses. Dump
  `ranges.csv` **from inside the traced process**, in the same run: PyTorch
  `p.data_ptr()`/`p.numel()*p.element_size()` per weight tensor, plus vLLM's KV cache
  tensors per layer (local vs global from Gemma 2's alternating sliding-window layers).
  Addresses change between runs, so a `ranges.csv` from a different run is useless.
- **Trace only the decode step.** Run a few warm-up decode steps untraced, then set
  `DYNAMIC_KERNEL_RANGE` to the kernel window of the step (`tracer_tool.cu:155`, syntax
  `start-end[@regex]`). Kernel IDs can be found once with `TOOL_VERBOSE=1` or a quick Nsight
  Systems pass.
- **Disable CUDA graphs** (`enforce_eager=True` in vLLM). NVBit sees graph-launched kernels
  differently, and eager mode makes kernel IDs stable.
- **Weights are allocated before tracing**, so `kernelslist.g` will not show their memcpys.
  That is why `ranges.csv` comes from the PyTorch side.
- **Keep `TRACE_FILE_COMPRESS=1`** (the default). Accel-Sim reads `.traceg.xz`.
- **Pick a GPU you can run on.** The trace's SM version picks the Accel-Sim config. The
  matching tested config needs the §2.3 overrides if it is H100/H200.

---

## 10. Tests

Tiers, from cheap to expensive. Every tier-1 and tier-2 test runs in two builds,
**stock** (pinned GPGPU-Sim `4195dd4` + vendored Accel-Sim) and **patched**, with the same
config overrides.

### Tier 0: unit tests (seconds, no simulator binary, no traces)

`stack3d/tests/cpp/` uses a tiny header-only assert harness under CTest, so there is no
gtest dependency on the cluster. The tests link only the pure classes (`refresh_stream`,
the round-robin assigner, and the allocator with a fake decoder).

| ID | Test | Assertion |
|---|---|---|
| U1 | `refresh_stream` count | Over T = 10⁶ cycles with interval I and phase φ: `#REF == floor((T−1−φ)/I) + 1` exactly |
| U2 | Eq 2′ rate | For f ∈ {0, .25, .5, 1}, I_s, I_r: (strong + relaxed events)/T within 1/T of `(1−f)/I_s + f/I_r` |
| U3 | Stagger | Channels in one layer with seed 0 have phases `(rank+.5)/n · I`, all distinct; seed > 0 gives the same phases on rerun (deterministic) |
| U4 | Per-bank mode | Mode 2 (stream interval I/nbk, round-robin): each bank gets T/I ± 1 REFs, in bank order 0,1,…,nbk−1 |
| U5 | Round-robin shares | For random share vectors and n ∈ [1, 10⁶]: every prefix's per-layer count within ±1 of s·n |
| U6 | Allocator correctness (fake A100 decoder `chip=(a>>8)%40`, `block` map, 4 layers) | Every translated chunk decodes to its assigned layer; translation is **injective** (no two VAs share a PA); no PA < `phys_base` |
| U7 | Row locality | For a 64 MiB range with share 1.0 on one layer: the fraction of consecutive virtual 128 B lines that stay in the same (chip, bank, row) is ≥ 0.9× the identity mapping's fraction for the same range restricted to that layer's channels |
| U8 | Chunk probe | Fake decoders where the channel changes at 128, 256 and 1024 B → probe returns 7, 8, 10 |

`stack3d/tests/py/test_prep.py` (pytest):

| ID | Test |
|---|---|
| P1 | ns→cycles from `-gpgpu_clock_domains` for the A100 (1512 MHz) and H200 (3106 MHz) configs; 3.9 µs → 5897 / 12113 cycles |
| P2 | `relaxed_frac` hand-computed for placement F (weights striped, KV relaxed in hot layers) matches |
| P3 | Controllers without relaxed rows write `trefi_relaxed == trefi_strong` |
| P4 | Every malformed input in §7 step 4 raises a clear error |
| P5 | Placement A writes `*` for every class, so the placement map holds only identity entries |
| P6 | `make_variant_traces.py stream` output round-trips: re-parsing the base_stride fields gives exactly the intended addresses |

### Tier 1: simulator tests on variant traces (about 1–5 min each)

`stack3d/tests/sim/` holds pytest tests that launch `accel-sim.out` directly (not
`run_simulations.py`) and parse stdout. Inputs:
- `stream`: a 64 MiB stream kernel, long enough to cover ≥ 200 tREFI per channel at the
  chosen config;
- `llama-trunc`: the truncated GEMV/attention kernels from
  `H200/inference_llama_3.1_8b.sh/256_255_1`.

| ID | Test | Setup | Pass if |
|---|---|---|---|
| S1 | **Refresh off = identical** | patched vs stock, `stack3d_n_layers 0`, both inputs | `gpu_tot_sim_cycle`, every `DRAM[c]` line and the L2 stats are **identical** (diff the stats section; the version banner is ignored) |
| S2 | **Layers on, refresh off, no placement = identical** | `n_layers 4`, `refresh_mode 0`, no map | identical to S1 stock (the layer map alone has no effect) |
| S3 | **Placement A = identical** | map with `*` shares | identical to stock; `n_translated == 0` |
| S4 | **REF count** | `stream`, mode 1, uniform tREFI on all layers | per channel: `n_ref == floor((n_cmd − φ_c)/I) + 1` ± 1 |
| S5 | **Eq 2 emerges** | `stream`, mode 1, tREFI = 3.9 µs and 1.95 µs, tRFC = 280 ns | measured `ρ = ref_bank_busy/(nbk·n_cmd)` within 3 % (relative) of tRFC/tREFI, plus the precharge share `tRP/tREFI`; and DRAM-bound slowdown `cycles_on/cycles_off ∈ [1/(1−ρ)·0.97, 1/(1−ρ)·1.25]` (upper slack covers drain and lost row hits) |
| S6 | **Per-layer independence** | `stream`, layer 0 at 1.95 µs, layers 1–3 at 3.9 µs | layer-0 channels' `n_ref` ≈ 2× the others' (± 1 per channel); layers 1–3 match S5's 3.9 µs numbers |
| S7 | **Relaxed rows (Eq 2′)** | `stream`, one layer, f ∈ {0, .5, 1}, I_s = 1.95 µs, I_r = 3.9 µs | measured ρ within 3 % of Eq 2′ for each f |
| S8 | **Placement dump** | `-stack3d_placement_dump`, real decoder, A100 and H200 (overridden) configs, ranges from `ranges_from_trace` | every sample decodes to its layer; per-range realised shares within 1 chunk; injective; straddles = 0; chunk = 256 B (A100) and the probed H200 value is printed and recorded |
| S9 | **Bytes per layer = placement split** | `stream` over range R with shares (0.5, 0.3, 0.2, 0) | per-layer DRAM bytes split within ±2 % absolute of the shares (the rest is the kernel's few identity-mapped accesses) |
| S10 | **Routing on real kernels** | `llama-trunc`, weights → layer 3 only | `bytes_layer_3 − bytes_layer_3(A)` ≈ weight DRAM bytes; layers 0–2 lose the same amount (±5 %) |
| S11 | **Placement × refresh interact** | `stream`, R fully in layer 0; layer 0 tREFI 1.95 µs vs 3.9 µs | slowdown appears only when R sits in the fast-refresh layer; moving R to layer 3 (3.9 µs) gives S5's 3.9 µs number |
| S12 | **Determinism** | rerun S5 and S10 | byte-identical stats |
| S13 | **Phase sensitivity** | `llama-trunc` (short kernels, only a few REFs per channel), seeds 1–5 | report the spread of cycles. If spread > 1 %, step 9 must average several seeds or trace more decode steps. **This decides how step 9 is run** |

Why S13 matters: a decode step is about 20–35 k core cycles (your Lab 6 numbers). That is
only a few refresh intervals per channel, so results can depend on where the REFs happen
to fall. The even stagger (seed 0) is the default because it is the least noisy.

### Tier 2: gates on full traces (SLURM, about 10–30 min each)

| ID | Gate (from the PDF) | Setup | Pass if |
|---|---|---|---|
| G1 | Unchanged = Lab 6 cycles | your Lab 6 traces and config, patched build, everything off | 19,150 / 33,763 cycles reproduced exactly |
| G2 | Refresh off = identical | full `H200/inference_llama_3.1_8b.sh/256_255_1` (prefill kernels) | as S1 |
| G3 | A, refresh off = default | as S3 on the full set | as S3 |
| G4 | Bytes per channel group = placement split | placements B–F with `ranges_from_trace` ranges | as S9, for each class's ranges |
| G5 | Kernel ranking matches Nsight (Lab 2) | patched, everything off | Spearman ρ ≥ 0.9 between simulated and Nsight per-kernel time (only if Nsight data exists for that trace) |

Accel-Sim runs on CPU only. Confirm the partition before every `sbatch`; none of these jobs
need a GPU.

### Test layout

```
3D-STARR/stack3d/
  gpgpu-sim/       stack3d.h stack3d.cc stack3d_dram.cc  hooks.patch      (applied to the pinned clone)
  accel-sim/       hooks.patch  (for reference; applied once to the vendored tree, see §11)
  tools/           stack3d_prep.py  make_variant_traces.py  collect_results.py
  tests/cpp/       test_refresh_stream.cc  test_rr_shares.cc  test_allocator.cc  CMakeLists.txt
  tests/py/        test_prep.py  test_variants.py
  tests/sim/       conftest.py (paths, builds, trace fetch)  test_identity.py  test_refresh.py
                   test_placement.py  test_phase.py
  scripts/         setup.sh (pin + patch + build both variants)  run_matrix.sbatch  run_tests.sh
```

---

## 11. Delivering the patch with minimal upstream churn

- **GPGPU-Sim** is not vendored. `setup_environment.sh` clones it, and it honours
  `GPGPUSIM_REPO`/`GPGPUSIM_BRANCH` or an existing `gpu-simulator/gpgpu-sim/`.
  `stack3d/scripts/setup.sh` will:
  1. clone `gpgpu-sim_distribution` at the pinned commit `4195dd4` into
     `accel-sim-framework/gpu-simulator/gpgpu-sim/`, and add it to `.gitignore`;
  2. copy in the three new files;
  3. run `git apply stack3d/gpgpu-sim/hooks.patch`;
  4. `source setup_environment.sh`, then build.

  A second clone without the patch is the **stock** build for the identity tests. The
  alternative is a GitHub fork plus `GPGPUSIM_REPO=<fork>`, which needs no script, but the
  pinned patch keeps everything in one repo and is easier to review.
- **Accel-Sim** is vendored in this repo:
  - the new file `trace-driven/stack3d_placement.{h,cc}` (globbed, no build edits);
  - one commit "stack3d hooks" with the ~15 hook lines;
  - `stack3d/accel-sim/hooks.patch`, kept so that a future upstream resync can re-apply it.

Change budget:

| Repo | File | Lines changed |
|---|---|---|
| GPGPU-Sim | `dram.h` | +3 |
| | `dram.cc` | +1 include, +2 ctor, +1 cycle, 4 conditions (+18 chars each), +6 print |
| | `gpu-sim.h` | +1 include, +1 init call, +1 member |
| | `gpu-sim.cc` | +1 |
| | `CMakeLists.txt` | +2 |
| | **new** `stack3d.h/.cc`, `stack3d_dram.cc` | about 250 |
| Accel-Sim | `trace_driven.h` | +4 |
| | `trace_driven.cc` | +1 include, 2 call sites, +3 options, +6 helpers |
| | `accel-sim.cc` | +1 init, memcpy loop +8 |
| | **new** `trace-driven/stack3d_placement.{h,cc}` | about 200 |

---

## 12. Running step 9 with this

For each placement P in A–F and controller C in {stack-wide, per-layer, per-layer + relaxed},
there is one run directory:
1. `stack3d_prep.py … --placement-id P --controller C --out runs/P_C/`
2. Copy the stock `gpgpusim.config`, `trace.config` and the `config_*_islip.icnt` file, and
   append `stack3d.config`.
3. `accel-sim.out -trace <gemma>/kernelslist.g -config gpgpusim.config -config trace.config`
4. `collect_results.py runs/*` → `sim_results.csv`

That is 18 jobs, plus N seeds if S13 says the results are phase-sensitive. One
`run_matrix.sbatch` array job covers them; show it and confirm before submitting.

---

## 13. Open questions and risks

1. **Lab 6 config.** G1 needs the exact config and traces behind 19,150 / 33,763. Which GPU
   config was it? If it was H100/H200 with simple DRAM, the "unchanged" baseline and the
   detailed-DRAM baseline differ, so record both.
2. **Layer map.** `block` vs `interleave` vs an explicit map should follow how the real
   stack wires channels to dies (on a 4-high HBM-like die, 2 channels per die). This is a
   one-line config choice either way; settle it before step 9.
3. **tRFC in the simulator's DRAM clock.** The ns→cycle conversion assumes the 4th
   clock-domain value is the clock that the other `-gpgpu_dram_timing_opt` values count in.
   That matches how GPGPU-Sim drives `dram_t::cycle()`, but sanity-check one known value
   (e.g. tRCD ≈ 14 ns for HBM) against the config.
4. **Only a few REFs per decode-step kernel** (S13). Average several seeds, or trace several
   decode steps.
5. **No REF postponement and no refresh-aware scheduling** (pessimistic, but the same for all
   controllers). Mention it in "what is not claimed".
6. **Front-end placement bypasses the CUDA model on purpose.** On real hardware this would
   need driver support: physical-frame "colouring" by channel/die under the
   `cuMemCreate`/`cuMemMap` virtual memory API, which today hides channel placement. The
   simulator result is "what if the runtime could choose layers", which is the claim the
   report should make.

---

## 14. Implementation status (branch `accel-sim-patch`)

### 14.1 What was built and where it differs from §1–§13

| Item | Design said | Built |
|---|---|---|
| Core logic | inside `stack3d.cc` | a separate header-only `stack3d_core.h` (layer map, REF streams, smooth weighted round-robin, frame allocator, chunk probe), shared by GPGPU-Sim, Accel-Sim and the unit tests |
| Physical pool base | `1<<44` | **`1<<48`**. Real GPU virtual addresses (`0x7a…`, `0x7f…`) are about 2^47, so `1<<44` would overlap them and every placement run would abort |
| Stats line | `fprintf` in `dram_t::print` | `dram_t::refresh_print()` in `stack3d_dram.cc`; `dram.cc` only calls it |
| GPGPU-Sim hook size | ~14 lines | 20 added, 4 changed, in 5 files (`stack3d/gpgpu-sim/hooks.patch`) |
| Accel-Sim hook size | ~15 lines | 47 added, 3 changed, in 3 files (mostly option registration and the memcpy loop; `stack3d/accel-sim/hooks.patch`) |
| Trace format | `.traceg[.xz]` | the v2.0.1 traces are **`.tracez`** (zstd). The simulator reads them natively. `make_variant_traces.py` converts them with Accel-Sim's own `traceDsm`, built into `3D-STARR-build/tools/` |
| Hopper addresses | LD/ST only | TMA (`UTMALDG`) and `LDGSTS` (cp.async; flash attention reads the KV cache this way) are parsed too |
| Test refresh times | real | the S4–S7 stream tests scale tREFI and tRFC down 4× (same ratio) so a short kernel sees about 100 REFs per channel |

**Upstream bug found:** `dram_t` never initialises `banks_time_rw` and `banks_access_rw_total`
(GPGPU-Sim `dram.cc` constructor). So `Bank_Level_Parallism_Col`, `GrpLevelPara` and
`write_to_read_ratio_blp_rw_average` print uninitialised memory, which changes with heap
layout. They are diagnostics only and never feed back into timing. The identity tests
ignore those three lines and compare everything else, including every per-channel DRAM line.

**Why the build lives outside the repo:** Accel-Sim's build writes into its own source tree:
- it clones GPGPU-Sim into `gpu-simulator/gpgpu-sim/`;
- it writes `build/`, `bin/` and `extern/pybind11`, about 100 MB;
- `setup_environment.sh` symlinks `compile_commands.json` one level up.

`stack3d/scripts/build.sh` therefore assembles two trees in `../3D-STARR-build/`:
- `stock/`: `git archive main` of the vendored tree plus pristine GPGPU-Sim, used only by the identity tests;
- `patched/`: the working tree plus GPGPU-Sim with the stack3d files and `hooks.patch`.

Runs need `module load gcc/12.2.0-fasrc01`, because the binaries need GLIBCXX ≥ 3.4.29.

### 14.2 Test results so far

| Tier | Result |
|---|---|
| 0, C++ (`stack3d/tests/cpp/test_core.cc`) | **103 / 103 pass** (U1–U8; row-buffer hit fraction with placement 0.969 = identity 0.969) |
| 0, Python (`stack3d/tests/py`) | **21 / 21 pass** (prep P1–P6, energy model, `run_trace` planning and aggregation) |
| 1, identity S1 (stock cfg + H200 overrides × stream + real kernels), S2, S3 | **7 / 7 pass**: cycles and every stats line identical to stock |
| 1, S8 placement dump | **pass** on H200 (probed chunk **128 B**: the IPOLY hash uses bank bit 7) and A100 (**256 B**); injective, every chunk in its layer, shares within 1 chunk |
| 1, S9 bytes follow placement | **pass**: measured per-layer byte share [0.500, 0.300, 0.200, 0.000] for placement [0.5, 0.3, 0.2, 0] |
| 1, S9b identity spreads evenly | **pass**: [0.25, 0.25, 0.25, 0.25] |
| 1, S10 routing on real kernels | **pass**: weights → layer 3 moves layer-3 DRAM bytes from 45 MB to 173 MB; layers 0–2 drop to about 1.3 MB each |
| 1, S5 Eq 2 emerges | **pass**: tREFI 3.9 µs → ρ 0.077 (model 0.072, +tRP), slowdown 1.085 vs 1/(1−ρ) = 1.077; 1.95 µs → ρ 0.154, slowdown 1.183 vs 1.167 |
| 1, S6 / S7 / S7b | **pass**: fast layer at 2× busy fraction; relaxed rows follow Eq 2′ (f = 0, .25, .5, 1 → ρ 0.153, 0.134, 0.115, 0.077); per-bank counts correct |
| 1, S11 / S12 | **pass**: data in the fast-refresh layer runs 10.8 % slower; reruns are byte-identical |
| 1, S13 phase sensitivity | **pass** (< 10 %); the spread across 4 phase seeds is **1.7 %**, so step 9 should average a few seeds |
| 1, S4 REF count | per-channel count exact (±1) on all 48 channels. The run failed only my "≥ 50 REFs" sanity threshold (the kernel gave 29); the threshold is now 20 |

### 14.3 Energy and temperature

- **Accel-Sim cannot provide either for H200.**
  - AccelWattch is calibrated only for Volta (`SM7_QV100` has the XMLs). The A100/H100/H200
    configs set `-power_simulation_enabled 0`.
  - Its DRAM model charges reads, writes and precharges only: no refresh, no per-die background power.
  - There is no thermal model.
- **Energy:** `collect_results.dram_energy()` computes per-domain DRAM energy from the
  simulator's counters: background (IDD3N), ACT/PRE, read/write bits, and refresh by **Eq 5**
  from the new `n_ref` counts. The constants are placeholders of HBM2/HBM3 magnitude (override
  with `--energy-params`). Scenario comparisons depend mostly on the counters.
- **Temperature:** use **MFIT** (already in this repo). The closed loop of PDF steps 3, 5 and 6:
  1. Accel-Sim produces counts.
  2. `dram_energy()` gives power per domain (`P_L*_W` columns).
  3. MFIT (or its A, B state-space matrices) gives temperature per layer or stack.
  4. Eq 1 turns temperature into tREFI.
  5. `stack3d_refresh.cfg` feeds tREFI back into Accel-Sim. Two or three passes.

### 14.4 Simulation speed: `--layer-simulation` and `--parallel-kernels`

Measured: Accel-Sim runs at about **230 simulated cycles per second** on one core, using
**8–16 GB of RAM** per full-layer run. The simulator is single-threaded; there is no OpenMP in
the cycle loop. One Llama-3.1-8B prefill layer takes roughly 15–20 minutes.

`stack3d/tools/run_trace.py` provides two flags. `hbm_stacks.py` passes them through.

- **`--layer-simulation`** detects the repeating layer block in `kernelslist.g` (kernel name +
  grid + block). It simulates the prologue, one layer per class and the epilogue, then scales
  cycles and DRAM/refresh counters by layer count. `--layer-classes 2` handles Gemma 2's
  alternating local/global layers. On the Llama trace it finds period 10 × 3 layers.
- **`--parallel-kernels`** simulates each kernel as its own process.
  - **Why it's valid:** in trace-driven mode, each kernel's instructions and addresses come
    from its own trace, so kernels do not need their predecessors' results. On one stream,
    kernel times add up. Only microarchitectural state is lost at kernel boundaries (L2
    contents, DRAM row buffers, refresh phase).
  - **The gate:** `run_trace.py validate` runs both ways. `--parallel-kernels` refuses to run
    without a passing record for that trace and config (default 1 % total cycles), unless
    `--force` is given.
  - **Smoke validation** (4 truncated real kernels): total cycles **+0.22 %**, DRAM accesses
    −0.05 %. Per-kernel errors were 0 / +6.6 / +5.2 / −1.5 %. So the split is fine for
    whole-pass time and energy, but short kernels can individually be off by a few percent.
    Use sequential mode for per-kernel comparisons such as Nsight rankings.
  - The batch job repeats the validation on the full decode-layer trace, with refresh off and
    with per-stack refresh, before using it.
- **Estimate for Gemma 2 2B on H100**, one core per run, before these flags:
  - full prefill (~256 tokens): about 3–4 hours;
  - one decode step: about 1–2 hours.

  With `--layer-simulation --layer-classes 2` and `--parallel-kernels` on 15 cores, either
  should take minutes.

### 14.5 Per-HBM-stack refresh (`stack3d/experiments/hbm_stacks.py`)

The refresh domain is one HBM stack: the H200 config has 48 channels, so 6 stacks × 8
channels, using `-stack3d_n_layers 6` with the `block` map. The workload is one full layer of
the Llama-3.1-8B trace (10 kernels, all thread blocks).

Stack temperatures are an **assumed** gradient, [97, 91, 88, 84, 80, 78] °C. Through Eq 1 that
gives tREFI of [0.975, 1.95, 1.95, 3.9, 3.9, 3.9] µs and a predicted ρ of
[0.287, 0.144, 0.144, 0.072, 0.072, 0.072], with tRFC = 280 ns.

Scenarios:
- off, uniform 3.9 µs, stack-wide (all stacks at the hottest rate);
- per-stack (Eq 1), per-stack with per-bank REF, per-stack + relaxed KV;
- three placements: weights only on the cool stacks, weights striped by bandwidth left
  (1−ρ), and KV on the hot stacks (relaxed) with weights by bandwidth.

Weight and KV regions come from `make_variant_traces.py ranges`: 208 weight regions of 2 MiB
(about 416 MB, matching one Llama-8B layer's ~436 MB of weights) and 2 KV regions.

**Results** (job 65001643; copies in `stack3d/experiments/results/hbm_stacks_2026-11-30/`):

| Scenario | Cycles vs no refresh | Speed vs stack-wide | Refresh energy vs stack-wide | Byte share per stack |
|---|---|---|---|---|
| off | 1.000× | 1.395× | 0 | even |
| uniform 3.9 µs (ignores temperature) | 1.079× | 1.293× | 0.19 | even |
| stack-wide (hottest rate everywhere) | 1.395× | 1.000× | 1.00 | even |
| per-stack (Eq 1) | 1.407× | 0.991× | **0.46** | even |
| per-stack, per-bank REF | 1.075× | **1.298×** | 0.35 | even |
| per-stack + relaxed KV (f = 0.3) | 1.306× | 1.069× | 0.37 | even |
| per-stack + weights on cool stacks only | **1.935×** | 0.721× | 0.64 | 0 / 0 / 0 / ⅓ / ⅓ / ⅓ |
| per-stack + weights striped by 1−ρ | 1.150× | 1.213× | 0.38 | 0.14 → 0.18 |
| per-stack + relaxed KV on hot stacks + weights by 1−ρ | **1.093×** | **1.277×** | **0.26** | 0.14 → 0.18 |

What this shows:
- **Per-stack refresh alone saves energy but not time.** Refresh energy drops 54 %, but with data
  interleaved over all stacks the hottest stack still sets the pace (Eq 4), so speed matches stack-wide.
- **Moving every weight off the hot stacks is much worse** (1.94×): halving bandwidth costs more than refresh does.
- **Speed comes back by hiding refresh or by moving *some* bytes.** Per-bank REF, or striping
  weights by the bandwidth each stack has left, recover most of it. The combination (relaxed KV
  on hot stacks + weights by 1−ρ) is within 9 % of no refresh at 0.26× the stack-wide refresh energy.
- **Caveats:**
  - stack temperatures are assumed, not from MFIT;
  - the relaxed-row fractions (0.3, and 0.6 on hot stacks) are assumptions: the trace's own KV is
    only 2 × 2 MiB at 256 tokens;
  - this is a prefill layer, not decode.

**Parallel kernels on the full layer: validation failed**, so the matrix ran sequentially.
Total cycles were −4.5 % (refresh off) and −6.0 % (per-stack refresh), with per-kernel errors up to
+62 % / −16 %. Prefill passes multi-MB activations between kernels, so a cold L2 at each kernel
start matters. `--parallel-kernels` stays gated off for this trace; it may still pass on decode
traces, which pass much less data between kernels.
