// Tier-0 unit tests for stack3d_core.h (no simulator needed).
//   g++ -std=c++17 -O2 -I../../gpgpu-sim/src test_core.cc -o test_core && ./test_core
#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <tuple>

#include "stack3d_core.h"

static int g_fail = 0, g_pass = 0;
#define CHECK(cond)                                                         \
  do {                                                                      \
    if (cond) g_pass++;                                                     \
    else { g_fail++; fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
  } while (0)

using namespace stack3d;

// Fake decoders --------------------------------------------------------------
// A100 gap mode: chip = (addr >> 8) % 40
static unsigned dec_a100(uint64_t a) { return (unsigned)((a >> 8) % 40); }
// channel changes every 2^lg bytes
static std::function<unsigned(uint64_t)> dec_every(unsigned lg, unsigned n) {
  return [lg, n](uint64_t a) { return (unsigned)((a >> lg) % n); };
}
// A100-like full decode for the row-locality test: chip, then bank/row from the rest.
struct a100_tlx { unsigned chip, bank, row; };
static a100_tlx tlx_a100(uint64_t a) {
  uint64_t rest = ((a >> 8) / 40) << 8 | (a & 0xff);
  return {(unsigned)((a >> 8) % 40), (unsigned)((rest >> 12) & 0xf), (unsigned)(rest >> 16)};
}

static void test_layer_map() {
  auto b = parse_layer_map("block", 40, 4);
  CHECK(b[0] == 0 && b[9] == 0 && b[10] == 1 && b[39] == 3);
  auto i = parse_layer_map("interleave", 40, 4);
  CHECK(i[0] == 0 && i[1] == 1 && i[4] == 0 && i[39] == 3);
  auto e = parse_layer_map("0,1,1,0", 4, 2);
  CHECK(e[0] == 0 && e[1] == 1 && e[3] == 0);
  bool threw = false;
  try { parse_layer_map("block", 42, 4); } catch (...) { threw = true; }
  CHECK(threw);
  threw = false;
  try { parse_layer_map("0,1,2", 4, 2); } catch (...) { threw = true; }
  CHECK(threw);
}

// U1: exact event count for a stream
static void test_refresh_stream_count() {
  const uint64_t T = 1000000;
  for (double I : {6056.0, 12113.0, 997.5}) {
    for (double phi_frac : {0.0, 0.125, 0.5, 0.999}) {
      const double phi = phi_frac * I;
      refresh_stream s(I, phi);
      uint64_t n = 0;
      for (uint64_t t = 0; t < T; t++) n += s.due(t);
      // events at phi, phi+I, ... that are <= T-1
      const uint64_t expect = (uint64_t)std::floor((T - 1 - phi) / I) + 1;
      CHECK(n == expect);
    }
  }
  refresh_stream off(0, 0);
  unsigned n = 0;
  for (uint64_t t = 0; t < 1000; t++) n += off.due(t);
  CHECK(n == 0);
}

// U2: Eq 2' event rate for strong + relaxed streams
static void test_eq2prime_rate() {
  const double Is = 6056, Ir = 12113;
  const uint64_t T = 4000000;
  for (double f : {0.0, 0.25, 0.5, 1.0}) {
    auto iv = effective_intervals(Is, Ir, f, 0);
    refresh_stream a(iv.strong, 0.3 * iv.strong), b(iv.relaxed, 0.3 * iv.relaxed);
    uint64_t n = 0;
    for (uint64_t t = 0; t < T; t++) n += a.due(t) + b.due(t);
    const double rate = (double)n / T, expect = (1 - f) / Is + f / Ir;
    CHECK(std::fabs(rate - expect) <= 2.0 / T);
  }
  // per-bank: nbk times the events
  auto pb = effective_intervals(Is, Ir, 0.0, 16);
  CHECK(std::fabs(pb.strong - Is / 16) < 1e-9 && pb.relaxed == 0.0);
}

// U3: phases
static void test_phase() {
  std::set<double> seen;
  for (unsigned r = 0; r < 10; r++) {
    double p = phase_frac(0, r, r, 10);
    CHECK(std::fabs(p - (r + 0.5) / 10) < 1e-12);
    seen.insert(p);
  }
  CHECK(seen.size() == 10);
  for (unsigned c = 0; c < 48; c++) {
    double p = phase_frac(7, c, 0, 1);
    CHECK(p >= 0 && p < 1 && p == phase_frac(7, c, 0, 1));
  }
  CHECK(phase_frac(1, 3, 0, 1) != phase_frac(2, 3, 0, 1));
}

// U5: smooth WRR prefix accuracy
static void test_wrr() {
  std::vector<std::vector<double>> shares = {
      {0.25, 0.25, 0.25, 0.25}, {0.5, 0.3, 0.2, 0}, {1, 0, 0, 0}, {0.1, 0.7, 0.15, 0.05},
      {1.0 / 3, 1.0 / 3, 1.0 / 3, 0}};
  for (auto &s : shares) {
    smooth_wrr w(s);
    std::vector<uint64_t> cnt(s.size(), 0);
    bool ok = true;
    for (uint64_t n = 1; n <= 200000; n++) {
      cnt[w.next()]++;
      for (size_t l = 0; l < s.size(); l++)
        if (std::fabs((double)cnt[l] - s[l] * n) > 1.0 + 1e-9) ok = false;
    }
    CHECK(ok);
    for (size_t l = 0; l < s.size(); l++)
      if (s[l] == 0) CHECK(cnt[l] == 0);
  }
  bool threw = false;
  try { smooth_wrr bad({0, 0}); } catch (...) { threw = true; }
  CHECK(threw);
}

// U6: allocator correctness, injectivity, bounds (fake A100 decoder)
static void test_allocator() {
  const uint64_t base = 1ull << 44;
  auto lm = parse_layer_map("block", 40, 4);
  frame_allocator fa(dec_a100, lm, 4, base, 8);
  std::set<uint64_t> used;
  bool layer_ok = true, inj = true;
  for (unsigned k = 0; k < 40000; k++) {
    unsigned l = k % 4 == 3 ? 0 : k % 4;  // uneven demand
    uint64_t idx = fa.next_frame(l);
    uint64_t pa = fa.frame_addr(idx);
    if (lm[dec_a100(pa)] != l) layer_ok = false;
    if (!used.insert(idx).second) inj = false;
    if (pa < base) inj = false;
  }
  CHECK(layer_ok);
  CHECK(inj);
}

// U7: row locality is preserved relative to identity on that layer's channels
static void test_row_locality() {
  const uint64_t base = 1ull << 44, range = 64ull << 20, line = 128;
  auto lm = parse_layer_map("block", 40, 4);
  frame_allocator fa(dec_a100, lm, 4, base, 8);
  // placed: whole range on layer 2, chunk = 256 B
  std::vector<uint64_t> pa_of_chunk;
  for (uint64_t k = 0; k < range / 256; k++) pa_of_chunk.push_back(fa.frame_addr(fa.next_frame(2)));
  auto same_row_frac = [&](auto addr_of_line, uint64_t nlines) {
    // per channel, fraction of consecutive accesses (in stream order) hitting the open row
    std::map<unsigned, std::pair<unsigned, unsigned>> open;  // chip -> (bank,row)
    std::map<unsigned, std::map<unsigned, unsigned>> rows;   // chip -> bank -> row
    uint64_t hits = 0, total = 0;
    for (uint64_t i = 0; i < nlines; i++) {
      a100_tlx t = tlx_a100(addr_of_line(i));
      auto &br = rows[t.chip];
      if (br.count(t.bank)) { total++; if (br[t.bank] == t.row) hits++; }
      br[t.bank] = t.row;
    }
    return total ? (double)hits / total : 1.0;
  };
  const uint64_t nlines = range / line;
  double placed = same_row_frac([&](uint64_t i) {
    uint64_t va = i * line; return pa_of_chunk[va >> 8] + (va & 0xff); }, nlines);
  // identity on the same physical region, keeping only lines that already map to layer 2
  std::vector<uint64_t> ident;
  for (uint64_t a = base; ident.size() < nlines; a += line)
    if (lm[dec_a100(a)] == 2) ident.push_back(a);
  double identity = same_row_frac([&](uint64_t i) { return ident[i]; }, nlines);
  printf("  row-buffer hit fraction: placed=%.4f identity(layer-2 lines)=%.4f\n", placed, identity);
  CHECK(placed >= 0.9 * identity);
}

// U8: chunk probe
static void test_probe() {
  CHECK(probe_chunk_log2(dec_every(7, 48), 1ull << 44) == 7);
  CHECK(probe_chunk_log2(dec_every(8, 40), 1ull << 44) == 8);
  CHECK(probe_chunk_log2(dec_every(10, 32), 1ull << 44) == 10);
  CHECK(probe_chunk_log2(dec_every(13, 32), 1ull << 44) == 12);  // capped at 4 KiB
  CHECK(probe_chunk_log2(dec_every(5, 32), 1ull << 44) == 0);    // changes inside a line
  CHECK(probe_chunk_log2(dec_a100, 1ull << 44) == 8);
}

int main() {
  test_layer_map();
  test_refresh_stream_count();
  test_eq2prime_rate();
  test_phase();
  test_wrr();
  test_allocator();
  test_row_locality();
  test_probe();
  printf("stack3d core tests: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
