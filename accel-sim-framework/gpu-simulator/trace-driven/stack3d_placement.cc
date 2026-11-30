// stack3d_placement.cc - see stack3d_placement.h
#include "stack3d_placement.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "gpgpu-sim/gpu-sim.h"
#include "gpgpu-sim/stack3d_core.h"

static void placement_fail(const std::string &msg) {
  fprintf(stderr, "Accel-Sim stack3d: ERROR %s\n", msg.c_str());
  abort();
}

unsigned stack3d_placement::channel_of(uint64_t pa) const {
  addrdec_t t;
  m_mc->m_address_mapping.addrdec_tlx(pa, &t, /*tpc=*/0);
  return t.chip;
}

stack3d_placement::stack3d_placement(const char *map_file,
                                     const memory_config *mc,
                                     uint64_t phys_base, const char *dump_file)
    : m_mc(mc), m_phys_base(phys_base) {
  const stack3d_config &cfg = mc->m_stack3d;
  if (!cfg.enabled())
    placement_fail("placement needs -stack3d_n_layers > 0");
  if (cfg.n_chiplet() != 1)
    placement_fail("placement needs -gpgpu_n_chiplet_partition 1 (the channel "
                   "of an address must not depend on the requesting SM)");
  m_n_layers = cfg.n_layers();

  auto decode = [this](uint64_t pa) { return channel_of(pa); };
  m_log2g = stack3d::probe_chunk_log2(decode, m_phys_base);
  if (!m_log2g) placement_fail("channel changes inside a 128 B line; unsupported");
  const uint64_t g = 1ull << m_log2g;
  if (m_phys_base & (g - 1)) placement_fail("-stack3d_phys_base must be chunk aligned");

  std::ifstream f(map_file);
  if (!f) placement_fail(std::string("cannot open ") + map_file);
  std::string line;
  while (std::getline(f, line)) {
    size_t p = line.find_first_not_of(" \t");
    if (p == std::string::npos || line[p] == '#') continue;
    std::istringstream ls(line);
    range_t r;
    std::string a, b, tok;
    if (!(ls >> a >> b >> r.cls)) placement_fail("bad placement line: " + line);
    const uint64_t s = std::stoull(a, nullptr, 0), e = std::stoull(b, nullptr, 0);
    if (e <= s) placement_fail("empty range: " + line);
    r.start = s & ~(g - 1);
    r.end = (e + g - 1) & ~(g - 1);
    bool identity = false;
    while (ls >> tok) {
      if (tok == "*") identity = true;
      else r.share.push_back(std::stod(tok));
    }
    if (identity) r.share.clear();
    else if (r.share.size() != m_n_layers)
      placement_fail("need one share per layer (or '*'): " + line);
    if (r.end > m_phys_base) placement_fail("range overlaps -stack3d_phys_base: " + line);
    m_ranges.push_back(std::move(r));
  }
  std::sort(m_ranges.begin(), m_ranges.end(),
            [](const range_t &x, const range_t &y) { return x.start < y.start; });
  for (size_t i = 1; i < m_ranges.size(); i++)
    if (m_ranges[i].start < m_ranges[i - 1].end)
      placement_fail("overlapping ranges (after chunk alignment) in placement map");

  try {
    stack3d::frame_allocator alloc(decode, cfg.layer_map(), m_n_layers,
                                   m_phys_base, m_log2g);
    for (range_t &r : m_ranges) {
      r.per_layer.assign(m_n_layers, 0);
      if (r.share.empty()) continue;
      const uint64_t n = (r.end - r.start) >> m_log2g;
      r.pchunk.resize(n);
      stack3d::smooth_wrr wrr(r.share);
      for (uint64_t k = 0; k < n; k++) {
        const unsigned l = wrr.next();
        const uint64_t idx = alloc.next_frame(l);
        if (idx >= (1ull << 32)) placement_fail("physical pool exhausted (32-bit index)");
        r.pchunk[k] = (uint32_t)idx;
        r.per_layer[l]++;
      }
    }
  } catch (const std::exception &ex) {
    placement_fail(ex.what());
  }

  printf("Accel-Sim stack3d: placement chunk=%llu B ranges=%zu phys_base=0x%llx\n",
         (unsigned long long)g, m_ranges.size(), (unsigned long long)m_phys_base);
  for (const range_t &r : m_ranges) {
    printf("Accel-Sim stack3d: range 0x%llx-0x%llx %s", (unsigned long long)r.start,
           (unsigned long long)r.end, r.cls.c_str());
    if (r.share.empty()) printf(" identity\n");
    else {
      for (unsigned l = 0; l < m_n_layers; l++)
        printf(" L%u=%llu", l, (unsigned long long)r.per_layer[l]);
      printf(" chunks\n");
    }
  }
  if (dump_file && *dump_file) dump(dump_file);
}

uint64_t stack3d_placement::translate(uint64_t va) const {
  auto it = std::upper_bound(
      m_ranges.begin(), m_ranges.end(), va,
      [](uint64_t v, const range_t &r) { return v < r.start; });
  if (it == m_ranges.begin()) { m_n_identity++; return va; }
  const range_t &r = *--it;
  if (va >= r.end || r.share.empty()) { m_n_identity++; return va; }
  m_n_translated++;
  const uint64_t k = (va - r.start) >> m_log2g;
  const uint64_t off = va & ((1ull << m_log2g) - 1);
  return m_phys_base + ((uint64_t)r.pchunk[k] << m_log2g) + off;
}

void stack3d_placement::print_stats(FILE *fp) const {
  fprintf(fp, "STACK3D_PLACEMENT translated=%llu identity=%llu chunk=%u\n",
          m_n_translated, m_n_identity, chunk_bytes());
}

// Dump format (read by stack3d/tests/sim):
//   G <chunk_bytes> <phys_base> <n_layers>
//   R <start> <end> <class> <chunks_L0> ... | identity
//   C <va> <pa> <channel> <layer>        (every chunk if <= 2M chunks, else sampled)
void stack3d_placement::dump(const char *path) const {
  FILE *fp = fopen(path, "w");
  if (!fp) placement_fail(std::string("cannot write ") + path);
  const stack3d_config &cfg = m_mc->m_stack3d;
  fprintf(fp, "G %u 0x%llx %u\n", chunk_bytes(), (unsigned long long)m_phys_base,
          m_n_layers);
  uint64_t total = 0;
  for (const range_t &r : m_ranges) total += r.pchunk.size();
  const uint64_t step = total > (2u << 20) ? total / (2u << 20) + 1 : 1;
  for (const range_t &r : m_ranges) {
    fprintf(fp, "R 0x%llx 0x%llx %s", (unsigned long long)r.start,
            (unsigned long long)r.end, r.cls.c_str());
    if (r.share.empty()) fprintf(fp, " identity\n");
    else {
      for (unsigned l = 0; l < m_n_layers; l++)
        fprintf(fp, " %llu", (unsigned long long)r.per_layer[l]);
      fprintf(fp, "\n");
    }
    for (uint64_t k = 0; k < r.pchunk.size(); k += step) {
      const uint64_t va = r.start + (k << m_log2g);
      const uint64_t pa = translate(va);
      const unsigned ch = channel_of(pa);
      fprintf(fp, "C 0x%llx 0x%llx %u %u\n", (unsigned long long)va,
              (unsigned long long)pa, ch, cfg.layer_of_channel(ch));
    }
  }
  fclose(fp);
  m_n_translated = 0;  // do not count dump lookups in the run statistics
  m_n_identity = 0;
}
