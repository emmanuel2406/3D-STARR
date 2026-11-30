// stack3d_placement.h - 3D-STARR tensor placement for Accel-Sim.
//
// A simulated page table in the trace front end. Addresses inside the ranges
// of -stack3d_placement_file are translated to simulated-physical addresses
// that the UNMODIFIED GPGPU-Sim address decoder maps to the layer(s) the
// placement asks for. Everything downstream (coalescer, L1, L2 set index,
// address decoder, DRAM) only sees the translated address, so it stays
// consistent. Addresses outside the ranges are left untouched.
#ifndef STACK3D_PLACEMENT_H
#define STACK3D_PLACEMENT_H

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

class memory_config;

class stack3d_placement {
 public:
  stack3d_placement(const char *map_file, const memory_config *mc,
                    uint64_t phys_base, const char *dump_file);

  // Identity outside placed ranges; keeps the offset inside the chunk.
  uint64_t translate(uint64_t va) const;
  unsigned chunk_bytes() const { return 1u << m_log2g; }
  void print_stats(FILE *fp) const;

 private:
  struct range_t {
    uint64_t start = 0, end = 0;  // [start, end), chunk aligned
    std::string cls;
    std::vector<double> share;    // empty => identity
    std::vector<uint32_t> pchunk; // physical chunk index per virtual chunk
    std::vector<uint64_t> per_layer;  // realised chunks per layer
  };
  unsigned channel_of(uint64_t pa) const;
  void dump(const char *path) const;

  const memory_config *m_mc;
  uint64_t m_phys_base;
  unsigned m_log2g = 0, m_n_layers = 0;
  std::vector<range_t> m_ranges;  // sorted, non-overlapping
  mutable unsigned long long m_n_translated = 0, m_n_identity = 0;
};

#endif  // STACK3D_PLACEMENT_H
