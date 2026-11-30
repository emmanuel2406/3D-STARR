// stack3d.h - 3D-STARR per-layer DRAM refresh for GPGPU-Sim.
//
// stack3d_config is owned by memory_config (one per GPU) and shared with the
// Accel-Sim placement front end (channel -> layer map).  stack3d_refresh_state
// is owned by each dram_t (one per channel) when refresh is enabled.
#ifndef STACK3D_H
#define STACK3D_H

#include <cstdint>
#include <vector>
#include "stack3d_core.h"

class OptionParser;

struct stack3d_domain_t {
  double trefi_strong = 0;   // DRAM cycles
  double trefi_relaxed = 0;  // DRAM cycles
  double relaxed_frac = 0;   // fraction of rows in this layer that are relaxed
};

class stack3d_config {
 public:
  void reg_options(OptionParser *opp);
  void init(unsigned n_mem, unsigned nbk, bool simple_dram_model,
            unsigned n_chiplet);

  bool enabled() const { return m_n_layers > 0; }
  bool refresh_enabled() const { return enabled() && m_refresh_mode != 0; }
  unsigned n_layers() const { return m_n_layers; }
  unsigned n_mem() const { return (unsigned)m_layer_of_ch.size(); }
  unsigned layer_of_channel(unsigned ch) const { return m_layer_of_ch.at(ch); }
  const std::vector<unsigned> &layer_map() const { return m_layer_of_ch; }
  unsigned channels_in_layer(unsigned l) const { return m_ch_per_layer.at(l); }
  unsigned rank_in_layer(unsigned ch) const { return m_rank_in_layer.at(ch); }
  const stack3d_domain_t &domain(unsigned l) const { return m_domains.at(l); }
  unsigned refresh_mode() const { return m_refresh_mode; }  // 1 all-bank, 2 per-bank
  unsigned tRFC() const { return m_tRFC; }
  unsigned tRFCpb() const { return m_tRFCpb; }
  unsigned phase_seed() const { return m_phase_seed; }
  unsigned n_chiplet() const { return m_n_chiplet; }

 private:
  unsigned m_n_layers = 0, m_refresh_mode = 0, m_tRFC = 0, m_tRFCpb = 0,
           m_phase_seed = 0, m_n_chiplet = 1;
  char *m_layer_map_str = nullptr;
  char *m_refresh_file = nullptr;
  std::vector<unsigned> m_layer_of_ch, m_ch_per_layer, m_rank_in_layer;
  std::vector<stack3d_domain_t> m_domains;
};

struct stack3d_refresh_state {
  stack3d_refresh_state(const stack3d_config &cfg, unsigned channel,
                        unsigned nbk);
  void tick() {  // one DRAM cycle
    debt += strong.due(t) + relaxed.due(t);
    ++t;
  }
  stack3d::refresh_stream strong, relaxed;
  uint64_t t = 0;
  unsigned debt = 0;       // REF commands owed
  unsigned next_bank = 0;  // per-bank round-robin pointer
  std::vector<unsigned> REFc;  // per-bank cycles left blocked by REF (incl. tRP)
  unsigned layer;
  // stats
  unsigned long long n_ref = 0, ref_bank_busy = 0, ref_wait_cycles = 0;
  mutable unsigned long long ref_blocked_cmds = 0;
};

#endif  // STACK3D_H
