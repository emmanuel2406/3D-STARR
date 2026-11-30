// stack3d.cc - options, config loading and per-channel refresh state.
#include "stack3d.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include "../option_parser.h"

static void stack3d_fail(const std::string &msg) {
  fprintf(stderr, "GPGPU-Sim stack3d: ERROR %s\n", msg.c_str());
  abort();
}

void stack3d_config::reg_options(OptionParser *opp) {
  option_parser_register(opp, "-stack3d_n_layers", OPT_UINT32, &m_n_layers,
                         "3D-STARR: number of DRAM layers in the stack (0 = off)",
                         "0");
  option_parser_register(opp, "-stack3d_layer_map", OPT_CSTR, &m_layer_map_str,
                         "3D-STARR: channel->layer map: block | interleave | "
                         "comma list with one layer per channel",
                         "block");
  option_parser_register(opp, "-stack3d_refresh_mode", OPT_UINT32,
                         &m_refresh_mode,
                         "3D-STARR: 0 refresh off, 1 all-bank REF, 2 per-bank REF",
                         "0");
  option_parser_register(opp, "-stack3d_refresh_file", OPT_CSTR,
                         &m_refresh_file,
                         "3D-STARR: per-layer refresh intervals in DRAM cycles "
                         "(layer trefi_strong trefi_relaxed relaxed_frac)",
                         "");
  option_parser_register(opp, "-stack3d_tRFC", OPT_UINT32, &m_tRFC,
                         "3D-STARR: all-bank refresh cycle time (DRAM cycles)",
                         "0");
  option_parser_register(opp, "-stack3d_tRFCpb", OPT_UINT32, &m_tRFCpb,
                         "3D-STARR: per-bank refresh cycle time (DRAM cycles)",
                         "0");
  option_parser_register(opp, "-stack3d_refresh_phase_seed", OPT_UINT32,
                         &m_phase_seed,
                         "3D-STARR: 0 = evenly staggered REF phases, >0 = "
                         "seeded phase per channel",
                         "0");
}

void stack3d_config::init(unsigned n_mem, unsigned nbk, bool simple_dram_model,
                          unsigned n_chiplet) {
  m_n_chiplet = n_chiplet;
  if (!enabled()) return;
  try {
    m_layer_of_ch = stack3d::parse_layer_map(
        m_layer_map_str ? m_layer_map_str : "block", n_mem, m_n_layers);
  } catch (const std::exception &e) {
    stack3d_fail(e.what());
  }
  m_ch_per_layer.assign(m_n_layers, 0);
  m_rank_in_layer.assign(n_mem, 0);
  for (unsigned c = 0; c < n_mem; c++)
    m_rank_in_layer[c] = m_ch_per_layer[m_layer_of_ch[c]]++;
  for (unsigned l = 0; l < m_n_layers; l++)
    if (!m_ch_per_layer[l])
      stack3d_fail("layer " + std::to_string(l) + " has no channels");

  printf("GPGPU-Sim stack3d: %u layers, map=%s:", m_n_layers,
         m_layer_map_str ? m_layer_map_str : "block");
  for (unsigned l = 0; l < m_n_layers; l++) printf(" L%u=%u ch", l, m_ch_per_layer[l]);
  printf("\n");

  if (!refresh_enabled()) return;
  if (m_refresh_mode > 2) stack3d_fail("-stack3d_refresh_mode must be 0, 1 or 2");
  if (simple_dram_model)
    stack3d_fail("refresh needs the detailed DRAM model: set -gpgpu_simple_dram_model 0");
  if (m_refresh_mode == 1 && m_tRFC == 0) stack3d_fail("-stack3d_tRFC must be > 0");
  if (m_refresh_mode == 2 && m_tRFCpb == 0) stack3d_fail("-stack3d_tRFCpb must be > 0");
  if (!m_refresh_file || !*m_refresh_file) stack3d_fail("-stack3d_refresh_file is required");

  m_domains.assign(m_n_layers, stack3d_domain_t());
  std::vector<bool> seen(m_n_layers, false);
  std::ifstream f(m_refresh_file);
  if (!f) stack3d_fail(std::string("cannot open ") + m_refresh_file);
  std::string line;
  while (std::getline(f, line)) {
    size_t p = line.find_first_not_of(" \t");
    if (p == std::string::npos || line[p] == '#') continue;
    std::istringstream ls(line);
    unsigned l;
    stack3d_domain_t d;
    if (!(ls >> l >> d.trefi_strong >> d.trefi_relaxed >> d.relaxed_frac))
      stack3d_fail("bad line in refresh file: " + line);
    if (l >= m_n_layers || seen[l]) stack3d_fail("bad or repeated layer: " + line);
    if (d.trefi_strong <= 0 || d.trefi_relaxed < d.trefi_strong)
      stack3d_fail("need 0 < trefi_strong <= trefi_relaxed: " + line);
    if (d.relaxed_frac < 0 || d.relaxed_frac > 1)
      stack3d_fail("relaxed_frac must be in [0,1]: " + line);
    m_domains[l] = d;
    seen[l] = true;
  }
  for (unsigned l = 0; l < m_n_layers; l++)
    if (!seen[l]) stack3d_fail("refresh file is missing layer " + std::to_string(l));

  for (unsigned l = 0; l < m_n_layers; l++) {
    const stack3d_domain_t &d = m_domains[l];
    const double trfc = m_refresh_mode == 1 ? m_tRFC : (double)m_tRFCpb / nbk;
    const double rho = trfc * ((1 - d.relaxed_frac) / d.trefi_strong +
                               d.relaxed_frac / d.trefi_relaxed);
    printf("GPGPU-Sim stack3d: L%u refresh tREFI_s=%.0f tREFI_r=%.0f f=%.3f "
           "predicted_rho=%.4f (mode %u)\n",
           l, d.trefi_strong, d.trefi_relaxed, d.relaxed_frac, rho, m_refresh_mode);
  }
}

stack3d_refresh_state::stack3d_refresh_state(const stack3d_config &cfg,
                                             unsigned ch, unsigned nbk)
    : REFc(nbk, 0), layer(cfg.layer_of_channel(ch)) {
  const stack3d_domain_t &d = cfg.domain(layer);
  const stack3d::stream_intervals iv = stack3d::effective_intervals(
      d.trefi_strong, d.trefi_relaxed, d.relaxed_frac,
      cfg.refresh_mode() == 2 ? nbk : 0);
  const double p = stack3d::phase_frac(cfg.phase_seed(), ch, cfg.rank_in_layer(ch),
                                       cfg.channels_in_layer(layer));
  strong = stack3d::refresh_stream(iv.strong, p * iv.strong);
  relaxed = stack3d::refresh_stream(iv.relaxed, p * iv.relaxed);
}
