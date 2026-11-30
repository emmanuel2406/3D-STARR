// stack3d_core.h - dependency-free core of the 3D-STARR stack model.
//
// Used by GPGPU-Sim (per-layer refresh in dram_t) and by the Accel-Sim trace
// front end (tensor placement). Header-only and free of simulator types so the
// unit tests in 3D-STARR/stack3d/tests/cpp can include it directly.
#ifndef STACK3D_CORE_H
#define STACK3D_CORE_H

#include <cassert>
#include <cstdint>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace stack3d {

// ---------------------------------------------------------------------------
// Channel -> layer map.  spec: "block" | "interleave" | "l0,l1,...,l{n_mem-1}"
// ---------------------------------------------------------------------------
inline std::vector<unsigned> parse_layer_map(const std::string &spec,
                                             unsigned n_mem, unsigned n_layers) {
  if (n_layers == 0) throw std::invalid_argument("stack3d: n_layers must be > 0");
  std::vector<unsigned> m(n_mem, 0);
  if (spec.empty() || spec == "block") {
    if (n_mem % n_layers)
      throw std::invalid_argument("stack3d: 'block' layer map needs n_mem % n_layers == 0");
    for (unsigned c = 0; c < n_mem; c++) m[c] = c / (n_mem / n_layers);
  } else if (spec == "interleave") {
    for (unsigned c = 0; c < n_mem; c++) m[c] = c % n_layers;
  } else {
    std::stringstream ss(spec);
    std::string tok;
    unsigned c = 0;
    while (std::getline(ss, tok, ',')) {
      if (c >= n_mem) throw std::invalid_argument("stack3d: layer map longer than n_mem");
      m[c++] = (unsigned)std::stoul(tok);
    }
    if (c != n_mem) throw std::invalid_argument("stack3d: layer map needs one entry per channel");
  }
  for (unsigned c = 0; c < n_mem; c++)
    if (m[c] >= n_layers) throw std::invalid_argument("stack3d: layer id out of range");
  return m;
}

// ---------------------------------------------------------------------------
// Deterministic REF event generator: one event every `interval` cycles,
// first event at `phase`.  interval <= 0 disables the stream.
// ---------------------------------------------------------------------------
class refresh_stream {
 public:
  refresh_stream() = default;
  refresh_stream(double interval, double phase)
      : m_interval(interval), m_next(phase) {}
  // Number of events due at local time t.  Call with t = 0, 1, 2, ...
  unsigned due(uint64_t t) {
    unsigned n = 0;
    while (m_interval > 0 && (double)t >= m_next) {
      m_next += m_interval;
      ++n;
    }
    return n;
  }
  double interval() const { return m_interval; }

 private:
  double m_interval = 0, m_next = 0;
};

// Phase of a channel's refresh streams as a fraction of the interval.
// seed == 0: evenly staggered inside the layer; seed > 0: splitmix64 hash.
inline double phase_frac(unsigned seed, unsigned channel, unsigned rank_in_layer,
                         unsigned n_in_layer) {
  if (seed == 0) return (rank_in_layer + 0.5) / (double)n_in_layer;
  uint64_t x = (uint64_t)seed * 0x9E3779B97F4A7C15ull ^
               (uint64_t)(channel + 1) * 0xBF58476D1CE4E5B9ull;
  x ^= x >> 31;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 29;
  return (double)(x >> 11) * (1.0 / 9007199254740992.0);
}

// Effective stream intervals for a layer with relaxed-row fraction f.
//   strong : trefi_s / (1-f)   relaxed : trefi_r / f     (Eq 2' in the doc)
// per_bank divides both by nbk (one REFpb per bank per interval).
struct stream_intervals {
  double strong, relaxed;
};
inline stream_intervals effective_intervals(double trefi_s, double trefi_r,
                                            double f, unsigned per_bank_nbk) {
  const double div = per_bank_nbk ? (double)per_bank_nbk : 1.0;
  stream_intervals s;
  s.strong = (f < 1.0) ? trefi_s / (1.0 - f) / div : 0.0;
  s.relaxed = (f > 0.0) ? trefi_r / f / div : 0.0;
  return s;
}

// ---------------------------------------------------------------------------
// Smooth weighted round-robin: deterministic layer sequence whose every
// prefix matches the shares within one item per layer.
// ---------------------------------------------------------------------------
class smooth_wrr {
 public:
  explicit smooth_wrr(const std::vector<double> &share)
      : m_share(share), m_credit(share.size(), 0.0) {
    double s = 0;
    for (double x : share) {
      if (x < 0) throw std::invalid_argument("stack3d: negative share");
      s += x;
    }
    if (s <= 0) throw std::invalid_argument("stack3d: shares sum to zero");
    for (double &x : m_share) x /= s;
  }
  unsigned next() {
    unsigned best = 0;
    for (unsigned l = 0; l < m_share.size(); l++) {
      m_credit[l] += m_share[l];
      if (m_credit[l] > m_credit[best]) best = l;
    }
    m_credit[best] -= 1.0;
    return best;
  }

 private:
  std::vector<double> m_share, m_credit;
};

// ---------------------------------------------------------------------------
// Physical-frame allocator for tensor placement.
//
// decode(pa) returns the channel the (unmodified) simulator address decoder
// maps pa to.  Frames are chunks of 2^log2g bytes starting at phys_base.
// Each layer keeps its own increasing scan cursor; a physical chunk belongs to
// exactly one layer, so no chunk is ever handed out twice.
// ---------------------------------------------------------------------------
class frame_allocator {
 public:
  using decode_fn = std::function<unsigned(uint64_t)>;

  frame_allocator(decode_fn decode, std::vector<unsigned> layer_of_channel,
                  unsigned n_layers, uint64_t phys_base, unsigned log2g)
      : m_decode(std::move(decode)),
        m_layer_of_ch(std::move(layer_of_channel)),
        m_phys_base(phys_base),
        m_log2g(log2g),
        m_cursor(n_layers, 0) {}

  unsigned layer_of_pa(uint64_t pa) const { return m_layer_of_ch.at(m_decode(pa)); }
  uint64_t frame_addr(uint64_t idx) const { return m_phys_base + (idx << m_log2g); }

  // Next free frame index (relative to phys_base) in layer l.
  uint64_t next_frame(unsigned l) {
    for (uint64_t guard = 0;; guard++) {
      uint64_t p = m_cursor.at(l)++;
      if (layer_of_pa(frame_addr(p)) == l) return p;
      if (guard > (1ull << 24))
        throw std::runtime_error("stack3d: layer has no reachable channels");
    }
  }

 private:
  decode_fn m_decode;
  std::vector<unsigned> m_layer_of_ch;
  uint64_t m_phys_base;
  unsigned m_log2g;
  std::vector<uint64_t> m_cursor;
};

// Largest log2 chunk size in [lo, hi] such that every 32 B sector in each
// sampled chunk decodes to the same channel.  Returns 0 if even 2^lo fails.
inline unsigned probe_chunk_log2(const std::function<unsigned(uint64_t)> &decode,
                                 uint64_t base, unsigned lo = 7, unsigned hi = 12,
                                 unsigned samples = 4096) {
  for (unsigned lg = hi; lg >= lo; --lg) {
    bool ok = true;
    for (uint64_t i = 0; i < samples && ok; i++) {
      const uint64_t a = base + ((i * 7919ull) << lg);
      const unsigned c0 = decode(a);
      for (uint64_t off = 32; off < (1ull << lg) && ok; off += 32)
        ok = (decode(a + off) == c0);
    }
    if (ok) return lg;
    if (lg == 0) break;
  }
  return 0;
}

}  // namespace stack3d

#endif  // STACK3D_CORE_H
