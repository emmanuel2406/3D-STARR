// stack3d_dram.cc - the only code that touches dram_t bank state for refresh.
// Kept out of dram.cc so the upstream file only carries one-line hooks.
#include "dram.h"
#include "gpu-sim.h"
#include "mem_fetch.h"
#include "stack3d.h"

// Same legality as the precharge in dram_t::issue_row_command().
static inline bool stack3d_closable(const bank_t *b, const bankgrp_t *g) {
  return !b->RASc && !b->WTPc && !b->RTPc && !g->RTPLc;
}

void dram_t::refresh_cycle() {
  stack3d_refresh_state &r = *m_refresh;
  r.tick();
  for (unsigned j = 0; j < m_config->nbk; j++) {
    if (r.REFc[j]) {
      r.ref_bank_busy++;
      r.REFc[j]--;
    }
  }
  if (!r.debt) return;

  const stack3d_config &c = m_config->m_stack3d;
  if (c.refresh_mode() == 1) {
    // All-bank REF: start only when every bank can be closed.
    for (unsigned j = 0; j < m_config->nbk; j++) {
      if (r.REFc[j] || !stack3d_closable(bk[j], bkgrp[get_bankgrp_number(j)])) {
        r.ref_wait_cycles++;
        return;
      }
    }
    for (unsigned j = 0; j < m_config->nbk; j++) {
      const unsigned pre =
          (bk[j]->state == BANK_ACTIVE) ? m_config->tRP : bk[j]->RPc;
      bk[j]->state = BANK_IDLE;  // implicit precharge-all
      r.REFc[j] = pre + c.tRFC();
    }
  } else {
    // Per-bank REF, round-robin over banks.
    const unsigned j = r.next_bank;
    if (r.REFc[j] || !stack3d_closable(bk[j], bkgrp[get_bankgrp_number(j)])) {
      r.ref_wait_cycles++;
      return;
    }
    const unsigned pre = (bk[j]->state == BANK_ACTIVE) ? m_config->tRP : bk[j]->RPc;
    bk[j]->state = BANK_IDLE;
    r.REFc[j] = pre + c.tRFCpb();
    r.next_bank = (j + 1) % m_config->nbk;
  }
  r.debt--;
  r.n_ref++;
  n_ref++;  // existing dram_t counter, printed as n_ref_event / n_ref
}

// True if bank j may not take a row or column command this cycle: it is
// refreshing, or a REF is owed that needs this bank and the bank is not in
// the middle of a burst (a burst already started may finish so the bank can
// drain).
bool dram_t::refresh_blocks(unsigned j) const {
  if (!m_refresh) return false;
  const stack3d_refresh_state &r = *m_refresh;
  if (r.REFc[j]) {
    r.ref_blocked_cmds++;
    return true;
  }
  if (!r.debt) return false;
  const bool needed = (m_config->m_stack3d.refresh_mode() == 1) || (j == r.next_bank);
  if (needed && !(bk[j]->mrq && bk[j]->mrq->txbytes > 0)) {
    r.ref_blocked_cmds++;
    return true;
  }
  return false;
}

void dram_t::refresh_print(FILE *fp) const {
  if (!m_refresh) return;
  const stack3d_refresh_state &r = *m_refresh;
  fprintf(fp,
          "STACK3D_REF ch=%u layer=%u nbk=%u n_cmd=%llu n_ref=%llu "
          "ref_bank_busy=%llu ref_wait=%llu ref_blocked_cmds=%llu "
          "n_rd=%llu n_rd_L2_A=%llu n_wr=%llu n_wr_WB=%llu atom=%u\n",
          id, r.layer, m_config->nbk, n_cmd, r.n_ref, r.ref_bank_busy,
          r.ref_wait_cycles, r.ref_blocked_cmds, n_rd, n_rd_L2_A, n_wr, n_wr_WB,
          m_config->dram_atom_size);
}
