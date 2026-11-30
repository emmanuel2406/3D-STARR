# Per-HBM-stack refresh on one Llama-3.1-8B prefill layer (~256 tokens, H200 config)

Assumed stack temperatures (C): [97, 91, 88, 84, 80, 78]; Eq 1 tREFI (ns): [975.0, 1950.0, 1950.0, 3900.0, 3900.0, 3900.0]; tRFC 280.0 ns; DRAM 3106.0 MHz.

| scenario | what | cycles | vs off | vs stack-wide | refresh energy vs stack-wide | measured rho per stack | byte share per stack |
|---|---|---|---|---|---|---|---|
| off | no refresh (stock DRAM timing) | 678219 | 1.000x | 1.395x | 0.00 |  | 0.17 0.17 0.17 0.17 0.17 0.17 |
| uniform39 | every stack at 3.9 us (ignores temperature; reference) | 731571 | 1.079x | 1.293x | 0.19 | 0.073 0.073 0.073 0.073 0.073 0.073 | 0.17 0.17 0.17 0.17 0.17 0.17 |
| stackwide | one controller: every stack at the hottest stack's rate | 946234 | 1.395x | 1.000x | 1.00 | 0.292 0.292 0.292 0.292 0.292 0.292 | 0.17 0.17 0.17 0.17 0.17 0.17 |
| perstack | each stack at its own Eq 1 rate | 954530 | 1.407x | 0.991x | 0.46 | 0.292 0.146 0.146 0.073 0.073 0.073 | 0.17 0.17 0.17 0.17 0.17 0.17 |
| perstack_pb | per-stack, per-bank REF (REFpb, tRFCpb = tRFC/2) | 729270 | 1.075x | 1.298x | 0.35 | 0.149 0.074 0.074 0.037 0.037 0.037 | 0.17 0.17 0.17 0.17 0.17 0.17 |
| perstack_relaxed | per-stack + KV rows (30%) capped at 3.9 us | 885531 | 1.306x | 1.069x | 0.37 | 0.226 0.124 0.124 0.073 0.073 0.073 | 0.17 0.17 0.17 0.17 0.17 0.17 |
| perstack_w_cool | per-stack + weights only on the 3 cool stacks | 1312628 | 1.935x | 0.721x | 0.64 | 0.287 0.144 0.144 0.073 0.073 0.073 | 0.00 0.00 0.00 0.33 0.33 0.33 |
| perstack_w_bw | per-stack + weights striped by bandwidth left (1-rho) | 779868 | 1.150x | 1.213x | 0.38 | 0.292 0.146 0.146 0.073 0.073 0.073 | 0.14 0.16 0.16 0.18 0.18 0.18 |
| perstack_kv_hot | per-stack + KV (relaxed) on hot stacks, weights by bandwidth left | 741063 | 1.093x | 1.277x | 0.26 | 0.161 0.102 0.102 0.073 0.073 0.073 | 0.14 0.17 0.16 0.18 0.18 0.18 |
