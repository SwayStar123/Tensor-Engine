# P420 gemma: normaliser notes

- Counts (90 cells = 11 params x {init_std, lr, eps, wd} x {width, depth} + knob `head_multiplier` x 2 axes):
  AGREE 88, AGREE_IN_FAMILY 2, DIFF 0, NA_BOTH 0, ONE_SIDED 0. No referee run (CASE_RUNNER step 5 needs a DIFF /
  ONE_SIDED cell).
- AGREE_IN_FAMILY: `blocks.*.attn.q_proj.weight|eps|width` and `blocks.*.attn.k_proj.weight|eps|width`. Engine
  -5/4; blind chose -3/4 but its `open` list gives "eps width exponent -3/4 (trained, picked) or -5/4 (first step
  only); depth -1 either way". Read literally as an open family containing the engine's value. Without that entry
  these two cells would be DIFF (same pattern as P420_qwen's q_norm/k_norm eps); the lead may want them refereed.
  Related engine statement: `engine/stated.txt` "eps below the trained gradient" (engine sizes eps at the onset
  reading and states that it falls relative to the trained gradient along width).
- Schema readings: blind `init_std: "zero"` for the three gains vs engine init exponent 0 (table `1`) on the zero
  init read as AGREE (P420 precedent). Blind keys `blocks.*.` matched to engine `blocks.0.`. Knob: engine `free=`
  factor on `lm_head` (`factors.txt`: n^(-1/2), depth 0) mapped to `head_multiplier` per author_notes. Engine
  1-beta1 / 1-beta2 columns not asked of the blind side and not compared.
- Omissions: none; both sides cover all 11 parameters and the knob. `lm_head.weight` is tied (no row on either side).
- Blind open families whose chosen member equals the engine value: q/k split of the n^-1/2 score suppression
  (a=1/4); stream scale n^c (c=0; engine undetermined.txt lists a width trade-off on embed init / lm_head);
  o_proj/down_proj init depth exponent (<= -1/2, picked -1); gain wd reading (0/0). The blind solver did not list
  the engine's depth trade-off (embed init L^-1 with head multiplier L^1).
- Blind assumptions with no direct counterpart in engine/stated.txt (names only): eps set from the trained
  (aligned) gradient scale from step 2 on (engine: "eps below the trained gradient", "attainment step
  undetermined"); both tanh caps in linear range (engine: "nondegenerate reads", open); gain decay read on the
  deviation `weight`.
- Blind solver ran no experiments (paper derivation only, per its own statement); its turn took ~2 minutes.
