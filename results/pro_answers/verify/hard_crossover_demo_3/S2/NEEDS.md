# S2 -> NUM: measurement request (weight of block 0's token readers in the shared-lr optimum)

Group g = block 0's `wq`,`wk`,`wv` (one group; if cheap also separately g_qk = {wq,wk}, g_v = {wv}).
Notation: s = log2(base lr), theta_g = log2(extra lr multiplier on group g only; 0 = engine rule). L = final
(EMA) eval loss, same seeds / data order for every cell (paired).

Wanted, at ONE width (proxy), around the shared optimum s0 (nearest grid point), a = 1 octave, b = 1 octave:

1. Corners  L(s0 +- a, theta_g = +- b)  : 4 runs per seed.
   (H1)_g = [L(+a,+b) - L(+a,-b) - L(-a,+b) + L(-a,-b)] / (4ab).
2. Shared curve L(s0 - a), L(s0), L(s0 + a) at theta = 0 (probably exists): 1'H1 = [L(+a) - 2L(0) + L(-a)]/a^2.
3. Report w_g = (H1)_g / 1'H1 with paired-seed SE (per-seed corner combination, then mean/SE over seeds), and
   the raw per-seed losses as jsonl.
4. If budget allows: L(s0, theta_g = +-b) (2 runs/seed) -> own curvature H_gg = [L(+b) - 2L(0) + L(-b)]/b^2,
   giving the PSD bound |w_g| <= sqrt(H_gg / 1'H1); and the same corners for g = embedding and g = head
   (sanity: weights of a full partition sum to 1).
5. Same thing at a second width if cheap (is w_g width-stable?).

Equivalent reading: w_g = -(shift of the shared-lr optimum in octaves) per octave of lr multiplier on g.
Priority order: 1+2 for g = {wq,wk,wv} of block 0; then 4; then 5.
