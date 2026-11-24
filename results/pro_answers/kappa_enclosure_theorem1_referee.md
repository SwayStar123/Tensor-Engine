# Referee of kappa_enclosure_theorem1.md

Independent referee; scripts and logs in `kappa_enclosure_theorem1_referee.d/` (written for `/tmp/claude-0/ref_t1`;
`rec.py` regenerates the three pattern-(15, 0) recursions `Kt_{0,1,2}.pt`, not kept). Every number reproduced.

| claim | verdict | note |
|---|---|---|
| (i) 2·4·2080 δ′ | SURVIVES | wording: Y ∈ [0, W] needs C^ ≥ 0 (fixed) |
| (ii) box ∩ {K ≥ 0, K_aa ≥ 1 + m E silu²} | SURVIVES | 0 violations in 4e5 points; the unclamped corners do fail (`normbox.log`) |
| (iii) γ̄ with tail | SURVIVES | |
| (iv) budget, ‖Z‖₁₄, P(Gᶜ)^(6/7) | NARROWED (bookkeeping) | δ_T is per pattern inside F_ι; interval-valued sampled targets need the strata's seminorm widening; κ̄_a only with λ_lo(K~_SS) > 0, else 1 (all fixed) |
| (v) a-priori bounds, tail ratios | SURVIVES | 0.306972, 71.84615, 1.960052 η |
| Prop F | SURVIVES | exact targets: 2.2483e-3 ± 4e-7; 2.2532e-3 and 2.2433e-3 are target-MC noise around it (fixed) |
| Adam ε (Lemma E and bounds) | SURVIVES, conditional | the ε/s ratios rest on a code-read gradient scale (stated now); \|Δa_out(15,0)\| = 2.017e-6 at the point K~ |
| F3 in the limit | SURVIVES | valid, ~6000× loose; tighter κ_a² form (added) |
| c_32 | SURVIVES | 1.6896062 at p = 12.5629; marginals only |
