# Hypothesis send-backs: batches 31 and 32

One row per distinct untagged hypothesis and reason (× marks repeats). Names omit the TensorEngine namespace. A condition stated in prose is not necessarily a declared side premise. Unfolded conditions would require edits outside the claim binder. Bundle names are retained because renaming the data would change references in the body.

## Batch 31 — 236 hypotheses

### Decay

| Theorem | Hypothesis | Why |
|---|---|---|
| `decay_tangent_momentum_identity_holds` | `HasFDerivAt L ((innerSL ℝ) g) W` | Scale invariance does not ensure differentiability at W. |
| `decay_tangent_momentum_identity_holds` | `∀ (t : ℕ), inner ℝ (W t) (g t) = 0` | Tangency at every step needs the gradient argument at every iterate; a scale symmetry check alone does not check this sequence. |
| `decay_tangent_momentum_identity_holds` | `Filter.Tendsto n Filter.atTop (nhds (U ^ 2))` | Convergence of step energy is a training assumption. No side key here, even though parameterization records step stationarity. |
| `decay_tangent_momentum_identity_holds` | `0 < a` ×2 | Strict contraction needs 0 < lr·wd < 1. The declared-run crossover checks do not cover general decay. |
| `decay_tangent_momentum_identity_holds` | `a < 1` ×2 | Strict contraction needs 0 < lr·wd < 1. The declared-run crossover checks do not cover general decay. |
| `decay_tangent_momentum_identity_holds` | `0 < η` | Positive learning rate not ensured outside the declared-run policy. |
| `decay_tangent_momentum_identity_holds` | `0 < U` | A nonzero limiting step norm is not guaranteed. |
| `decay_tangent_momentum_identity_holds` | `g : ℕ → E` | Function data used in the recurrence hypotheses, not a proof of a gradient or step law. |
| `decay_coherence_certificate_identity_holds` | `0 < a` ×3 | Strict contraction needs 0 < lr·wd < 1. The declared-run crossover checks do not cover general decay. |
| `decay_coherence_certificate_identity_holds` | `a < 1` ×3 | Strict contraction needs 0 < lr·wd < 1. The declared-run crossover checks do not cover general decay. |
| `decay_coherence_certificate_identity_holds` | `0 < η` | Positive learning rate not ensured outside the declared-run policy. |
| `decay_coherence_certificate_identity_holds` | `0 < U` | Stationary step and weight norms need not be strictly positive. |
| `decay_coherence_certificate_identity_holds` | `0 < R` | Stationary step and weight norms need not be strictly positive. |
| `decay_coherence_certificate_identity_holds` | `(1 - a ^ 2) * R ^ 2 + 2 * a * η * M = η ^ 2 * U ^ 2` | Stationary energy balance is not the one-step recursion; requires stationarity. |
| `decay_coherence_certificate_identity_holds` | `\|M\| ≤ R * U` | No declared law ties the scalar M to the norms via Cauchy–Schwarz. |
| `decay_coherence_certificate_identity_holds` | `0 < d` | The decay numerator is restricted relative to the scale N. |
| `decay_coherence_certificate_identity_holds` | `d < N` | The decay numerator is restricted relative to the scale N. |
| `decay_coherence_certificate_identity_holds` | `\|x\| ≤ 2` | The sign average changes outside this input interval; no input bound is declared. |
| `decay_radius_branches_identity_holds` | `0 < a` | Strict contraction needs 0 < lr·wd < 1. The declared-run crossover checks do not cover general decay. |
| `decay_radius_branches_identity_holds` | `a < 1` | Strict contraction needs 0 < lr·wd < 1. The declared-run crossover checks do not cover general decay. |
| `decay_radius_branches_identity_holds` | `0 < η` | Positive learning rate not ensured outside the declared-run policy. |
| `decay_radius_branches_identity_holds` | `0 < U` | The scalar model assumes signs for the update scale and radius; the claim has no corresponding fact or premise. |
| `decay_radius_branches_identity_holds` | `0 ≤ R` | The scalar model assumes signs for the update scale and radius; the claim has no corresponding fact or premise. |
| `decay_radius_branches_identity_holds` | `R ^ 2 = a ^ 2 * R ^ 2 - 2 * a * η * c * R * U + η ^ 2 * U ^ 2` | The scalar radius must satisfy a stationary balance, not just the update equation. |
| `decay_radius_branches_identity_holds` | `0 < q` | The target step-to-radius ratio is not forced into the open unit interval. |
| `decay_radius_branches_identity_holds` | `q < 1` | The target step-to-radius ratio is not forced into the open unit interval. |
| `decay_radius_branches_identity_holds` | `\|c\| ≤ 1` | The scalar radial share has no certified correlation bound. |
| `decay_adam_tangent_orbit_identity_holds` | `0 < a` ×2 | Strict contraction needs 0 < lr·wd < 1. The declared-run crossover checks do not cover general decay. |
| `decay_adam_tangent_orbit_identity_holds` | `a < 1` ×2 | Strict contraction needs 0 < lr·wd < 1. The declared-run crossover checks do not cover general decay. |
| `decay_adam_tangent_orbit_identity_holds` | `0 < ε` ×2 | The optimizer admits zero epsilon; this orbit requires strict positivity. |
| `decay_adam_tangent_orbit_identity_holds` | `0 < η` | Positive learning rate not ensured outside the declared-run policy. |
| `decay_adam_tangent_orbit_identity_holds` | `0 < κ` | The existence conjunct takes an independent positive κ, without the beta equation. |
| `decay_box_identity_holds` | `0 ≤ a` ×2 | The uniform box needs nonnegative lr and 0 < lr·wd ≤ 1. parameterization also states DECAY_BOX without a DecayRun; then the declared-run and rendered crossover guards do not apply. |
| `decay_box_identity_holds` | `a < 1` ×2 | The uniform box needs nonnegative lr and 0 < lr·wd ≤ 1. parameterization also states DECAY_BOX without a DecayRun; then the declared-run and rendered crossover guards do not apply. |
| `decay_box_identity_holds` | `0 ≤ η` ×2 | The uniform box needs nonnegative lr and 0 < lr·wd ≤ 1. parameterization also states DECAY_BOX without a DecayRun; then the declared-run and rendered crossover guards do not apply. |
| `decay_box_identity_holds` | `u : ℕ → E` | Function data used in the recurrence hypotheses, not a proof of a gradient or step law. |

### DyckTracking

| Theorem | Hypothesis | Why |
|---|---|---|
| `dyck_projected_exponential_identity_holds` | `∀ (i : Fin n), P i i ≤ 1 / 2` | Orthogonal projection alone does not cap leverage at one half. |
| `dyck_projected_exponential_identity_holds` | `0 < B` | Requires a positive global bound on an arbitrary family of tests. |
| `dyck_projected_exponential_identity_holds` | `∀ (i : Fin n) (x : ℝ), \|f i x\| ≤ B` | Requires a positive global bound on an arbitrary family of tests. |
| `dyck_projected_variance_identity_holds` | `∀ (i : Fin n), P i i ≤ 1 / 2` | Orthogonal projection alone does not cap leverage at one half. |
| `dyck_projected_variance_identity_holds` | `∀ (i : Fin n), MeasureTheory.MemLp (f i) 2 (ProbabilityTheory.gaussianReal 0 1)` | An unbounded real test under the Gaussian law need not be square integrable; not an executed float tensor. |
| `dyck_projected_cube_identity_holds` | `∀ (i : Fin n), P i i ≤ 1 / 2` | Orthogonal projection alone does not cap leverage at one half. |
| `dyck_projected_cube_identity_holds` | `∀ (i : Fin n), DyckTracking.Family (G i) (D i)` | Family.meas, ac and bound require measurable jets, absolutely continuous sections and common domination. |
| `dyck_projected_cube_identity_holds` | `2 ≤ q` | The estimate requires moment order at least two. |
| `dyck_projected_cube_identity_holds` | `∀ (i : Fin n), MeasureTheory.MemLp (D i) (ENNReal.ofReal q) (ProbabilityTheory.gaussianReal 0 1)` | Integrability and a quantitative Gaussian moment bound on a generic derivative envelope. |
| `dyck_projected_cube_identity_holds` | `∑ i, ∫ (y : ℝ), D i y ^ q ∂ProbabilityTheory.gaussianReal 0 1 ≤ ↑n * M` | Integrability and a quantitative Gaussian moment bound on a generic derivative envelope. |
| `dyck_projected_floor_identity_holds` | `∀ (i : Fin n), P i i ≤ 1 / 2` | Orthogonal projection alone does not cap leverage at one half. |
| `dyck_projected_floor_identity_holds` | `∀ (i : Fin n), DyckTracking.Family (G i) (D i)` | Family.meas, ac and bound require measurable jets, absolutely continuous sections and common domination. |
| `dyck_projected_floor_identity_holds` | `∀ (i : Fin n), MeasureTheory.MemLp (D i) (↑(4 * s + 4)) (ProbabilityTheory.gaussianReal 0 1)` | Integrability and a quantitative Gaussian moment bound on a generic derivative envelope. |
| `dyck_projected_floor_identity_holds` | `∑ i, ∫ (y : ℝ), D i y ^ (4 * s + 4) ∂ProbabilityTheory.gaussianReal 0 1 ≤ ↑n * M` | Integrability and a quantitative Gaussian moment bound on a generic derivative envelope. |
| `dyck_population_identity_holds` | `DyckTracking.Admissible U K` | Admissible requires Reusable (borel, reads, map_bdd) and simple: no repeated matrix orientation on the prefix. |
| `dyck_population_identity_holds` | `DyckTracking.Jetted U K N` | Jetted.gates and moments require polynomial jets near all relevant profile centres. |
| `dyck_population_identity_holds` | `DyckTracking.PolyMaps U ∨ ∃ s, ∀ (i : ι), ρ i ≤ s` | Polynomial scalar maps or a uniform size bound is extra growth control. |
| `dyck_population_identity_holds` | `∀ j < k, DyckTracking.Branched U N ρ j` | Branched requires a uniform pivot dichotomy under regular row laws. |
| `dyck_population_identity_holds` | `U : BorelFeedback.VarDim.Usage C M L` | Usage.causal requires earlier, class-compatible reads. The skeleton inherits Program.ordered (monotone times). |
| `dyck_population_identity_holds` | `N : ι → VardimReal.Forward.PosProfile C` | PosProfile carries positivity at every class, including in function domains. Data used in the body. |
| `dyck_reuse_population_identity_holds` | `DyckTracking.FreeReusable U K` | FreeReusable requires Reusable (borel, reads, map_bdd) and poly, a polynomial bound on every gate. |
| `dyck_reuse_population_identity_holds` | `∀ (i : ι), ∀ j < k, 0 < DyckTracking.pivot U (N i) j` | All earlier pivots must be positive on each profile. |
| `dyck_reuse_population_identity_holds` | `U : BorelFeedback.VarDim.Usage C M 0` | Usage.causal requires earlier, class-compatible reads. The skeleton inherits Program.ordered (monotone times). |
| `dyck_reuse_population_identity_holds` | `N : ι → VardimReal.Forward.PosProfile C` | PosProfile carries positivity at every class, including in function domains. Data used in the body. |
| `dyck_reuse_region_identity_holds` | `DyckTracking.FreeReusable U K` | FreeReusable requires Reusable (borel, reads, map_bdd) and poly, a polynomial bound on every gate. |
| `dyck_reuse_region_identity_holds` | `∃ n₀, ∀ j < K, 0 < DyckTracking.pivot U n₀ j` | Existence of a profile with all positive pivots is a nondegeneracy premise. |
| `dyck_reuse_region_identity_holds` | `U : BorelFeedback.VarDim.Usage C M 0` | Usage.causal requires earlier, class-compatible reads. The skeleton inherits Program.ordered (monotone times). |
| `dyck_reuse_region_identity_holds` | `n₀ : VardimReal.Forward.PosProfile C` | PosProfile carries positivity at every class, including in function domains. Data used in the body. |
| `dyck_reuse_region_identity_holds` | `n : VardimReal.Forward.PosProfile C` | PosProfile carries positivity at every class, including in function domains. Data used in the body. |
| `dyck_source_obstruction_identity_holds` | `a : VardimReal.Forward.PosProfile Bool → ℝ` | PosProfile carries positivity at every class, including in function domains. Data used in the body. |
| `dyck_rate_uniform_identity_holds` | `DyckTracking.Admissible U K` | Admissible requires Reusable (borel, reads, map_bdd) and simple: no repeated matrix orientation on the prefix. |
| `dyck_rate_uniform_identity_holds` | `DyckTracking.PolyMaps U` | Scalar maps need polynomial growth and difference-quotient bounds. |
| `dyck_rate_uniform_identity_holds` | `DyckTracking.InactiveRadius U K N r` | InactiveRadius.pos and dead require controlled radii and local vanishing at zero pivots. |
| `dyck_rate_uniform_identity_holds` | `DyckTracking.JetBoxes U K N r` | JetBoxes.pos, gates and moments require polynomial jets on the full specified balls. |
| `dyck_rate_uniform_identity_holds` | `∀ (i : ι), Metric.closedBall (DyckTracking.thetaStar U (N i) K) (r i) ⊆ S₀` | An arbitrary test domain need not cover the neighbourhoods of all final centres. |
| `dyck_rate_uniform_identity_holds` | `U : BorelFeedback.VarDim.Usage C M L` | Usage.causal requires earlier, class-compatible reads. The skeleton inherits Program.ordered (monotone times). |
| `dyck_rate_uniform_identity_holds` | `N : ι → VardimReal.Forward.PosProfile C` | PosProfile carries positivity at every class, including in function domains. Data used in the body. |
| `dyck_rate_subpoly_identity_holds` | `DyckTracking.Admissible U K` | Admissible requires Reusable (borel, reads, map_bdd) and simple: no repeated matrix orientation on the prefix. |
| `dyck_rate_subpoly_identity_holds` | `DyckTracking.PolyMaps U` | Scalar maps need polynomial growth and difference-quotient bounds. |
| `dyck_rate_subpoly_identity_holds` | `DyckTracking.InactiveRadius U K N r` | InactiveRadius.pos and dead require controlled radii and local vanishing at zero pivots. |
| `dyck_rate_subpoly_identity_holds` | `DyckTracking.JetBoxes U K N r` | JetBoxes.pos, gates and moments require polynomial jets on the full specified balls. |
| `dyck_rate_subpoly_identity_holds` | `∀ (i : ι), Metric.closedBall (DyckTracking.thetaStar U (N i) K) (r i) ⊆ S₀` | An arbitrary test domain need not cover the neighbourhoods of all final centres. |
| `dyck_rate_subpoly_identity_holds` | `U : BorelFeedback.VarDim.Usage C M L` | Usage.causal requires earlier, class-compatible reads. The skeleton inherits Program.ordered (monotone times). |
| `dyck_rate_subpoly_identity_holds` | `N : ι → VardimReal.Forward.PosProfile C` | PosProfile carries positivity at every class, including in function domains. Data used in the body. |
| `dyck_feedback_rate_identity_holds` | `DyckTracking.Admissible U K` | Admissible requires Reusable (borel, reads, map_bdd) and simple: no repeated matrix orientation on the prefix. |
| `dyck_feedback_rate_identity_holds` | `DyckTracking.LocalJets U K ↑R` | LocalJets.gates and moments require polynomial jets near the centres. |
| `dyck_feedback_rate_identity_holds` | `DyckTracking.MapsCont U K ↑R` | Continuity of generic scalar maps at the specified centres is not automatic. |
| `dyck_feedback_rate_identity_holds` | `DyckTracking.Dich U K ↑R` | Each gate must satisfy the inactive/active dichotomy. |
| `dyck_feedback_rate_identity_holds` | `∃ A q e, ∃ S ∈ nhdsSet (DyckTracking.centres U K (↑R) K), ∀ n ∈ DyckTracking.DyckRegion U K ↑R, DyckTracking.PolyJetBy A q e S fun u θ => F n (u, θ)` | Requires a common polynomial jet envelope and neighbourhood across profiles. |
| `dyck_feedback_rate_identity_holds` | `U : BorelFeedback.VarDim.Usage C M L` | Usage.causal requires earlier, class-compatible reads. The skeleton inherits Program.ordered (monotone times). |
| `dyck_feedback_rate_identity_holds` | `F : VardimReal.Forward.PosProfile C → DyckTracking.Observable K L` | PosProfile carries positivity at every class, including in function domains. Data used in the body. |
| `vardim_dyck_moment_free_rate_identity_holds` | `DyckTracking.Admissible U K` | Admissible requires Reusable (borel, reads, map_bdd) and simple: no repeated matrix orientation on the prefix. |
| `vardim_dyck_moment_free_rate_identity_holds` | `BorelFeedback.VarDim.MomentFreeRegular U.skeleton K` | MomentFreeRegular requires measurable gates with polynomial growth. |
| `vardim_dyck_moment_free_rate_identity_holds` | `Programs.Measurable.PolyBounded fun u => f (u, 0)` | The observable need not be polynomially bounded. |
| `vardim_dyck_moment_free_rate_identity_holds` | `U : BorelFeedback.VarDim.Usage C M 0` | Usage.causal requires earlier, class-compatible reads. The skeleton inherits Program.ordered (monotone times). |
| `dyck_schedule_as_identity_holds` | `DyckTracking.Admissible U K` | Admissible requires Reusable (borel, reads, map_bdd) and simple: no repeated matrix orientation on the prefix. |
| `dyck_schedule_as_identity_holds` | `BorelFeedback.VarDim.MomentFreeRegular U.skeleton K` | MomentFreeRegular requires measurable gates with polynomial growth. |
| `dyck_schedule_as_identity_holds` | `Programs.Measurable.PolyBounded fun u => f (u, 0)` | The observable need not be polynomially bounded. |
| `dyck_schedule_as_identity_holds` | `∀ (j : ℕ), n j ∈ DyckTracking.DyckRegion U K ↑R` | Unfolded BoxAS; no claim-local binder. Dyck-region membership and summability restrict the width schedule. |
| `dyck_schedule_as_identity_holds` | `∃ s, Summable fun j => (↑(VardimReal.minDim ↑(n j)))⁻¹ ^ s` | Unfolded BoxAS; no claim-local binder. Dyck-region membership and summability restrict the width schedule. |
| `dyck_schedule_as_identity_holds` | `BorelFeedback.VarDim.DrawCoupling μ n W` | Unfolded BoxAS; no claim-local binder. DrawCoupling requires measurable draws with prescribed Gaussian marginals. |
| `dyck_schedule_as_identity_holds` | `∀ᵐ (ω : Ω) ∂μ, ∀ᶠ (j : ℕ) in Filter.atTop, W j ω ∈ (fun j => BorelFeedback.VarDim.allDraws M (n j)) j` | Unfolded BoxAS; no claim-local binder. Eventual event membership (allDraws here). |
| `dyck_schedule_as_identity_holds` | `U : BorelFeedback.VarDim.Usage C M 0` | Usage.causal requires earlier, class-compatible reads. The skeleton inherits Program.ordered (monotone times). |
| `dyck_schedule_as_identity_holds` | `n : ℕ → VardimReal.Forward.PosProfile C` | PosProfile carries positivity at every class, including in function domains. Data used in the body. |
| `dyck_schedule_as_identity_holds` | `W : (j : ℕ) → Ω → BorelFeedback.VarDim.Draw M (n j)` | Draw is indexed by a positive profile; no separate law proof in the draw. Used data. |
| `dyck_region_unbounded_witness_identity_holds` | `T : BorelFeedback.VarDim.Refocusing DyckTracking.exampleYUsage 3 0` | Refocusing.root requires opposite uses; derive carries read membership and opposite-use proofs in its derivation tree. |
| `dyck_feedback_witness_identity_holds` | `k < 2` | Unfolded Dich; no claim-local binder. |
| `dyck_feedback_witness_identity_holds` | `DyckTracking.RegularLaws ρ (DyckTracking.lawsAt DyckTracking.rmsUsage N k)` | Unfolded Branched; no claim-local binder. The regular-law premise includes mutual absolute continuity and moment control. |
| `dyck_feedback_witness_identity_holds` | `DyckTracking.rmsUsage.skeleton.scalar ℓ = BorelFeedback.Scalar.map Φ` ×2 | Unfolded PolyMaps / MapsCont; no claim-local binder. |
| `dyck_feedback_witness_identity_holds` | `x ∈ DyckTracking.mapCentres DyckTracking.rmsUsage 2 R ℓ` | Unfolded PolyMaps / MapsCont; no claim-local binder. |
| `dyck_feedback_witness_identity_holds` | `N : ι → VardimReal.Forward.PosProfile Bool` | PosProfile carries positivity at every class, including in function domains. Data used in the body. |
| `dyck_feedback_witness_identity_holds` | `R : WithTop ℝ` ×2 | Extended radius data used in the witness; WithTop has no project premise fields. |
| `dyck_cont_map_witness_identity_holds` | `(DyckTracking.sqrtUsage c).skeleton.scalar ℓ = BorelFeedback.Scalar.map Φ` | Unfolded MapsCont; no claim-local binder. |
| `dyck_cont_map_witness_identity_holds` | `x ∈ DyckTracking.mapCentres (DyckTracking.sqrtUsage c) 2 (↑R) ℓ` | Unfolded MapsCont; no claim-local binder. |
| `dyck_cont_map_witness_identity_holds` | `k < 2` | Unfolded Dich; no claim-local binder. |
| `dyck_local_jet_witness_identity_holds` | `DyckTracking.expUsage.skeleton.scalar ℓ = BorelFeedback.Scalar.map Φ` | Unfolded MapsCont; no claim-local binder. |
| `dyck_local_jet_witness_identity_holds` | `x ∈ DyckTracking.mapCentres DyckTracking.expUsage 2 (↑R) ℓ` | Unfolded MapsCont; no claim-local binder. |
| `dyck_local_jet_witness_identity_holds` | `k < 2` | Unfolded Dich; no claim-local binder. |
| `dyck_local_jet_witness_identity_holds` | `1 ≤ R` | The radius bound admits the equal-width witness; Dyck regions themselves allow smaller radii. |
| `dyck_reuse_witness_identity_holds` | `n : VardimReal.Forward.PosProfile Bool` ×2 | PosProfile carries positivity at every class, including in function domains. Data used in the body. |

### DyckRegion

| Theorem | Hypothesis | Why |
|---|---|---|
| `dyck_refocusing_path_sum_identity_holds` | `U : BorelFeedback.VarDim.Usage C M L` | Usage.causal requires earlier, class-compatible reads. The skeleton inherits Program.ordered (monotone times). |
| `dyck_refocusing_path_sum_identity_holds` | `n : VardimReal.Forward.PosProfile C` | PosProfile carries positivity at every class, including in function domains. Data used in the body. |
| `dyck_primitive_block_identity_holds` | `U : BorelFeedback.VarDim.Usage C M L` | Usage.causal requires earlier, class-compatible reads. The skeleton inherits Program.ordered (monotone times). |
| `dyck_structural_pivot_identity_holds` | `h : U.Pivot u B` | Pivot.earlier, mat_eq, tr_eq and reads_le constrain the replacement set. The proof h is used by eliminate and Sim. |
| `dyck_structural_pivot_identity_holds` | `∀ (r : BorelFeedback.Row u) (t : BorelFeedback.Row 0), U.skeleton.gate u r t = ∑ a ∈ B, c a * U.skeleton.gate a (fun j => Programs.eg r ↑j) t` | Requires exact linear dependence of the pivot gate on its block-mates. |
| `dyck_structural_pivot_identity_holds` | `∀ (j : ℕ) (x y : BorelFeedback.Row j) (t : BorelFeedback.Row 0), (∀ (i : Fin j), ↑i ∈ U.reads j → x i = y i) → U.skeleton.gate j x t = U.skeleton.gate j y t` | The original gate must respect its declared read set; Usage.causal does not ensure it. |
| `dyck_structural_pivot_identity_holds` | `U : BorelFeedback.VarDim.Usage C M 0` | Usage.causal requires earlier, class-compatible reads. The skeleton inherits Program.ordered (monotone times). |
| `dyck_structural_pivot_identity_holds` | `T' : BorelFeedback.VarDim.Refocusing (U.eliminate u B c h) k r` | Refocusing.root requires opposite uses; derive carries read membership and opposite-use proofs in its derivation tree. |
| `dyck_structural_pivot_identity_holds` | `n : VardimReal.Forward.PosProfile C` | PosProfile carries positivity at every class, including in function domains. Data used in the body. |
| `dyck_structural_pivot_identity_holds` | `W : BorelFeedback.VarDim.Draw M n` | Draw is indexed by a positive profile; no separate law proof in the draw. Used data. |

### Universality

| Theorem | Hypothesis | Why |
|---|---|---|
| `netsor_general_master_univ_identity_holds` | `Programs.Univ.Std μ` | Std.prob, int, mean, var require a probability law with integrable square, mean zero and second moment one. |
| `netsor_general_master_univ_identity_holds` | `∀ (k : ℕ), MeasureTheory.Integrable (fun x => \|x\| ^ k) μ` | All absolute moments of an arbitrary real entry law must exist; not the finite-float integrability case. |
| `netsor_general_master_univ_identity_holds` | `∀ (k : ℕ), Programs.Univ.PolySmooth (φ k)` | Generic instruction maps need polynomial smoothness or global Lipschitz control. |
| `netsor_general_master_univ_identity_holds` | `Limits.PseudoLipschitz ψ L p` | A generic test or activation need not satisfy this pseudo-Lipschitz bound. |
| `netsor_general_master_univ_identity_holds` | `0 < ε` | Unfolded MasterConcl; no claim-local binder. Positive tolerance. |
| `netsor_general_master_univ_subg_identity_holds` | `Programs.Univ.Std μ` | Std.prob, int, mean, var require a probability law with integrable square, mean zero and second moment one. |
| `netsor_general_master_univ_subg_identity_holds` | `Programs.Univ.SubG μ` | A sub-Gaussian entry law is not declared or checked here. |
| `netsor_general_master_univ_subg_identity_holds` | `∀ (k : ℕ), Programs.Univ.PolySmooth (φ k)` | Generic instruction maps need polynomial smoothness or global Lipschitz control. |
| `netsor_general_master_univ_subg_identity_holds` | `Limits.PseudoLipschitz ψ L p` | A generic test or activation need not satisfy this pseudo-Lipschitz bound. |
| `netsor_general_master_univ_subg_identity_holds` | `0 < ε` | Unfolded MasterConcl; no claim-local binder. Positive tolerance. |
| `master_univ_mix_identity_holds` | `Programs.Univ.Std μ` | Std.prob, int, mean, var require a probability law with integrable square, mean zero and second moment one. |
| `master_univ_mix_identity_holds` | `∀ (k : ℕ), MeasureTheory.Integrable (fun x => \|x\| ^ k) μ` | All absolute moments of an arbitrary real entry law must exist; not the finite-float integrability case. |
| `master_univ_mix_identity_holds` | `∀ (k : ℕ), Programs.Univ.PolySmooth (φ k)` | Generic instruction maps need polynomial smoothness or global Lipschitz control. |
| `master_univ_mix_identity_holds` | `Limits.PseudoLipschitz ψ L p` | A generic test or activation need not satisfy this pseudo-Lipschitz bound. |
| `master_univ_mix_identity_holds` | `0 < ε` | Unfolded MasterConcl; no claim-local binder. Positive tolerance. |
| `netsor_general_master_univ_lip_identity_holds` | `Programs.Univ.Std μ` | Std.prob, int, mean, var require a probability law with integrable square, mean zero and second moment one. |
| `netsor_general_master_univ_lip_identity_holds` | `Programs.Univ.SubG μ` | A sub-Gaussian entry law is not declared or checked here. |
| `netsor_general_master_univ_lip_identity_holds` | `∀ (k : ℕ), ∃ L, ∀ (u v : Fin k → ℝ), \|φ k u - φ k v\| ≤ L * ‖u - v‖` | Generic instruction maps need polynomial smoothness or global Lipschitz control. |
| `netsor_general_master_univ_lip_identity_holds` | `Limits.PseudoLipschitz ψ L p` | A generic test or activation need not satisfy this pseudo-Lipschitz bound. |
| `netsor_general_master_univ_lip_identity_holds` | `0 < ε` | Unfolded MasterConcl; no claim-local binder. Positive tolerance. |
| `netsor_layered_univ_identity_holds` | `Programs.Univ.Std μ` | Std.prob, int, mean, var require a probability law with integrable square, mean zero and second moment one. |
| `netsor_layered_univ_identity_holds` | `∀ (k : ℕ), MeasureTheory.Integrable (fun x => \|x\| ^ k) μ` | All absolute moments of an arbitrary real entry law must exist; not the finite-float integrability case. |
| `netsor_layered_univ_identity_holds` | `Programs.Univ.Layered mat φ K` | Layered restricts dependencies to earlier matrix layers. |
| `netsor_layered_univ_identity_holds` | `∀ (k : ℕ), ∃ L p, Limits.PseudoLipschitz (φ k) L p` | A generic test or activation need not satisfy this pseudo-Lipschitz bound. |
| `netsor_layered_univ_identity_holds` | `Limits.PseudoLipschitz ψ L p` | A generic test or activation need not satisfy this pseudo-Lipschitz bound. |
| `netsor_layered_univ_identity_holds` | `k < d + L * B` ×2 | Unfolded Layered; no claim-local binder. Instruction range and agreement on earlier layers. |
| `netsor_layered_univ_identity_holds` | `∀ (s : Fin k), Programs.Univ.netMat d L B ↑s < Programs.Univ.netMat d L B k → u s = u' s` ×2 | Unfolded Layered; no claim-local binder. Instruction range and agreement on earlier layers. |
| `netsor_layered_haar_identity_holds` | `Programs.Univ.Layered mat φ K` | Layered restricts dependencies to earlier matrix layers. |
| `netsor_layered_haar_identity_holds` | `∀ (k : ℕ), ∃ L p, Limits.PseudoLipschitz (φ k) L p` | A generic test or activation need not satisfy this pseudo-Lipschitz bound. |
| `netsor_layered_haar_identity_holds` | `Limits.PseudoLipschitz ψ L p` | A generic test or activation need not satisfy this pseudo-Lipschitz bound. |
| `operator_norm_subgaussian_identity_holds` | `∀ (e : Programs.Idx M n), ProbabilityTheory.HasSubgaussianMGF id c (ν e)` | Requires sub-Gaussian MGF control at the specified variance proxy. |
| `operator_norm_subgaussian_identity_holds` | `ProbabilityTheory.HasSubgaussianMGF id c μ` | Requires sub-Gaussian MGF control at the specified variance proxy. |
| `operator_norm_subgaussian_identity_holds` | `c : NNReal` ×2 | Nonnegative real subtype with a sign proof, used in the formula. |
| `entry_laws_standardised_identity_holds` | `∀ᵐ (x : ℝ) ∂μ, x ∈ Set.Icc a b` | Bounded support, centring and a nonzero second moment are extra law conditions. |
| `entry_laws_standardised_identity_holds` | `∫ (x : ℝ), x ∂μ = 0` | Bounded support, centring and a nonzero second moment are extra law conditions. |
| `entry_laws_standardised_identity_holds` | `0 < ∫ (x : ℝ), x ^ 2 ∂μ` | Bounded support, centring and a nonzero second moment are extra law conditions. |
| `netsor_tanh_uniform_identity_holds` | `Limits.PseudoLipschitz ψ L p` ×2 | A generic test or activation need not satisfy this pseudo-Lipschitz bound. |
| `netsor_tanh_uniform_identity_holds` | `0 < ε` ×2 | Unfolded MasterConcl; no claim-local binder. Positive tolerance. |
| `netsor_tanh_two_matrix_witness_identity_holds` | `σ 0 ≠ 0` | Both matrix scales must be nonzero for the nondegeneracy witness. |
| `netsor_tanh_two_matrix_witness_identity_holds` | `σ 1 ≠ 0` | Both matrix scales must be nonzero for the nondegeneracy witness. |
| `netsor_relu_two_matrix_witness_identity_holds` | `σ 0 ≠ 0` | Both matrix scales must be nonzero for the nondegeneracy witness. |
| `netsor_relu_two_matrix_witness_identity_holds` | `σ 1 ≠ 0` | Both matrix scales must be nonzero for the nondegeneracy witness. |
| `netsor_mlp_t_steps_executed_univ_identity_holds` | `Programs.Univ.Std μ` | Std.prob, int, mean, var require a probability law with integrable square, mean zero and second moment one. |
| `netsor_mlp_t_steps_executed_univ_identity_holds` | `Programs.Univ.SubG μ` | A sub-Gaussian entry law is not declared or checked here. |
| `netsor_mlp_t_steps_executed_univ_identity_holds` | `Programs.GenX.Lip act` | Global Lipschitz, bounded derivative or polynomial smoothness condition on generic functions; not every activation/loss qualifies. |
| `netsor_mlp_t_steps_executed_univ_identity_holds` | `Programs.GenX.Lip dact` | Global Lipschitz, bounded derivative or polynomial smoothness condition on generic functions; not every activation/loss qualifies. |
| `netsor_mlp_t_steps_executed_univ_identity_holds` | `∀ (x : ℝ), \|dact x\| ≤ B` | Global Lipschitz, bounded derivative or polynomial smoothness condition on generic functions; not every activation/loss qualifies. |
| `netsor_mlp_t_steps_executed_univ_identity_holds` | `Programs.GenX.Lip dl` | Global Lipschitz, bounded derivative or polynomial smoothness condition on generic functions; not every activation/loss qualifies. |
| `netsor_mlp_t_steps_executed_univ_identity_holds` | `Programs.Univ.PolySmooth fun u => act (u 0)` | Global Lipschitz, bounded derivative or polynomial smoothness condition on generic functions; not every activation/loss qualifies. |
| `netsor_mlp_t_steps_executed_univ_identity_holds` | `Programs.Univ.PolySmooth fun u => dact (u 0)` | Global Lipschitz, bounded derivative or polynomial smoothness condition on generic functions; not every activation/loss qualifies. |
| `netsor_mlp_t_steps_network_law_univ_identity_holds` | `Programs.Univ.Std μ` | Std.prob, int, mean, var require a probability law with integrable square, mean zero and second moment one. |
| `netsor_mlp_t_steps_network_law_univ_identity_holds` | `Programs.Univ.SubG μ` | A sub-Gaussian entry law is not declared or checked here. |
| `netsor_mlp_t_steps_network_law_univ_identity_holds` | `Programs.Univ.PolySmooth fun u => act (u 0)` | Global Lipschitz, bounded derivative or polynomial smoothness condition on generic functions; not every activation/loss qualifies. |
| `netsor_mlp_t_steps_network_law_univ_identity_holds` | `Programs.Univ.PolySmooth fun u => dact (u 0)` | Global Lipschitz, bounded derivative or polynomial smoothness condition on generic functions; not every activation/loss qualifies. |
| `netsor_mlp_t_steps_network_law_univ_identity_holds` | `Programs.GenX.Lip act` | Global Lipschitz, bounded derivative or polynomial smoothness condition on generic functions; not every activation/loss qualifies. |
| `netsor_mlp_t_steps_network_law_univ_identity_holds` | `Programs.GenX.Lip dact` | Global Lipschitz, bounded derivative or polynomial smoothness condition on generic functions; not every activation/loss qualifies. |
| `netsor_mlp_t_steps_network_law_univ_identity_holds` | `Programs.GenX.Lip dl` | Global Lipschitz, bounded derivative or polynomial smoothness condition on generic functions; not every activation/loss qualifies. |
| `netsor_mlp_t_steps_network_law_univ_identity_holds` | `∃ B, ∀ (x : ℝ), \|dact x\| ≤ B` | Global Lipschitz, bounded derivative or polynomial smoothness condition on generic functions; not every activation/loss qualifies. |
| `netsor_mlp_tanh_logistic_univ_identity_holds` | `Programs.Univ.Std μ` | Std.prob, int, mean, var require a probability law with integrable square, mean zero and second moment one. |
| `netsor_mlp_tanh_logistic_univ_identity_holds` | `Programs.Univ.SubG μ` | A sub-Gaussian entry law is not declared or checked here. |

### Solver

| Theorem | Hypothesis | Why |
|---|---|---|
| `lp_certificate_identity_holds` | `r ∈ c.rows` | Unfolded LexMax; no claim-local binder. Row and objective indices, feasibility and agreement on fixed variables. |
| `lp_certificate_identity_holds` | `hk : k < c.order.length` | Unfolded LexMax; no claim-local binder. Row and objective indices, feasibility and agreement on fixed variables. |
| `lp_certificate_identity_holds` | `Solver.Feasible c.rows x` | Unfolded LexMax; no claim-local binder. Row and objective indices, feasibility and agreement on fixed variables. |
| `lp_certificate_identity_holds` | `∀ j ∈ c.pins ++ List.take k c.order, x j = (fun i => ↑(c.at i)) j` | Unfolded LexMax; no claim-local binder. Row and objective indices, feasibility and agreement on fixed variables. |
| `lp_certificate_identity_holds` | `c : Solver.Certificate` | Certificate data used in the body. Certificate, Uniqueness and FixedPoint have no direct proof fields; nested Rat carries den_nz and reduced, not feasibility. |
| `envelope_certificate_identity_holds` | `us : List Solver.Uniqueness` | Certificate data used in the body. Certificate, Uniqueness and FixedPoint have no direct proof fields; nested Rat carries den_nz and reduced, not feasibility. |
| `uniqueness_certificate_identity_holds` | `u : Solver.Uniqueness` | Certificate data used in the body. Certificate, Uniqueness and FixedPoint have no direct proof fields; nested Rat carries den_nz and reduced, not feasibility. |
| `fixed_point_certificate_identity_holds` | `∀ (a : ℕ), 0 ≤ w a` | Unfolded FixedPoint.Sound; no claim-local binder. Nonnegative rays and read exponents are required. |
| `fixed_point_certificate_identity_holds` | `∀ (i : ℕ), 0 ≤ t i` | Unfolded FixedPoint.Sound; no claim-local binder. Nonnegative rays and read exponents are required. |
| `fixed_point_certificate_identity_holds` | `c.Feasible κ w t x` | Unfolded FixedPoint.Sound; no claim-local binder. Feasibility and the solved-row, split and variable domains. |
| `fixed_point_certificate_identity_holds` | `r ∈ c.solvedRows` | Unfolded FixedPoint.Sound; no claim-local binder. Feasibility and the solved-row, split and variable domains. |
| `fixed_point_certificate_identity_holds` | `d ∈ c.solvedSplits` | Unfolded FixedPoint.Sound; no claim-local binder. Feasibility and the solved-row, split and variable domains. |
| `fixed_point_certificate_identity_holds` | `i ∉ c.vars` | Unfolded FixedPoint.Sound; no claim-local binder. Feasibility and the solved-row, split and variable domains. |
| `fixed_point_certificate_identity_holds` | `c : Solver.FixedPoint` | Certificate data used in the body. Certificate, Uniqueness and FixedPoint have no direct proof fields; nested Rat carries den_nz and reduced, not feasibility. |

### VardimModes

| Theorem | Hypothesis | Why |
|---|---|---|
| `vardim_ratio_modes_identity_holds` | `P : VardimReal.FeedbackPLProgram S T L p` | FeedbackPLProgram.L_nonneg, input_pl and moment_pl impose joint pseudo-Lipschitz bounds on inputs and moments. |
| `vardim_ratio_modes_identity_holds` | `hρ : ∀ (a : C), 0 < ρ a` | Positive limiting width ratios, their convergence and divergence of the width scale are schedule assumptions. |
| `vardim_ratio_modes_identity_holds` | `hn : ∀ (a : C), Filter.Tendsto (fun m => ↑(n m a) / w m) Filter.atTop (nhds (ρ a))` | Positive limiting width ratios, their convergence and divergence of the width scale are schedule assumptions. |
| `vardim_ratio_modes_identity_holds` | `hw : Filter.Tendsto w Filter.atTop Filter.atTop` | Positive limiting width ratios, their convergence and divergence of the width scale are schedule assumptions. |
| `vardim_ratio_modes_as_identity_holds` | `P : VardimReal.FeedbackPLProgram S T L p` | FeedbackPLProgram.L_nonneg, input_pl and moment_pl impose joint pseudo-Lipschitz bounds on inputs and moments. |
| `vardim_ratio_modes_as_identity_holds` | `hρ : ∀ (a : C), 0 < ρ a` | Positive limiting width ratios, their convergence and divergence of the width scale are schedule assumptions. |
| `vardim_ratio_modes_as_identity_holds` | `hn : ∀ (a : C), Filter.Tendsto (fun m => ↑(n m a) / w m) Filter.atTop (nhds (ρ a))` | Positive limiting width ratios, their convergence and divergence of the width scale are schedule assumptions. |
| `vardim_ratio_modes_as_identity_holds` | `hw : Filter.Tendsto w Filter.atTop Filter.atTop` | Positive limiting width ratios, their convergence and divergence of the width scale are schedule assumptions. |
| `vardim_ratio_modes_as_identity_holds` | `hs : Summable fun m => (w m)⁻¹ ^ s` | Divergence does not ensure inverse-power summability. |
| `vardim_box_modes_identity_holds` | `P : VardimReal.FeedbackPLProgram S T L p` | FeedbackPLProgram.L_nonneg, input_pl and moment_pl impose joint pseudo-Lipschitz bounds on inputs and moments. |
| `vardim_box_modes_identity_holds` | `f ∈ ProgramsModes.plTests (T + T)` | Unfolded BoxModes / BoxConditionalAS; no claim-local binder. PL tests, probability space, marginal-preserving draws and conditioning sub-σ-algebras. |
| `vardim_box_modes_identity_holds` | `MeasureTheory.IsProbabilityMeasure P` | Unfolded BoxModes / BoxConditionalAS; no claim-local binder. PL tests, probability space, marginal-preserving draws and conditioning sub-σ-algebras. |
| `vardim_box_modes_identity_holds` | `∀ (N : ProgramsModes.BoxProfile C R), MeasureTheory.MeasurePreserving (W N) P (VardimReal.law S ↑N)` | Unfolded BoxModes / BoxConditionalAS; no claim-local binder. PL tests, probability space, marginal-preserving draws and conditioning sub-σ-algebras. |
| `vardim_box_modes_identity_holds` | `∀ (N : ProgramsModes.BoxProfile C R), B N ≤ mΩ` | Unfolded BoxModes / BoxConditionalAS; no claim-local binder. PL tests, probability space, marginal-preserving draws and conditioning sub-σ-algebras. |
| `vardim_box_modes_identity_holds` | `W : (N : ProgramsModes.BoxProfile C R) → Ω → VardimReal.WIdx S ↑N → ℝ` | Function on BoxProfile, a subtype carrying Balanced (positive widths and the ratio box). No independent law proof. |
| `vardim_box_modes_identity_holds` | `B : ProgramsModes.BoxProfile C R → MeasurableSpace Ω` | Function on BoxProfile, a subtype carrying Balanced (positive widths and the ratio box). No independent law proof. |

## Batch 32 — 133 hypotheses

### SignStein

| Theorem | Hypothesis | Why |
|---|---|---|
| `sign_sum_second_moment_identity_holds` | `∀ (j k : Fin n), j ≠ k → ProbabilityTheory.IndepFun (Z j) (Z k) MeasureTheory.volume` | Pairwise independence is not implied by integrability or by coordinate marginals. |
| `sign_sum_second_moment_identity_holds` | `0 ≤ a` ×2 | Additional sign or range restriction on the response or moment parameters. |
| `sign_sum_second_moment_identity_holds` | `0 ≤ ρ` ×2 | Additional sign or range restriction on the response or moment parameters. |
| `sign_sum_second_moment_identity_holds` | `∀ (j : Fin n), τ ≤ ∫ (ω : Ω), Z j ω ^ 2 ∧ ∫ (ω : Ω), Z j ω ^ 2 ≤ 1` | Uniform bounds on the second moments or signed responses need a law premise. |
| `sign_sum_second_moment_identity_holds` | `∀ (j : Fin n), a * ρ ≤ s * ∫ (ω : Ω), Z j ω ∧ s * ∫ (ω : Ω), Z j ω ≤ b * ρ` | Uniform bounds on the second moments or signed responses need a law premise. |
| `sign_sum_second_moment_identity_holds` | `0 ≤ τ` | Additional sign or range restriction on the response or moment parameters. |
| `sign_sum_second_moment_identity_holds` | `ρ ^ 2 ≤ 1` | Additional sign or range restriction on the response or moment parameters. |
| `sign_sum_second_moment_identity_holds` | `τ * ↑n + a ^ 2 * (↑n * (↑n - 1)) * ρ ^ 2 ≤ H` | The comparison requires H already between the two supplied moment bounds. |
| `sign_sum_second_moment_identity_holds` | `H ≤ ↑n + b ^ 2 * (↑n * (↑n - 1)) * ρ ^ 2` | The comparison requires H already between the two supplied moment bounds. |
| `sign_sum_second_moment_identity_holds` | `∀ (j : Fin n), ∫ (ω : Ω), Z j ω ^ 2 ≤ 1` | Uniform bounds on the second moments or signed responses need a law premise. |
| `sign_sum_second_moment_identity_holds` | `∀ (j : Fin n), a * ρ ≤ s * ∫ (ω : Ω), Z j ω` | Uniform bounds on the second moments or signed responses need a law premise. |
| `sign_sum_small_ball_identity_holds` | `0 ≤ K0` ×2 | Requires signs for the kurtosis constant or proposed second-moment floor. |
| `sign_sum_small_ball_identity_holds` | `∫ (ω : Ω), (y ω - ∫ (ω' : Ω), y ω') ^ 4 ≤ K0 * (∫ (ω : Ω), y ω ^ 2) ^ 2` ×2 | Fourth-moment control relative to the second moment is stronger than finite fourth moment. |
| `sign_sum_small_ball_identity_holds` | `0 < A * D` | Requires signs for the kurtosis constant or proposed second-moment floor. |
| `sign_sum_small_ball_identity_holds` | `A * D ≤ ∫ (ω : Ω), y ω ^ 2` | The quantitative moment inequality is not a finite-float regularity fact. |
| `sign_sum_small_ball_identity_holds` | `ProbabilityTheory.iIndepFun Z MeasureTheory.volume` | Joint independence of the coordinate terms is not declared. |
| `sign_sum_small_ball_identity_holds` | `∀ (j : Fin n), ∫ (ω : Ω), Z j ω ^ 2 ≤ 1` | The quantitative moment inequality is not a finite-float regularity fact. |
| `sign_sum_small_ball_identity_holds` | `∀ (j : Fin n), ∫ (ω : Ω), Z j ω ^ 4 ≤ κ` | The quantitative moment inequality is not a finite-float regularity fact. |
| `sign_sum_small_ball_identity_holds` | `∀ (j : Fin n), 0 ≤ (∫ (ω : Ω), Z j ω) * ∫ (ω : Ω), Z j ω ^ 3` | The quantitative moment inequality is not a finite-float regularity fact. |
| `sign_sum_small_ball_identity_holds` | `0 < τ` | Requires signs for the kurtosis constant or proposed second-moment floor. |
| `sign_sum_small_ball_identity_holds` | `τ * ↑n ≤ ∫ (ω : Ω), (∑ j, Z j ω) ^ 2` | The quantitative moment inequality is not a finite-float regularity fact. |
| `sign_sum_coherent_identity_holds` | `∀ (j k : Fin n), j ≠ k → ProbabilityTheory.IndepFun (Z j) (Z k) MeasureTheory.volume` | Pairwise independence is not implied by integrability or by coordinate marginals. |
| `sign_sum_coherent_identity_holds` | `0 < a` | Extra sign or range condition on the coherence parameters. |
| `sign_sum_coherent_identity_holds` | `a ≤ 1` | Extra sign or range condition on the coherence parameters. |
| `sign_sum_coherent_identity_holds` | `0 ≤ ρ` | Extra sign or range condition on the coherence parameters. |
| `sign_sum_coherent_identity_holds` | `∀ (j : Fin n), ∫ (ω : Ω), Z j ω ^ 2 ≤ 1` | Uniform second-moment cap and signed response floor are law assumptions. |
| `sign_sum_coherent_identity_holds` | `∀ (j : Fin n), a * ρ ≤ s * ∫ (ω : Ω), Z j ω` | Uniform second-moment cap and signed response floor are law assumptions. |
| `sign_sum_coherent_identity_holds` | `4 ≤ a ^ 2 * δ * (↑n * ρ ^ 2)` | High confidence requires sufficient width relative to the response and failure probability. |
| `sign_noncancellation_counterexamples_identity_holds` | `ProbabilityTheory.IndepFun Z₁ Z₂ MeasureTheory.volume` | The example requires independent Rademacher variables; no declared law key. |
| `sign_noncancellation_counterexamples_identity_holds` | `MeasureTheory.volume.real {ω \| Z₁ ω = 1} = 1 / 2` | The example requires independent Rademacher variables; no declared law key. |
| `sign_noncancellation_counterexamples_identity_holds` | `MeasureTheory.volume.real {ω \| Z₁ ω = -1} = 1 / 2` | The example requires independent Rademacher variables; no declared law key. |
| `sign_noncancellation_counterexamples_identity_holds` | `MeasureTheory.volume.real {ω \| Z₂ ω = 1} = 1 / 2` | The example requires independent Rademacher variables; no declared law key. |
| `sign_noncancellation_counterexamples_identity_holds` | `MeasureTheory.volume.real {ω \| Z₂ ω = -1} = 1 / 2` | The example requires independent Rademacher variables; no declared law key. |
| `sign_noncancellation_counterexamples_identity_holds` | `3 ≤ K` | The three-point law and sign computation use a kurtosis floor and restricted remainder. |
| `sign_noncancellation_counterexamples_identity_holds` | `\|r\| < √3` | The three-point law and sign computation use a kurtosis floor and restricted remainder. |
| `sign_noncancellation_counterexamples_identity_holds` | `∀ (j : Fin (2 * m)), X j = 1 ∨ X j = -1` | A sign-valued input is required; the arbitrary vector has no declared support. |
| `sign_noncancellation_counterexamples_identity_holds` | `0 < c` ×2 | The counterexample restricts signal strength or excludes sign ties. |
| `sign_noncancellation_counterexamples_identity_holds` | `\|r\| ≠ c` | The counterexample restricts signal strength or excludes sign ties. |
| `sign_noncancellation_counterexamples_identity_holds` | `c ≤ √3` | The counterexample restricts signal strength or excludes sign ties. |
| `gaussian_effective_positions_identity_holds` | `0 < S i i` ×2 | Joint Gaussianity permits degeneracy, including zero variance or a vanishing tested covariance. |
| `gaussian_effective_positions_identity_holds` | `0 < ∑ p, ∑ q, g p * g q * S p q` | Joint Gaussianity permits degeneracy, including zero variance or a vanishing tested covariance. |
| `gaussian_effective_positions_identity_holds` | `∑ p, S i p * g p ≠ 0` ×2 | Joint Gaussianity permits degeneracy, including zero variance or a vanishing tested covariance. |
| `gaussian_effective_positions_identity_holds` | `g i * σ i ≠ 0` | Joint Gaussianity permits degeneracy, including zero variance or a vanishing tested covariance. |
| `gaussian_effective_positions_identity_holds` | `0 < m` | Uniformly comparable nonzero weighted scales are not guaranteed by joint Gaussianity. |
| `gaussian_effective_positions_identity_holds` | `∀ (p : Fin P), m ≤ \|g p * σ p\| ∧ \|g p * σ p\| ≤ M` | Uniformly comparable nonzero weighted scales are not guaranteed by joint Gaussianity. |
| `gaussian_effective_positions_identity_holds` | `0 < ρ₀` | Joint Gaussianity does not ensure a positive correlation floor or like-signed coefficients. |
| `gaussian_effective_positions_identity_holds` | `∀ (p : Fin P), ρ₀ * √(S i i * S p p) ≤ S i p` | Joint Gaussianity does not ensure a positive correlation floor or like-signed coefficients. |
| `gaussian_effective_positions_identity_holds` | `∀ (p : Fin P), 0 ≤ g p` | Joint Gaussianity does not ensure a positive correlation floor or like-signed coefficients. |
| `gaussian_effective_positions_identity_holds` | `ε ≠ 0` | The two-position example excludes a zero coefficient, not ruled out by the Gaussian law. |
| `gaussian_effective_positions_identity_holds` | `ρ ^ 2 ≤ 1` | The scalar comparison takes a free ρ; no binder identifies it with a correlation of the Gaussian positions. |

### VardimStretched

| Theorem | Hypothesis | Why |
|---|---|---|
| `gaussian_lipschitz_concentration_identity_holds` | `LipschitzWith K f` | The arbitrary real map need not be globally K-Lipschitz. |
| `gaussian_lipschitz_concentration_identity_holds` | `0 < K` | The Gaussian tail expression needs K strictly positive; NNReal also admits zero. |
| `gaussian_lipschitz_concentration_identity_holds` | `K : NNReal` | Nonnegative real subtype with a sign proof, used in the formula. |
| `vardim_forward_stretched_rate_identity_holds` | `P : VardimReal.PLProgram S T L p` | PLProgram.L_nonneg, momentFree and pl impose a nonnegative constant, no moment dependence and PL input bounds. |
| `vardim_forward_stretched_rate_identity_holds` | `hf : S.Forward T` | No general guarantee excludes transposed instructions. |
| `vardim_forward_stretched_rate_identity_holds` | `hψ : Limits.PseudoLipschitz ψ Lψ pψ` | A generic test or activation need not satisfy this pseudo-Lipschitz bound. |
| `vardim_forward_stretched_iff_identity_holds` | `∀ (c : C), 0 < ρ c` | Positive limiting ratios and convergence of the width schedule are additional assumptions. |
| `vardim_forward_stretched_iff_identity_holds` | `∀ (c : C), Filter.Tendsto (fun m => ↑(n m c) / w m) Filter.atTop (nhds (ρ c))` | Positive limiting ratios and convergence of the width schedule are additional assumptions. |
| `vardim_lipschitz_balanced_rate_identity_holds` | `P : VardimReal.FeedbackPLProgram S T L 0` | FeedbackPLProgram.L_nonneg, input_pl and moment_pl impose joint pseudo-Lipschitz bounds on inputs and moments. |
| `vardim_lipschitz_balanced_rate_identity_holds` | `hf : Limits.PseudoLipschitz f Lf 0` | A generic test or activation need not satisfy this pseudo-Lipschitz bound. |
| `vardim_lipschitz_stretched_iff_identity_holds` | `∀ (c : C), 0 < ρ c` | Positive limiting ratios and convergence of the width schedule are additional assumptions. |
| `vardim_lipschitz_stretched_iff_identity_holds` | `∀ (c : C), Filter.Tendsto (fun m => ↑(n m c) / w m) Filter.atTop (nhds (ρ c))` | Positive limiting ratios and convergence of the width schedule are additional assumptions. |
| `vardim_beta_star_rate_identity_holds` | `P.Valid p q` | Valid imposes steps_lt, input/moment/test read dependence, input_vec/moment_vec/test_vec, input_scalar/moment_scalar/test_scalar, padding, regularity and test_regularity. |
| `vardim_beta_star_rate_identity_holds` | `1 ≤ P.depth` | A concrete program may have no MatMul; this is stronger than a positive depth budget. |
| `vardim_beta_star_three_identity_holds` | `P.Valid p q` | Valid imposes steps_lt, input/moment/test read dependence, input_vec/moment_vec/test_vec, input_scalar/moment_scalar/test_scalar, padding, regularity and test_regularity. |
| `vardim_beta_star_stretched_iff_identity_holds` | `∀ (c : C), 0 < ρ c` | Positive limiting ratios and convergence of the width schedule are additional assumptions. |
| `vardim_beta_star_stretched_iff_identity_holds` | `∀ (c : C), Filter.Tendsto (fun m => ↑(n m c) / w m) Filter.atTop (nhds (ρ c))` | Positive limiting ratios and convergence of the width schedule are additional assumptions. |
| `vardim_borel_power_lower_identity_holds` | `_hb : 2 < b` | Requires a superquadratic power test. |
| `vardim_borel_power_lower_identity_holds` | `k < (VardimReal.BorelTails.oneRow c (VardimReal.BorelTails.powerTest b)).D` | Unfolded Polynomial; no claim-local binder. |
| `vardim_borel_controlled_lower_identity_holds` | `_hh : 0 < h` | The example needs a subquadratic positive exponent, positive scale and a strict rate threshold. |
| `vardim_borel_controlled_lower_identity_holds` | `_hh₂ : h < 2` | The example needs a subquadratic positive exponent, positive scale and a strict rate threshold. |
| `vardim_borel_controlled_lower_identity_holds` | `_hB : 0 < B` | The example needs a subquadratic positive exponent, positive scale and a strict rate threshold. |
| `vardim_borel_controlled_lower_identity_holds` | `_ha : 1 / (2 * B ^ (2 / h)) < a` | The example needs a subquadratic positive exponent, positive scale and a strict rate threshold. |
| `vardim_borel_controlled_lower_identity_holds` | `k < (VardimReal.BorelTails.oneRow c (VardimReal.BorelTails.expPowerTest h B)).D` | Unfolded ControlledAt; no claim-local binder. |
| `vardim_borel_no_uniform_exponent_identity_holds` | `_hβ : 0 < β` | The candidate stretched exponent is required to be positive. |
| `vardim_borel_depth_sharp_identity_holds` | `_hq : 1 ≤ q` | Positive/nonnegative polynomial growth label required; no side key certifies the exponent range. |
| `vardim_borel_box_sharp_identity_holds` | `_hq : 1 ≤ q` | Positive/nonnegative polynomial growth label required; no side key certifies the exponent range. |
| `vardim_controlled_transpose_diverges_identity_holds` | `k < (VardimReal.BorelTails.refocus k✝ (VardimReal.BorelTails.expPowerTest h 1)).D` | Unfolded ControlledAt; no claim-local binder. |
| `vardim_controlled_transpose_diverges_identity_holds` | `Measurable f` | Unfolded RefocusLimitLaw; no claim-local binder. |
| `vardim_controlled_transpose_finite_lower_identity_holds` | `k < VardimReal.BorelTails.finiteCenterWitness.D` | Unfolded ControlledAt; no claim-local binder. |
| `vardim_controlled_transpose_finite_lower_identity_holds` | `Measurable f` | Unfolded RefocusLimitLaw; no claim-local binder. |
| `vardim_controlled_transpose_finite_as_failure_identity_holds` | `k < VardimReal.BorelTails.finiteCenterWitness.D` | Unfolded ControlledAt; no claim-local binder. |
| `vardim_controlled_transpose_finite_as_failure_identity_holds` | `Measurable f` | Unfolded RefocusLimitLaw; no claim-local binder. |
| `vardim_borel_distinct_profiles_box_identity_holds` | `_hP : (∃ q b, 1 ≤ q ∧ 0 ≤ b ∧ VardimReal.BorelTails.Polynomial P q b ∧ 1 ≤ P.D) ∨ VardimReal.BorelTails.FullControlled P` | Requires polynomial growth with positive depth or the full controlled forward class. |
| `vardim_borel_distinct_profiles_box_identity_holds` | `_hlaw : ∀ n ∈ VardimReal.BorelTails.box R, MeasureTheory.Measure.map (X n) μ = MeasureTheory.Measure.map (VardimReal.BorelTails.average P n) (VardimReal.law P.spec n)` | The coupled variable must have exactly the prescribed marginal law. |
| `vardim_borel_distinct_ratio_as_identity_holds` | `_hP : (∃ q b, 1 ≤ q ∧ 0 ≤ b ∧ VardimReal.BorelTails.Polynomial P q b ∧ 1 ≤ P.D) ∨ VardimReal.BorelTails.FullControlled P` | Requires polynomial growth with positive depth or the full controlled forward class. |
| `vardim_borel_distinct_ratio_as_identity_holds` | `_hn : VardimReal.BorelTails.RatioSchedule n w r` | RatioSchedule.pos, width and ratio require positive limits, a divergent scale and convergence of each normalized width. |
| `vardim_borel_distinct_ratio_as_identity_holds` | `_hlaw : ∀ (n : C → ℕ), MeasureTheory.Measure.map (X n) μ = MeasureTheory.Measure.map (VardimReal.BorelTails.average P n) (VardimReal.law P.spec n)` | The coupled variable must have exactly the prescribed marginal law. |
| `vardim_borel_two_scale_identity_holds` | `_hq : 1 ≤ q` | Positive/nonnegative polynomial growth label required; no side key certifies the exponent range. |
| `vardim_borel_two_scale_identity_holds` | `_hb : 0 ≤ b` | Positive/nonnegative polynomial growth label required; no side key certifies the exponent range. |
| `vardim_borel_two_scale_identity_holds` | `_hP : VardimReal.BorelTails.Polynomial P q b` | Polynomial requires a measurable moment-free program, a measurable test and polynomial growth of both gates and test. |
| `vardim_borel_two_scale_identity_holds` | `_hD : 1 ≤ P.D` | A concrete program may have no MatMul; this is stronger than a positive depth budget. |
| `vardim_borel_stretched_balanced_identity_holds` | `_hq : 1 ≤ q` | Positive/nonnegative polynomial growth label required; no side key certifies the exponent range. |
| `vardim_borel_stretched_balanced_identity_holds` | `_hb : 0 ≤ b` | Positive/nonnegative polynomial growth label required; no side key certifies the exponent range. |
| `vardim_borel_stretched_balanced_identity_holds` | `_hP : VardimReal.BorelTails.Polynomial P q b` | Polynomial requires a measurable moment-free program, a measurable test and polynomial growth of both gates and test. |
| `vardim_borel_stretched_balanced_identity_holds` | `_hD : 1 ≤ P.D` | A concrete program may have no MatMul; this is stronger than a positive depth budget. |
| `vardim_borel_stretched_forward_identity_holds` | `_hq : 1 ≤ q` | Positive/nonnegative polynomial growth label required; no side key certifies the exponent range. |
| `vardim_borel_stretched_forward_identity_holds` | `_hb : 0 ≤ b` | Positive/nonnegative polynomial growth label required; no side key certifies the exponent range. |
| `vardim_borel_stretched_forward_identity_holds` | `_hP : VardimReal.BorelTails.Polynomial P q b` | Polynomial requires a measurable moment-free program, a measurable test and polynomial growth of both gates and test. |
| `vardim_borel_stretched_forward_identity_holds` | `_hD : 1 ≤ P.D` | A concrete program may have no MatMul; this is stronger than a positive depth budget. |
| `vardim_borel_stretched_forward_identity_holds` | `_hf : P.spec.Forward P.D` | The rate excludes transposes; arbitrary specs do not. |
| `vardim_borel_controlled_log_rate_identity_holds` | `_hh : 0 < h` | The control power must be positive and strictly subquadratic. |
| `vardim_borel_controlled_log_rate_identity_holds` | `_hh₂ : h < 2` | The control power must be positive and strictly subquadratic. |
| `vardim_borel_controlled_log_rate_identity_holds` | `_hP : VardimReal.BorelTails.ControlledAt P h` | ControlledAt requires measurable moment-free syntax and growth control of the gates and test. |
| `vardim_borel_controlled_log_rate_identity_holds` | `_hf : P.spec.Forward P.D` | The rate excludes transposes; arbitrary specs do not. |
| `vardim_borel_bounded_rate_identity_holds` | `_hP : VardimReal.BorelTails.Polynomial P 0 0` | Polynomial requires a measurable moment-free program, a measurable test and polynomial growth of both gates and test. Here the degree-zero bounds require boundedness. |
| `vardim_borel_bounded_rate_identity_holds` | `_hD : 1 ≤ P.D` | A concrete program may have no MatMul; this is stronger than a positive depth budget. |
| `vardim_borel_square_rate_identity_holds` | `_hq : 1 ≤ q` | Positive/nonnegative polynomial growth label required; no side key certifies the exponent range. |
| `vardim_borel_square_rate_identity_holds` | `_hb : 0 ≤ b` | Positive/nonnegative polynomial growth label required; no side key certifies the exponent range. |
| `vardim_borel_square_rate_identity_holds` | `_hP : VardimReal.BorelTails.Polynomial P q b` | Polynomial requires a measurable moment-free program, a measurable test and polynomial growth of both gates and test. |
| `vardim_borel_square_rate_identity_holds` | `_hD : 1 ≤ P.D` | A concrete program may have no MatMul; this is stronger than a positive depth budget. |
| `vardim_borel_graph_rate_identity_holds` | `_hL : VardimReal.BorelTails.GraphLabels.Valid P L` | GraphLabels.Valid requires measurable moment-free syntax, nonnegative growth labels, growth bounds and dependence on declared reads. |
| `vardim_borel_depth_schedule_iff_identity_holds` | `_hq : 1 ≤ q` | Positive/nonnegative polynomial growth label required; no side key certifies the exponent range. |
| `vardim_borel_depth_schedule_iff_identity_holds` | `_hn : VardimReal.BorelTails.RatioSchedule n w r` | RatioSchedule.pos, width and ratio require positive limits, a divergent scale and convergence of each normalized width. |
| `vardim_borel_controlled_schedule_iff_identity_holds` | `_hh : 0 < h` | The control power must be positive and strictly subquadratic. |
| `vardim_borel_controlled_schedule_iff_identity_holds` | `_hh₂ : h < 2` | The control power must be positive and strictly subquadratic. |
| `vardim_borel_controlled_schedule_iff_identity_holds` | `_hn : VardimReal.BorelTails.RatioSchedule n w r` | RatioSchedule.pos, width and ratio require positive limits, a divergent scale and convergence of each normalized width. |
| `vardim_borel_full_polynomial_schedule_iff_identity_holds` | `_hn : VardimReal.BorelTails.RatioSchedule n w r` | RatioSchedule.pos, width and ratio require positive limits, a divergent scale and convergence of each normalized width. |
| `vardim_borel_full_controlled_schedule_iff_identity_holds` | `_hn : VardimReal.BorelTails.RatioSchedule n w r` | RatioSchedule.pos, width and ratio require positive limits, a divergent scale and convergence of each normalized width. |

### VardimPoincare

| Theorem | Hypothesis | Why |
|---|---|---|
| `gaussian_poincare_lipschitz_identity_holds` | `LipschitzWith K f` | The arbitrary real map need not be globally K-Lipschitz. |
| `gaussian_poincare_lipschitz_identity_holds` | `K : NNReal` | Nonnegative real subtype with a sign proof, used in the formula. |
| `gaussian_lipschitz_moment_identity_holds` | `LipschitzWith K f` | The arbitrary real map need not be globally K-Lipschitz. |
| `gaussian_lipschitz_moment_identity_holds` | `K : NNReal` | Nonnegative real subtype with a sign proof, used in the formula. |
| `restricted_event_lipschitz_moment_identity_holds` | `LipschitzOnWith K f S` | The arbitrary map need not be Lipschitz even on the selected event. |
| `restricted_event_lipschitz_moment_identity_holds` | `K : NNReal` | Nonnegative real subtype with a sign proof, used in the formula. |
| `gaussian_poincare_witness_identity_holds` | `K : NNReal` | Nonnegative real subtype with a sign proof, used in the formula. |
