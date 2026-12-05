/- VarDim programs with random initial scalar registers, almost surely (G1 at VarDim).

   Statement (`classAverage_random_scalars`). `S` a jointly pseudo-Lipschitz VarDim feedback program; its first `r`
   moments are scalar registers, `S.setScalars c` sets them to `c ∈ ℝ^r` (constant maps, read jointly PL by every
   later nonlinearity and moment). Widths `n_a(m) / m → ρ_a > 0`. Under ANY coupling `W_m : Ω → seeds` with law
   `law S (n m)` at each `m`, and for registers `θ_m : Ω → ℝ^r` with `θ_m → c₀` a.s. (no measurability, any dependence
   on the draws): for every class `cl` and every pseudo-Lipschitz test `f` of the class row (moments, history),
   a.s. the class average of `f` for `S.setScalars (θ_m ω)` converges to its expectation under the limit of the
   program frozen at `c₀` (`classRowModel (S.setScalars c₀)`); a.s. every moment converges to its frozen value.

   Against TP2 `thm:selfParamNetsorplusMasterTheoremVarDim` [F:577-636] under `assm:netsorplusScalarLimit`
   [F:298-301] ("each input C-var θ → θ̊ a.s. for deterministic θ̊") and TP3 `thm:PLNetsorT+MasterTheoremVarDim`
   [A:366-379] (scalars per `setup:netsortplus` [A:31], "each c converges to a deterministic c̊"):
   * tests are pseudo-Lipschitz, as corrected in tp2 9a#22 and tp3 9a#16; the row carries the moments, so tests are
     jointly PL in (moments, row);
   * no rank stability and no CDC Gaussian hypotheses beyond the repo's VarDim Gaussian seeds;
   * the initial scalars need no measurability and may depend on the draws arbitrarily (the papers leave this open);
   * the quantifier is `∀ f, ∀ᵐ ω` as in the papers, and `∀ᵐ ω, ∀ b` for the moments.

   Proof (the step write-up's (3)–(6)): the clipped class average is within `D / K` of the original in L¹ uniformly
   over registers (`classAverage_clip_l1`); on a grid of mesh `1/m` of the register ball, P68 (27) at order `2k`
   concentrates the gap of the `m^δ`- and `K`-clipped averages, Markov bounds the reads at the grid points, and the
   clipped programs' register-Lipschitz bounds interpolate; Borel–Cantelli under the coupling gives
   `limsup sup_{‖c‖ ≤ R} |A(c) - A^K(c)| ≤ D' / K` a.s. (`clip_error_uniform`). The `K`-clipped average is Lipschitz in
   the registers, and the average at `c₀` converges by `classAverage_complete`. -/
import TensorEngine.Proofs.VardimPL.ScalarsClip
import TensorEngine.Proofs.Programs.NoRank.ScalarTight

open MeasureTheory Filter Topology Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal

open ProgramsModes (classRows boundedReads)
open Programs.NoRank (gridPt exists_gridPt norm_gridPt_le grid_card_le)

variable {C : Type} [DecidableEq C] {r : ℕ} {S : Spec C} {T : ℕ} {L : ℝ} {p : ℕ}

omit [DecidableEq C] in
open ProbabilityTheory Metric in
/-- P68 (27) at order `2k`: seeds `ε`-separated from a half-mass set have mass `≤ (k + √2)^{2k} / ε^{2k}`. -/
theorem measureReal_le_of_separated {N : C → ℕ} {A B : Set (WIdx S N → ℝ)} (k : ℕ) {ε : ℝ} (hε : 0 < ε)
    (hA : 1 / 2 ≤ (law S N).real A) (hsep : ∀ V ∈ B, ∀ W ∈ A, ε ≤ Real.sqrt (∑ i, (V i - W i) ^ 2)) :
    (law S N).real B ≤ (k + Real.sqrt 2) ^ (2 * k) / ε ^ (2 * k) := by
  let e := MeasurableEquiv.toLp 2 (WIdx S N → ℝ)
  let A' := e.symm ⁻¹' A
  have hmap (s : Set (EuclideanSpace ℝ (WIdx S N))) :
      (stdGaussian _).real s = (law S N).real (e ⁻¹' s) := by
    rw [← map_law_toLp S (N := N)]
    exact congrArg ENNReal.toReal (e.map_apply (μ := law S N) s)
  have hpre : e ⁻¹' A' = A := by
    ext W
    change e.symm (e W) ∈ A ↔ W ∈ A
    rw [e.symm_apply_apply]
  have hA' : 1 / 2 ≤ (stdGaussian _).real A' := by simpa only [hmap, hpre] using hA
  have hne : A'.Nonempty := Set.nonempty_iff_ne_empty.2 fun h0 => by
    rw [h0, measureReal_empty] at hA'
    norm_num at hA'
  let F := {y : EuclideanSpace ℝ (WIdx S N) | ε ≤ infDist y A'}
  have hsub : B ⊆ e ⁻¹' F := by
    intro V hV
    apply (le_infDist hne).2
    intro y hy
    simpa only [e, EuclideanSpace.dist_eq, MeasurableEquiv.toLp_apply,
      MeasurableEquiv.toLp_symm_apply, PiLp.toLp_apply, Real.dist_eq, sq_abs] using
      hsep V hV (e.symm y) hy
  calc
    (law S N).real B ≤ (law S N).real (e ⁻¹' F) := measureReal_mono hsub
    _ = (stdGaussian _).real F := (hmap F).symm
    _ ≤ _ := ProgramsAS.measureReal_le_infDist_le hA' k hε

variable (S) in
/-- With continuous maps, a class average of a continuous test is measurable in the seed. -/
theorem measurable_classAvg {N : C → ℕ}
    (hφ : ∀ k < T, Continuous fun x : (Fin k → ℝ) × (Fin k → ℝ) => S.σ k * S.φ k x.1 x.2)
    (hψ : ∀ b < T, Continuous fun x : (Fin b → ℝ) × (Fin b → ℝ) => S.ψ b x.1 x.2) (cl : C)
    {g : (Fin (T + T) → ℝ) → ℝ} (hg : Continuous g) :
    Measurable fun W => (∑ i : Fin (N cl), g (classRows S T cl N W i)) / N cl := by
  have hrow (i : Fin (N cl)) : Continuous fun W => classRows S T cl N W i := by
    have hm : Continuous fun W : WIdx S N → ℝ => fun b : Fin T => outMoment S N W b :=
      continuous_pi fun b => continuous_outMoment_of N hφ hψ b.isLt
    have hh : Continuous fun W => history S cl (execute S N W T) i := continuous_pi fun t => by
      unfold history
      split_ifs
      · exact continuous_execute_feedback S N hφ hψ T le_rfl t i
      · exact continuous_const
    exact (Fin.continuous_append T T).comp (hm.prodMk hh)
  exact ((continuous_finsetSum _ fun i _ => hg.comp (hrow i)).div_const _).measurable

variable {f : (Fin (T + T) → ℝ) → ℝ} {Lf : ℝ} {pf : ℕ}

/-- The original and the clipped class averages of programs with registers are measurable. -/
theorem measurable_avg_clipAvg (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf) (N : C → ℕ)
    (cl : C) (c : Fin r → ℝ) {U : ℝ} (hU : 0 ≤ U) :
    Measurable (fun W => (∑ i : Fin (N cl), f (classRows (S.setScalars c) T cl N W i)) / N cl) ∧
      Measurable (clipAvg S T cl f U c N) := by
  have Pc := P.setScalars c
  have PU := Pc.clipped hU
  refine ⟨measurable_classAvg _ (fun _ h => Pc.continuous_input h) (fun _ h => Pc.continuous_moment h) cl
    hf.continuous, measurable_classAvg _ (fun _ h => PU.continuous_input h) (fun _ h => PU.continuous_moment h) cl
    (hf.continuous.comp (continuous_pi fun j => ?_))⟩
  exact (continuous_const.max (continuous_const.min (continuous_apply j)))

/-- P71 (1.2) uniformly over a feedback family: `P(some read exceeds U) ≤ R ν H / U^q`. -/
theorem boundedReads_compl_case {J : ℕ} {B R₀ : ℝ} (q : ℕ) :
    ∃ H : ℝ, 0 ≤ H ∧ ∀ (z : Programs.ClipMom.FeedbackCase C T J p L B R₀) (U : ℝ), 0 < U →
      law z.spec z.width (boundedReads z.spec T z.width U)ᶜ ≤ ENNReal.ofReal (R₀ * z.floor * H / U ^ q) := by
  obtain ⟨Mv, Ms, hM⟩ := Programs.ClipMom.FeedbackCase.moment_tables (C := C) (T := T) (J := J) (p := p)
    (L := L) (B := B) (R := R₀)
  let H := ∑ k : Fin T, (|Ms k q| + |Mv k q|)
  refine ⟨H, sum_nonneg fun k _ => add_nonneg (abs_nonneg _) (abs_nonneg _), fun z U hU => ?_⟩
  have hφ := fun j (hj : j < T) => z.regular.continuous_input hj
  have hψ := fun b (hb : b < T) => z.regular.continuous_moment hb
  let X (k : Fin T) (W : WIdx z.spec z.width → ℝ) :=
    |outMoment z.spec z.width W k| ^ q + empMoment z.spec z.width W k q
  let Y (W : WIdx z.spec z.width → ℝ) := ∑ k, X k W
  have hx (k : Fin T) (W : WIdx z.spec z.width → ℝ) : 0 ≤ X k W :=
    add_nonneg (pow_nonneg (abs_nonneg _) _) (empMoment_nonneg z.width W k q)
  have hy (W : WIdx z.spec z.width → ℝ) : 0 ≤ Y W := sum_nonneg fun k _ => hx k W
  have hXm (k : Fin T) : Measurable (X k) :=
    ((continuous_outMoment_of z.width hφ hψ k.isLt).abs.pow q).measurable.add
      (measurable_empMoment_of z.width hφ hψ k.isLt q)
  have hYm : Measurable Y := Finset.measurable_sum _ fun k _ => hXm k
  have hmean : ∫⁻ W, ENNReal.ofReal (Y W) ∂law z.spec z.width ≤ ENNReal.ofReal H :=
    lintegral_ofReal_sum_le _ (fun k _ => hXm k) (fun k _ W => hx k W)
      (fun k _ => add_nonneg (abs_nonneg _) (abs_nonneg _)) fun k _ =>
        lintegral_ofReal_add_le ((continuous_outMoment_of z.width hφ hψ k.isLt).abs.pow q).measurable
          (fun W => pow_nonneg (abs_nonneg _) q) (fun W => empMoment_nonneg z.width W k q) (abs_nonneg _)
          (abs_nonneg _) ((hM z k k.isLt q).2.trans (ENNReal.ofReal_le_ofReal (le_abs_self _)))
          ((hM z k k.isLt q).1.trans (ENNReal.ofReal_le_ofReal (le_abs_self _)))
  have hB := z.balanced
  have hwidth : 1 ≤ R₀ * z.floor := one_le_mul_of_one_le_of_one_le hB.R_one_le hB.one_le
  have hw0 : 0 ≤ R₀ * z.floor := zero_le_one.trans hwidth
  -- A failed read contributes its full power after multiplying by the width bound.
  have hsub : (boundedReads z.spec T z.width U)ᶜ ⊆
      {W | ENNReal.ofReal (U ^ q) ≤ ENNReal.ofReal (R₀ * z.floor * Y W)} := by
    intro W hW
    by_contra hnW
    have hsmall : R₀ * z.floor * Y W < U ^ q := by
      by_contra h
      exact hnW (ENNReal.ofReal_le_ofReal (le_of_not_gt h))
    apply hW
    intro k
    have hk : X k W ≤ Y W := single_le_sum (fun j _ => hx j W) (mem_univ k)
    have bound (x : ℝ) (h : |x| ^ q ≤ R₀ * z.floor * Y W) : |x| ≤ U := by
      by_contra! hgt
      exact (not_lt_of_ge (pow_le_pow_left₀ hU.le hgt.le q)) (h.trans_lt hsmall)
    refine ⟨bound _ (((le_add_of_nonneg_right (empMoment_nonneg z.width W k q)).trans hk).trans
      (le_mul_of_one_le_left (hy W) hwidth)), fun i => bound _ ?_⟩
    calc
      |outVec z.spec z.width W k i| ^ q ≤ ∑ j, |outVec z.spec z.width W k j| ^ q :=
        single_le_sum (f := fun j : Fin (z.width (z.spec.outputClass k)) => |outVec z.spec z.width W k j| ^ q)
          (fun j _ => pow_nonneg (abs_nonneg _) q) (mem_univ i)
      _ = (z.width (z.spec.outputClass k) : ℝ) * empMoment z.spec z.width W k q := by
        rw [empMoment, mul_div_cancel₀ _ (Nat.cast_ne_zero.mpr (hB.pos _).ne')]
      _ ≤ R₀ * z.floor * Y W := mul_le_mul (hB.upper _)
        ((le_add_of_nonneg_left (pow_nonneg (abs_nonneg _) q)).trans hk) (empMoment_nonneg z.width W k q) hw0
  have hq : 0 < U ^ q := pow_pos hU q
  refine (measure_mono hsub).trans ((meas_ge_le_lintegral_div (hYm.const_mul _).ennreal_ofReal.aemeasurable
    (ENNReal.ofReal_pos.2 hq).ne' ENNReal.ofReal_ne_top).trans ?_)
  rw [ENNReal.ofReal_div_of_pos hq]
  exact ENNReal.div_le_div_right (lintegral_ofReal_mul_le hw0 hmean) _

omit [DecidableEq C] in
/-- P68 (27) around a typical set: if `P(Gᶜ), P(|X| ≥ t) ≤ 1/4` and `X` is `Λ`-Lipschitz on `G`, then
    `P(G, |X| ≥ t + ε) ≤ (k + √2)^{2k} / (ε / Λ)^{2k}`. -/
theorem concentration_of_typical {N : C → ℕ} {X : (WIdx S N → ℝ) → ℝ} {G : Set (WIdx S N → ℝ)} {t ε Λ : ℝ}
    (hε : 0 < ε) (hΛ : 0 < Λ) (hG : law S N Gᶜ ≤ ENNReal.ofReal (1 / 4))
    (hX : law S N {W | t ≤ |X W|} ≤ ENNReal.ofReal (1 / 4))
    (hlip : ∀ W ∈ G, ∀ W' ∈ G, |X W - X W'| ≤ Λ * Real.sqrt (∑ x, (W x - W' x) ^ 2)) (k : ℕ) :
    law S N (G ∩ {W | t + ε ≤ |X W|}) ≤ ENNReal.ofReal ((k + Real.sqrt 2) ^ (2 * k) / (ε / Λ) ^ (2 * k)) := by
  let A := G ∩ {W | |X W| < t}
  have hAc : law S N Aᶜ ≤ ENNReal.ofReal (1 / 2) := by
    have hsub : Aᶜ ⊆ Gᶜ ∪ {W | t ≤ |X W|} := by
      intro W hW
      by_contra h
      simp only [Set.mem_union, Set.mem_compl_iff, Set.mem_setOf_eq, not_or, not_le] at h
      exact hW ⟨not_not.1 h.1, h.2⟩
    refine (measure_mono hsub).trans ((measure_union_le _ _).trans ((add_le_add hG hX).trans_eq ?_))
    rw [← ENNReal.ofReal_add (by norm_num) (by norm_num)]
    norm_num
  have hA : 1 / 2 ≤ (law S N).real A := by
    have h1 := measureReal_union_le (μ := law S N) A Aᶜ
    rw [Set.union_compl_self, probReal_univ] at h1
    have h2 : (law S N).real Aᶜ ≤ 1 / 2 := by
      exact (ENNReal.toReal_mono ENNReal.ofReal_ne_top hAc).trans_eq (ENNReal.toReal_ofReal (by norm_num))
    linarith
  have hsep (V : WIdx S N → ℝ) (hV : V ∈ G ∩ {W | t + ε ≤ |X W|}) (W : WIdx S N → ℝ) (hW : W ∈ A) :
      ε / Λ ≤ Real.sqrt (∑ i, (V i - W i) ^ 2) := by
    rw [div_le_iff₀ hΛ, mul_comm]
    have hgap : ε ≤ |X V - X W| := by
      have h1 : t + ε ≤ |X V| := hV.2
      have h2 : |X W| < t := hW.2
      linarith [abs_sub_abs_le_abs_sub (X V) (X W)]
    exact hgap.trans (hlip V hV.1 W hW.1)
  rw [← ofReal_measureReal]
  exact ENNReal.ofReal_le_ofReal (measureReal_le_of_separated k (div_pos hε hΛ) hA hsep)

/-- Reads of `S_{c'}` within `U / 2` and a register gap below `U / 2` after the clipped growth make the class average
    at `c` its `U`-clipped one. -/
theorem avg_eq_clipAvg_of_near (P : FeedbackPLProgram S T L p) (R₀ J : ℝ) (hJ : 0 ≤ J) :
    ∃ H : ℝ, 0 ≤ H ∧ ∀ {N : C → ℕ} {ν U : ℝ}, Balanced N R₀ ν → 1 ≤ U → ∀ W ∈ operatorEvent S N J,
      ∀ c c' : Fin r → ℝ, W ∈ boundedReads (S.setScalars c') T N (U / 2) →
        H * U ^ (p * T) * (Real.sqrt ν * ∑ b, |c b - c' b|) ≤ U / 2 → ∀ cl : C,
          (∑ i : Fin (N cl), f (classRows (S.setScalars c) T cl N W i)) / N cl = clipAvg S T cl f U c N W := by
  obtain ⟨H, hH, hgap⟩ := setScalars_clipped_poly P R₀ J hJ (r := r)
  refine ⟨H, hH, fun {N ν U} hB hU W hW c c' hW' hsmall cl => avg_eq_clipAvg (by linarith) c ?_⟩
  have hU0 : 0 ≤ U := by linarith
  have hν : 1 ≤ Real.sqrt ν := Real.one_le_sqrt.2 hB.one_le
  refine boundedReads_of_clipped hU0 fun k => ?_
  obtain ⟨hm, hv⟩ := clipped_read_eq (S.setScalars c') hU0 W (j := k) fun a ha =>
    ⟨((hW' ⟨a, ha.trans k.isLt⟩).1).trans (by linarith),
      fun i => ((hW' ⟨a, ha.trans k.isLt⟩).2 i).trans (by linarith)⟩
  have hg := (hgap hB hU W hW c c' k).trans hsmall
  have hrow := (le_add_of_nonneg_right (mul_nonneg (Real.sqrt_nonneg ν) (abs_nonneg _))).trans hg
  have hmom : |outMoment ((S.setScalars c).clipped U) N W k - outMoment ((S.setScalars c').clipped U) N W k| ≤
      U / 2 := by
    have h := (le_add_of_nonneg_left (norm_nonneg _)).trans hg
    nlinarith [abs_nonneg (outMoment ((S.setScalars c).clipped U) N W k -
      outMoment ((S.setScalars c').clipped U) N W k)]
  have hex (S' : Spec C) (W : WIdx S' N → ℝ) (j : Fin T) (i : Fin (N (S'.outputClass j))) :
      execute S' N W T j i = outVec S' N W j i := by
    simp only [execute_eq_outVec S' W j, Programs.eg, dite_eq_left i.isLt]
  refine ⟨?_, fun i => ?_⟩
  · have h0 := (hW' k).1
    rw [← hm] at h0
    linarith [abs_sub_abs_le_abs_sub (outMoment ((S.setScalars c).clipped U) N W k)
      (outMoment ((S.setScalars c').clipped U) N W k)]
  · have h0 := (hW' k).2 i
    rw [← hv] at h0
    have hi := (abs_le_rowNorm (fun i => execute ((S.setScalars c).clipped U) N W T k i -
      execute ((S.setScalars c').clipped U) N W T k i) i).trans hrow
    beta_reduce at hi
    rw [hex ((S.setScalars c).clipped U) W k i, hex ((S.setScalars c').clipped U) W k i] at hi
    linarith [abs_sub_abs_le_abs_sub (outVec ((S.setScalars c).clipped U) N W k i)
      (outVec ((S.setScalars c').clipped U) N W k i)]

end TensorEngine.VardimReal
