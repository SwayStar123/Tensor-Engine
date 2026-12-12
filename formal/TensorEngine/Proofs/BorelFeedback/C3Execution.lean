import TensorEngine.Proofs.BorelFeedback.C3Decoder
import TensorEngine.Proofs.BorelFeedback.C3Finite
import TensorEngine.Proofs.BorelFeedback.C3Program

open Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

private lemma c3_eval_mean {Φ : Row 3 → ℝ} {n k : ℕ} (G : Fin n → Row k) (hk : 1 ≤ k) :
    (c3 Φ).evalScalars G 0 = avg fun i => G i ⟨0, by omega⟩ := by
  rw [evalScalars_instruction (P := c3 Φ) G 0 hk]
  rfl

private lemma c3_run_two {Φ : Row 3 → ℝ} {n : ℕ} (W : Idx 1 n → ℝ) (i : Fin n) :
    (c3 Φ).run n 2 W i 0 = gaussianColumn 0 W i ∧
    (c3 Φ).run n 2 W i 1 = affineColumn W i := by
  let P := c3 Φ
  let m := avg (gaussianColumn 0 W)
  have hz (i : Fin n) : P.run n 1 W i 0 = gaussianColumn 0 W i :=
    first_run_const P rfl (fun _ _ => rfl) W i
  have hG : (fun i (j : Fin 1) => P.run n 2 W i (Fin.castLE (show 1 ≤ 2 by decide) j)) = P.run n 1 W :=
    GenX.gvarsT_restrict P.mat P.tr P.X W (show 1 ≤ 2 by decide)
  refine ⟨(congrFun (congrFun hG i) 0).trans (hz i), ?_⟩
  have hX : P.X 1 (P.run n 1 W) = fun j => 1 + m * gaussianColumn 0 W j := by
    funext j
    change 1 + P.evalScalars (P.run n 1 W) 0 * P.run n 1 W j 0 = _
    rw [c3_eval_mean _ (by decide), hz]
    congr 2
    exact congrArg avg (funext hz)
  have h := congrFun (ClipMom.gvarsT_last (mat := P.mat) (tr := P.tr) P.X (k := 1) W) i
  change P.run n 2 W i 1 =
    Ops.linear (1 / Real.sqrt n) (blk W 0) (P.X 1 (P.run n 1 W)) i at h
  rw [hX] at h
  rw [h, Ops.linear_apply, affineColumn, gaussianColumn, secondColumn]
  have he (j : Fin n) : blk W 0 i j * (1 + m * gaussianColumn 0 W j) =
      W (0,i,j) + m * (W (0,i,j) * gaussianColumn 0 W j) := by
    simp only [blk]
    ring
  simp_rw [he, Finset.sum_add_distrib, ← Finset.mul_sum]
  dsimp [m]
  ring

private lemma c3_exec {Φ : Row 3 → ℝ} {n : ℕ} (W : Idx 1 n → ℝ) :
    let P := c3 Φ
    let G := P.run n 3 W
    let t := P.evalScalars (P.run n 2 W)
    t 0 = avg (gaussianColumn 0 W) ∧ t 1 = sampleCode (gaussianColumn 0 W) ∧
    t 2 = sampleCode (affineColumn W) ∧ t 3 = Φ (prior (3 : Fin 4) t) ∧
    (∀ i, G i 2 = (1+t 3) * secondColumn W i) ∧
    GenX.xin P.X G 0 = 1 ∧
    GenX.xin P.X G 1 = (fun i => 1 + t 0 * gaussianColumn 0 W i) ∧
    GenX.xin P.X G 2 = (fun i => (1+t 3) * gaussianColumn 0 W i) := by
  let P := c3 Φ
  let t := P.evalScalars (P.run n 2 W)
  have h₀ (i) : P.run n 2 W i 0 = gaussianColumn 0 W i := (c3_run_two W i).1
  have h₁ (i) : P.run n 2 W i 1 = affineColumn W i := (c3_run_two W i).2
  have ht₀ : t 0 = avg (gaussianColumn 0 W) := by
    change P.evalScalars (P.run n 2 W) 0 = _
    rw [c3_eval_mean _ (by decide)]
    exact congrArg avg (funext h₀)
  have ht₁ : t 1 = sampleCode (gaussianColumn 0 W) := by
    change P.evalScalars (P.run n 2 W) 1 = _
    rw [evalScalars_instruction (P := P) (P.run n 2 W) 1 le_rfl]
    change (avg fun i => independentMoment (P.run n 2 W i 0)) = _
    simp [h₀, avg, Programs.Measurable.winAvg, sampleCode, div_eq_mul_inv, mul_comm]
  have ht₂ : t 2 = sampleCode (affineColumn W) := by
    change P.evalScalars (P.run n 2 W) 2 = _
    rw [evalScalars_instruction (P := P) (P.run n 2 W) 2 le_rfl]
    change (avg fun i => independentMoment (P.run n 2 W i 1)) = _
    simp [h₁, avg, Programs.Measurable.winAvg, sampleCode, div_eq_mul_inv, mul_comm]
  have ht₃ : t 3 = Φ (prior (3 : Fin 4) t) := by
    change P.evalScalars (P.run n 2 W) 3 = _
    rw [evalScalars_instruction (P := P) (P.run n 2 W) 3 le_rfl]
    exact congrFun (c3_map_arg Φ) _
  have hX₂ : P.X 2 (P.run n 2 W) = fun i => (1+t 3) * gaussianColumn 0 W i := by
    funext i
    change (1+t 3) * P.run n 2 W i 0 = _
    rw [h₀]
  have hG₂ : (fun i => GenX.restrRow (show 2 ≤ 3 by decide) (P.run n 3 W i)) = P.run n 2 W :=
    GenX.gvarsT_restrict P.mat P.tr P.X W (show 2 ≤ 3 by decide)
  have hG₁ : (fun i => GenX.restrRow (show 1 ≤ 3 by decide) (P.run n 3 W i)) = P.run n 1 W :=
    GenX.gvarsT_restrict P.mat P.tr P.X W (show 1 ≤ 3 by decide)
  refine ⟨ht₀,ht₁,ht₂,ht₃,?_,?_,?_,?_⟩
  · intro i
    have h := congrFun (ClipMom.gvarsT_last (mat := P.mat) (tr := P.tr) P.X (k := 2) W) i
    change P.run n 3 W i 2 =
      Ops.linear (1 / Real.sqrt n) (blk W 0) (P.X 2 (P.run n 2 W)) i at h
    rw [hX₂] at h
    rw [h, Ops.linear_apply, secondColumn]
    have he (j : Fin n) : blk W 0 i j * ((1+t 3) * gaussianColumn 0 W j) =
        (1+t 3) * (W (0,i,j) * gaussianColumn 0 W j) := by
      simp only [blk]
      ring
    simp_rw [he, ← Finset.mul_sum]
    ring
  · funext i
    rfl
  · unfold GenX.xin
    rw [dite_eq_left (show 1 ≤ 3 by decide)]
    change P.X 1 (fun i => GenX.restrRow _ (P.run n 3 W i)) = _
    rw [hG₁]
    have hz (i : Fin n) : P.run n 1 W i 0 = gaussianColumn 0 W i :=
      first_run_const P rfl (fun _ _ => rfl) W i
    funext i
    change 1 + P.evalScalars (P.run n 1 W) 0 * P.run n 1 W i 0 = 1 + t 0 * gaussianColumn 0 W i
    rw [c3_eval_mean _ (by decide), ht₀, hz]
    exact congrArg (fun m => 1 + m * gaussianColumn 0 W i) (congrArg avg (funext hz))
  · unfold GenX.xin
    rw [dite_eq_left (show 2 ≤ 3 by decide)]
    change P.X 2 (fun i => GenX.restrRow _ (P.run n 3 W i)) = _
    rw [hG₂]
    exact hX₂

private lemma c3_geometry {Φ : Row 3 → ℝ} {q : ℕ ≃ ℚ}
    (hb : ∀ t, |Φ t| ≤ min (|t 0|) (1/2))
    (hsteer : ∀ n > 0, ∀ x y : Row n, Function.Injective x → Function.Injective y →
      ∀ t : Row 3, t 0 ≠ 0 → t 1 = sampleCode x → t 2 = sampleCode y →
      ∀ i j, (1 + Φ t) * ((y j - x i) / t 0) ∈ selectorTarget q) :
    ∀ n > 0, ∀ᵐ W ∂matsLaw 1 n,
      (2 ≤ n → Module.finrank ℝ (Submodule.span ℝ {x | ∃ j < 3,
        x = GenX.xin (c3 Φ).X ((c3 Φ).run n 3 W) j}) = 2) ∧
      (c3 Φ).stat (c3_test q) ((c3 Φ).run n 3 W) = 1 := by
  intro n hn
  filter_upwards [gaussianColumn_injective_ae (M := 1) (n := n) 0, affineColumn_injective_ae n,
    gaussianColumn_mean_ne_zero (M := 1) (n := n) 0 hn] with W hx hy hm
  let P := c3 Φ
  let G := P.run n 3 W
  let t := P.evalScalars (P.run n 2 W)
  let z := gaussianColumn 0 W
  let b : Row 3 := prior (3 : Fin 4) t
  obtain ⟨ht₀,ht₁,ht₂,ht₃,hG,hX₀,hX₁,hX₂⟩ := c3_exec (Φ := Φ) W
  change t 0 = avg z at ht₀
  change t 1 = sampleCode z at ht₁
  change t 2 = sampleCode (affineColumn W) at ht₂
  change t 3 = Φ b at ht₃
  change (∀ i, G i 2 = (1+t 3) * secondColumn W i) at hG
  change GenX.xin P.X G 0 = 1 at hX₀
  change GenX.xin P.X G 1 = (fun i => 1+t 0*z i) at hX₁
  change GenX.xin P.X G 2 = (fun i => (1+t 3)*z i) at hX₂
  have hb₀ : b 0 ≠ 0 := by
    change t 0 ≠ 0
    rwa [ht₀]
  have hscale : 1 + t 3 ≠ 0 := by
    have hl := (hb b).trans (min_le_right _ _)
    rw [← ht₃] at hl
    have hh := (abs_le.mp hl).1
    linarith
  refine ⟨?_, ?_⟩
  · intro hn₂
    let i : Fin n := ⟨0, by omega⟩
    let j : Fin n := ⟨1, by omega⟩
    have hij : i ≠ j := by
      intro h
      simpa [i,j] using congrArg Fin.val h
    have hR : {x : Row n | ∃ a < 3, x = GenX.xin P.X G a} =
        Set.range ![(1 : Row n), 1+t 0 • z, (1+t 3) • z] := by
      ext x
      constructor
      · rintro ⟨a,ha,rfl⟩
        interval_cases a
        · exact ⟨0, hX₀.symm⟩
        · exact ⟨1, hX₁.symm⟩
        · exact ⟨2, hX₂.symm⟩
      · rintro ⟨a,rfl⟩
        fin_cases a
        · exact ⟨0, by decide, hX₀.symm⟩
        · exact ⟨1, by decide, hX₁.symm⟩
        · exact ⟨2, by decide, hX₂.symm⟩
    change Module.finrank ℝ (Submodule.span ℝ {x | ∃ a < 3, x = GenX.xin P.X G a}) = 2
    rw [hR]
    exact affine_three_rank hscale ⟨i,j,fun e => hij (hx e)⟩
  · have hstat (i : Fin n) : c3_test q (G i, P.evalScalars G) = 1 := by
      have he : (affineColumn W i - z i) / b 0 = secondColumn W i := by
        change (affineColumn W i - z i) / t 0 = _
        rw [ht₀, affineColumn, show gaussianColumn 0 W i = z i from rfl, add_sub_cancel_left,
          mul_div_cancel_left₀ _ hm]
      have hmem : G i 2 ∈ selectorTarget q := by
        rw [hG i, ht₃, ← he]
        exact hsteer n hn z (affineColumn W) hx hy b hb₀ ht₁ ht₂ i i
      simp [c3_test,hmem]
    change avg (fun i => c3_test q (G i, P.evalScalars G)) = 1
    rw [show (fun i => c3_test q (G i, P.evalScalars G)) = fun _ => 1 from funext hstat]
    exact Programs.Measurable.winAvg_const hn le_rfl 1

theorem counterexample_c3 :
    ∃ (q : ℕ ≃ ℚ) (Φ : Row 3 → ℝ),
      let P := c3 Φ
      let F := fun x : Row 3 × Row 4 => if x.1 2 ∈ selectorTarget q then 1 else 0
      Measurable Φ ∧ (∀ t, |Φ t| ≤ min (|t 0|) (1/2)) ∧ Standing P 3 ∧
      P.integrands 3 (fun _ F => P.osc F) ∧ P.osc F ∧
      P.pivot 1 = 0 ∧ (∀ c : Coefficients 4, ¬ P.exact ∅ c 1) ∧
      (∀ n ≥ 2, ∀ᵐ W ∂matsLaw 1 n, Module.finrank ℝ
        (Submodule.span ℝ {x | ∃ j < 3, x = GenX.xin P.X (P.run n 3 W) j}) = 2) ∧
      P.center F = 0 ∧ ∀ n > 0, ∀ᵐ W ∂matsLaw 1 n, P.stat F (P.run n 3 W) = 1 := by
  let q : ℕ ≃ ℚ := (Denumerable.eqv ℚ).symm
  obtain ⟨Φ,hΦ,hb,hsteer⟩ := exists_coded_dilation q
  have hs := c3_standing hΦ hb
  refine ⟨q, Φ, hΦ, hb, hs, c3_integrands hb hs, c3_test_osc hs hb, (c3_repeat hs).2.2.1, ?_, ?_,
    c3_center_zero hs hb, ?_⟩
  · refine no_exact_first_affine (j := 0) (c3_theta_mean_one Φ) (c3_pivot_zero Φ)
      (c3_repeat hs).1 (fun _ _ => rfl) ?_
      (first_pop_not_const _ rfl)
    intro u t _
    rfl
  · intro n hn
    filter_upwards [c3_geometry hb hsteer n (by omega)] with W hW
    exact hW.1 hn
  · intro n hn
    exact (c3_geometry hb hsteer n hn).mono fun _ h => h.2

end TensorEngine.BorelFeedback
