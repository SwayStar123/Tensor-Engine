import TensorEngine.Proofs.VardimRate.BetaStar.ChainRoundtrip
import TensorEngine.Proofs.VardimRate.BetaStar.FreshSquare
import TensorEngine.Proofs.VardimRate.BetaStar.SpikeGaussianBlock

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- The first coordinate before any round trip has exactly the scalar standard Gaussian law. -/
theorem chain_initial_law (c : C) (D p : ℕ) (hD : 1 ≤ D) (f : ℝ → ℝ) (flag : Bool)
    (test : ℝ → ℝ) (n : C → ℕ) (hn : 0 < n c) :
    let S := (chain c D p f flag test).spec
    MeasurePreserving (fun W => chainRow c D p f flag test n W 0 ⟨0,hn⟩)
      (law S n) (gaussianReal 0 1) := by
  let S := (chain c D p f flag test).spec
  let m : Fin (D+1) := 0
  let idx (a : Fin (n c) × Fin (n c)) : WIdx S n := ⟨m,a⟩
  have hi : Function.Injective idx := fun _ _ h => eq_of_heq (Sigma.mk.inj h).2
  have hW : MeasurePreserving (fun W a => W (idx a)) (law S n)
      (Programs.stdG (Fin (n c) × Fin (n c))) :=
    ⟨Measurable.of_eval fun a => measurable_pi_apply (idx a),Programs.stdG_map_comp hi⟩
  have hw := (GaussianInputs.onesBlock_law (n c) (n c) hn).comp hW
  have he : (fun W i => chainRow c D p f flag test n W 0 i) =
      (fun A : Fin (n c) × Fin (n c) → ℝ =>
        Ops.linear (1/Real.sqrt (n c)) (fun i j => A (i,j)) (fun _ => 1)) ∘ fun W a => W (idx a) := by
    funext W i
    have ht : S.mat 0 = m := by
      rw [chain_mat_eq c D p f flag test hD 0 (by omega)]
      rfl
    have htr : S.tr 0 = false := by simp [S,chain,square,chain_eff_eq hD (show 0 ≤ 2*((D-1)/2) by omega)]
    have hIn (i : ℕ) : input S n (execute S n W 0) i = 1 := by
      simp [input,S,chain,square,chain_eff_eq hD (show 0 ≤ 2*((D-1)/2) by omega),show 0<D by omega]
    change execute S n W 1 (Fin.last 0) i = _
    rw [execute,Fin.snoc_last]
    have hh := chain_next_mulVec c D p f flag test n W 0 (execute S n W 0) m ht (fun _ => 1)
      (fun j => hIn j) i
    let B : Matrix (Fin (n c)) (Fin (n c)) ℝ := factor S n m • matrix S W m
    have heq : next S n W (execute S n W 0) i = B.mulVec (fun _ => 1) i := by
      change _ = (if S.tr 0 then B.transpose else B).mulVec (fun _ => 1) i at hh
      simpa only [htr,Bool.false_eq_true,if_false] using hh
    change next S n W (execute S n W 0) i = _
    rw [heq]
    change B.mulVec (fun _ => 1) i =
      Ops.linear (factor S n m) (matrix S W m) (fun _ => 1) i
    let M : Fin (n c) → Fin (n c) → ℝ := matrix S W m
    have hLin := Ops.linear_apply (factor S n m) M (fun _ => 1) i
    change B.mulVec (fun _ => 1) i = Ops.linear (factor S n m) M (fun _ => 1) i
    rw [hLin,Matrix.mulVec_apply_eq_sum,sum_mul]
    exact sum_congr rfl fun j _ => by
      change (factor S n m * matrix S W m i j) * 1 = (matrix S W m i j * 1) * factor S n m
      ring
  have hg : MeasurePreserving (fun W i => chainRow c D p f flag test n W 0 i) (law S n)
      (Programs.stdPi (n c)) := by
        rw [he]
        exact hw
  exact (measurePreserving_eval (fun _ : Fin (n c) => gaussianReal 0 1) ⟨0,hn⟩).comp hg

/-- A fresh square block contributes the same conditional reflection prefactor on every input. -/
theorem chain_roundtrip_tail (c : C) (D p : ℕ) (hD : 1 ≤ D) (f : ℝ → ℝ) (flag : Bool)
    (test : ℝ → ℝ) (n : C → ℕ) (N : 16 ≤ n c) (r : ℕ) (hr : r < (D-1)/2)
    (v : ℝ) (hv : 0 ≤ v) :
    let S := (chain c D p f flag test).spec
    let X (j : ℕ) (W : WIdx S n → ℝ) :=
      chainRow c D p f flag test n W j ⟨0,by omega⟩
    (1/4 : ℝ≥0∞)*law S n {W | v ≤ X r W} ≤ law S n {W | v^(p+1)/2 ≤ X (r+1) W} := by
  let S := (chain c D p f flag test).spec
  let m : Fin (D+1) := ⟨r+1,by omega⟩
  let W := WIdx S n → ℝ
  let A := Matrix (Fin (n c)) (Fin (n c)) ℝ
  let i₀ : Fin (n c) := ⟨0,by omega⟩
  let X (j : ℕ) (w : W) := chainRow c D p f flag test n w j i₀
  let E : Set W := {w | v ≤ X r w}
  let F : Set W := {w | v^(p+1)/2 ≤ X (r+1) w}
  have hX {j : ℕ} (hj : j ≤ (D-1)/2) : Measurable (X j) :=
    (continuous_chain_execute c D p f flag test n (2*j+1) (by omega) (Fin.last (2*j)) i₀).measurable
  have hE : MeasurableSet E := measurableSet_le measurable_const (hX hr.le)
  have hF : MeasurableSet F := measurableSet_le measurable_const (hX (Nat.succ_le_of_lt hr))
  let Fst (w : W) (a : A) := replaceSquare S n c (fun _ => rfl) (fun _ => rfl) m w a
  have hfresh (t : ℕ) (ht : t < 2*r+1) : S.mat t ≠ m := by
    rw [chain_mat_eq c D p f flag test hD t (by omega)]
    intro hh
    have hn := congrArg Fin.val hh
    change (t+1)/2 = r+1 at hn
    omega
  have hpast (w : W) (a : A) (i : Fin (n c)) :
      chainRow c D p f flag test n (Fst w a) r i = chainRow c D p f flag test n w r i :=
    congrFun (congrFun (replaceSquare_prefix S n c (fun _ => rfl) (fun _ => rfl) m w a
      (2*r+1) hfresh) (Fin.last (2*r))) i
  have hstable (w : W) (a : A) : Fst w a ∈ E ↔ w ∈ E := by
    change v ≤ X r (Fst w a) ↔ v ≤ X r w
    exact Iff.of_eq (congrArg (v ≤ ·) (hpast w a i₀))
  change (1/4 : ℝ≥0∞) * law S n E ≤ law S n F
  refine fresh_square_section_lower S n c (fun _ => rfl) (fun _ => rfl) m hE hF hstable _ ?_
  intro w hw
  let u (i : Fin (n c)) := reluPow p 0 (chainRow c D p f flag test n w r i)
  have h0 : 0 ≤ u i₀ := by
    unfold u reluPow
    positivity
  refine (square_reflection_raw N u h0).trans (measure_mono ?_)
  intro a ha
  have hB : matrix S (Fst w a) m = a := by
    funext i j
    exact replaceSquare_block S n c (fun _ => rfl) (fun _ => rfl) m w a i j
  let B : A := (1/Real.sqrt (n c)) • a
  have hpt : X (r+1) (Fst w a) = (B*B.transpose).mulVec u i₀ := by
    have hq := congrFun (chain_roundtrip_eq c D p hD f flag test n (Fst w a) r hr) i₀
    let B' : A := factor S n m • matrix S (Fst w a) m
    have hBB : B' = B := congrArg (fun M : A => (1/Real.sqrt (n c)) • M) hB
    change X (r+1) (Fst w a) =
      (B'*B'.transpose).mulVec (fun i => reluPow p 0 (chainRow c D p f flag test n (Fst w a) r i)) i₀ at hq
    have hvec : (fun i => reluPow p 0 (chainRow c D p f flag test n (Fst w a) r i)) = u :=
      funext (fun i => congrArg (reluPow p 0) (hpast w a i))
    rw [hBB,hvec] at hq
    exact hq
  change v^(p+1)/2 ≤ X (r+1) (Fst w a)
  refine le_trans ?_ hpt.symm.le
  calc
    v^(p+1)/2 ≤ u i₀ / 2 := by
      apply div_le_div_of_nonneg_right _ (by norm_num)
      have hY : v ≤ chainRow c D p f flag test n w r i₀ := hw
      unfold u reluPow
      simp only [sub_zero]
      exact pow_le_pow_left₀ hv (hY.trans (le_max_left _ _)) _
    _ ≤ (B*B.transpose).mulVec u i₀ := by
      change (1/2:ℝ)*u i₀ ≤ (B*B.transpose).mulVec u i₀ at ha
      linarith only [ha]

end TensorEngine.VardimReal.BetaStar
