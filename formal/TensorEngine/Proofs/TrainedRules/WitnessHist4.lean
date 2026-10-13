/- Non-vacuity witness with a NONZERO training history, part 4 (Muon): every hypothesis of
   `mlp2_relu_muon_trained_natural` holds for the Gaussian witness network trained by t ≥ 1 steps of plain Muon
   (`Ops.orthogonalise` of the frozen backprop gradient matrices, ks Newton-Schulz steps, any ε ≥ 0) with the learning
   rates whose flat entry scale (1.21 η)² min(n, m) / (m n) has the model's scales:
   η = c √N (W_in: 1), c (W_h1: N^-1/2), c / √N (W_out: N^-1). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedRules.WitnessHist3

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained.Witness

open Exp Claims TensorEngine.Rules

theorem n1_ge (N : ℝ) : N ≤ (n1 N : ℝ) := by
  simp only [n1, Nat.cast_add, Nat.cast_one]; linarith [Nat.le_ceil N]

theorem n1_ge_one (N : ℝ) (hN : 1 ≤ N) : 1 ≤ (n1 N : ℝ) := (hN.trans (n1_ge N))

/-- W_in: (1.21 c √N)² · min(1, n1) / (n1 · 1) ≤ (1.21 c)² = (1.21 c)² N^0. -/
theorem upper_muon1 (c : ℝ) :
    Upper A r (fun N => (121 / 100 * |c * Real.sqrt N|) ^ 2 * min ((d0 N : ℕ) : ℝ) ((n1 N : ℕ) : ℝ) /
      (((n1 N : ℕ) : ℝ) * ((d0 N : ℕ) : ℝ))) Exp.one := by
  refine ⟨(121 / 100 * c) ^ 2, fun N hN => ?_⟩
  beta_reduce
  have hN0 : 0 ≤ N := by linarith
  have hx := n1_ge N
  have hx1 := n1_ge_one N hN
  have hxpos : (0 : ℝ) < n1 N := by linarith
  have hd : ((d0 N : ℕ) : ℝ) = 1 := by simp [d0]
  have hmin : min ((d0 N : ℕ) : ℝ) ((n1 N : ℕ) : ℝ) = 1 := by rw [hd]; exact min_eq_left hx1
  have e : (121 / 100 * |c * Real.sqrt N|) ^ 2 = (121 / 100 * c) ^ 2 * N := by
    rw [mul_pow, sq_abs, mul_pow, Real.sq_sqrt hN0]; ring
  rw [hmin, hd, e, val_one, mul_zero, Real.rpow_zero, mul_one, mul_one, mul_one, div_le_iff₀ hxpos]
  exact mul_le_mul_of_nonneg_left hx (sq_nonneg _)

/-- W_h1: (1.21 c)² · n1 / (n1 n1) ≤ (1.21 c)² N^-1. -/
theorem upper_muon2 (c : ℝ) :
    Upper A r (fun N => (121 / 100 * |c|) ^ 2 * min ((n1 N : ℕ) : ℝ) ((n2 N : ℕ) : ℝ) /
      (((n2 N : ℕ) : ℝ) * ((n1 N : ℕ) : ℝ))) (Mlp2.width (-1 / 2)) := by
  refine ⟨(121 / 100 * c) ^ 2, fun N hN => ?_⟩
  beta_reduce
  have hN0 : 0 < N := by linarith
  have hx := n1_ge N
  have hxpos : (0 : ℝ) < n1 N := by linarith
  have hv : 2 * val A r (Mlp2.width (-1 / 2)) = -1 := by rw [val_width]; norm_num
  have hmin : min ((n1 N : ℕ) : ℝ) ((n2 N : ℕ) : ℝ) = (n1 N : ℝ) := by
    show min ((n1 N : ℕ) : ℝ) ((n1 N : ℕ) : ℝ) = _
    exact min_self _
  rw [hv, Real.rpow_neg_one, hmin]
  show (121 / 100 * |c|) ^ 2 * ((n1 N : ℕ) : ℝ) / (((n1 N : ℕ) : ℝ) * ((n1 N : ℕ) : ℝ)) ≤ _
  have e : (121 / 100 * |c|) ^ 2 = (121 / 100 * c) ^ 2 := by rw [mul_pow, sq_abs, mul_pow]
  rw [e]
  have : (121 / 100 * c) ^ 2 * ((n1 N : ℕ) : ℝ) / (((n1 N : ℕ) : ℝ) * ((n1 N : ℕ) : ℝ))
      = (121 / 100 * c) ^ 2 / (n1 N : ℝ) := by field_simp
  rw [this, div_eq_mul_inv]
  have hinv : (n1 N : ℝ)⁻¹ ≤ N⁻¹ := inv_anti₀ hN0 hx
  exact mul_le_mul_of_nonneg_left hinv (sq_nonneg _)

/-- W_out: (1.21 c / √N)² · min(n2, 1) / (1 · n2) ≤ (1.21 c)² N^-2. -/
theorem upper_muon3 (c : ℝ) :
    Upper A r (fun N => (121 / 100 * |c / Real.sqrt N|) ^ 2 * min ((n2 N : ℕ) : ℝ) ((n3 N : ℕ) : ℝ) /
      (((n3 N : ℕ) : ℝ) * ((n2 N : ℕ) : ℝ))) (Mlp2.width (-1)) := by
  refine ⟨(121 / 100 * c) ^ 2, fun N hN => ?_⟩
  beta_reduce
  have hN0 : 0 < N := by linarith
  have hx := n1_ge N
  have hx1 := n1_ge_one N hN
  have hxpos : (0 : ℝ) < n1 N := by linarith
  have hv : 2 * val A r (Mlp2.width (-1)) = -2 := by rw [val_width]; norm_num
  have hd : ((n3 N : ℕ) : ℝ) = 1 := by simp [n3]
  have hmin : min ((n2 N : ℕ) : ℝ) ((n3 N : ℕ) : ℝ) = 1 := by
    rw [hd]; exact min_eq_right (by show (1 : ℝ) ≤ ((n1 N : ℕ) : ℝ); exact hx1)
  have e : (121 / 100 * |c / Real.sqrt N|) ^ 2 = (121 / 100 * c) ^ 2 / N := by
    rw [mul_pow, sq_abs, div_pow c (Real.sqrt N) 2, Real.sq_sqrt hN0.le, mul_pow]; ring
  have hr : N ^ (-2 : ℝ) = (N ^ 2)⁻¹ := by
    rw [Real.rpow_neg hN0.le]; norm_num
  rw [hv, hr, hmin, hd, e]
  show (121 / 100 * c) ^ 2 / N * 1 / (1 * ((n1 N : ℕ) : ℝ)) ≤ _
  have hinv : (n1 N : ℝ)⁻¹ ≤ N⁻¹ := inv_anti₀ hN0 hx
  have h2 : (121 / 100 * c) ^ 2 / N * 1 / (1 * ((n1 N : ℕ) : ℝ)) = (121 / 100 * c) ^ 2 * (N⁻¹ * (n1 N : ℝ)⁻¹) := by
    field_simp
  rw [h2]
  have h3 : N⁻¹ * (n1 N : ℝ)⁻¹ ≤ N⁻¹ * N⁻¹ := mul_le_mul_of_nonneg_left hinv (inv_nonneg.2 hN0.le)
  have h4 : (121 / 100 * c) ^ 2 * (N⁻¹ * (n1 N : ℝ)⁻¹) ≤ (121 / 100 * c) ^ 2 * (N⁻¹ * N⁻¹) :=
    mul_le_mul_of_nonneg_left h3 (sq_nonneg _)
  refine h4.trans (le_of_eq ?_)
  rw [← mul_inv, ← sq]

/-- The witness network after t Muon steps with the learning rates η = c√N (W_in), c (W_h1), c/√N (W_out). -/
noncomputable def histMuonE (ks : ℕ) (eps : ℝ → ℝ) (t : ℕ) (c : ℝ) : Mlp2Net Om d0 n1 n2 n3 :=
  histMuon ks eps t (fun N => c * Real.sqrt N) (fun _ => c) (fun N => c / Real.sqrt N)

theorem histMuonE_isGauss (ks : ℕ) (eps : ℝ → ℝ) (t : ℕ) (c : ℝ) : Mlp2IsGauss (histMuonE ks eps t c) Z1 Z2 Z3 :=
  ⟨fun _ _ _ _ => rfl, fun _ _ _ _ => rfl, fun _ _ _ _ => rfl⟩

section Hyp

variable {ks : ℕ} {eps : ℝ → ℝ} (heps : ∀ N, 0 ≤ eps N) {t : ℕ} (ht : 1 ≤ t) (c : ℝ)

include heps ht

/-- Each of the three matrices' steps is Muon's, with the model's flat scales. -/
theorem histMuonE_muon : Mlp2Muon (histMuonE ks eps t c) A r := by
  refine ⟨?_, ?_, ?_⟩
  · exact History.muonStep_muonLayer lay1 ks eps heps (fun N ω _ i j => grad1 N ω i j)
      (fun N s i j => measurable_grad1 N i j) t ht (fun _ N => c * Real.sqrt N) (fun N => |c * Real.sqrt N|)
      (fun _ _ _ N => le_rfl) (upper_muon1 c) (upper_muon1 c)
  · exact History.muonStep_muonLayer lay2 ks eps heps (fun N ω _ i j => grad2 N ω i j)
      (fun N s i j => measurable_grad2 N i j) t ht (fun _ N => c) (fun N => |c|) (fun _ _ _ N => le_rfl)
      (upper_muon2 c) (upper_muon2 c)
  · exact History.muonStep_muonLayer lay3 ks eps heps (fun N ω _ i j => grad3 N ω i j)
      (fun N s i j => measurable_grad3 N i j) t ht (fun _ N => c / Real.sqrt N) (fun N => |c / Real.sqrt N|)
      (fun _ _ _ N => le_rfl) (upper_muon3 c) (upper_muon3 c)

theorem histMuonE_hist :
    History.HistLayer (histMuonE ks eps t c).L1 (Mlp2Event Z1 Z2 Z3) ∧
    History.HistLayer (histMuonE ks eps t c).L2 (Mlp2Event Z1 Z2 Z3) ∧
    History.HistLayer (histMuonE ks eps t c).L3 (Mlp2Event Z1 Z2 Z3) :=
  ⟨History.muonStep_hist lay1 ks eps heps (fun N ω _ i j => grad1 N ω i j)
      (fun N s i j => measurable_grad1 N i j) t ht (fun _ N => c * Real.sqrt N) (fun N => |c * Real.sqrt N|)
      (fun _ _ _ N => le_rfl) w0m1 w0b1,
    History.muonStep_hist lay2 ks eps heps (fun N ω _ i j => grad2 N ω i j)
      (fun N s i j => measurable_grad2 N i j) t ht (fun _ N => c) (fun N => |c|) (fun _ _ _ N => le_rfl)
      w0m2 w0b2,
    History.muonStep_hist lay3 ks eps heps (fun N ω _ i j => grad3 N ω i j)
      (fun N s i j => measurable_grad3 N i j) t ht (fun _ N => c / Real.sqrt N) (fun N => |c / Real.sqrt N|)
      (fun _ _ _ N => le_rfl) w0m3 w0b3⟩

theorem histMuonE_tbase : Mlp2TBase (mlp2Trunc (Mlp2Event Z1 Z2 Z3) (histMuonE ks eps t c)) A r := by
  obtain ⟨h1, h2, h3⟩ := histMuonE_hist heps ht c
  exact tbase_of_hist _ _ _ _ _ _ h1 h2 h3

/-- **`mlp2_relu_muon_trained_natural` has instances with a nonzero training history**: its conclusion for the Gaussian
    witness network after t ≥ 1 Muon steps on the backprop gradient matrices. -/
theorem witness_hist_muon :
    (∀ i (hi : i < Mlp2.vals.length),
      ChangeR A r ((mlp2Trunc (Mlp2Event Z1 Z2 Z3) (histMuonE ks eps t c)).q i) Mlp2.vals[i]) ∧
    (∀ N (ω : Om N), ω ∈ Mlp2Event Z1 Z2 Z3 N →
      Mlp2Agree (histMuonE ks eps t c) (mlp2Trunc (Mlp2Event Z1 Z2 Z3) (histMuonE ks eps t c)) N ω) ∧
    (∀ N, volume (Mlp2Event Z1 Z2 Z3 N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n1 N))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n1 N + n2 N)) + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n2 N + n3 N))) :=
  mlp2_relu_muon_trained_natural r_nonneg (histMuonE ks eps t c) Z1 Z2 Z3 measurable_Z1 measurable_Z2 measurable_Z3
    indep_Z1 hasLaw_Z1 indep_Z2 hasLaw_Z2 indep_Z3 hasLaw_Z3 (histMuonE_isGauss ks eps t c)
    (histMuonE_muon heps ht c) (histMuonE_tbase heps ht c)

end Hyp

end TensorEngine.Rules.Trained.Witness
