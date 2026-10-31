/- Haar-orthogonal matrices beyond `netsor_layered_haar` (task 41).
   * `opNormLe_scaled` / `opNormBoundC_haarMats`: √n·O used with 1/√n is an isometry, so the operator-norm bound of the
     stability layer holds with C = 1 under `haarMats` (with probability 1 at every width).
   * The transposed witness (one matrix, σ = 1): g⁰ = W 1/√n, g¹ = Wᵀ g⁰/√n. Under Haar, g¹ = OᵀO 1 = 1 exactly, so
     ms(g¹) = 1 at every width (`ms_witness_scaled`, `ms_witness_haar`); under Gaussian weights ms(g¹) → 2 in
     probability (`ms_witness_gauss`: the limit Z¹ = ξ₁ + 1 of the transposed master theorem, Ż = 1). So the Haar limit
     differs from the Gaussian one once a matrix is used transposed after a forward use. The test function is
     u₁² (pseudo-Lipschitz of degree 1, inside `netsor_layered_haar`'s test class), so only the layered hypothesis
     (the inputs of a matrix read only earlier matrices) is dropped. -/
import TensorEngine.Proofs.Programs.Univ.Haar.Layered
import TensorEngine.Proofs.Programs.Stability.Basic
import TensorEngine.Proofs.Programs.Degenerate.Transpose
import TensorEngine.Proofs.Programs.Transpose.ResampleTLaw

open MeasureTheory ProbabilityTheory Filter Topology Finset
open scoped Matrix

noncomputable section

namespace TensorEngine.Programs.Univ.Haar

open Stab (ms OpNormLe)

variable {n : ℕ}

/-! ### Isometry -/

/-- An orthogonal matrix scaled by √n, used with the factor 1/√n, has operator norm ≤ 1. -/
theorem opNormLe_scaled {O : Matrix (Fin n) (Fin n) ℝ} (hO : O ∈ Matrix.orthogonalGroup (Fin n) ℝ) :
    OpNormLe (fun i j => Real.sqrt n * O i j / Real.sqrt n) 1 := by
  intro v
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  have hs : Real.sqrt n ≠ 0 := Real.sqrt_ne_zero'.2 (Nat.cast_pos.2 hn)
  have h := mulVec_dotProduct hO v v
  simp only [Matrix.mulVec, dotProduct] at h
  simp only [mul_div_cancel_left₀ _ hs, one_mul, sq]
  exact h.le

lemma isClosed_opNormLe {M : ℕ} (w : Fin M) (C : ℝ) :
    IsClosed {Ws : Idx M n → ℝ | OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) C} := by
  simp only [OpNormLe, Set.ofPred_forall, blk]
  exact isClosed_iInter fun v => isClosed_le (by fun_prop) continuous_const

/-- Under `haarMats` every matrix has operator norm ≤ 1 almost surely: `OpNormBoundC M 1`. -/
theorem opNormBoundC_haarMats (M : ℕ) : Stab.OpNormBoundC M 1 fun n => haarMats M n := by
  intro w
  refine tendsto_const_nhds.congr fun n => ?_
  beta_reduce
  have hS : MeasurableSet {Ws : Idx M n → ℝ | ¬ OpNormLe (fun i j => blk Ws w i j / Real.sqrt n) 1} :=
    (isClosed_opNormLe w 1).measurableSet.compl
  rw [haarMats_eq, Measure.map_apply measurable_scaled hS, eq_comm]
  refine measure_mono_null (t := Function.eval w ⁻¹'
    (Matrix.orthogonalGroup (Fin n) ℝ : Set (Matrix (Fin n) (Fin n) ℝ))ᶜ) (fun Os hOs hw => hOs (opNormLe_scaled hw)) ?_
  rw [(measurePreserving_eval (fun _ : Fin M => haarLaw n) w).measure_preimage
    measurableSet_orthogonalGroup.compl.nullMeasurableSet]
  exact measure_eq_zero_iff_ae_notMem.2 (by
    filter_upwards [haarLaw_mem_orthogonalGroup_ae n] with A hA using fun h => h hA)

/-! ### The transposed witness -/

/-- One matrix. -/
abbrev witMat : ℕ → Fin 1 := fun _ => 0

/-- Instruction 1 is the transposed use. -/
abbrev witTr : ℕ → Bool := fun k => decide (k = 1)

/-- Input 1 (all ones) at instruction 0, then the previous G-var g⁰. -/
def witPhi (k : ℕ) (u : Fin k → ℝ) : ℝ := if h : k = 0 then 1 else u ⟨0, Nat.pos_of_ne_zero h⟩

/-- The witness program run to 2 instructions on the family Ws. -/
abbrev witG (Ws : Idx 1 n → ℝ) : Fin n → Fin 2 → ℝ := gvarsT witMat witTr (fun _ => 1) witPhi n 2 Ws

lemma witG_one (Ws : Idx 1 n → ℝ) (j : Fin n) :
    witG Ws j 1 = ∑ i, (∑ l, Ws (0, i, l) / Real.sqrt n) * (Ws (0, i, j) / Real.sqrt n) := by
  simp only [witG, gvarsT, Fin.snoc, witPhi, witTr]
  simp only [Fin.isValue, Fin.val_one, lt_self_iff_false, ↓reduceDIte, decide_true, one_ne_zero, cast_eq,
    Ops.linearT_apply, decide_eq_true_eq, zero_ne_one, ↓reduceIte, Ops.linear_apply, blk, witMat, mul_one, one_mul,
    div_eq_mul_inv, sum_mul]
  exact sum_congr rfl fun i _ => sum_congr rfl fun l _ => by ring

/-- **Haar half.** On √n·O with O orthogonal, g¹ = OᵀO 1 = 1, so ms(g¹) = 1 at every width n ≥ 1. -/
theorem ms_witness_scaled (hn : 0 < n) {O : Matrix (Fin n) (Fin n) ℝ}
    (hO : O ∈ Matrix.orthogonalGroup (Fin n) ℝ) : ms (fun j => witG (scaled n fun _ => O) j 1) = 1 := by
  have hs : Real.sqrt n ≠ 0 := Real.sqrt_ne_zero'.2 (Nat.cast_pos.2 hn)
  have hOO := (Matrix.mem_orthogonalGroup_iff' _ _).1 hO
  have hone : ∀ j, witG (scaled n fun _ => O) j 1 = 1 := by
    intro j
    rw [witG_one]
    simp only [scaled, mul_div_cancel_left₀ _ hs, sum_mul]
    rw [sum_comm]
    have : ∀ l, ∑ i, O i l * O i j = (Oᵀ * O) l j := fun l => by simp [Matrix.mul_apply]
    simp only [this, hOO, Matrix.one_apply, sum_ite_eq', mem_univ, ite_true]
  simp only [ms, hone, one_pow, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  exact div_self (Nat.cast_pos.2 hn).ne'

/-- **Haar half, law form.** Under `haarMats 1 n`, ms(g¹) = 1 almost surely, at every width n ≥ 1. -/
theorem ms_witness_haar (hn : 0 < n) : ∀ᵐ Ws ∂haarMats 1 n, ms (fun j => witG Ws j 1) = 1 := by
  have hφm : ∀ k, Measurable (witPhi k) := fun k => by
    unfold witPhi
    split_ifs
    · exact measurable_const
    · exact measurable_pi_apply _
  have hm : MeasurableSet {Ws : Idx 1 n → ℝ | ms (fun j => witG Ws j 1) = 1} := by
    have := measurable_gvarsT (mat := witMat) (tr := witTr) (σ := fun _ => 1) hφm (n := n) 2
    refine measurableSet_eq_fun ?_ measurable_const
    exact (Finset.measurable_sum _ fun j _ =>
      ((measurable_pi_apply 1).comp ((measurable_pi_apply j).comp this)).pow_const 2).div_const _
  rw [haarMats_eq, ae_map_iff measurable_scaled.aemeasurable hm]
  have hmarg : ∀ᵐ Os ∂Measure.pi (fun _ : Fin 1 => haarLaw n), Os 0 ∈ Matrix.orthogonalGroup (Fin n) ℝ :=
    (measurePreserving_eval (fun _ : Fin 1 => haarLaw n) 0).quasiMeasurePreserving.ae
      (haarLaw_mem_orthogonalGroup_ae n)
  filter_upwards [hmarg] with Os hOs
  have : scaled n Os = scaled n fun _ => Os 0 := by
    funext e
    simp [scaled, Subsingleton.elim e.1 0]
  rw [this]
  exact ms_witness_scaled hn hOs

/-! ### Gaussian half -/

lemma pseudoLipschitz_witPhi (k : ℕ) : ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (witPhi k) L p := by
  by_cases hk : k = 0
  · exact ⟨0, 0, fun u v => by simp [witPhi, hk]⟩
  · exact ⟨1, 0, fun u v => by simpa [witPhi, hk] using pseudoLipschitz_coord (⟨0, Nat.pos_of_ne_zero hk⟩ : Fin k) u v⟩

/-- The limit of the witness: Z = (ξ₀, ξ₁ + 1) (a* = 1, b* = 1 for the transposed use). -/
lemma phiT_witness (ξ : Fin 2 → ℝ) :
    phiT witMat (fun _ => 1) witPhi 2 (thetaStar witMat witTr (fun _ => 1) witPhi 2) ξ 1 = ξ 1 + 1 := by
  have h0 : ∀ ξ : Fin 1 → ℝ, phiT witMat (fun _ => 1) witPhi 1 (thetaStar witMat witTr (fun _ => 1) witPhi 1) ξ
      = fun _ => ξ 0 := by
    intro ξ
    funext c
    fin_cases c
    simp [phiT, thetaStar, partIn, inp, witPhi, Fin.snoc]
  have ha : ∫ ξ, inp (fun _ => 1) witPhi 1 1 (phiT witMat (fun _ => 1) witPhi 1
      (thetaStar witMat witTr (fun _ => 1) witPhi 1) ξ) ^ 2 ∂stdPi 1 = 1 := by
    simp_rw [h0]
    simpa [inp, witPhi, sq] using integral_coord_mul 1 0 0
  have hb1 : ∫ ξ, partOut witMat 1 (phiT witMat (fun _ => 1) witPhi 1 (thetaStar witMat witTr (fun _ => 1) witPhi 1) ξ)
      * inp (fun _ => 1) witPhi 1 1 (phiT witMat (fun _ => 1) witPhi 1
        (thetaStar witMat witTr (fun _ => 1) witPhi 1) ξ) ∂stdPi 1 = 1 := by
    simp_rw [h0]
    simp [partOut, inp, witPhi, integral_coord_mul]
  have hb2 : ∫ ξ, partIn witMat (fun _ => 1) witPhi 1 (phiT witMat (fun _ => 1) witPhi 1
      (thetaStar witMat witTr (fun _ => 1) witPhi 1) ξ) ^ 2 ∂stdPi 1 = 1 := by
    simp [partIn, inp, witPhi]
  have hpi : partIn witMat (fun _ => 1) witPhi 1 (phiT witMat (fun _ => 1) witPhi 1
      (thetaStar witMat witTr (fun _ => 1) witPhi 1) (Fin.init ξ)) = 1 := by
    simp [partIn, inp, witPhi]
  rw [show (1 : Fin 2) = Fin.last 1 from rfl, phiT]
  beta_reduce
  rw [Fin.snoc_last, thetaStar, Fin.init_snoc, Fin.snoc_last]
  simp only [witTr, decide_true, ite_true]
  rw [ha, hb1, hb2, hpi, Real.sqrt_one]
  ring

/-- **Gaussian half.** Under iid N(0, 1) weights, ms(g¹) → 2 in probability. -/
theorem ms_witness_gauss (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun n => matsLaw 1 n {Ws | ε ≤ |ms (fun j => witG Ws j 1) - 2|}) atTop (𝓝 0) := by
  have hFB : FwdThenBwd witMat witTr 2 := fun s k hs hk _ => by
    obtain rfl : k = 1 := by omega
    obtain rfl : s = 0 := by omega
    simp
  have h := netsorT_master_free witMat witTr (fun _ => 1) witPhi pseudoLipschitz_witPhi 2 hFB
    (fun u => u 1 ^ 2) _ _ (pseudoLipschitz_coord 1).sq ε hε
  have hlim : ∫ ξ, (phiT witMat (fun _ => 1) witPhi 2 (thetaStar witMat witTr (fun _ => 1) witPhi 2) ξ 1) ^ 2
      ∂stdPi 2 = 2 := by
    have h1 : Integrable (fun ξ : Fin 2 → ℝ => ξ 1 * ξ 1) (stdPi 2) := by
      rw [← stdG_fin]
      exact (memLp_coord 1).integrable_mul (memLp_coord 1)
    have h2 : Integrable (fun ξ : Fin 2 → ℝ => 2 * ξ 1) (stdPi 2) := by
      rw [← stdG_fin]
      exact ((memLp_coord (A := Fin 2) 1).integrable one_le_two).const_mul 2
    have h12 : Integrable (fun ξ : Fin 2 → ℝ => ξ 1 * ξ 1 + 2 * ξ 1) (stdPi 2) := h1.add h2
    simp_rw [phiT_witness, show ∀ x : ℝ, (x + 1) ^ 2 = x * x + 2 * x + 1 from fun x => by ring]
    rw [integral_add h12 (integrable_const _), integral_add h1 h2, integral_const_mul, integral_coord,
      integral_coord_mul]
    simp
    norm_num
  rw [hlim] at h
  exact h

end TensorEngine.Programs.Univ.Haar
