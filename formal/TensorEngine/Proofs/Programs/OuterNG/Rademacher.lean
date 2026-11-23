import TensorEngine.Proofs.Programs.Outer.Witness
import TensorEngine.Proofs.Programs.OuterNG.Feedback

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS

/-- Multiply a scalar broadcast by the sign matrix, with the usual width normalization. -/
def signMatMul {r : ℕ} (i : Fin r) (s : ℝ) : PrimitiveProgram 1 0 r where
  step := fun _ => .matMul 0 false s
  order := fun _ => 0
  kernel := fun c _ _ _ => 1 + c i
  regular := fun _ => ⟨1, 0, fun x y => by
    simpa only [add_sub_add_left_eq_sub, pow_zero, mul_one, one_mul, Pi.sub_apply, Real.norm_eq_abs]
      using (norm_le_pi_norm (x.1 - y.1) i).trans (norm_fst_le (x - y))⟩

private lemma signMatMul_smooth {r : ℕ} (i : Fin r) (s : ℝ) :
    SmoothPrefix (signMatMul i s).encoded 1 := by
  intro k _
  exact (Univ.polySmooth_const 1).add
    (Univ.polySmooth_coord (Fintype.equivFin (KernelIndex r k 0) (Sum.inl i)))

abbrev signColumn (u : Fin (1 + 1) → ℝ) := u (Fin.castAdd 1 (0 : Fin 1))

/-- The first MatMul has the Gaussian ket |s(1 + cᵢ)|ξ at scalar c. -/
theorem signMatMul_ket {r : ℕ} (i : Fin r) (s : ℝ) (c : Fin r → ℝ) (ξ : Fin 1 → ℝ) :
    signColumn ((signMatMul i s).encoded.ketRow c 1 1 ξ) = |s * (1 + c i)| * ξ 0 := by
  let P := (signMatMul i s).encoded
  let H := Outer.frz P.mat P.tr P.scale P.order (P.kernel c) 1
  let φ := Outer.phiH H
  have hH (u : Fin 0 → ℝ) : H 0 u = 1 + c i := (Outer.frz_eq _ _ _ _ _).trans rfl
  have hg : GenX.gramG P.mat P.tr P.scale φ 0
      (GenX.thetaStarG P.mat P.tr P.scale φ Outer.psi0 1 0) 0 0 = (s * (1 + c i)) ^ 2 := by
    unfold GenX.gramG GenX.inpM
    simp only [dite_eq_left le_rfl, φ, Outer.phiH, hH]
    change (∫ _ : Fin 0 → ℝ, s * (1 + c i) * (s * (1 + c i)) ∂stdPi 0) = (s * (1 + c i)) ^ 2
    simp [pow_two]
  let θ := GenX.thetaStarG P.mat P.tr P.scale φ Outer.psi0 1 1
  have hp : GenX.pg θ 0 0 0 = |s * (1 + c i)| := by
    rw [GenX.pivotStar_first P.mat P.tr P.scale φ Outer.psi0 (by norm_num : 0 < 1)
      (fun j hj => absurd hj (Nat.not_lt_zero j)), hg, Real.sqrt_sq_eq_abs]
  change signColumn (P.ketRow c 1 1 ξ) = _
  unfold signColumn ScalarProgram.ketRow Outer.ket Outer.rowF
  rw [Fin.append_left]
  exact (GenX.zG_first_use P.mat P.tr P.scale φ (k := 0)
    (fun j hj => absurd hj (Nat.not_lt_zero j)) 1 le_rfl θ ξ).trans (by rw [hp]; rfl)

/-- Each line multiplies the sign matrix by 1 + (g⁰)²: by 1 on line 0, where g⁰ does not exist yet;
    the second MatMul exists so that the register h¹ = 1 + (g⁰)² is in the K = 2 row. -/
def squareMatMul : PrimitiveProgram 1 0 1 where
  step := fun _ => .matMul 0 false 1
  order := fun _ => 0
  kernel := fun _ _ x _ => 1 + Outer.rd x 0 ^ 2
  regular := fun _ => ⟨1, 1, fun x y => by
    show |1 + Outer.rd x.2.1 0 ^ 2 - (1 + Outer.rd y.2.1 0 ^ 2)| ≤ 1 * (1 + ‖x‖ + ‖y‖) ^ 1 * ‖x - y‖
    have hx := (Outer.abs_rd_le x.2.1 0).trans ((norm_fst_le x.2).trans (norm_snd_le x))
    have hy := (Outer.abs_rd_le y.2.1 0).trans ((norm_fst_le y.2).trans (norm_snd_le y))
    have hd := (Outer.abs_rd_le (x.2.1 - y.2.1) 0).trans
      ((norm_fst_le (x.2 - y.2)).trans (norm_snd_le (x - y)))
    rw [← Outer.rd_sub] at hd
    have hn := norm_nonneg (x - y)
    calc
      _ = |Outer.rd x.2.1 0 - Outer.rd y.2.1 0| * |Outer.rd x.2.1 0 + Outer.rd y.2.1 0| := by
        rw [← abs_mul]
        congr 1
        ring
      _ ≤ ‖x - y‖ * (‖x‖ + ‖y‖) :=
        mul_le_mul hd ((abs_add_le _ _).trans (add_le_add hx hy)) (abs_nonneg _) hn
      _ ≤ _ := by nlinarith⟩

private lemma squareMatMul_smooth : SmoothPrefix squareMatMul.encoded 2 := by
  intro k _
  by_cases h : 0 < k + k
  · have heq : flatKernel squareMatMul.encoded.toScalarKernels k = fun v =>
        1 + v (Fintype.equivFin (KernelIndex 1 k 0) (Sum.inr (none, ⟨0, h⟩))) *
          v (Fintype.equivFin (KernelIndex 1 k 0) (Sum.inr (none, ⟨0, h⟩))) := by
      funext v
      change 1 + Outer.rd _ 0 ^ 2 = _
      rw [Outer.rd_of_lt _ h, pow_two]
      rfl
    rw [heq]
    exact (Univ.polySmooth_const 1).add ((Univ.polySmooth_coord _).mul (Univ.polySmooth_coord _))
  · have heq : flatKernel squareMatMul.encoded.toScalarKernels k = fun _ => 1 := by
      funext v
      change 1 + Outer.rd _ 0 ^ 2 = 1
      simp [Outer.rd, h]
    rw [heq]
    exact Univ.polySmooth_const 1

/-- The register h¹ = 1 + (g⁰)² of the two-line prefix, read in its row. -/
abbrev squareRegister (u : Fin (2 + 2) → ℝ) := u (Fin.natAdd 2 (1 : Fin 2))

/-- The ket register is 1 + ξ₀², so the fed-back average has the nonzero limit 2. -/
theorem squareMatMul_ket (ξ : Fin 2 → ℝ) :
    squareRegister (squareMatMul.encoded.ketRow 0 2 2 ξ) = 1 + ξ 0 ^ 2 := by
  let P := squareMatMul.encoded
  let H := Outer.frz P.mat P.tr P.scale P.order (P.kernel 0) 2
  let φ := Outer.phiH H
  have hH (u : Fin 0 → ℝ) : H 0 u = 1 := by
    refine (Outer.frz_eq _ _ _ _ _).trans ?_
    change 1 + Outer.rd _ 0 ^ 2 = 1
    simp [Outer.rd]
  have hg : GenX.gramG P.mat P.tr P.scale φ 0
      (GenX.thetaStarG P.mat P.tr P.scale φ Outer.psi0 2 0) 0 0 = 1 := by
    unfold GenX.gramG GenX.inpM
    simp only [dite_eq_left le_rfl, φ, Outer.phiH, hH, mul_one]
    change (∫ _ : Fin 0 → ℝ, (1 : ℝ) * 1 ∂stdPi 0) = 1
    simp
  let θ := GenX.thetaStarG P.mat P.tr P.scale φ Outer.psi0 2 2
  have hp : GenX.pg θ 0 0 0 = 1 := by
    rw [GenX.pivotStar_first P.mat P.tr P.scale φ Outer.psi0 (by norm_num : 0 < 2)
      (fun j hj => absurd hj (Nat.not_lt_zero j)), hg, Real.sqrt_one]
  have hz : GenX.zG P.mat P.tr P.scale φ 2 θ ξ ⟨0, by norm_num⟩ = ξ 0 := by
    rw [GenX.zG_first_use P.mat P.tr P.scale φ (k := 0)
      (fun j hj => absurd hj (Nat.not_lt_zero j)) 2 (by norm_num) θ ξ, hp, one_mul]
    rfl
  change squareRegister (P.ketRow 0 2 2 ξ) = _
  unfold squareRegister ScalarProgram.ketRow Outer.ket Outer.rowF
  rw [Fin.append_right, Outer.frz_eq]
  change 1 + Outer.rd (Fin.append _ _) 0 ^ 2 = _
  rw [Outer.rd_of_lt _ (by norm_num : 0 < 1 + 1)]
  exact congrArg (fun t => 1 + t ^ 2) hz

/-- Feed Avg(1 + (W1/√n)²) back into a second use of exactly the same sign matrix. -/
def signHistory : ScalarHistory 1 0 1 2 :=
  .avg (K := 2) .inputs squareMatMul (Fin.natAdd 2 (1 : Fin 2))

abbrev signSquare (u : Fin (1 + 1) → ℝ) := signColumn u ^ 2

def signEnergy (s : ℝ) (n : ℕ) (x : PrimitiveDraw 1 0 n) : ℝ :=
  (signMatMul (0 : Fin 2) s).avg (K := 1) signSquare (signHistory.eval x 0) x

private lemma signHistory_limit : signHistory.limit 0 0 = 2 := by
  have hint : Integrable (fun ξ : Fin 2 → ℝ => ξ 0 * ξ 0) (stdPi 2) :=
    (memLp_coord (A := Fin 2) 0).integrable_mul (memLp_coord 0)
  change squareMatMul.encoded.ketAvg (K := 2) squareRegister 0 = 2
  unfold ScalarProgram.ketAvg
  simp_rw [squareMatMul_ket, pow_two]
  rw [integral_add (integrable_const 1) hint, integral_coord_mul]
  norm_num

private lemma signHistory_ket (s : ℝ) (ξ : Fin 1 → ℝ) :
    signColumn ((signMatMul (0 : Fin 2) s).encoded.ketRow (signHistory.limit 0) 1 1 ξ) = 3 * |s| * ξ 0 := by
  rw [signMatMul_ket, signHistory_limit, abs_mul, show |(1 : ℝ) + 2| = 3 by norm_num]
  ring

private lemma signSquare_smooth : Univ.PolySmooth signSquare := by
  unfold signSquare signColumn
  simpa only [pow_two] using
    (Univ.polySmooth_coord (Fin.castAdd 1 (0 : Fin 1))).mul (Univ.polySmooth_coord (Fin.castAdd 1 (0 : Fin 1)))

private lemma signEnergy_ket (s : ℝ) :
    (signMatMul (0 : Fin 2) s).encoded.ketAvg (K := 1) signSquare (signHistory.limit 0) = 9 * s ^ 2 := by
  change (∫ ξ, signColumn ((signMatMul (0 : Fin 2) s).encoded.ketRow (signHistory.limit 0) 1 1 ξ) ^ 2
    ∂stdPi 1) = 9 * s ^ 2
  have hpt (ξ : Fin 1 → ℝ) :
      signColumn ((signMatMul (0 : Fin 2) s).encoded.ketRow (signHistory.limit 0) 1 1 ξ) ^ 2 =
        9 * s ^ 2 * (ξ 0 * ξ 0) := by
    rw [signHistory_ket, mul_pow, mul_pow, sq_abs]
    ring
  simp_rw [hpt]
  rw [integral_const_mul, integral_coord_mul]
  norm_num

abbrev signLaw := Measure.infinitePi (fun n => drawLaw (rademacherEntries 1) 0 n)

/-- The fed-back scalar tends to 2, so the reused sign matrix sees 3s and the mean square tends to 9s²
    (s² with the feedback removed, `signMatMul_ket` at c = 0). -/
theorem rademacher_feedback_witness (s : ℝ) :
    signHistory.limit 0 0 = 2 ∧
    (∀ ξ, signColumn ((signMatMul (0 : Fin 2) s).encoded.ketRow (signHistory.limit 0) 1 1 ξ) =
      3 * |s| * ξ 0) ∧
    (∀ᵐ ω ∂signLaw, Tendsto (fun n => signEnergy s n (ω n)) atTop (𝓝 (9 * s ^ 2))) ∧
    ∀ p : ℝ, 1 ≤ p → (∀ n, MemLp (fun ω => signEnergy s n (ω n)) (ENNReal.ofReal p) signLaw) ∧
      Tendsto (fun n => eLpNorm (fun ω => signEnergy s n (ω n) - 9 * s ^ 2) (ENNReal.ofReal p) signLaw)
        atTop (𝓝 0) := by
  have hM : ScalarMoments (fun _ => signLaw) (fun _ _ => (0 : Fin 1 → ℝ)) := by
    intro k
    refine ⟨(0 : ℝ) ^ k, fun n _ => ⟨integrable_const _, ?_⟩⟩
    simp
  have hH : signHistory.Smooth := ⟨True.intro, squareMatMul_smooth⟩
  obtain ⟨ha, _, hlp⟩ := nongaussian_master (K := 1) signHistory (signMatMul (0 : Fin 2) s)
    (rademacherEntries 1) (c₀ := (0 : Fin 1 → ℝ)) hH (signMatMul_smooth _ _) signSquare_smooth
    (fun n => measurePreserving_eval_infinitePi (fun m => drawLaw (rademacherEntries 1) 0 m) n)
    (ae_of_all _ fun _ => tendsto_const_nhds)
  have hlp' := hlp (fun _ => aemeasurable_const) hM
  rw [signEnergy_ket] at ha hlp'
  exact ⟨signHistory_limit, signHistory_ket s, ha, hlp'⟩

abbrev gaussLaw := Measure.infinitePi (fun n => primitiveLaw 1 0 n)

/-- The same feedback program on Gaussian matrices has the a.s. root rate around 9s² (`nexort_feedback_rate_as`). -/
theorem gaussian_feedback_rate_witness (s : ℝ) :
    signHistory.limit 0 0 = 2 ∧
      OuterRate.ASRootRate gaussLaw (fun n ω => signEnergy s n (ω n) - 9 * s ^ 2) := by
  obtain ⟨L, p, hpl⟩ := Univ.polySmooth_pseudoLipschitz signSquare_smooth
  have hθ : OuterRate.ASRootRate gaussLaw (fun _ _ => ‖(0 : Fin 1 → ℝ) - 0‖) :=
    ae_of_all _ fun _ ε _ => by simp
  have h := nexort_feedback_rate_as (μ := gaussLaw) (X := fun n ω => ω n) (θ := fun _ _ => 0)
    signHistory (signMatMul (0 : Fin 2) s) 1
    (fun n => measurePreserving_eval_infinitePi (fun m => primitiveLaw 1 0 m) n)
    (fun _ => aemeasurable_const) hθ hpl
  rw [signEnergy_ket] at h
  exact ⟨signHistory_limit, h⟩

end TensorEngine.Programs.OuterNG
