import TensorEngine.Proofs.Programs.General.X.MlpStep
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

/-- The first MatMul has the nonconstant Gaussian ket |s|ξ whenever s ≠ 0. -/
theorem signMatMul_ket {r : ℕ} (i : Fin r) (s : ℝ) (ξ : Fin 1 → ℝ) :
    signColumn ((signMatMul i s).encoded.ketRow 0 1 1 ξ) = |s| * ξ 0 := by
  let P := (signMatMul i s).encoded
  let H := Outer.frz P.mat P.tr P.scale P.order (P.kernel 0) 1
  let φ := Outer.phiH H
  have hH (u : Fin 0 → ℝ) : H 0 u = 1 := by
    refine (Outer.frz_eq _ _ _ _ _).trans ?_
    change 1 + (0 : ℝ) = 1
    rw [add_zero]
  have hg : GenX.gramG P.mat P.tr P.scale φ 0
      (GenX.thetaStarG P.mat P.tr P.scale φ Outer.psi0 1 0) 0 0 = s ^ 2 := by
    unfold GenX.gramG GenX.inpM
    simp only [dif_pos le_rfl, φ, Outer.phiH, hH, mul_one]
    change (∫ _ : Fin 0 → ℝ, s * s ∂stdPi 0) = s ^ 2
    simp [pow_two]
  let θ := GenX.thetaStarG P.mat P.tr P.scale φ Outer.psi0 1 1
  have hp : GenX.pg θ 0 0 0 = |s| := by
    rw [GenX.pivotStar_first P.mat P.tr P.scale φ Outer.psi0 (by norm_num : 0 < 1)
      (fun j hj => absurd hj (Nat.not_lt_zero j)), hg, Real.sqrt_sq_eq_abs]
  change signColumn (P.ketRow 0 1 1 ξ) = _
  unfold signColumn ScalarProgram.ketRow Outer.ket Outer.rowF
  rw [Fin.append_left]
  exact (GenX.zG_first_use P.mat P.tr P.scale φ (k := 0)
    (fun j hj => absurd hj (Nat.not_lt_zero j)) 1 le_rfl θ ξ).trans (by rw [hp])

/-- Feed Avg(W1/√n) back into a second use of exactly the same sign matrix. -/
def signHistory : ScalarHistory 1 0 1 2 :=
  .avg (K := 1) .inputs (signMatMul (0 : Fin 1) 1) (Fin.castAdd 1 (0 : Fin 1))

abbrev signLaw := Measure.infinitePi (fun n => drawLaw (rademacherEntries 1) 0 n)

def signEnergy (s : ℝ) (n : ℕ) (x : PrimitiveDraw 1 0 n) : ℝ :=
  (signMatMul (0 : Fin 2) s).avg (K := 1) (fun u => signColumn u ^ 2) (signHistory.eval x 0) x

/-- The mean square after sign-matrix reuse has the scale-dependent limit s² on the product space. -/
theorem rademacher_feedback_witness (s : ℝ) :
    (∀ ξ, signColumn ((signMatMul (0 : Fin 2) s).encoded.ketRow (signHistory.limit 0) 1 1 ξ) =
      |s| * ξ 0) ∧
    (∀ᵐ ω ∂signLaw, Tendsto (fun n => signEnergy s n (ω n)) atTop (𝓝 (s ^ 2))) ∧
    ∀ p : ℝ, 1 ≤ p → (∀ n, MemLp (fun ω => signEnergy s n (ω n)) (ENNReal.ofReal p) signLaw) ∧
      Tendsto (fun n => eLpNorm (fun ω => signEnergy s n (ω n) - s ^ 2) (ENNReal.ofReal p) signLaw)
        atTop (𝓝 0) := by
  have hmean : (signMatMul (0 : Fin 1) 1).encoded.ketAvg (K := 1) signColumn 0 = 0 := by
    unfold ScalarProgram.ketAvg
    simp only [signMatMul_ket, abs_one, one_mul, integral_coord]
  have hb : signHistory.limit 0 = 0 := by
    change Fin.cons (α := fun _ => ℝ) ((signMatMul (0 : Fin 1) 1).encoded.ketAvg (K := 1) signColumn 0) 0 = 0
    rw [hmean]
    funext i
    exact Fin.cases rfl (fun _ => rfl) i
  let P := signMatMul (0 : Fin 2) s
  let f := fun u : Fin (1 + 1) → ℝ => signColumn u ^ 2
  have hf : Univ.PolySmooth f := by
    simpa only [f, signColumn, pow_two] using
      (Univ.polySmooth_coord (Fin.castAdd 1 (0 : Fin 1))).mul
        (Univ.polySmooth_coord (Fin.castAdd 1 (0 : Fin 1)))
  have hlim : P.encoded.ketAvg (K := 1) f (signHistory.limit 0) = s ^ 2 := by
    rw [hb]
    change (∫ ξ, signColumn (P.encoded.ketRow 0 1 1 ξ) ^ 2 ∂stdPi 1) = s ^ 2
    simp only [P, signMatMul_ket, mul_pow, sq_abs]
    simp [pow_two, integral_const_mul, integral_coord_mul]
  have hM : ScalarMoments (fun _ => signLaw) (fun _ _ => (0 : Fin 1 → ℝ)) := by
    intro k
    refine ⟨(0 : ℝ) ^ k, fun n _ => ⟨integrable_const _, ?_⟩⟩
    simp
  have hH : signHistory.Smooth := ⟨True.intro, signMatMul_smooth _ _⟩
  obtain ⟨ha, hlp, _⟩ := nongaussian_feedback_master (K := 1) signHistory P (rademacherEntries 1)
    (c₀ := (0 : Fin 1 → ℝ)) hH (signMatMul_smooth _ _) hf
    (fun n => measurePreserving_eval_infinitePi (fun m => drawLaw (rademacherEntries 1) 0 m) n)
    (fun _ => aemeasurable_const) hM (ae_of_all _ fun _ => tendsto_const_nhds)
  rw [hlim] at ha hlp
  refine ⟨?_, ha, hlp⟩
  rw [hb]
  exact signMatMul_ket (0 : Fin 2) s

end TensorEngine.Programs.OuterNG
