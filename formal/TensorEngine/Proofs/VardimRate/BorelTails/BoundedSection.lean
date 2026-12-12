import TensorEngine.Proofs.Programs.Measurable.EventSucc
import TensorEngine.Proofs.VardimRate.BorelTails.BoundedSmoothing
import TensorEngine.Proofs.VardimRate.BorelTails.Prefix
import TensorEngine.Proofs.VardimRate.BorelTails.ProjectedWindow

open Filter MeasureTheory ProbabilityTheory Finset Matrix
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {k : ℕ} {z : A.ι} {e : Fin (A.N z) → Fin k → ℝ}

private lemma projected_response (hp : PositivePrefix A k z e) (w : Fin (A.N z) → ℝ)
    (i : Fin (A.N z)) :
    let ν := limLaw mat tr σ φ θ k
    let SX := retained mat tr σ φ ν (cls mat tr k)
    let SU := retained mat tr σ φ ν (oppClass mat tr k)
    let u := prefixRows A k z e
    let x := GenX.xin (A.X z) u
    prefixRows A (k+1) z (snocCol (e,w)) i = Fin.snoc (α := fun _ => ℝ) (u i)
      (condMean mat tr (A.X z) SX SU e i +
        gsNrm (cls mat tr) x k * (w i - (projU x SU *ᵥ w) i)) := by
  intro ν SX SU u x
  obtain ⟨hspanX,hspanU,hdetX,hdetU,_,_⟩ := hp.1
  have he : GenX.resGen mat tr (A.X z) k (fun j => Fin.init (snocCol (e,w) j)) = u :=
    congrArg _ (initCol_snocCol e w)
  have hw : (fun j => snocCol (e,w) j (Fin.last k)) = w := by
    funext j
    simp [snocCol]
  unfold prefixRows
  rw [resGen_succ_row,initCol_snocCol,resGen_basis_event mat tr (A.X z) (snocCol (e,w)) he
    (fun j hj => (mem_retained_iff.1 hj).imp_right And.left)
    (fun j hj => (mem_retained_iff.1 hj).imp_right And.left) hspanX hspanU hdetX hdetU,
    hw,sum_solveOn_eq_projU]
  rfl

/-- After conditioning, pay the trace bias and the difference of the two unprojected centres separately. -/
lemma bounded_section (hp : PositivePrefix A k z e)
    {f : (Fin (k+1) → ℝ) → ℝ} (hf : Measurable f) {L η : ℝ} (hL : 0 < L)
    (hb : ∀ u, |f u| ≤ L) (hη : 0 < η) :
    let ν := limLaw mat tr σ φ θ k
    let SX := retained mat tr σ φ ν (cls mat tr k)
    let SU := retained mat tr σ φ ν (oppClass mat tr k)
    let u := prefixRows A k z e
    let s := gsNrm (cls mat tr) (GenX.xin (A.X z) u) k
    let m := condMean mat tr (A.X z) SX SU e
    4*L*SU.card/η ≤ A.m z →
    |winAvg (A.r z (A.oOut k)) (fun i => rowSmooth f (u i) (m i) s) -
      ∫ y, f y ∂limLaw mat tr σ φ θ (k+1)| ≤ 4*η →
    stdPi (A.N z) {w | snocCol (e,w) ∈ devEvent A (k+1) z (A.oOut k) f (6*η)} ≤
      ENNReal.ofReal (2*Real.exp (-(η^2/(4*L^2)*A.m z))) := by
  intro ν SX SU u s m hsize hmean
  let x := GenX.xin (A.X z) u
  let P := projU x SU
  let r := A.r z (A.oOut k)
  have hr : 0 < r := A.r_pos z _
  have hmr : (A.m z:ℝ) ≤ r := Nat.cast_le.2 (A.m_le z _)
  have hz (i j : Fin (A.N z)) (hj : r ≤ j.val) : P i j = 0 := by
    have hu (t : SU) : colMat x SU j t = 0 := by
      change GenX.xin (A.X z) u t j = 0
      rw [xin_opp z u (mem_retained_iff.1 t.2).2.1,ite_eq_right (not_lt.mpr hj),zero_mul]
    unfold P projU
    simp [Matrix.mul_apply,hu]
  obtain ⟨_,_,_,hd,hs,_⟩ := hp.1
  have hs₀ : 0 < s := lt_of_le_of_ne (Real.sqrt_nonneg _) hs.symm
  have htrace : 4*L*P.trace/r ≤ η := by
    rw [projU_trace x SU hd, div_le_iff₀ (Nat.cast_pos.2 hr),mul_comm η]
    exact (div_le_iff₀ hη).1 (hsize.trans hmr)
  let F := fun (i : Fin (A.N z)) (y : ℝ) => f (Fin.snoc (α := fun _ => ℝ) (u i) y)
  have ht := projected_window (A.r_le z (A.oOut k)) hr P (projU_transpose x SU)
    (projU_mul_self x SU hd) hp.2 hz m s L η hs₀ hL hη F
    (fun i => measurable_section hf _) (fun _ _ => hb _)
  refine le_trans (measure_mono ?_) (ht.trans (ENNReal.ofReal_le_ofReal ?_))
  · intro w hw
    let Y := fun i => F i (m i + s * (w i - (P *ᵥ w) i))
    let Z := fun i => rowSmooth f (u i) (m i) s
    let b := ∫ y, f y ∂limLaw mat tr σ φ θ (k+1)
    have hbad : 6*η ≤ |winAvg r Y - b| := by
      change 6*η ≤ |winAvg r (fun i => f (prefixRows A (k+1) z (snocCol (e,w)) i)) - b| at hw
      simp only [projected_response hp] at hw
      exact hw
    change η + 4*L*P.trace/r ≤ |winAvg r (fun i => Y i - Z i)|
    rw [winAvg_sub]
    change |winAvg r Z - b| ≤ 4*η at hmean
    linarith [abs_sub_le (winAvg r Y) (winAvg r Z) b]
  · apply mul_le_mul_of_nonneg_left _ zero_le_two
    apply Real.exp_le_exp.2
    apply neg_le_neg
    refine (mul_le_mul_of_nonneg_left hmr (by positivity : 0 ≤ η^2/(4*L^2))).trans_eq ?_
    ring

end TensorEngine.Programs.Measurable
