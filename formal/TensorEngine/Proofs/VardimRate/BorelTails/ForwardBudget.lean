import TensorEngine.Proofs.Programs.Measurable.CtrlClass
import TensorEngine.Proofs.VardimRate.BorelTails.LinearTest
import TensorEngine.Proofs.VardimRate.BorelTails.StageBudget

open Filter MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {H : TailScale}

/-- A zero pivot appends just a linear combination of retained coordinates. -/
lemma zeroRow_bound {k : ℕ} (ν : Measure (Fin k → ℝ)) :
    ∃ B > (0:ℝ), ∀ u, ‖zeroRow (mat := mat) (tr := tr) (σ := σ) (φ := φ) ν u‖ ≤ B * ‖u‖ := by
  let S := retained mat tr σ φ ν (cls mat tr k)
  let c := cStar mat tr σ φ ν
  refine ⟨1 + ∑ j ∈ S, |c j|, by positivity, fun u => ?_⟩
  refine (norm_snoc_le u _).trans ?_
  rw [add_mul, one_mul, sum_mul]
  exact add_le_add le_rfl ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => by
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left (abs_eg_le u j) (abs_nonneg _)))

/-- In a one-orientation program all Gram tests suffice; cross seeds and leverage are absent. -/
lemma one_orientation_budget (A : Design mat tr σ φ θ)
    (hH : H.Valid) (h1 : OneOrientation mat tr) (hm : ∀ a, Measurable (φ a))
    (hf : ∀ a, Controlled (φ a)) (D : ℕ)
    (hgram : ∀ k < D, ∀ j ≤ k, ∀ l ≤ k, LinearTest H k
      (fun u => inp σ φ k j u * inp σ φ k l u)) :
    ∃ R X : ℕ → ℝ → ℝ, SeedEnvelope A X ∧ ∀ k < D, StageBudget A H (LinearTest H) R X k := by
  let X := fun (_ : ℕ) (r : ℝ) => Real.exp ((max 0 r)^2/4)
  have hc := ctrlClass (σ := σ) (θ := θ) h1 hm hf
  refine ⟨fun _ => id, X, ?_, fun k hk => ?_⟩
  · let a := |inp σ φ 0 0 Fin.elim0|
    have h : 0 ≤ a := abs_nonneg _
    refine ⟨a+1,by positivity,(le_add_of_nonneg_right zero_le_one).trans ?_⟩
    exact le_mul_of_one_le_right (by positivity)
      (Real.one_le_exp_iff.2 (div_nonneg (sq_nonneg _) (by norm_num)))
  refine ⟨fun _ => monotone_id, ?_, fun _ h hG => hc.integrable h hG.1,
    hc.integrable_resStar_sq hm, ?_, ?_, fun j hj l hl _ => hgram k hk j hj l hl,
    fun t _ he => (cls_ne_oppClass h1 t k he).elim, ?_, ?_, ?_⟩
  · intro j x y hxy
    unfold X
    gcongr
  · refine ⟨1,one_pos,fun r _ => ?_⟩
    rw [one_mul]
    exact ⟨le_rfl,fun _ _ _ _ => le_rfl,fun j _ he hne => (hne (h1 j k he)).elim⟩
  · intro K hK
    obtain ⟨L,hL,hb⟩ := controlled_linear_bound (hc.inp_mem (k := k+1) (k+1)) hK
    refine ⟨L,hL,fun r hr u hu => ?_⟩
    have hr₀ := zero_le_one.trans hr
    rw [show X (k+1) r = Real.exp (r^2/4) by simp [X,hr₀]]
    exact hb r hr₀ u ((pi_norm_le_iff_of_nonneg (mul_nonneg hK.le hr₀)).2 fun j => by
      rw [Real.norm_eq_abs]
      exact hu j)
  · intro f hG K hK
    obtain ⟨Y,hy,hn,⟨L,hL,hc⟩,hb⟩ := hG.2 K hK
    let Z := fun e : Fin (k+1) → ℝ => Y (1+‖e‖)
    have hz : Measurable Z := hy.comp (by fun_prop : Measurable (fun e : Fin (k+1) → ℝ => 1+‖e‖))
    have hr (e : Fin (k+1) → ℝ) : 1 ≤ 1+‖e‖ := le_add_of_nonneg_right (norm_nonneg _)
    have hn' (e) : 0 ≤ Z e := hn _ (hr e)
    obtain ⟨hi, ht⟩ := gaussian_cost hH hz hn' hL (fun e => hc _ (hr e))
    refine ⟨Z,hz,hn',hi,ht,fun e u hu => hb _ (hr e) u ?_⟩
    exact (pi_norm_le_iff_of_nonneg (by positivity : 0 ≤ K*(1+‖e‖))).2 fun j => by
      rw [Real.norm_eq_abs]
      exact hu j
  · intro f hG
    obtain ⟨L,hL,hl⟩ := zeroRow_bound (mat := mat) (tr := tr) (σ := σ) (φ := φ)
      (limLaw mat tr σ φ θ k)
    exact hG.precomp hL _ hl
  · intro c _
    refine ⟨1,one_pos,1,one_pos,Eventually.of_forall fun z => ?_⟩
    simp [cls_ne_oppClass h1]

/-- Lift a norm-monotone predicate on gates to every padded input. -/
lemma unit_inp_mem {T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop}
    (hcomp : ∀ {k m} {f : (Fin m → ℝ) → ℝ}, T m f →
      ∀ r : (Fin k → ℝ) → Fin m → ℝ, (∀ u, ‖r u‖ ≤ ‖u‖) → T k (fun u => f (r u)))
    (hf : ∀ j, T j (φ j)) {k j : ℕ} (hj : j ≤ k) :
    T k (inp (fun _ => 1) φ k j) := by
  rw [show inp (fun _ => 1) φ k j = fun u => φ j (fun i => u (Fin.castLE hj i)) from
    funext fun u => by rw [inp, dite_eq_left hj, one_mul]]
  exact hcomp (hf j) _ fun u =>
    (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun i => norm_le_pi_norm u _

end TensorEngine.Programs.Measurable
