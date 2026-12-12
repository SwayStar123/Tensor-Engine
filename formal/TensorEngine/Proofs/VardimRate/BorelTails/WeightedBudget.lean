import TensorEngine.Proofs.Programs.Measurable.PolyClass
import TensorEngine.Proofs.VardimRate.BorelTails.LinearTest
import TensorEngine.Proofs.VardimRate.BorelTails.StageBudget
import TensorEngine.Proofs.VardimRate.BorelTails.WeightedTests

open MeasureTheory Filter Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool}
    {φ : (j : ℕ) → (Fin j → ℝ) → ℝ} {θ σ : ℕ → ℝ} {B β : ℝ}

/-- The seed envelope is scaled only for arguments at least one. -/
def powerBox (d : ℕ → ℝ) (j : ℕ) (r : ℝ) : ℝ := (max 1 r)^d j

lemma powerBox_mono {d : ℕ → ℝ} (hd : ∀ i, 0 ≤ d i) (j : ℕ) : Monotone (powerBox d j) := by
  intro x y hxy
  unfold powerBox
  exact Real.rpow_le_rpow (le_trans zero_le_one (le_max_left _ _)) (max_le_max le_rfl hxy) (hd j)

lemma gaussian_power_cost (hβ : (TailScale.power β).Valid) (hB : B * β ≤ 2)
    (k : ℕ) (L : ℝ) (hL : 0 < L) :
    let Y := fun z : Fin k → ℝ => L*(1+‖z‖)^B
    Integrable Y (stdPi k) ∧ ∃ C > (0:ℝ), ∃ c > (0:ℝ), ∀ t ≥ 0,
      stdPi k {z | t < Y z} ≤ ENNReal.ofReal (C * Real.exp (-(c * t^β))) := by
  apply gaussian_cost hβ (by fun_prop) (fun _ => by positivity) (Real.rpow_pos_of_pos hL β)
  intro z
  change (L*(1+‖z‖)^B)^β ≤ _
  rw [Real.mul_rpow hL.le (by positivity), ← Real.rpow_mul (by positivity)]
  exact mul_le_mul_of_nonneg_left (by
    simpa only [Real.rpow_two] using Real.rpow_le_rpow_of_exponent_le
      (le_add_of_nonneg_right (a := 1) (norm_nonneg z)) hB) (by positivity)

/-- A union over the padded rows is affordable whenever an opposite block is active. -/
lemma power_max_leverage (A : Design mat tr σ φ θ)
    (hβ : (TailScale.power β).Valid) (hB : B*β ≤ 2)
    {k : ℕ} (x : ℕ → ℝ) (hx : ∀ j < k, 2*x j ≤ B) (c : ℝ) (hc : 0 < c) :
    Cheap A (.power β) fun z => Limits.weightLaw (A.N z) k
      {E | ∃ j < k, cls mat tr j = oppClass mat tr k ∧
        ∃ i : Fin (A.N z), c * A.r z (A.oOut k) ≤ (powerBox x j (1 + ‖E i‖)) ^ 2} := by
  by_cases hop : ∃ j < k, cls mat tr j = oppClass mat tr k
  case neg =>
    push Not at hop
    refine ⟨1,one_pos,1,one_pos,Eventually.of_forall fun z => ?_⟩
    refine le_trans (measure_mono (t := ∅) ?_) (by simp)
    rintro E ⟨j,hj,he,_⟩
    exact (hop j hj he).elim
  obtain ⟨K,hK⟩ := A.width k hop
  obtain ⟨_,L,hL,a,ha,ht⟩ := gaussian_power_cost hβ hB k 1 one_pos
  let b := a*(c/2)^β/2
  have hb : 0 < b := by
    unfold b
    positivity
  obtain ⟨N,hN⟩ := eventually_atTop.1 ((TailScale.power β).eventually_log hβ 1 b one_pos hb)
  let C := max 1 N
  let J := max 1 K
  have hC : 0 < C := zero_lt_one.trans_le (le_max_left _ _)
  have hJ : 0 < J := zero_lt_one.trans_le (le_max_left _ _)
  refine ⟨J*C*L,by positivity,b,hb,?_⟩
  filter_upwards [hK] with z hz
  let r : ℝ := A.r z (A.oOut k)
  have hr : 0 < r := Nat.cast_pos.2 (A.r_pos _ _)
  let S := {u : Fin k → ℝ | c/2*r < 1*(1+‖u‖)^B}
  have hm : MeasurableSet S := measurableSet_lt measurable_const (by fun_prop)
  let E := fun i : Fin (A.N z) => (fun e : Fin (A.N z) → Fin k → ℝ => e i) ⁻¹' S
  refine le_trans (measure_mono (t := ⋃ i, E i) ?_) ((measure_iUnion_fintype_le _ _).trans ?_)
  · rintro e ⟨j,hj,_,i,hi⟩
    refine Set.mem_iUnion.2 ⟨i,?_⟩
    have hu := le_add_of_nonneg_right (a := (1:ℝ)) (norm_nonneg (e i))
    rw [powerBox, max_eq_right hu, ← Real.rpow_two, ← Real.rpow_mul (zero_le_one.trans hu),
      mul_comm (x j)] at hi
    change c/2*r < 1*(1+‖e i‖)^B
    rw [one_mul]
    exact lt_of_lt_of_le (by nlinarith : c/2*r < c*r)
      (hi.trans (Real.rpow_le_rpow_of_exponent_le hu (hx j hj)))
  · have hrow (i) : Limits.weightLaw (A.N z) k (E i) ≤
        ENNReal.ofReal (L * Real.exp (-(a * (c/2*r)^β))) :=
      ((measurePreserving_eval (fun _ : Fin (A.N z) => stdPi k) i).measure_preimage
        hm.nullMeasurableSet).le.trans (ht _ (by positivity))
    refine le_trans (sum_le_sum (fun i _ => hrow i)) ?_
    rw [sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,← ENNReal.ofReal_natCast,
      ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
    have hw : r ≤ C * Real.exp (b*r^β) := by
      by_cases h : N ≤ r
      · exact ((Real.log_le_iff_le_exp hr).1 (by simpa only [one_mul,TailScale.eval] using hN _ h)).trans
          (le_mul_of_one_le_left (Real.exp_pos _).le (le_max_left _ _))
      · exact ((not_le.mp h).le.trans (le_max_right _ _)).trans
          (le_mul_of_one_le_right hC.le (Real.one_le_exp_iff.2 (by positivity)))
    have hn : (A.N z:ℝ) ≤ J * (C * Real.exp (b*r^β)) :=
      hz.trans ((mul_le_mul_of_nonneg_right (le_max_right 1 K) hr.le).trans
        (mul_le_mul_of_nonneg_left hw hJ.le))
    apply ENNReal.ofReal_le_ofReal
    calc
      _ ≤ J*(C * Real.exp (b*r^β)) * (L * Real.exp (-(a * (c/2*r)^β))) :=
        mul_le_mul_of_nonneg_right hn (by positivity)
      _ = J*C*L * Real.exp (-(b*r^β)) := by
        rw [Real.mul_rpow (by positivity) hr.le, show -(b*r^β) =
          b*r^β + -(a*((c/2)^β*r^β)) by
            unfold b
            ring,Real.exp_add]
        ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (neg_le_neg
        (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow (Nat.cast_nonneg _)
          (Nat.cast_le.2 (A.m_le z _)) hβ.1.le) hb.le))) (by positivity)

variable {D : ℕ} {d x : ℕ → ℝ}

/-- Common degree certificate for the uniform and graph-sensitive polynomial bounds. -/
structure DegreePlan (mat : ℕ → Fin M) (tr : ℕ → Bool) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)
    (D : ℕ) (d x : ℕ → ℝ) (B : ℝ) : Prop where
  row : ∀ j, 1 ≤ d j
  input : ∀ j, 0 ≤ x j
  same : ∀ k < D, ∀ j < k, cls mat tr j = cls mat tr k → d j ≤ d k
  opp : ∀ k < D, ∀ j < k, cls mat tr j = oppClass mat tr k → x j ≤ d k
  gate : ∀ j ≤ D, WeightedTest d (x j) j (φ j)
  gram : ∀ j < D, 2*x j ≤ B
  cross : ∀ k < D, ∀ j < k, cls mat tr j = oppClass mat tr k →
    ∀ l ≤ k, cls mat tr l = cls mat tr k → d j + x l ≤ B

lemma DegreePlan.budget (hp : DegreePlan mat tr φ D d x B)
    (A : Design mat tr σ φ θ) (hm : ∀ a, Measurable (φ a))
    (hf : ∀ a, PolyBounded (φ a)) (hβ : (TailScale.power β).Valid) (hB : B*β ≤ 2) :
    SeedEnvelope A (powerBox x) ∧
    ∀ k < D, StageBudget A (.power β) (WeightedTest d B) (powerBox d) (powerBox x) k := by
  have hc := polyClass (mat := mat) (tr := tr) (σ := σ) (θ := θ) hm hf
  constructor
  · let t := |inp σ φ 0 0 Fin.elim0|
    have ht : 0 ≤ t := abs_nonneg _
    refine ⟨t+1,by positivity,?_⟩
    simpa only [powerBox,max_self,Real.one_rpow,mul_one] using le_add_of_nonneg_right
      (a := t) zero_le_one
  intro k hk
  refine ⟨powerBox_mono (fun j => zero_le_one.trans (hp.row j)),powerBox_mono hp.input,
    fun _ h hG => hc.integrable h (hG.poly hp.row),hc.integrable_resStar_sq hm,
    ?_,?_,?_,?_,?_,fun _ h => weighted_zero h hp.row _ (hp.same k hk),
    power_max_leverage A hβ hB x (fun j hj => hp.gram j (hj.trans hk))⟩
  · refine ⟨1,one_pos,fun r hr => ?_⟩
    simp only [powerBox,max_eq_right hr,one_mul]
    exact ⟨by simpa using Real.rpow_le_rpow_of_exponent_le hr (hp.row k),
      fun j hj hm ht => Real.rpow_le_rpow_of_exponent_le hr
        (hp.same k hk j hj ((cls_eq_iff mat tr).2 ⟨hm,ht⟩)),
      fun j hj hm ht => Real.rpow_le_rpow_of_exponent_le hr
        (hp.opp k hk j hj ((cls_eq_opp_iff mat tr).2 ⟨hm,ht⟩))⟩
  · intro K _
    obtain ⟨L,hL,hg⟩ := (weighted_input σ le_rfl (hp.gate (k+1) hk)).scale hp.row K
    refine ⟨L,hL,fun r hr u hu => ?_⟩
    simp only [powerBox,max_eq_right hr] at hu ⊢
    exact hg r hr u hu
  · intro j hj l hl _
    exact (weighted_input σ hj (hp.gate j (hj.trans hk.le))).mul
      (weighted_input σ hl (hp.gate l (hl.trans hk.le)))
      (by linarith [hp.gram j (hj.trans_lt hk),hp.gram l (hl.trans_lt hk)])
  · intro j hj he l hl hl'
    exact (weighted_coordinate hj).mul (weighted_input σ hl (hp.gate l (hl.trans hk.le)))
      (hp.cross k hk j hj he l hl hl')
  · intro f h K _
    obtain ⟨L,hL,hg⟩ := h.scale hp.row K
    obtain ⟨hi,ht⟩ := gaussian_power_cost hβ hB (k+1) L hL
    refine ⟨fun z => L*(1+‖z‖)^B, by fun_prop, fun _ => by positivity, hi, ht,
      fun e u hu => hg _ (le_add_of_nonneg_right (norm_nonneg _)) _ ?_⟩
    simpa only [powerBox,max_eq_right (le_add_of_nonneg_right (a := (1:ℝ)) (norm_nonneg e))] using hu

end TensorEngine.Programs.Measurable
