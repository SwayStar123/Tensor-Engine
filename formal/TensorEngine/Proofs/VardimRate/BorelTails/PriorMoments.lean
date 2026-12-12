import TensorEngine.Proofs.VardimRate.BorelTails.BoundedCenter

open Filter MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails
open GenX (restrRow measurable_restrRow stdPi_map_restr)

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {H : TailScale} {T j : ℕ} {G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop} {R X : ℕ → ℝ → ℝ}

lemma limLaw_restriction (hφ : ∀ a, Measurable (φ a)) (hj : j ≤ T) :
    MeasurePreserving (restrRow hj) (limLaw mat tr σ φ θ T) (limLaw mat tr σ φ θ j) := by
  refine ⟨measurable_restrRow hj,?_⟩
  rw [limLaw_eq_map_zRow hφ, limLaw_eq_map_zRow hφ,
    Measure.map_map (measurable_restrRow hj) (measurable_zRow hφ _)]
  rw [show restrRow hj ∘ zRow mat tr σ φ θ T = zRow mat tr σ φ θ j ∘ restrRow hj
    from funext (restrRow_zRow hj)]
  rw [← Measure.map_map (measurable_zRow hφ _) (measurable_restrRow hj), stdPi_map_restr hj]

lemma prefix_restriction (A : Design mat tr σ φ θ) (hj : j ≤ T) (z : A.ι)
    (e : Fin (A.N z) → Fin T → ℝ) (i : Fin (A.N z)) :
    restrRow hj (prefixRows A T z e i) = prefixRows A j z (fun l => restrRow hj (e l)) i := by
  induction T,hj using Nat.le_induction with
  | base => rfl
  | succ T h ih =>
    change restrRow h (Fin.init (prefixRows A (T+1) z e i)) = _
    rw [prefixRows,resGen_init]
    exact ih (initCol e)

/-- An exact zero-pivot relation on the stopped arrays is a population identity:
the bounded discrepancy indicator reads just the input window. -/
private lemma prior_residual_ae (hφ : ∀ a, Measurable (φ a))
    (hI : BorelTailInvariant A H G R X T) (hn : ¬Cheap A H (fun _ => 1))
    (hj : j < T) (hq : qStar mat tr σ φ (limLaw mat tr σ φ θ j) = 0) :
    resStar mat tr σ φ (limLaw mat tr σ φ θ j) =ᵐ[limLaw mat tr σ φ θ j] 0 := by
  let μ := limLaw mat tr σ φ θ j
  let ν := limLaw mat tr σ φ θ T
  have : IsProbabilityMeasure μ := isProbabilityMeasure_limLaw hφ j
  let S := retained mat tr σ φ μ (cls mat tr j)
  let c := cStar mat tr σ φ μ
  let U := {u | resStar mat tr σ φ μ u ≠ 0}
  let g := U.indicator (fun _ => (1:ℝ))
  have hu : MeasurableSet U := (measurable_resStar hφ) (measurableSet_singleton 0).compl
  have hg : Measurable g := measurable_const.indicator hu
  let F := g ∘ restrRow hj.le
  have hr : MeasurePreserving (restrRow hj.le) ν μ := limLaw_restriction hφ _
  have hf : Measurable F := hg.comp hr.measurable
  have hmean : (∫ u, F u ∂ν) = μ.real U := by
    unfold F
    rw [Function.comp_def, ← integral_map hr.measurable.aemeasurable hg.aestronglyMeasurable,
      hr.map_eq]
    exact integral_indicator_one hu
  have ha : A.Adm (A.oIn j) F := by
    intro u v huv
    have he (a) (ha : cls mat tr a = cls mat tr j) :
        inp σ φ j a (restrRow hj.le u) = inp σ φ j a (restrRow hj.le v) :=
      A.adm_inp j a _ _ fun i hi => huv (Fin.castLE hj.le i) (hi.trans (A.oIn_eq ha))
    have hz : resStar mat tr σ φ μ (restrRow hj.le u) = resStar mat tr σ φ μ (restrRow hj.le v) := by
      rw [resStar,resStar,he j rfl]
      exact congrArg _ (sum_congr rfl fun a h => by rw [he a (mem_retained_iff.1 h).2.1])
    simp only [F,g,U,Function.comp_apply,Set.indicator,Set.mem_ofPred,hz]
  have hb (u) : |F u| ≤ 1 := by
    unfold F g
    simp only [Function.comp_apply,Set.indicator]
    split_ifs <;> simp
  by_contra hbad
  have hp : 0 < μ.real U := ENNReal.toReal_pos (fun h => hbad (ae_iff.2 h)) (measure_ne_top _ _)
  obtain ⟨Ω,_,hΩ,_,B,_,hprior⟩ := hI.good
  have hgood : Typical A H T (fun z e => e ∈ Ω z) := hΩ
  have hw : Typical A H T (fun z _ => |A.κ z j - 1| < 1) :=
    Typical.of_eventually ((A.eventually_κ T one_pos).mono fun _ hz _ => hz j (mem_range.2 hj))
  obtain ⟨z,e,⟨he,hκ⟩,ht⟩ :=
    ((hgood.and hw).and (hI.bounded_test hf ⟨1,hb⟩ ha hp)).exists_good hn
  have hw₀ : A.ω z (cls mat tr j) ≠ 0 := by
    intro hz
    simp [Design.κ,hz] at hκ
  let u := prefixRows A j z (fun i => restrRow hj.le (e i))
  have hxin : GenX.xin (A.X z) u j = ∑ a ∈ S, c a • GenX.xin (A.X z) u a :=
    (((hprior z e he).1 ⟨j,hj⟩).1 hq).1
  have hzero (i : Fin (A.N z)) (hi : i.val < A.r z (A.oIn j)) :
      F (prefixRows A T z e i) = 0 := by
    have hint (a) (ha : cls mat tr a = cls mat tr j) :
        GenX.xin (A.X z) u a i = A.ω z (cls mat tr j) * inp σ φ j a (u i) := by
      unfold Design.oIn at hi
      rw [A.weighted, ha, ite_eq_left hi]
    have h := congrFun hxin i
    rw [hint j rfl,Finset.sum_apply] at h
    have hr : resStar mat tr σ φ μ (u i) = 0 := by
      rw [resStar,sub_eq_zero]
      apply mul_left_cancel₀ hw₀
      rw [h,mul_sum]
      refine sum_congr rfl fun a ha => ?_
      rw [Pi.smul_apply,smul_eq_mul,hint a (mem_retained_iff.1 ha).2.1,mul_left_comm]
    rw [show F (prefixRows A T z e i) = g (u i) from congrArg g (prefix_restriction A hj.le z e i)]
    exact Set.indicator_of_notMem (show u i ∉ U from not_not.mpr hr) _
  have hdev := lt_of_not_mem_devEvent ht
  change |winAvg (A.r z (A.oIn j)) (fun i => F (prefixRows A T z e i)) - ∫ u, F u ∂ν| < μ.real U at hdev
  rw [winAvg_congr _ hzero,winAvg_const (A.r_pos _ _) (A.r_le _ _),hmean,zero_sub,abs_neg,
    abs_of_pos hp] at hdev
  exact lt_irrefl _ hdev

/-- All input second moments follow from the final stopped certificate. Nonzero pivots
are genuine integrals; zero pivots are exact by the preceding indicator test. -/
lemma BorelTailInvariant.prior_inputs (hφ : ∀ a, Measurable (φ a))
    (hI : BorelTailInvariant A H G R X T) (hn : ¬Cheap A H (fun _ => 1)) (hT : φ T = 0)
    (hj : j ≤ T) (a : ℕ) :
    MemLp (inp σ φ j a) 2 (limLaw mat tr σ φ θ j) := by
  have lift {b l : ℕ} (h : b ≤ l)
      (hp : MemLp (inp σ φ b b) 2 (limLaw mat tr σ φ θ b)) :
      MemLp (inp σ φ l b) 2 (limLaw mat tr σ φ θ l) := by
    have he : inp σ φ l b = inp σ φ b b ∘ restrRow h :=
      funext (inp_restrRow h le_rfl)
    rw [he]
    exact hp.comp_measurePreserving (limLaw_restriction hφ _)
  have diag (b : ℕ) (hb : b ≤ T) : MemLp (inp σ φ b b) 2 (limLaw mat tr σ φ θ b) := by
    induction b using Nat.strong_induction_on with
    | h b ih =>
      rcases hb.eq_or_lt with rfl | hb
      · rw [show inp σ φ b b = 0 from funext fun _ => by simp [inp,hT]]
        exact MemLp.zero
      let μ := limLaw mat tr σ φ θ b
      let S := retained mat tr σ φ μ (cls mat tr b)
      have hr : MemLp (resStar mat tr σ φ μ) 2 μ := by
        apply (memLp_two_iff_integrable_sq (measurable_resStar hφ).aestronglyMeasurable).2
        by_cases hq : qStar mat tr σ φ μ = 0
        · have hz := prior_residual_ae hφ hI hn hb hq
          refine (integrable_zero _ _ _).congr ?_
          filter_upwards [hz] with u hu
          simp [μ,hu]
        exact Integrable.of_integral_ne_zero hq
      have hs : MemLp (fun u => ∑ i ∈ S, cStar mat tr σ φ μ i * inp σ φ b i u) 2 μ := by
        refine memLp_finsetSum _ fun i hi => ?_
        have h := (mem_retained_iff.1 hi).1
        exact (lift h.le (ih i h (h.trans hb).le)).const_mul _
      convert hr.add hs using 1
      funext u
      exact (sub_add_cancel _ _).symm
  by_cases ha : a ≤ j
  · exact lift ha (diag a (ha.trans hj))
  rw [show inp σ φ j a = 0 from funext fun _ => dite_eq_right ha]
  exact MemLp.zero

end TensorEngine.Programs.Measurable
