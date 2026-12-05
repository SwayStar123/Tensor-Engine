/- Top-k decisions are locally constant wherever the cutoff is strict. -/
import Mathlib.MeasureTheory.Measure.Portmanteau
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Proofs.TopKLimit.MoeTopkInit.Stream

open MeasureTheory ProbabilityTheory Filter Topology Set

noncomputable section

namespace TensorEngine.TopKLimit

variable {B N n : ℕ}

/-- Matching strict comparisons give the same sorting comparator, including at ties. -/
lemma routeSel_eq_of_lt_iff {s t : Fin N → ℝ} (k : ℕ)
    (h : ∀ i j, s i < s j ↔ t i < t j) :
    Ops.routeSel s k none = Ops.routeSel t k none := by
  have hh : (fun i j => decide (¬ s i < s j)) = fun i j => decide (¬ t i < t j) := by
    funext i j
    simp [h i j]
  simp only [Ops.routeSel, Ops.routeIndices, add_zero, hh]

/-- A fixed-size set that strictly beats its complement is the executed top-k. -/
lemma routeSel_eq_of_strict {s : Fin N → ℝ} {S : Finset (Fin N)} {k : ℕ}
    (hcard : S.card = min k N) (hsep : ∀ i ∈ S, ∀ j ∉ S, s j < s i) :
    Ops.routeSel s k none = S := by
  classical
  have hc : S.card = (Ops.routeSel s k none).card := hcard.trans (Ops.routeSel_card _ _ _).symm
  symm
  refine Finset.eq_of_subset_of_card_le ?_ hc.ge
  intro i hi
  by_contra his
  have hn : ¬ Ops.routeSel s k none ⊆ S := by
    intro hsub
    exact his ((Finset.eq_of_subset_of_card_le hsub hc.le).symm ▸ hi)
  obtain ⟨j, hj⟩ := Finset.sdiff_nonempty.mpr hn
  obtain ⟨hj', hjS⟩ := Finset.mem_sdiff.mp hj
  have hle : s i ≤ s j := by simpa using Ops.routeSel_key_ge s k none j hj' i his
  exact (not_lt_of_ge hle) (hsep i hi j hjS)

/-- Router readouts at the variance-preserving scale. -/
def initReadout (act : ℝ → ℝ) (xs : Fin B → Fin 2 → ℝ) (θ : MoeW N n) :
    Fin N → Fin B → ℝ :=
  fun e b => (1 / Real.sqrt n) * ∑ i, wQ θ e i * moeH act θ (xs b) i

lemma continuous_initReadout {act : ℝ → ℝ} (hact : Continuous act) (xs : Fin B → Fin 2 → ℝ) :
    Continuous (fun θ : MoeW N n => initReadout act xs θ) := by
  have hH b : Continuous (fun θ : MoeW N n => moeH act θ (xs b)) := continuous_moeH hact _
  unfold initReadout wQ
  fun_prop

lemma moeLogit_eq_initReadout {act : ℝ → ℝ} (xs : Fin B → Fin 2 → ℝ)
    (θ : MoeW N n) (hn : 0 < n) (c : ℝ) (e : Fin N) (b : Fin B) :
    moeLogit act c θ (xs b) e = (Real.sqrt n * c) * initReadout act xs θ e b := by
  have h : Real.sqrt (n : ℝ) ≠ 0 := (Real.sqrt_pos.2 (by exact_mod_cast hn)).ne'
  unfold moeLogit initReadout
  field_simp

lemma moeSel_eq_initReadout {act φ : ℝ → ℝ} (hφ : StrictMono φ) (k : ℕ) {c : ℝ}
    (hc : 0 < c) (xs : Fin B → Fin 2 → ℝ) (θ : MoeW N n) (hn : 0 < n) (b : Fin B) :
    moeSel act φ k c none θ (xs b) = Ops.routeSel (fun e => initReadout act xs θ e b) k none := by
  have hp : 0 < Real.sqrt n * c := mul_pos (Real.sqrt_pos.2 (by exact_mod_cast hn)) hc
  apply routeSel_eq_of_lt_iff
  intro i j
  simp only [moeLogit_eq_initReadout xs θ hn, hφ.lt_iff_lt, mul_lt_mul_iff_right₀ hp]

/-- No equal scores for distinct experts at any token. -/
def TieFree (G : Fin N → Fin B → ℝ) : Prop :=
  ∀ b e f, e ≠ f → G e b ≠ G f b

lemma eventually_routeSel_eq (k : ℕ) {G : Fin N → Fin B → ℝ} (hG : TieFree G) (b : Fin B) :
    ∀ᶠ G' in 𝓝 G, Ops.routeSel (fun e => G' e b) k none = Ops.routeSel (fun e => G e b) k none := by
  have hp : ∀ e f : Fin N, ∀ᶠ G' : Fin N → Fin B → ℝ in 𝓝 G,
      G e b < G f b → G' e b < G' f b := by
    intro e f
    by_cases h : G e b < G f b
    · exact (((continuous_apply b).comp (continuous_apply e)).continuousAt.eventually_lt
        ((continuous_apply b).comp (continuous_apply f)).continuousAt h).mono fun _ h' _ => h'
    · exact Eventually.of_forall fun _ h' => (h h').elim
  have H := eventually_all.2 fun e : Fin N => eventually_all.2 (hp e)
  filter_upwards [H] with G' hG'
  let S := Ops.routeSel (fun e => G e b) k none
  refine routeSel_eq_of_strict (Ops.routeSel_card _ _ _) fun i hi j hj => hG' j i ?_
  have hle : G j b ≤ G i b := by simpa using Ops.routeSel_key_ge (fun e => G e b) k none i hi j hj
  exact lt_of_le_of_ne hle (hG b j i (fun h => hj (h.symm ▸ hi)))

/-- Selection event boundaries are contained in the tie set. -/
lemma frontier_selection_subset (k : ℕ) (sel : Fin B → Finset (Fin N)) :
    frontier {G : Fin N → Fin B → ℝ | ∀ b, Ops.routeSel (fun e => G e b) k none = sel b}
      ⊆ {G | ¬ TieFree G} := by
  intro G hG htf
  have h := eventually_all.2 (eventually_routeSel_eq k htf)
  let A := {G : Fin N → Fin B → ℝ | ∀ b, Ops.routeSel (fun e => G e b) k none = sel b}
  change G ∈ frontier A at hG
  by_cases hGA : G ∈ A
  · have hInt : G ∈ interior A := mem_interior_iff_mem_nhds.mpr <|
      h.mono fun G' hG' b => (hG' b).trans (hGA b)
    exact hG.2 hInt
  · have hInt : G ∈ interior Aᶜ := mem_interior_iff_mem_nhds.mpr <|
      h.mono fun G' hG' ha => hGA fun b => (hG' b).symm.trans (ha b)
    have hcl : G ∈ closure A := hG.1
    rw [closure_eq_compl_interior_compl] at hcl
    exact hcl hInt

/-- Each selection fibre is a finite union of measurable comparison regions. -/
lemma measurableSet_routeSel_eq (k : ℕ) (S : Finset (Fin N)) :
    MeasurableSet {s : Fin N → ℝ | Ops.routeSel s k none = S} := by
  classical
  let cmp (s : Fin N → ℝ) (i j : Fin N) := decide (s i < s j)
  let A (q : Fin N → Fin N → Bool) : Set (Fin N → ℝ) :=
    ⋂ i, ⋂ j, {s | cmp s i j = q i j}
  let T := {q | ∃ s ∈ A q, Ops.routeSel s k none = S}
  have heq : {s : Fin N → ℝ | Ops.routeSel s k none = S} = ⋃ q : T, A q := by
    ext s
    simp only [mem_ofPred_eq, mem_iUnion]
    constructor
    · intro hs
      have ha : s ∈ A (cmp s) := by simp [A]
      exact ⟨⟨cmp s, s, ha, hs⟩, ha⟩
    · rintro ⟨⟨q, t, ht, htS⟩, hs⟩
      simp only [A, mem_iInter, mem_ofPred_eq] at hs ht
      rw [← htS]
      apply routeSel_eq_of_lt_iff
      intro i j
      exact decide_eq_decide.mp ((hs i j).trans (ht i j).symm)
  rw [heq]
  refine MeasurableSet.iUnion fun q => MeasurableSet.iInter fun i => MeasurableSet.iInter fun j => ?_
  have hlt : MeasurableSet {s : Fin N → ℝ | s i < s j} :=
    measurableSet_lt (measurable_pi_apply i) (measurable_pi_apply j)
  cases hb : q.val i j
  · simpa only [cmp, hb, decide_eq_false_iff_not, ← Set.compl_ofPred] using hlt.compl
  · simpa only [cmp, hb, decide_eq_true_eq] using hlt

instance gaussField_isProbability (N : ℕ) (R : Fin B → Fin B → ℝ) :
    IsProbabilityMeasure (gaussField N R) := by
  unfold gaussField
  infer_instance

/-- Distinct experts have a nontrivial Gaussian contrast at every positive-variance token. -/
lemma gaussField_tie_null (R : Fin B → Fin B → ℝ) (b : Fin B)
    (hb : 0 < ∑ l, R b l * R b l) (e f : Fin N) (hef : e ≠ f) :
    gaussField N R {G | G e b = G f b} = 0 := by
  classical
  let c (a : Fin N × Fin B) : ℝ :=
    (if a.1 = e then R b a.2 else 0) - (if a.1 = f then R b a.2 else 0)
  obtain ⟨l, hl⟩ : ∃ l, R b l ≠ 0 := by
    by_contra! h
    simp [h] at hb
  have hc : c (e, l) ≠ 0 := by simpa [c, hef] using hl
  have hv : 0 < ∑ a, c a ^ 2 := by
    exact (sq_pos_of_ne_zero hc).trans_le
      (Finset.single_le_sum (f := fun a => c a ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ _))
  let F (ξ : Fin N × Fin B → ℝ) (g : Fin N) (t : Fin B) := ∑ l, R t l * ξ (g, l)
  have heq (ξ : Fin N × Fin B → ℝ) : ∑ a, ξ a * c a = F ξ e b - F ξ f b := by
    simp only [c, Fintype.sum_prod_type, mul_sub, mul_ite, mul_zero, Finset.sum_sub_distrib]
    simp [F, mul_comm]
  have hFm : Measurable F := by
    unfold F
    fun_prop
  have hmeas : Measurable (fun ξ : Fin N × Fin B → ℝ => ∑ a, ξ a * c a) := by fun_prop
  have hmap := Programs.Stab.map_sum_gaussian c
  have := nullSingletonClass_gaussianReal (μ := 0) (Real.toNNReal_pos.mpr hv).ne'
  have hn : (gaussianReal 0 (∑ a, c a ^ 2).toNNReal) {0} = 0 := measure_singleton 0
  rw [← hmap, Measure.map_apply hmeas (measurableSet_singleton 0)] at hn
  change ((Programs.stdG (Fin N × Fin B)).map F) _ = 0
  rw [Measure.map_apply hFm (measurableSet_eq_fun (by fun_prop) (by fun_prop))]
  have hs : F ⁻¹' {G | G e b = G f b} =
      (fun ξ : Fin N × Fin B → ℝ => ∑ a, ξ a * c a) ⁻¹' {0} := by
    ext ξ
    simp [heq, sub_eq_zero]
  rw [hs]
  exact hn

lemma gaussField_ae_tieFree (R : Fin B → Fin B → ℝ)
    (hpos : ∀ b, 0 < ∑ l, R b l * R b l) : ∀ᵐ G ∂gaussField N R, TieFree G := by
  unfold TieFree
  refine ae_all_iff.2 fun b => ae_all_iff.2 fun e => ae_all_iff.2 fun f => ?_
  by_cases h : e = f
  · simp [h]
  simpa [h, ae_iff] using gaussField_tie_null R b (hpos b) e f h

end TensorEngine.TopKLimit
