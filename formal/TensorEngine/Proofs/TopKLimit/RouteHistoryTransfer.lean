/- Proof of `route_history_transfer_identity` (`tensor_engine/claims/topk_limit.py`). -/
import TensorEngine.Generated.TopKLimit

open MeasureTheory Filter Topology
open scoped ENNReal BigOperators

namespace TensorEngine

open TopKLimit

/-- A perturbation by less than half the margin preserves the selected set. -/
private theorem routeSel_eq_of_margin {N k : ℕ} {s κ : Fin N → ℝ} {δ : ℝ}
    (hgap : Margin k κ δ) (hclose : ∀ e, |s e - κ e| < δ / 2) :
    Ops.routeSel s k none = Ops.routeSel κ k none := by
  classical
  have hc : (Ops.routeSel s k none).card = (Ops.routeSel κ k none).card := by
    rw [Ops.routeSel_card, Ops.routeSel_card]
  symm
  refine Finset.eq_of_subset_of_card_le ?_ hc.le
  intro e he
  by_contra he'
  have hn : ¬ Ops.routeSel s k none ⊆ Ops.routeSel κ k none := by
    intro h
    exact he' ((Finset.eq_of_subset_of_card_le h hc.ge).symm ▸ he)
  obtain ⟨f, hf⟩ := Finset.sdiff_nonempty.mpr hn
  obtain ⟨hfs, hfκ⟩ := Finset.mem_sdiff.mp hf
  have hle : s e ≤ s f := by
    simpa using Ops.routeSel_key_ge s k none f hfs e he'
  have hsep := hgap e he f hfκ
  have hec := (abs_lt.mp (hclose e)).1
  have hfc := (abs_lt.mp (hclose f)).2
  linarith

/-- Truncating the completed history before step `t` recovers the recursion state at `t`. -/
private theorem prefixH_histRec_eq {T B N : ℕ}
    (F : Hist T B N → Fin T → Fin B → Finset (Fin N)) (t : Fin T) :
    prefixH (histRec F) t = histUpTo F t := by
  have hprefix : ∀ m : ℕ, (t : ℕ) ≤ m →
      prefixH (histUpTo F m) t = histUpTo F t := by
    apply Nat.le_induction
    · funext j b
      by_cases hj : (j : ℕ) < t
      · simp [prefixH, show j < t from hj]
      · have hjt : ¬ j < t := hj
        have hempty : ∀ m : ℕ, m ≤ j → histUpTo F m j b = ∅ := by
          intro m hm
          cases m with
          | zero => rfl
          | succ m =>
            simp [histUpTo, show ¬ (j : ℕ) < m by omega, show (j : ℕ) ≠ m by omega]
        simp [prefixH, hjt, hempty t (Nat.le_of_not_gt hj)]
    · intro m hm ih
      calc
        prefixH (histUpTo F (m + 1)) t = prefixH (histUpTo F m) t := by
          funext j b
          by_cases hj : j < t
          · have hjm : (j : ℕ) < m := lt_of_lt_of_le hj hm
            simp [prefixH, hj, histUpTo, hjm]
          · simp [prefixH, hj]
        _ = histUpTo F t := ih
  exact hprefix T t.isLt.le

/-- Agreement on the prefixes of the reference history suffices for agreement of the runs. -/
private theorem histRec_eq_of_prefix_agreement {T B N : ℕ}
    {F G : Hist T B N → Fin T → Fin B → Finset (Fin N)}
    (h : ∀ t b, F (prefixH (histRec G) t) t b = G (prefixH (histRec G) t) t b) :
    histRec F = histRec G := by
  have heq (m : ℕ) : histUpTo F m = histUpTo G m := by
    induction m with
    | zero => rfl
    | succ m ih =>
      funext t b
      rw [histUpTo, histUpTo, ih]
      by_cases ht : (t : ℕ) = m
      · have htb := h t b
        rw [prefixH_histRec_eq, ht] at htb
        simp [htb]
      · simp [ht]
  exact heq T

/-- A finite union of events with vanishing outer measure has vanishing outer measure. -/
private theorem tendsto_measure_finite_union {I : Type*} [Fintype I]
    {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (P : ∀ n, Measure (Ω n))
    (E : ∀ n, I → Set (Ω n))
    (h : ∀ i, Tendsto (fun n => P n (E n i)) atTop (𝓝 0)) :
    Tendsto (fun n => P n (⋃ i, E n i)) atTop (𝓝 0) := by
  have hsum : Tendsto (fun n => ∑ i, P n (E n i)) atTop (𝓝 0) := by
    simpa using tendsto_finsetSum (a := fun _ : I => (0 : ℝ≥0∞)) Finset.univ (fun i _ => h i)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hsum (fun _ => zero_le) ?_
  exact fun n => measure_iUnion_fintype_le (P n) (E n)

theorem route_history_transfer_identity_holds : route_history_transfer_identity := by
  classical
  intro T B N k _ Ω _ P _ s κ L ℓ hs hL hgap
  let H (n : ℕ) (ω : Ω n) := histRec fun A t b => Ops.routeSel (s n A t b ω) k none
  let H' (n : ℕ) (ω : Ω n) := histRec fun A t b => Ops.routeSel (κ n A t b ω) k none
  let M (δ : ℝ) (n : ℕ) : Set (Ω n) :=
    {ω | ∃ t b, ¬ Margin k (κ n (prefixH (H' n ω) t) t b ω) δ}
  let D (δ : ℝ) (n : ℕ) (i : Hist T B N × Fin T × Fin B × Fin N) : Set (Ω n) :=
    {ω | δ / 2 ≤ |s n i.1 i.2.1 i.2.2.1 ω i.2.2.2 - κ n i.1 i.2.1 i.2.2.1 ω i.2.2.2|}
  let E (n : ℕ) : Set (Ω n) := {ω | H n ω ≠ H' n ω}
  have hE : Tendsto (fun n => P n (E n)) atTop (𝓝 0) := by
    apply ENNReal.tendsto_nhds_zero.mpr
    intro r hr
    obtain ⟨ε, _, hε, hεr⟩ := ENNReal.lt_iff_exists_real_btwn.mp hr
    have hεpos : 0 < ε := ENNReal.ofReal_pos.mp hε
    obtain ⟨δ, hδ, hm⟩ := hgap (ε / 2) (by positivity)
    have hD : Tendsto (fun n => P n (⋃ i, D δ n i)) atTop (𝓝 0) :=
      tendsto_measure_finite_union P (D δ) fun i =>
        hs i.1 i.2.1 i.2.2.1 i.2.2.2 (δ / 2) (by positivity)
    have hd := ENNReal.tendsto_nhds_zero.mp hD (ENNReal.ofReal (ε / 2))
      (ENNReal.ofReal_pos.mpr (by positivity))
    have hsub (n : ℕ) : E n ⊆ M δ n ∪ ⋃ i, D δ n i := by
      intro ω hω
      by_contra hbad
      rw [Set.mem_union, not_or] at hbad
      apply hω
      apply histRec_eq_of_prefix_agreement
      intro t b
      apply routeSel_eq_of_margin
      · by_contra hmarg
        exact hbad.1 ⟨t, b, hmarg⟩
      · intro e
        apply lt_of_not_ge
        intro hdev
        exact hbad.2 (Set.mem_iUnion.mpr ⟨(prefixH (H' n ω) t, t, b, e), hdev⟩)
    filter_upwards [hm, hd] with n hmn hdn
    calc
      P n (E n) ≤ P n (M δ n ∪ ⋃ i, D δ n i) := measure_mono (hsub n)
      _ ≤ P n (M δ n) + P n (⋃ i, D δ n i) := measure_union_le _ _
      _ ≤ ENNReal.ofReal (ε / 2) + ENNReal.ofReal (ε / 2) := add_le_add hmn hdn
      _ = ENNReal.ofReal ε := by
        rw [← ENNReal.ofReal_add (by positivity) (by positivity), add_halves]
      _ ≤ r := hεr.le
  refine ⟨hE, ?_⟩
  intro ε hε
  let O (n : ℕ) (A : Hist T B N) : Set (Ω n) := {ω | ε ≤ |L n A ω - ℓ n A ω|}
  have hO : Tendsto (fun n => P n (⋃ A, O n A)) atTop (𝓝 0) :=
    tendsto_measure_finite_union P O fun A => hL A ε hε
  change Tendsto (fun n => P n {ω | ε ≤ |L n (H n ω) ω - ℓ n (H' n ω) ω|}) atTop (𝓝 0)
  have hsum : Tendsto (fun n => P n (E n) + P n (⋃ A, O n A)) atTop (𝓝 0) := by
    simpa using hE.add hO
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hsum (fun _ => zero_le) ?_
  intro n
  refine (measure_mono (t := E n ∪ ⋃ A, O n A) ?_).trans (measure_union_le _ _)
  intro ω hω
  by_cases he : H n ω = H' n ω
  · right
    refine Set.mem_iUnion.mpr ⟨H' n ω, ?_⟩
    change ε ≤ |L n (H n ω) ω - ℓ n (H' n ω) ω| at hω
    simpa only [O, Set.mem_ofPred_eq, he] using hω
  · exact Or.inl he

end TensorEngine
