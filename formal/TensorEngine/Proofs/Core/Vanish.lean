import TensorEngine.Core.Vanish
import TensorEngine.Proofs.Core.Gauss

/-! Soundness of the zero-set checker (`Core/Vanish.lean`) against the program's real semantics `denote`, as the
lower bounds a small-ball order reads: `vanish_none` (|g| ≥ c on [−8, 8]) and `vanish_simple` (g 0 = 0 and
|g z| ≥ c|z| there). A cell's value enclosure excluding 0 bounds |g| below by its distance from 0 (`ival_mem`); a
derivative enclosure excluding 0 on a cell holding 0 bounds |g z| by m|z| (mean value theorem, from `jet_mem`). -/

open Set

noncomputable section

namespace TensorEngine.Core.Interval

/-- An enclosure excluding 0 is bounded away from it. -/
lemma Ival.gap_of_invOk {I : Ival} (h : I.invOk = true) : ∃ c > 0, ∀ t, I.Mem t → c ≤ |t| := by
  have hp := Ival.two_pow_pos P
  rcases Bool.or_eq_true_iff.mp h with h | h
  · simp only [Bool.not_eq_true', ← Bool.not_eq_true, Ival.nonneg_iff, not_le, Left.neg_neg_iff] at h
    exact ⟨(I.lo : ℝ) / 2 ^ P, div_pos (by exact_mod_cast h) hp, fun t ht => ht.1.trans (le_abs_self t)⟩
  · have h0 : ¬ 0 ≤ I.hi := fun h0 => by simp [(Ival.nonneg_iff _).mpr h0] at h
    have hh : (I.hi : ℝ) / 2 ^ P < 0 := div_neg_of_neg_of_pos (by exact_mod_cast not_le.mp h0) hp
    refine ⟨-((I.hi : ℝ) / 2 ^ P), neg_pos.mpr hh, fun t ht => ?_⟩
    rw [abs_of_neg (lt_of_le_of_lt ht.2 hh)]
    linarith [ht.2]

/-- What a cell certifies at z with constant c: c ≤ |g z| (`false`), or c|z| ≤ |g z| once g 0 = 0 (`true`). -/
def PointFact (g : ℝ → ℝ) (c z : ℝ) : Bool → Prop
  | false => c ≤ |g z|
  | true => g 0 = 0 → c * |z| ≤ |g z|

lemma PointFact.mono {g : ℝ → ℝ} {c c' z : ℝ} {t : Bool} (hc : c' ≤ c) (h : PointFact g c z t) :
    PointFact g c' z t := by
  cases t
  · exact hc.trans h
  · exact fun h0 => (mul_le_mul_of_nonneg_right hc (abs_nonneg z)).trans (h h0)

/-- g′ at least m in size on [l, r] ∋ 0 and g 0 = 0: |g z| ≥ m|z| there (mean value theorem). -/
lemma lower_of_slope {g g' : ℝ → ℝ} {l r m : ℝ} (hd : ∀ y ∈ Icc l r, HasDerivAt g (g' y) y ∧ m ≤ |g' y|)
    (h0 : (0 : ℝ) ∈ Icc l r) (hg : g 0 = 0) {z : ℝ} (hz : z ∈ Icc l r) : m * |z| ≤ |g z| := by
  have mvt : ∀ u v, u < v → u ∈ Icc l r → v ∈ Icc l r → m * (v - u) ≤ |g v - g u| := fun u v huv hu hv => by
    have sub : Icc u v ⊆ Icc l r := Icc_subset_Icc hu.1 hv.2
    obtain ⟨c, hc, he⟩ := exists_hasDerivAt_eq_slope g g' huv
      (fun y hy => (hd y (sub hy)).1.continuousAt.continuousWithinAt)
      (fun y hy => (hd y (sub (Ioo_subset_Icc_self hy))).1)
    have hvu : 0 < v - u := sub_pos.mpr huv
    rw [eq_div_iff hvu.ne'] at he
    rw [← he, abs_mul, abs_of_pos hvu]
    exact mul_le_mul_of_nonneg_right (hd c (sub (Ioo_subset_Icc_self hc))).2 hvu.le
  rcases lt_trichotomy z 0 with hlt | rfl | hgt
  · simpa [hg, abs_of_neg hlt, abs_sub_comm] using mvt z 0 hlt hz h0
  · simp
  · simpa [hg, abs_of_pos hgt] using mvt 0 z hgt h0 hz

lemma inBox_nil : InBox [] fun _ => 0 := fun _ => Ival.mem_zero

/-- The one enclosure of a one-slot run, of slot k over X. -/
lemma ival_one {X A : Ival} {p : List Instr} {k : ℕ} (h : (ivalOps [] X).outs p [k] = some [A]) :
    ∀ x, X.Mem x → A.Mem (denote p k (fun _ => 0) x) := by
  obtain ⟨F, hF, hm⟩ := ival_mem inBox_nil h
  obtain rfl : A = F k := by simpa using hF
  exact hm k (by simp)

lemma slopeCell_sound {G : ℕ} (hG : G ≤ P) {p : List Instr} {k : ℕ} {a b : ℤ} {s : Bool}
    (h : zeroCell.slopeCell G p k a b = some s) :
    ∃ c > 0, ∀ z ∈ Icc ((a : ℝ) / 2 ^ G) (b / 2 ^ G), PointFact (denote p k fun _ => 0) c z s := by
  unfold zeroCell.slopeCell at h
  split_ifs at h with hab
  split at h
  · rename_i J hJ
    cases hd : J.d1.invOk <;> simp only [hd, Bool.cond_true, Bool.cond_false, reduceCtorEq, Option.some_inj] at h
    subst h
    obtain ⟨H, hH, hm⟩ := jet_mem inBox_nil hJ
    obtain rfl : J = H k := by simpa using hH
    obtain ⟨m, hm0, hgap⟩ := Ival.gap_of_invOk hd
    have hp := Ival.two_pow_pos G
    have h0 : (0 : ℝ) ∈ Icc ((a : ℝ) / 2 ^ G) (b / 2 ^ G) :=
      ⟨(div_neg_of_neg_of_pos (by exact_mod_cast hab.1) hp).le, (div_pos (by exact_mod_cast hab.2) hp).le⟩
    have hd' : ∀ y ∈ Icc ((a : ℝ) / 2 ^ G) (b / 2 ^ G),
        HasDerivAt (denote p k fun _ => 0) (deriv1 p k (fun _ => 0) y) y ∧ m ≤ |deriv1 p k (fun _ => 0) y| :=
      fun y hy => by
        obtain ⟨-, hd1, -, hder, -⟩ := hm k (by simp) y (mem_grid hG hy)
        exact ⟨hder, hgap _ hd1⟩
    exact ⟨m, hm0, fun z hz hg => lower_of_slope hd' h0 hg hz⟩
  · exact absurd h (by simp)

lemma zeroCell_sound {G : ℕ} (hG : G ≤ P) {p : List Instr} {k : ℕ} {a b : ℤ} {s : Bool}
    (h : zeroCell G p k a b = some s) :
    ∃ c > 0, ∀ z ∈ Icc ((a : ℝ) / 2 ^ G) (b / 2 ^ G), PointFact (denote p k fun _ => 0) c z s := by
  unfold zeroCell at h
  split at h
  · rename_i A hA
    cases hv : A.invOk <;> simp only [hv, Bool.cond_true, Bool.cond_false, Option.some_inj] at h
    · exact slopeCell_sound hG h
    · subst h
      obtain ⟨c, hc, hgap⟩ := Ival.gap_of_invOk hv
      exact ⟨c, hc, fun z hz => hgap _ (ival_one hA z (mem_grid hG hz))⟩
  · exact slopeCell_sound hG h

/-- The cells over a, b, pts cover [a, last]·2^−G with one constant; a slope fact only where the answer is `true`. -/
lemma zeroCells_cover {G : ℕ} (hG : G ≤ P) {p : List Instr} {k : ℕ} :
    ∀ (pts : List ℤ) (a b : ℤ) (s : Bool), zeroCells G p k a (b :: pts) = some s →
      ∃ c > 0, ∀ z, (a : ℝ) / 2 ^ G ≤ z → z ≤ (pts.getLastD b : ℝ) / 2 ^ G →
        ∃ t : Bool, PointFact (denote p k fun _ => 0) c z t ∧ (t → s) := by
  intro pts
  induction pts with
  | nil =>
    intro a b s h
    obtain ⟨t, ht, h⟩ := Option.bind_eq_some_iff.mp h
    simp only [zeroCells, Option.map_some, Option.some_inj, Bool.or_false] at h
    obtain ⟨c, hc, hf⟩ := zeroCell_sound hG ht
    exact ⟨c, hc, fun z hl hr => ⟨t, hf z ⟨hl, hr⟩, fun ht => h ▸ ht⟩⟩
  | cons d pts ih =>
    intro a b s h
    obtain ⟨t, ht, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨s', hs', rfl⟩ := Option.map_eq_some_iff.mp h
    obtain ⟨c₁, hc₁, hf₁⟩ := zeroCell_sound hG ht
    obtain ⟨c₂, hc₂, hf₂⟩ := ih b d s' hs'
    refine ⟨min c₁ c₂, lt_min hc₁ hc₂, fun z hl hr => ?_⟩
    rw [List.getLastD_cons] at hr
    by_cases hb : z ≤ (b : ℝ) / 2 ^ G
    · exact ⟨t, (hf₁ z ⟨hl, hb⟩).mono (min_le_left _ _), fun ht => by simp [ht]⟩
    · obtain ⟨t', hf, hts⟩ := hf₂ z (not_le.mp hb).le hr
      exact ⟨t', hf.mono (min_le_right _ _), fun ht' => by simp [hts ht']⟩

/-- An `ok` verdict other than `undecided` bounds the slot on [−8, 8] with one constant, under `none` by value facts
only; under `simple` the slot vanishes at 0. -/
lemma vanish_ok {p : List Instr} {k G : ℕ} {pts : List ℤ} {v : Vanish} (h : vanish p k G pts = .ok v) :
    ∃ s : Bool, (v ≠ .undecided → ∃ c > 0, ∀ z ∈ Icc (-8 : ℝ) 8, ∃ t : Bool,
      PointFact (denote p k fun _ => 0) c z t ∧ (t → s)) ∧
      (v = .none → s = false) ∧ (v = .simple → denote p k (fun _ => 0) 0 = 0) := by
  unfold vanish at h
  split_ifs at h with hG
  split at h
  · rename_i a b rest
    split_ifs at h with hr
    have hp := Ival.two_pow_pos G
    have cover := zeroCells_cover (not_lt.mp hG) (p := p) (k := k) rest a b
    have lo : (a : ℝ) / 2 ^ G ≤ -8 := by
      rw [div_le_iff₀ hp]
      have := hr.1
      rw [Ival.pow2_eq] at this
      exact_mod_cast this
    have hi : (8 : ℝ) ≤ (rest.getLastD b : ℝ) / 2 ^ G := by
      rw [le_div_iff₀ hp]
      have := hr.2
      rw [Ival.pow2_eq] at this
      exact_mod_cast (by linarith : 8 * (2 : ℤ) ^ G ≤ rest.getLastD b)
    have covers : ∀ s, zeroCells G p k a (b :: rest) = some s → ∃ c > 0, ∀ z ∈ Icc (-8 : ℝ) 8, ∃ t : Bool,
        PointFact (denote p k fun _ => 0) c z t ∧ (t → s) := fun s hs => by
      obtain ⟨c, hc, hf⟩ := cover s hs
      exact ⟨c, hc, fun z hz => hf z (lo.trans hz.1) (hz.2.trans hi)⟩
    cases hz : zeroCells G p k a (b :: rest) with
    | none =>
      simp only [hz, Except.ok.injEq] at h
      subst h
      exact ⟨false, fun hv => (hv rfl).elim, nofun, nofun⟩
    | some s =>
      cases s
      · simp only [hz, Except.ok.injEq] at h
        subst h
        exact ⟨false, fun _ => covers false hz, fun _ => rfl, nofun⟩
      · simp only [hz] at h
        refine ⟨true, fun _ => covers true hz, fun hv => ?_, fun hv => ?_⟩ <;> subst hv <;> split at h
        · rename_i Z _
          cases hc : (Z.lo == 0 && Z.hi == 0) <;> simp [hc] at h
        · simp at h
        · rename_i Z hZ
          cases hc : (Z.lo == 0 && Z.hi == 0) <;> simp [hc] at h
          obtain ⟨hlo, hhi⟩ := Bool.and_eq_true_iff.mp hc
          obtain ⟨h1, h2⟩ := ival_one hZ 0 Ival.mem_zero
          simp only [beq_iff_eq.mp hlo, beq_iff_eq.mp hhi, Int.cast_zero, zero_div] at h1 h2
          exact le_antisymm h2 h1
        · simp at h
  · exact absurd h (by simp)

/-- **`none` is sound**: slot k (no parameters) is bounded away from 0 on [−8, 8]. -/
theorem vanish_none {p : List Instr} {k G : ℕ} {pts : List ℤ} (h : vanish p k G pts = .ok .none) :
    ∃ c > 0, ∀ z ∈ Icc (-8 : ℝ) 8, c ≤ |denote p k (fun _ => 0) z| := by
  obtain ⟨s, cover, hs, -⟩ := vanish_ok h
  obtain ⟨c, hc, hf⟩ := cover (by simp)
  refine ⟨c, hc, fun z hz => ?_⟩
  obtain ⟨t, hft, hts⟩ := hf z hz
  cases t
  · exact hft
  · exact absurd (hts rfl) (by simp [hs rfl])

/-- **`simple` is sound**: slot k (no parameters) vanishes at 0 and |g z| ≥ c|z| on [−8, 8]. -/
theorem vanish_simple {p : List Instr} {k G : ℕ} {pts : List ℤ} (h : vanish p k G pts = .ok .simple) :
    denote p k (fun _ => 0) 0 = 0 ∧ ∃ c > 0, ∀ z ∈ Icc (-8 : ℝ) 8, c * |z| ≤ |denote p k (fun _ => 0) z| := by
  obtain ⟨_, cover, -, hg0⟩ := vanish_ok h
  have hg := hg0 rfl
  obtain ⟨c, hc, hf⟩ := cover (by simp)
  refine ⟨hg, c / 8, by positivity, fun z hz => ?_⟩
  obtain ⟨t, hft, -⟩ := hf z hz
  have hz8 : |z| ≤ 8 := abs_le.mpr hz
  cases t
  · calc c / 8 * |z| ≤ c / 8 * 8 := mul_le_mul_of_nonneg_left hz8 (by positivity)
      _ = c := by ring
      _ ≤ _ := hft
  · exact (mul_le_mul_of_nonneg_right (by linarith) (abs_nonneg z)).trans (hft hg)

end TensorEngine.Core.Interval
