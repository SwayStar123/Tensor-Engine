import TensorEngine.Core.Vanish
import TensorEngine.Proofs.Core.Gauss

/-! Soundness of the zero-set checker (`Core/Vanish.lean`) against the program's real semantics `denote`:
`vanish_none` and `vanish_simple`. A cell's value enclosure excluding 0 rules out a zero there (`ival_mem`); a
derivative enclosure excluding 0 on a cell holding 0 leaves 0 its only zero there (Rolle, from `jet_mem`). -/

open Set

noncomputable section

namespace TensorEngine.Core.Interval

/-- What a cell [l, r] certifies about g (derivative g'): no zero (`false`), or it holds 0 and g′ ≠ 0 on it
(`true`). -/
def CellFact (g g' : ℝ → ℝ) (l r : ℝ) : Bool → Prop
  | false => ∀ z ∈ Icc l r, g z ≠ 0
  | true => l < 0 ∧ 0 < r ∧ ∀ z ∈ Icc l r, HasDerivAt g (g' z) z ∧ g' z ≠ 0

/-- With g′ ≠ 0 on [l, r] ∋ 0 and g 0 = 0, 0 is g's only zero there. -/
lemma CellFact.eq_zero {g g' : ℝ → ℝ} {l r z : ℝ} (h : CellFact g g' l r true) (hg : g 0 = 0) (hz : z ∈ Icc l r)
    (hgz : g z = 0) : z = 0 := by
  obtain ⟨hl, hr, hd⟩ := h
  have rolle : ∀ u v, u < v → u ∈ Icc l r → v ∈ Icc l r → g u = g v → False := fun u v huv hu hv he => by
    have sub : Icc u v ⊆ Icc l r := Icc_subset_Icc hu.1 hv.2
    obtain ⟨c, hc, h0⟩ := exists_hasDerivAt_eq_zero huv
      (fun y hy => (hd y (sub hy)).1.continuousAt.continuousWithinAt) he
      (fun y hy => (hd y (sub (Ioo_subset_Icc_self hy))).1)
    exact (hd c (sub (Ioo_subset_Icc_self hc))).2 h0
  have h0 : (0 : ℝ) ∈ Icc l r := ⟨hl.le, hr.le⟩
  rcases lt_trichotomy z 0 with hlt | heq | hgt
  · exact (rolle z 0 hlt hz h0 (hgz.trans hg.symm)).elim
  · exact heq
  · exact (rolle 0 z hgt h0 hz (hg.trans hgz.symm)).elim

lemma inBox_nil : InBox [] fun _ => 0 := fun _ => Ival.mem_zero

/-- The one enclosure of a one-slot run, of slot k over X. -/
lemma ival_one {X A : Ival} {p : List Instr} {k : ℕ} (h : (ivalOps [] X).outs p [k] = some [A]) :
    ∀ x, X.Mem x → A.Mem (denote p k (fun _ => 0) x) := by
  obtain ⟨F, hF, hm⟩ := ival_mem inBox_nil h
  obtain rfl : A = F k := by simpa using hF
  exact hm k (by simp)

lemma slopeCell_sound {G : ℕ} (hG : G ≤ P) {p : List Instr} {k : ℕ} {a b : ℤ} {s : Bool}
    (h : zeroCell.slopeCell G p k a b = some s) :
    CellFact (denote p k fun _ => 0) (deriv1 p k fun _ => 0) (a / 2 ^ G) (b / 2 ^ G) s := by
  unfold zeroCell.slopeCell at h
  split_ifs at h with hab
  split at h
  · rename_i J hJ
    cases hd : J.d1.invOk <;> simp only [hd, Bool.cond_true, Bool.cond_false, reduceCtorEq, Option.some_inj] at h
    subst h
    obtain ⟨H, hH, hm⟩ := jet_mem inBox_nil hJ
    obtain rfl : J = H k := by simpa using hH
    have hp := Ival.two_pow_pos G
    refine ⟨div_neg_of_neg_of_pos (by exact_mod_cast hab.1) hp, div_pos (by exact_mod_cast hab.2) hp,
      fun z hz => ?_⟩
    obtain ⟨-, hd1, -, hder, -⟩ := hm k (by simp) z (mem_grid hG hz)
    exact ⟨hder, Ival.ne_zero_of_invOk hd hd1⟩
  · exact absurd h (by simp)

lemma zeroCell_sound {G : ℕ} (hG : G ≤ P) {p : List Instr} {k : ℕ} {a b : ℤ} {s : Bool}
    (h : zeroCell G p k a b = some s) :
    CellFact (denote p k fun _ => 0) (deriv1 p k fun _ => 0) (a / 2 ^ G) (b / 2 ^ G) s := by
  unfold zeroCell at h
  split at h
  · rename_i A hA
    cases hv : A.invOk <;> simp only [hv, Bool.cond_true, Bool.cond_false, Option.some_inj] at h
    · exact slopeCell_sound hG h
    · subst h
      exact fun z hz => Ival.ne_zero_of_invOk hv (ival_one hA z (mem_grid hG hz))
  · exact slopeCell_sound hG h

/-- The cells over a, b, pts cover [a, last]·2^−G, each with its fact; a slope cell only where the answer is `true`. -/
lemma zeroCells_cover {G : ℕ} (hG : G ≤ P) {p : List Instr} {k : ℕ} :
    ∀ (pts : List ℤ) (a b : ℤ) (s : Bool), zeroCells G p k a (b :: pts) = some s →
      ∀ z, (a : ℝ) / 2 ^ G ≤ z → z ≤ (pts.getLastD b : ℝ) / 2 ^ G →
        ∃ l r t, z ∈ Icc l r ∧ CellFact (denote p k fun _ => 0) (deriv1 p k fun _ => 0) l r t ∧ (t → s) := by
  intro pts
  induction pts with
  | nil =>
    intro a b s h z hl hr
    obtain ⟨t, ht, h⟩ := Option.bind_eq_some_iff.mp h
    simp only [zeroCells, Option.map_some, Option.some_inj, Bool.or_false] at h
    exact ⟨_, _, t, ⟨hl, hr⟩, zeroCell_sound hG ht, fun ht => h ▸ ht⟩
  | cons c pts ih =>
    intro a b s h z hl hr
    obtain ⟨t, ht, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨s', hs', rfl⟩ := Option.map_eq_some_iff.mp h
    rw [List.getLastD_cons] at hr
    by_cases hb : z ≤ (b : ℝ) / 2 ^ G
    · exact ⟨_, _, t, ⟨hl, hb⟩, zeroCell_sound hG ht, fun ht => by simp [ht]⟩
    · obtain ⟨l, r, t', hz, hf, hts⟩ := ih b c s' hs' z (not_le.mp hb).le hr
      exact ⟨l, r, t', hz, hf, fun ht' => by simp [hts ht']⟩

/-- An `ok` verdict other than `undecided` covers [−8, 8] by facts; under `none` none is a slope cell; under
`simple` the slot vanishes at 0. -/
lemma vanish_ok {p : List Instr} {k G : ℕ} {pts : List ℤ} {v : Vanish} (h : vanish p k G pts = .ok v) :
    ∃ s : Bool, (v ≠ .undecided → ∀ z ∈ Icc (-8 : ℝ) 8, ∃ l r t, z ∈ Icc l r ∧
      CellFact (denote p k fun _ => 0) (deriv1 p k fun _ => 0) l r t ∧ (t → s)) ∧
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
    have covers := fun s hs z (hz : z ∈ Icc (-8 : ℝ) 8) =>
      cover s hs z (lo.trans hz.1) (hz.2.trans hi)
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

/-- **`none` is sound**: slot k (no parameters) has no zero on [−8, 8]. -/
theorem vanish_none {p : List Instr} {k G : ℕ} {pts : List ℤ} (h : vanish p k G pts = .ok .none) :
    ∀ z ∈ Icc (-8 : ℝ) 8, denote p k (fun _ => 0) z ≠ 0 := by
  obtain ⟨s, cover, hs, -⟩ := vanish_ok h
  intro z hz
  obtain ⟨l, r, t, hzc, hf, hts⟩ := cover (by simp) z hz
  cases t
  · exact hf z hzc
  · exact absurd (hts rfl) (by simp [hs rfl])

/-- **`simple` is sound**: slot k (no parameters) vanishes at 0 with a nonzero derivative there, and nowhere else on
[−8, 8]. -/
theorem vanish_simple {p : List Instr} {k G : ℕ} {pts : List ℤ} (h : vanish p k G pts = .ok .simple) :
    denote p k (fun _ => 0) 0 = 0 ∧ (∃ d, HasDerivAt (denote p k fun _ => 0) d 0 ∧ d ≠ 0) ∧
      ∀ z ∈ Icc (-8 : ℝ) 8, z ≠ 0 → denote p k (fun _ => 0) z ≠ 0 := by
  obtain ⟨s, cover, -, hg0⟩ := vanish_ok h
  have hg := hg0 rfl
  have cover := cover (by simp)
  refine ⟨hg, ?_, fun z hz hz0 hgz => ?_⟩
  · obtain ⟨l, r, t, hzc, hf, -⟩ := cover 0 ⟨by norm_num, by norm_num⟩
    cases t
    · exact (hf 0 hzc hg).elim
    · obtain ⟨hd, hne⟩ := hf.2.2 0 hzc
      exact ⟨_, hd, hne⟩
  · obtain ⟨l, r, t, hzc, hf, -⟩ := cover z hz
    cases t
    · exact hf z hzc hgz
    · exact hz0 (hf.eq_zero hg hzc hgz)

end TensorEngine.Core.Interval
