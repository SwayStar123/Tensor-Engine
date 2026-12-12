import Mathlib.Analysis.Normed.Module.FiniteDimension
import Mathlib.Topology.Order.Lattice
import Mathlib.Topology.UniformSpace.UniformApproximation
import TensorEngine.Proofs.RankFree.Program

open Finset Filter Set
open scoped Classical Topology

noncomputable section

namespace TensorEngine.Programs.RankFree

/-- The finite family of cones and a zero sentinel. -/
private def coneIndex {d : ℕ} (C : Finset (Row d)) : Finset (Option (Row d)) :=
  insert none (C.image some)

private lemma coneIndex_nonempty {d : ℕ} (C : Finset (Row d)) : (coneIndex C).Nonempty :=
  ⟨none, mem_insert_self _ _⟩

private def cone {d : ℕ} (r : ℝ) (x : Row d) : Option (Row d) → ℝ
  | none => 0
  | some v => max (r - ‖x - v‖) 0

/-- Maximal positive tent with radius r over the given finite set of centers. -/
def positiveTent {d : ℕ} (r : ℝ) (C : Finset (Row d)) (x : Row d) : ℝ :=
  (coneIndex C).sup' (coneIndex_nonempty C) (cone r x)

lemma positiveTent_nonneg {d : ℕ} (r : ℝ) (C : Finset (Row d)) (x : Row d) :
    0 ≤ positiveTent r C x :=
  le_sup' (cone r x) (show none ∈ coneIndex C from mem_insert_self _ _)

lemma positiveTent_le {d : ℕ} {r : ℝ} (hr : 0 ≤ r) (C : Finset (Row d)) (x : Row d) :
    positiveTent r C x ≤ r := by
  apply sup'_le
  rintro (_ | v) _
  · exact hr
  · exact max_le (sub_le_self _ (norm_nonneg _)) hr

lemma positiveTent_lower {d : ℕ} (r : ℝ) {C : Finset (Row d)} (x : Row d)
    {v : Row d} (hv : v ∈ C) : r - ‖x - v‖ ≤ positiveTent r C x :=
  (le_max_left _ _).trans (le_sup' (cone r x) (show some v ∈ coneIndex C from
    mem_insert_of_mem (mem_image_of_mem some hv)))

lemma positiveTent_zero {d : ℕ} {r : ℝ} {C : Finset (Row d)} (x : Row d)
    (hx : ∀ v ∈ C, r ≤ ‖x - v‖) : positiveTent r C x = 0 := by
  apply le_antisymm _ (positiveTent_nonneg _ _ _)
  apply sup'_le
  rintro (_ | v) hv
  · exact le_rfl
  · have hmem : v ∈ C := by simpa [coneIndex] using hv
    exact max_le (sub_nonpos.mpr (hx v hmem)) le_rfl

lemma positiveTent_continuous {d : ℕ} (r : ℝ) (C : Finset (Row d)) :
    Continuous (positiveTent r C) := by
  apply Continuous.finset_sup'_apply
  rintro (_ | v) _
  · exact continuous_const
  · exact (continuous_const.sub (continuous_id.sub continuous_const).norm).max continuous_const

lemma positiveTent_lip {d : ℕ} (r : ℝ) (C : Finset (Row d)) (x y : Row d) :
    |positiveTent r C x - positiveTent r C y| ≤ ‖x - y‖ := by
  have h (x y : Row d) : positiveTent r C x ≤ positiveTent r C y + ‖x-y‖ := by
    apply sup'_le
    rintro (_ | v) hv
    · exact add_nonneg (positiveTent_nonneg _ _ _) (norm_nonneg _)
    · have hcone := abs_max_sub_max_le_abs (r - ‖x-v‖) (r - ‖y-v‖) (0 : ℝ)
      rw [show r - ‖x-v‖ - (r - ‖y-v‖) = ‖y-v‖ - ‖x-v‖ by ring,
        abs_sub_comm ‖y-v‖] at hcone
      have hn := abs_norm_sub_norm_le (x-v) (y-v)
      rw [show x-v-(y-v) = x-y by abel] at hn
      have h' := (le_abs_self _).trans (hcone.trans hn)
      have he : max (r - ‖y-v‖) 0 ≤ positiveTent r C y := le_sup' (cone r y) hv
      change max (r - ‖x-v‖) 0 ≤ _
      linarith only [h', he]
  have hy := h y x
  rw [norm_sub_rev] at hy
  exact abs_le.mpr ⟨by linarith only [hy], by linarith only [h x y]⟩

/-- A compact row cube can be covered by finitely many radius-epsilon balls. -/
lemma row_finite_net {d : ℕ} (B : ℝ) {ε : ℝ} (hε : 0 < ε) :
    ∃ C : Finset (Row d), ∀ x : Row d, ‖x‖ ≤ B → ∃ v ∈ C, ‖x-v‖ < ε := by
  have hK : IsCompact (Metric.closedBall (0 : Row d) B) := isCompact_closedBall _ _
  obtain ⟨S, hS, hcover⟩ := Metric.totallyBounded_iff.mp hK.totallyBounded ε hε
  refine ⟨hS.toFinset, fun x hx => ?_⟩
  have hb : x ∈ Metric.closedBall (0 : Row d) B := by simpa [Metric.mem_closedBall, dist_eq_norm] using hx
  obtain ⟨v, hv, hxv⟩ := mem_iUnion₂.mp (hcover hb)
  exact ⟨v, hS.mem_toFinset.mpr hv, by simpa [Metric.mem_ball, dist_eq_norm] using hxv⟩


/-- Uniformly vanishing tails of nonnegative continuous functions have a continuous supremum. -/
lemma continuous_iSup_nonneg_of_finite_large {ι Ω : Type*} [Nonempty ι] [TopologicalSpace Ω]
    (f : ι → Ω → ℝ) (hf : ∀ i, Continuous (f i)) (h₀ : ∀ i x, 0 ≤ f i x)
    (htail : ∀ ε > 0, ∃ S : Finset ι, ∀ i ∉ S, ∀ x, f i x ≤ ε) :
    Continuous fun x => ⨆ i, f i x := by
  classical
  let J (S : Finset ι) : Finset (Option ι) := insert none (S.image some)
  have hJ (S : Finset ι) : (J S).Nonempty := ⟨none, mem_insert_self _ _⟩
  let F (x : Ω) : Option ι → ℝ := fun a => a.elim 0 (fun i => f i x)
  let G (S : Finset ι) (x : Ω) : ℝ := (J S).sup' (hJ S) (F x)
  have hG (S : Finset ι) (x : Ω) : 0 ≤ G S x := by
    change F x none ≤ _
    exact le_sup' _ (mem_insert_self _ _)
  have hGi (S : Finset ι) (x : Ω) {i : ι} (hi : i ∈ S) : f i x ≤ G S x := by
    change F x (some i) ≤ _
    exact le_sup' _ (mem_insert_of_mem (mem_image_of_mem _ hi))
  have hb (x : Ω) : BddAbove (Set.range fun i => f i x) := by
    obtain ⟨S, hS⟩ := htail 1 zero_lt_one
    refine ⟨max 1 (G S x), ?_⟩
    rintro _ ⟨i, rfl⟩
    by_cases hi : i ∈ S
    · exact (hGi S x hi).trans (le_max_right _ _)
    · exact (hS i hi x).trans (le_max_left _ _)
  have hGL (S : Finset ι) (x : Ω) : G S x ≤ ⨆ i, f i x := by
    apply sup'_le
    rintro (_ | i) _
    · exact (h₀ (Classical.choice inferInstance) x).trans (le_ciSup (hb x) _)
    · exact le_ciSup (hb x) i
  have hconv : TendstoUniformly G (fun x => ⨆ i, f i x) atTop := by
    rw [Metric.tendstoUniformly_iff]
    intro ε hε
    obtain ⟨S, hS⟩ := htail (ε/2) (half_pos hε)
    filter_upwards [eventually_ge_atTop S] with T hT x
    have hu : (⨆ i, f i x) ≤ G T x + ε/2 := by
      apply ciSup_le
      intro i
      by_cases hi : i ∈ T
      · linarith only [hGi T x hi, hε]
      · have hns : i ∉ S := fun h => hi (hT h)
        linarith only [hS i hns x, hG T x]
    have hl := hGL T x
    rw [Real.dist_eq, abs_of_nonneg (sub_nonneg.mpr hl)]
    linarith only [hu, hε]
  apply hconv.continuous
  apply Filter.Eventually.frequently
  refine Filter.Eventually.of_forall fun S => Continuous.finset_sup'_apply (hJ S) ?_
  rintro (_ | i) _
  · exact continuous_const
  · exact hf i

/-- A scalar knob selects a uniformly vanishing template family on disjoint
continuous bump supports. -/
def switchedTents {ι : Type*} {d : ℕ} (bump : ι → ℝ → ℝ) (f : ι → Row d → ℝ)
    (u : Row d) (s : ℝ) : ℝ :=
  ⨆ i, bump i s * f i u

lemma switchedTents_at {ι : Type*} {d : ℕ} (bump : ι → ℝ → ℝ) (f : ι → Row d → ℝ)
    (i : ι) (s : ℝ) (hi : bump i s = 1) (hother : ∀ j ≠ i, bump j s = 0)
    (hf : ∀ u, 0 ≤ f i u) (u : Row d) :
    switchedTents bump f u s = f i u := by
  have : Nonempty ι := ⟨i⟩
  have hb (j : ι) : bump j s * f j u ≤ f i u := by
    by_cases hj : j = i
    · subst j; simp [hi]
    · simpa [hother j hj] using hf u
  have hB : BddAbove (Set.range fun j => bump j s * f j u) := ⟨f i u, Set.forall_mem_range.2 hb⟩
  unfold switchedTents
  refine le_antisymm (ciSup_le hb) ?_
  simpa only [hi, one_mul] using (le_ciSup hB i)


/-- A finite net includes a tent that aligns with every isolated positive seed
and vanishes at all nonpositive seeds. -/
lemma net_tent_alignment {d n : ℕ} {r : ℝ} (hr : 0 < r)
    (N : Finset (Row d)) (u : Fin n → Row d) (a : Row n) (I : Finset (Fin n))
    (hN : ∀ i, ∃ v ∈ N, ‖u i - v‖ < r/2)
    (hpos : ∀ i ∈ I, 1 ≤ a i)
    (hsep : ∀ i, a i ≤ 0 → ∀ j ∈ I, 2*r ≤ ‖u i - u j‖) :
    ∃ S ⊆ N, (r/2) * (I.card : ℝ) / n ≤ avg (fun i => a i * positiveTent r S (u i)) := by
  classical
  choose v hv hc using hN
  let S := I.image v
  have hsub : S ⊆ N := by
    intro x hx
    obtain ⟨i, _, rfl⟩ := mem_image.mp hx
    exact hv i
  refine ⟨S, hsub, ?_⟩
  have hzero (i : Fin n) (hi : a i ≤ 0) : positiveTent r S (u i) = 0 := by
    apply positiveTent_zero
    intro x hx
    obtain ⟨j, hj, rfl⟩ := mem_image.mp hx
    have h := dist_triangle (u i) (v j) (u j)
    simp only [dist_eq_norm] at h
    rw [norm_sub_rev (v j)] at h
    linarith only [h, hsep i hi j hj, hc j, hr]
  have hpoint (i : Fin n) :
      (if i ∈ I then r/2 else 0) ≤ a i * positiveTent r S (u i) := by
    by_cases hi : i ∈ I
    · rw [if_pos hi]
      have hl := positiveTent_lower r (u i) (mem_image_of_mem v hi)
      have hn := positiveTent_nonneg r S (u i)
      have h := mul_le_mul_of_nonneg_right (hpos i hi) hn
      linarith only [hl, hc i, h]
    · rw [if_neg hi]
      by_cases hp : 0 ≤ a i
      · exact mul_nonneg hp (positiveTent_nonneg _ _ _)
      · rw [hzero i (le_of_not_ge hp), mul_zero]
  unfold avg
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg n)
  have h := sum_le_sum (s := univ) (fun i _ => hpoint i)
  simpa [sum_ite, nsmul_eq_mul, mul_comm] using h


/-- A compactly supported triangular bump with height one. -/
private def scalarBump (c w x : ℝ) : ℝ := max 0 (1 - |x-c| / w)

private lemma scalarBump_bounds (c : ℝ) {w : ℝ} (hw : 0 < w) (x : ℝ) :
    0 ≤ scalarBump c w x ∧ scalarBump c w x ≤ 1 :=
  ⟨le_max_left _ _, max_le zero_le_one (sub_le_self _ (div_nonneg (abs_nonneg _) hw.le))⟩

private lemma scalarBump_zero {c w x : ℝ} (hw : 0 < w) (h : w ≤ |x-c|) :
    scalarBump c w x = 0 :=
  max_eq_left (sub_nonpos.mpr ((le_div_iff₀ hw).2 (by simpa using h)))

/-- A countable union of finite-width menus fits in disjoint scalar windows.
Within a window the exact template is returned at its knot. -/
lemma decreasing_tent_windows {d : ℕ} (k : ℕ → ℕ) (U : ℕ → ℝ)
    (hU : StrictAnti U) (hU₀ : ∀ n, 0 < U n) (hUL : Tendsto U atTop (𝓝 0))
    (f : ∀ n, Fin (k n) → Row d → ℝ) (hfC : ∀ n j, Continuous (f n j))
    (hfB : ∀ n j u, 0 ≤ f n j u ∧ f n j u ≤ U (n+1))
    (hfL : ∀ n j u v, |f n j u - f n j v| ≤ ‖u-v‖) :
    ∃ t : Row d → ℝ → ℝ, ∃ knots : ∀ n, Fin (k n) → ℝ,
      Continuous (fun p : Row d × ℝ => t p.1 p.2) ∧
      (∀ u v x, |t u x - t v x| ≤ ‖u-v‖) ∧
      (∀ u x, 0 ≤ t u x ∧ t u x ≤ |x|) ∧
      ∀ n j, U (n+1) < knots n j ∧ knots n j < U n ∧
        ∀ u, t u (knots n j) = f n j u := by
  classical
  let ι := Σ n : ℕ, Fin (k n)
  by_cases he : IsEmpty ι
  · refine ⟨fun _ _ => 0, fun _ _ => 0, continuous_const, ?_, ?_, ?_⟩
    · intro u v x; simp [norm_nonneg]
    · intro u x; exact ⟨le_rfl, abs_nonneg _⟩
    · intro n j; exact (he.false ⟨n,j⟩).elim
  letI : Nonempty ι := not_isEmpty_iff.mp he
  let Δ (n : ℕ) := U n - U (n+1)
  have hΔ (n : ℕ) : 0 < Δ n := sub_pos.mpr (hU (Nat.lt_succ_self n))
  let R (i : ι) := Δ i.1 / (4 * (k i.1 : ℝ))
  let K (i : ι) := U (i.1+1) + ((i.2 : ℝ) * 4 + 2) * R i
  have hk (i : ι) : 0 < (k i.1 : ℝ) := by exact_mod_cast i.2.pos
  have hR (i : ι) : 0 < R i := div_pos (hΔ _) (mul_pos (by norm_num) (hk i))
  have hRmul (i : ι) : (4 * (k i.1 : ℝ)) * R i = Δ i.1 := by
    dsimp [R]
    field_simp [(hk i).ne']
  have hlo (i : ι) : U (i.1+1) < K i - R i := by
    change U (i.1+1) < U (i.1+1) + ((i.2 : ℝ) * 4 + 2) * R i - R i
    have hp := mul_nonneg (Nat.cast_nonneg i.2.val : (0 : ℝ) ≤ i.2.val) (hR i).le
    nlinarith only [hp, hR i]
  have hhi (i : ι) : K i + R i < U i.1 := by
    have hi : (i.2 : ℝ) + 1 ≤ (k i.1 : ℝ) := by exact_mod_cast Nat.succ_le_of_lt i.2.isLt
    have hm := mul_le_mul_of_nonneg_right hi (hR i).le
    change U (i.1+1) + ((i.2 : ℝ) * 4 + 2) * R i + R i < U i.1
    have hR' := hRmul i
    dsimp [Δ] at hR'
    nlinarith only [hm, hR', hR i]
  let b (i : ι) (x : ℝ) := scalarBump (K i) (R i) x
  have hB (i : ι) (x : ℝ) : 0 ≤ b i x ∧ b i x ≤ 1 := scalarBump_bounds _ (hR i) _
  let g (i : ι) (p : Row d × ℝ) := b i p.2 * f i.1 i.2 p.1
  let t (u : Row d) (x : ℝ) := switchedTents b (fun i => f i.1 i.2) u x
  have hG₀ (i : ι) (p : Row d × ℝ) : 0 ≤ g i p := mul_nonneg (hB i _).1 (hfB _ _ _).1
  have hGB (i : ι) (p : Row d × ℝ) : g i p ≤ U (i.1+1) := by
    change b i p.2 * f i.1 i.2 p.1 ≤ _
    exact (mul_le_of_le_one_left (hfB _ _ _).1 (hB i _).2).trans (hfB _ _ _).2
  have hbdd (p : Row d × ℝ) : BddAbove (Set.range fun i : ι => g i p) := by
    refine ⟨U 0, Set.forall_mem_range.2 fun i => (hGB i p).trans (hU.antitone (Nat.zero_le _))⟩
  refine ⟨t, fun n j => K ⟨n,j⟩, ?_, ?_, ?_, ?_⟩
  · have hc : ∀ i : ι, Continuous (g i) := by
      intro i
      have hb : Continuous (b i) := by
        unfold b scalarBump
        exact continuous_const.max
          (continuous_const.sub (((continuous_id.sub continuous_const).abs).div_const _))
      exact (hb.comp continuous_snd).mul ((hfC i.1 i.2).comp continuous_fst)
    apply continuous_iSup_nonneg_of_finite_large g hc hG₀
    intro ε hε
    obtain ⟨N, hN⟩ := eventually_atTop.1 (hUL.eventually (Iic_mem_nhds hε))
    let S : Finset ι := (range N).sigma fun n => (univ : Finset (Fin (k n)))
    refine ⟨S, fun i hi p => (hGB i p).trans (hN _ ?_)⟩
    have h' : N ≤ i.1 := by
      by_contra! hn
      exact hi (Finset.mem_sigma.2 ⟨mem_range.mpr hn, mem_univ _⟩)
    omega
  · intro u v x
    have h (u v : Row d) : t u x ≤ t v x + ‖u-v‖ := by
      change (⨆ i : ι, g i (u,x)) ≤ _
      apply ciSup_le
      intro i
      have hF := (le_abs_self _).trans (hfL i.1 i.2 u v)
      have hmul := mul_le_mul_of_nonneg_left hF (hB i x).1
      have hcap := mul_le_of_le_one_left (norm_nonneg (u-v)) (hB i x).2
      have hi := le_ciSup (hbdd (v,x)) i
      change b i x * f i.1 i.2 u ≤ t v x + _
      change b i x * f i.1 i.2 v ≤ t v x at hi
      linarith only [hmul, hcap, hi]
    have h' := h v u
    rw [norm_sub_rev] at h'
    exact abs_le.mpr ⟨by linarith only [h'], by linarith only [h u v]⟩
  · intro u x
    change 0 ≤ (⨆ i : ι, g i (u,x)) ∧ _ ≤ |x|
    refine ⟨(hG₀ (Classical.choice ‹Nonempty ι›) (u,x)).trans (le_ciSup (hbdd (u,x)) _),
      ciSup_le fun i => ?_⟩
    by_cases hx : U (i.1+1) ≤ x
    · exact (hGB i (u,x)).trans (hx.trans (le_abs_self _))
    · have he : b i x = 0 := by
        apply scalarBump_zero (hR i)
        have h := hlo i
        have hx' := lt_of_not_ge hx
        exact (show R i ≤ -(x - K i) by linarith only [h, hx']).trans (neg_le_abs _)
      change b i x * _ ≤ _
      rw [he, zero_mul]
      exact abs_nonneg _
  · intro n j
    let i : ι := ⟨n,j⟩
    refine ⟨by linarith only [hlo i, hR i], by linarith only [hhi i, hR i], ?_⟩
    intro u
    change t u (K i) = f n j u
    apply switchedTents_at _ _ i
    · simp [b, scalarBump]
    · intro j' hj
      apply scalarBump_zero (hR j')
      change R j' ≤ |K i - K j'|
      rcases lt_trichotomy j'.1 i.1 with h | h | h
      · have hU' := hU.antitone (Nat.succ_le_of_lt h)
        exact (show R j' ≤ -(K i-K j') by linarith only [hlo j', hhi i, hR i, hU']).trans (neg_le_abs _)
      · obtain ⟨m, l⟩ := j'
        change m = n at h
        subst m
        have hcast : (l : ℝ) + 1 ≤ (j : ℝ) ∨ (j : ℝ) + 1 ≤ (l : ℝ) := by
          have hne : l.val ≠ j.val := fun he => hj (by have : l = j := Fin.eq_of_val_eq he; subst l; rfl)
          rcases lt_or_gt_of_ne hne with h | h
          · left; exact_mod_cast Nat.succ_le_of_lt h
          · right; exact_mod_cast Nat.succ_le_of_lt h
        have he : R (⟨n,l⟩ : ι) = R i := rfl
        change R (⟨n,l⟩ : ι) ≤ |(U (n+1) + ((j : ℝ)*4+2)*R i) -
          (U (n+1) + ((l : ℝ)*4+2)*R (⟨n,l⟩ : ι))|
        rw [he]
        rcases hcast with hl | hr
        · have hm := mul_le_mul_of_nonneg_right hl (hR i).le
          exact (show R i ≤ _ by nlinarith only [hm, hR i]).trans (le_abs_self _)
        · have hm := mul_le_mul_of_nonneg_right hr (hR i).le
          exact (show R i ≤ -_ by nlinarith only [hm, hR i]).trans (neg_le_abs _)
      · have hU' := hU.antitone (Nat.succ_le_of_lt h)
        exact (show R j' ≤ K i-K j' by linarith only [hlo i, hhi j', hR i, hU']).trans (le_abs_self _)
    · exact fun u => (hfB n j u).1

end TensorEngine.Programs.RankFree
