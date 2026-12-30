/- The relation forced by a zero forward pivot of the ideal batch Adam program (any inputs; no Gram condition).

   Suppose the pivot of the forward use of slot (t, b) were 0. Then (`GenX.limit_span_of_pivot_zero`) its limit input
   x1_(t,b) is, at every row, a fixed linear combination (β) of the limit inputs of the earlier forward uses. Fix any
   Z ∈ ℝ^d as the row coordinates of the columns of U_0 and move, one sample a0 at a time and with one real parameter τ,
   the Gaussian coordinates of the transposed uses of the previous step (`GenX.MuonBatch.exists_coords`, their slopes
   being the transposed pivots of that step, already known) so that the newest gradient entry of the first-layer column j
   shifts by τ act'(h1_(t−1,a0)) x_(a0,j)/B (at step 0 move the column coordinates of U_0 directly). The earlier stages'
   inputs do not move; the inputs of the forward uses of the step are act(H_b'(τ)). Differentiating the relation at
   τ = 0 (`span_deriv`) gives Σ_j λ_j x_(a0,j) (Σ_b' y_b' x_(b',j)) = 0 for every a0, with λ_j > 0 the derivative of Adam's
   update in its newest entry (`adS_newest_deriv`), y_b = act'(H_b) and y_b' = −β_b' act'(H_b') for b' < b. Summing
   against y gives Σ_j λ_j (Σ_b' y_b' x_b')_j² = 0 (`lam_finish`), so act'(⟨w, x_b⟩) x_b = Σ_(b'<b) β_b' act'(⟨w, x_b'⟩) x_b'
   at the first-layer row w of the base row, and |w − Z| is bounded uniformly in Z because Adam's update is bounded
   (`hh_dev`). This is `fwd_rel`; `RidgeSep` (`Ridge.lean`) rules the relation out. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AdamBatch.Diag
import TensorEngine.Proofs.AdamBatch.GramDefs
import TensorEngine.Proofs.AdamBatch.SpanDeriv
import TensorEngine.Proofs.MuonBatch.PivotGen

open MeasureTheory Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX

variable {d : ℕ} {c : Cfg d} {T : ℕ} {Fs Gs : OuterFns c.B}

/-! ### Closing the argument -/

lemma sum_ycoef (B b : ℕ) (hb : b < B) (p : ℝ) (q G : ℕ → ℝ) :
    ∑ i ∈ range B, (if i = b then p else if i < b then -(q i) else 0) * G i
      = p * G b - ∑ i ∈ range b, q i * G i := by
  have hsub : range (b + 1) ⊆ range B := range_subset_range.2 (by omega)
  rw [← Finset.sum_subset hsub (fun i hi hni => by
      have h1 := mem_range.1 hi
      have h2 : ¬ i < b + 1 := fun h => hni (mem_range.2 h)
      rw [if_neg (by omega), if_neg (by omega), zero_mul]), Finset.sum_range_succ, if_pos rfl]
  have : ∀ i ∈ range b, (if i = b then p else if i < b then -(q i) else 0) * G i = -(q i * G i) := by
    intro i hi
    have := mem_range.1 hi
    rw [if_neg (by omega), if_pos this]
    ring
  rw [Finset.sum_congr rfl this, Finset.sum_neg_distrib]
  ring

/-- Σ_j λ_j x_(a0,j) (Σ_i y_i x_(i,j)) = 0 for every a0 < B with λ > 0 forces Σ_i y_i x_i = 0. -/
lemma lam_finish (lam : Fin d → ℝ) (hlam : ∀ j, 0 < lam j) (y : ℕ → ℝ)
    (hE' : ∀ a0 < c.B, ∑ i ∈ range c.B, y i * (∑ j, c.xs i j * lam j * c.xs a0 j) = 0) :
    ∀ j, ∑ i ∈ range c.B, y i * c.xs i j = 0 := by
  set w : Fin d → ℝ := fun j => ∑ i ∈ range c.B, y i * c.xs i j with hw
  have hA : ∀ a0, ∑ i ∈ range c.B, y i * (∑ j, c.xs i j * lam j * c.xs a0 j)
      = ∑ j, w j * (lam j * c.xs a0 j) := by
    intro a0
    simp only [hw, Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by ring
  have hB : ∑ a0 ∈ range c.B, y a0 * (∑ j, w j * (lam j * c.xs a0 j)) = ∑ j, lam j * (w j * w j) := by
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    have : ∑ a0 ∈ range c.B, y a0 * (w j * (lam j * c.xs a0 j)) = lam j * w j * ∑ a0 ∈ range c.B, y a0 * c.xs a0 j := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun a0 _ => by ring
    rw [this]
    simp only [hw]
    ring
  have hsum : ∑ j, lam j * (w j * w j) = 0 := by
    rw [← hB]
    refine Finset.sum_eq_zero fun a0 ha0 => ?_
    rw [← hA a0, hE' a0 (mem_range.1 ha0), mul_zero]
  intro j
  have := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => mul_nonneg (hlam j).le (mul_self_nonneg (w j)))).1 hsum j
    (mem_univ j)
  rcases mul_eq_zero.1 this with h | h
  · exact absurd h (hlam j).ne'
  · exact mul_self_eq_zero.1 h

/-- The first-layer row moves a bounded distance from its initial value in t Adam steps, uniformly in the row. -/
lemma hh_dev (hc : Reg c) (t : ℕ) : ∃ R, ∀ (u z : ℕ → ℝ) (j : Fin d), |hh c u z t j - u j| ≤ R := by
  induction t with
  | zero => exact ⟨0, fun u z j => by rw [hh_zero, sub_self, abs_zero]⟩
  | succ t ih =>
    obtain ⟨R, hR⟩ := ih
    obtain ⟨C, -, hC⟩ := AdamMlp.adS_bound (c := c.ad) hc.β₂pos hc.β₂lt hc.εpos (t + 1)
    refine ⟨R + |c.η| * C, fun u z j => ?_⟩
    have e : hh c u z (t + 1) j - u j = (hh c u z t j - u j) - c.η * adS c (fun r : Fin (t + 1) =>
        (∑ b ∈ range c.B, d1 c u z r b * c.dact (h1of c (hh c u z r) b) * c.xs b j) / c.B) := by
      rw [hh_succ]
      ring
    rw [e]
    refine (abs_sub _ _).trans (add_le_add (hR u z j) ?_)
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_left (hC _) (abs_nonneg _)

/-! ### Rows of the limit below a coordinate -/

lemma pRow_congr_lt {u j : ℕ} (hj : j ≤ u) (ξ ξ' : Fin u → ℝ) (h : ∀ i : Fin u, (i : ℕ) < j → ξ' i = ξ i) :
    ∀ i < j, (limP c T Fs Gs).pRow u ξ' i = (limP c T Fs Gs).pRow u ξ i := by
  intro i hi
  have hiu : i < u := lt_of_lt_of_le hi hj
  simp only [eg, dif_pos hiu]
  exact GenX.MuonBatch.zG_congr_lt (aMat c.B d T) (aTr d) (fun _ => 1) ((limP c T Fs Gs).star u) ξ ξ' j h ⟨i, hiu⟩ hi

/-! ### The forward uses -/

section Rel

variable (hc : Reg c) (hF : OuterPL Fs) (hG : OuterPL Gs)
  (hact : ∀ x, HasDerivAt c.act (c.dact x) x) (hη : c.η ≠ 0) (hdact : ∀ x, c.dact x ≠ 0)
  (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1)
include hc hF hG hact hη hdact hβ0 hβ1

/-- **A zero forward pivot forces a ridge relation** (any inputs): if the pivots of the transposed uses of the previous
    step are nonzero and that of the forward use of slot (t, b) is 0, there are β and R such that every Z ∈ ℝ^d has a
    first-layer row w with |w_j − Z_j| ≤ R and act'(⟨w, x_b⟩) x_b = Σ_(i<b) β_i act'(⟨w, x_i⟩) x_i. -/
theorem fwd_rel {t b : ℕ} (htT : t ≤ T) (hbB : b < c.B)
    (hslope : ∀ t0, t = t0 + 1 → ∀ a < c.B, (limP c T Fs Gs).piv (bI c.B d t0 a))
    (h0 : ¬ (limP c T Fs Gs).piv (fI c.B d t b)) :
    ∃ (β : ℕ → ℝ) (R : ℝ), ∀ Z : Fin d → ℝ, ∃ w : Fin d → ℝ, (∀ j, |w j - Z j| ≤ R) ∧
      ∀ j, c.dact (h1of c w b) * c.xs b j = ∑ i ∈ range b, β i * c.dact (h1of c w i) * c.xs i j := by
  have hφ := jointPL_idealPhi hc hF hG
  have hFK : fI c.B d t b < K c.B d T := fI_lt_K htT hbB
  obtain ⟨β, hβ⟩ :=
    GenX.limit_span_of_pivot_zero (aMat c.B d T) (aTr d) (fun _ => 1) (idealPsi c Fs Gs) hφ hFK (not_not.1 h0)
  refine ⟨fun i => β (fI c.B d t i), ?_⟩
  -- the base rows: Z on the columns of U_0, 0 elsewhere
  set ξZ : (Z : Fin d → ℝ) → (u : ℕ) → Fin u → ℝ := fun Z u i => if h : (i : ℕ) < d then Z ⟨i, h⟩ else 0 with hξZ
  have hcls : ∀ s < fI c.B d t b, cls (aMat c.B d T) (aTr d) s = cls (aMat c.B d T) (aTr d) (fI c.B d t b) →
      ∃ t' b', t' ≤ T ∧ b' < c.B ∧ s = fI c.B d t' b' ∧ t' * c.B + b' < t * c.B + b := by
    intro s hs hcl
    obtain ⟨hm, htr⟩ := (cls_eq_iff (aMat c.B d T) (aTr d)).1 hcl
    rw [aMat_fI] at hm
    rw [aTr_fI] at htr
    obtain ⟨t', b', ht', hb', hst⟩ := fw_decomp (hs.trans hFK) hm htr
    refine ⟨t', b', ht', hb', hst, ?_⟩
    unfold fI at hs hst
    omega
  -- the abstract derivative identity along a family of rows
  have hkey : ∀ (ξτ : ℝ → Fin (fI c.B d t b) → ℝ) (Hf : ℕ → ℝ → ℝ) (hd : ℕ → ℝ),
      (∀ τ, ∀ t' b', t' < t → b' < c.B →
        GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) ((limP c T Fs Gs).star (fI c.B d t b)) (fI c.B d t b) (fI c.B d t' b')
            (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (fI c.B d t b)
              ((limP c T Fs Gs).star (fI c.B d t b)) (ξτ τ))
          = GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) ((limP c T Fs Gs).star (fI c.B d t b)) (fI c.B d t b)
            (fI c.B d t' b') (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (fI c.B d t b)
              ((limP c T Fs Gs).star (fI c.B d t b)) (ξτ 0))) →
      (∀ b'' < b, ∀ τ,
        GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) ((limP c T Fs Gs).star (fI c.B d t b)) (fI c.B d t b) (fI c.B d t b'')
            (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (fI c.B d t b)
              ((limP c T Fs Gs).star (fI c.B d t b)) (ξτ τ)) = c.act (Hf b'' τ)) →
      (∀ τ, GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) ((limP c T Fs Gs).star (fI c.B d t b)) (fI c.B d t b) (fI c.B d t b)
            (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (fI c.B d t b)
              ((limP c T Fs Gs).star (fI c.B d t b)) (ξτ τ)) = c.act (Hf b τ)) →
      (∀ b'' ≤ b, HasDerivAt (Hf b'') (hd b'') 0) →
      c.dact (Hf b 0) * hd b - ∑ b'' ∈ range b, β (fI c.B d t b'') * (c.dact (Hf b'' 0) * hd b'') = 0 := by
    intro ξτ Hf hd hconstE hI hIu hH
    refine span_deriv (u := fI c.B d t b)
      (fun τ s => GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) ((limP c T Fs Gs).star (fI c.B d t b)) (fI c.B d t b) s
        (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (fI c.B d t b)
          ((limP c T Fs Gs).star (fI c.B d t b)) (ξτ τ)))
      (fun s => cls (aMat c.B d T) (aTr d) s = cls (aMat c.B d T) (aTr d) (fI c.B d t b)) β
      (fun b'' => fI c.B d t b'') b c.act c.dact hact (fun τ => hβ (ξτ τ)) ?_ ?_ ?_ ?_ Hf hI hIu hd hH
    · intro b'' hb''
      unfold fI
      omega
    · intro b'' _
      exact (cls_eq_iff (aMat c.B d T) (aTr d)).2 ⟨by rw [aMat_fI, aMat_fI], by rw [aTr_fI, aTr_fI]⟩
    · intro b1 b2 hb1 hb2 h
      unfold fI at h
      omega
    · intro s hs hne τ
      obtain ⟨t', b', ht', hb', hst, hlt⟩ := hcls s s.isLt hs
      have ht'lt : t' < t := by
        by_contra hge
        have hteq : t' = t := le_antisymm (slot_le_of_lt hbB hlt) (not_lt.1 hge)
        subst hteq
        exact hne b' (by omega) (by rw [hst])
      show GenX.inpM _ _ _ _ s _ = GenX.inpM _ _ _ _ s _
      have hs' : (s : ℕ) = fI c.B d t' b' := hst
      rw [hs']
      exact hconstE τ t' b' ht'lt hb'
  rcases Nat.eq_zero_or_pos t with h0t | hpos
  · -- t = 0: move the first-layer columns of U_0
    subst h0t
    refine ⟨0, fun Z => ⟨Z, fun j => by rw [sub_self, abs_zero], fun k0 => ?_⟩⟩
    have hσ : ∀ k : Fin d, (k : ℕ) < d + 1 := fun k => by have := k.isLt; omega
    have hku : ∀ k : Fin d, (k : ℕ) < fI c.B d 0 b := fun k => by have := k.isLt; unfold fI; omega
    set ξτ : ℝ → Fin (fI c.B d 0 b) → ℝ := fun τ =>
      Function.update (ξZ Z (fI c.B d 0 b)) ⟨k0, hku k0⟩ (Z k0 + τ) with hξτ
    have hrow : ∀ τ (j : Fin d), (limP c T Fs Gs).pRow (fI c.B d 0 b) (ξτ τ) j = Z j + if j = k0 then τ else 0 := by
      intro τ j
      rw [piv_row_first c T Fs Gs (hσ j) (hku j)]
      by_cases h : j = k0
      · subst h; simp [hξτ]
      · rw [if_neg h, hξτ]
        simp only
        rw [Function.update_of_ne (fun h' => h (Fin.ext (by simpa using congrArg Fin.val h')))]
        simp [hξZ]
    have hH : ∀ b'' ≤ b, ∀ τ,
        GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) ((limP c T Fs Gs).star (fI c.B d 0 b)) (fI c.B d 0 b) (fI c.B d 0 b'')
            (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (fI c.B d 0 b)
              ((limP c T Fs Gs).star (fI c.B d 0 b)) (ξτ τ)) = c.act (h1of c Z b'' + c.xs b'' k0 * τ) := by
      intro b'' hb'' τ
      have hle : fI c.B d 0 b'' ≤ fI c.B d 0 b := by unfold fI; omega
      rw [inp_fwd c.Bpos (lt_of_le_of_lt hb'' hbB) hle (ξτ τ)]
      unfold x1 h1 h1of
      congr 1
      simp only [hh_zero, hrow, mul_add, sum_add_distrib, mul_ite, mul_zero, sum_ite_eq', mem_univ, if_true]
    have hder : ∀ b'' : ℕ, HasDerivAt (fun τ : ℝ => h1of c Z b'' + c.xs b'' k0 * τ) (c.xs b'' k0) 0 := fun b'' => by
      simpa using ((hasDerivAt_id (0 : ℝ)).const_mul (c.xs b'' k0)).const_add (h1of c Z b'')
    have := hkey ξτ (fun b'' τ => h1of c Z b'' + c.xs b'' k0 * τ) (fun b'' => c.xs b'' k0)
      (fun τ t' b' h => absurd h (Nat.not_lt_zero _)) (fun b'' hb'' τ => hH b'' hb''.le τ)
      (fun τ => hH b le_rfl τ) (fun b'' _ => hder b'')
    simp only [mul_zero, add_zero] at this
    rw [sub_eq_zero] at this
    rw [this]
    exact sum_congr rfl fun i _ => by ring
  · -- t = t0 + 1: move the G-vars of the transposed uses of step t0
    obtain ⟨t0, rfl⟩ : ∃ t0, t = t0 + 1 := ⟨t - 1, by omega⟩
    have hmul : (t0 + 1) * c.B = t0 * c.B + c.B := by ring
    have hJu : ∀ a, a < c.B → bI c.B d t0 a < fI c.B d (t0 + 1) b := fun a ha => by
      unfold bI fI; omega
    have hJm : StrictMono (fun a => bI c.B d t0 a) := fun a a' h => by show bI c.B d t0 a < bI c.B d t0 a'; unfold bI; omega
    have hsl : ∀ a < c.B, GenX.pg ((limP c T Fs Gs).star (fI c.B d (t0 + 1) b)) 0 (bI c.B d t0 a) (bI c.B d t0 a) ≠ 0 :=
      fun a ha => slope_ne _ _ _ _ hφ (hJu a ha) (hslope t0 rfl a ha)
    obtain ⟨R1, hR1⟩ := hh_dev hc (c := c) t0
    obtain ⟨C, -, hC⟩ := AdamMlp.adS_bound (c := c.ad) hc.β₂pos hc.β₂lt hc.εpos (t0 + 1)
    refine ⟨R1 + |c.η| * C, fun Z => ?_⟩
    set u := fI c.B d (t0 + 1) b with hu
    set ξ0 : Fin u → ℝ := ξZ Z u with hξ0
    set mo := (limP c T Fs Gs).pMom u with hmo
    set r0 := (limP c T Fs Gs).pRow u ξ0 with hr0
    set hh0 : Fin d → ℝ := fun j => hh c r0 (idealZ c Fs Gs r0 mo) t0 j with hhh0
    set D : ℕ → ℝ := fun a => c.dact (h1of c (hh c r0 (idealZ c Fs Gs r0 mo) t0) a) with hD
    set oldF : Fin d → ℕ → ℝ := fun j r =>
      (∑ a ∈ range c.B, d1 c r0 (idealZ c Fs Gs r0 mo) r a * c.dact (h1of c (hh c r0 (idealZ c Fs Gs r0 mo) r) a) * c.xs a j) / c.B with hold
    choose lam hlam hder using fun j : Fin d =>
      adS_newest_deriv hc hβ0 hβ1 (fun r : Fin (t0 + 1) => oldF j r)
    set sF : ℕ → Fin d → ℝ := fun a0 j => D a0 * c.xs a0 j / c.B with hsF
    set Hf : ℕ → ℕ → ℝ → ℝ := fun a0 b'' τ => ∑ j, c.xs b'' j * (hh0 j - c.η * adS c
      (fun r : Fin (t0 + 1) => if (r : ℕ) = t0 then τ * sF a0 j else oldF j r)) with hHf
    set w : Fin d → ℝ := fun j => hh0 j - c.η * adS c
      (fun r : Fin (t0 + 1) => if (r : ℕ) = t0 then 0 else oldF j r) with hw
    set H0 : ℕ → ℝ := fun b'' => h1of c w b'' with hH0
    have hHf0 : ∀ a0 b'', Hf a0 b'' 0 = H0 b'' := fun a0 b'' => by simp [hHf, hH0, hw, h1of]
    have hE : ∀ a0 < c.B, c.dact (H0 b) * (∑ j, c.xs b j * lam j * c.xs a0 j)
        - ∑ i ∈ range b, (β (fI c.B d (t0 + 1) i) * c.dact (H0 i)) * (∑ j, c.xs i j * lam j * c.xs a0 j) = 0 := by
      intro a0 ha0
      obtain ⟨ξτ, hξ1, hξ2⟩ : ∃ ξτ : ℝ → Fin u → ℝ, (∀ τ (i : Fin u), (i : ℕ) < bI c.B d t0 0 → ξτ τ i = ξ0 i) ∧
          ∀ τ, ∀ a < c.B, (limP c T Fs Gs).pRow u (ξτ τ) (bI c.B d t0 a)
            = c.η * idealZ c Fs Gs r0 mo (eB c.B t0 a) + (if a = a0 then τ else 0) := by
        have := fun τ : ℝ => GenX.MuonBatch.exists_coords (aMat c.B d T) (aTr d) (fun _ => 1)
          (φ := idealPhi c Fs Gs) ((limP c T Fs Gs).star u) (fun a => bI c.B d t0 a) hJm c.B (fun a ha => hJu a ha) hsl ξ0
          (fun a => c.η * idealZ c Fs Gs r0 mo (eB c.B t0 a) + (if a = a0 then τ else 0))
        choose ξτ h1 h2 using this
        refine ⟨ξτ, fun τ i hi => h1 τ i (fun k hk hik => ?_), fun τ a ha => h2 τ a ha⟩
        have : bI c.B d t0 0 ≤ bI c.B d t0 k := by unfold bI; omega
        have hik' : (i : ℕ) = bI c.B d t0 k := hik
        omega
      have hb0u : bI c.B d t0 0 ≤ u := (hJu 0 c.Bpos).le
      have hagree : ∀ τ, ∀ i < bI c.B d t0 0, (limP c T Fs Gs).pRow u (ξτ τ) i = r0 i := fun τ =>
        pRow_congr_lt hb0u ξ0 (ξτ τ) (hξ1 τ)
      have hshift : ∀ τ (j : Fin d), hh c ((limP c T Fs Gs).pRow u (ξτ τ)) (idealZ c Fs Gs ((limP c T Fs Gs).pRow u (ξτ τ)) mo)
          (t0 + 1) j = hh0 j - c.η * adS c (fun r : Fin (t0 + 1) => if (r : ℕ) = t0 then τ * sF a0 j else oldF j r) := by
        intro τ j
        rw [hh_shift_gen r0 ((limP c T Fs Gs).pRow u (ξτ τ)) mo t0 (fun i hi => (hagree τ i hi).symm) j]
        congr 3
        funext r
        by_cases hr : (r : ℕ) = t0
        · simp only [if_pos hr, hsF]
          have hsum : ∀ a ∈ range c.B, ((limP c T Fs Gs).pRow u (ξτ τ) (bI c.B d t0 a) - c.η * idealZ c Fs Gs r0 mo (eB c.B t0 a))
              * c.dact (h1of c (hh c r0 (idealZ c Fs Gs r0 mo) r) a) * c.xs a j
              = if a = a0 then τ * (c.dact (h1of c (hh c r0 (idealZ c Fs Gs r0 mo) r) a) * c.xs a j) else 0 := by
            intro a ha
            rw [hξ2 τ a (mem_range.1 ha)]
            by_cases h : a = a0
            · subst h; simp; ring
            · simp [h]
          rw [Finset.sum_congr rfl hsum, Finset.sum_ite_eq' (range c.B) a0, if_pos (mem_range.2 ha0), hr]
          simp only [hD]
          ring
        · simp only [if_neg hr]
          rfl
      have hle : ∀ b'', b'' ≤ b → fI c.B d (t0 + 1) b'' ≤ u := fun b'' hb'' => by rw [hu]; unfold fI; omega
      have hHx : ∀ b'' ≤ b, ∀ τ,
          GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) ((limP c T Fs Gs).star u) u (fI c.B d (t0 + 1) b'')
              (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) u ((limP c T Fs Gs).star u) (ξτ τ))
            = c.act (Hf a0 b'' τ) := by
        intro b'' hb'' τ
        rw [inp_fwd c.Bpos (lt_of_le_of_lt hb'' hbB) (hle b'' hb'') (ξτ τ)]
        unfold x1 h1 h1of
        congr 1
        exact Finset.sum_congr rfl fun j _ => by rw [hshift τ j]
      have hconstE : ∀ τ t' b', t' < t0 + 1 → b' < c.B →
          GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) ((limP c T Fs Gs).star u) u (fI c.B d t' b')
              (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) u ((limP c T Fs Gs).star u) (ξτ τ))
            = GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) ((limP c T Fs Gs).star u) u (fI c.B d t' b')
              (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) u ((limP c T Fs Gs).star u) (ξτ 0)) := by
        intro τ t' b' ht' hb'
        have hle' : fI c.B d t' b' ≤ u := by
          rw [hu]; unfold fI
          have := slot_lt (B := c.B) (r := t') (t := t0 + 1) (b := b') ht' hb'
          omega
        rw [inp_fwd c.Bpos hb' hle' (ξτ τ), inp_fwd c.Bpos hb' hle' (ξτ 0)]
        have hs : sI c.B d t' ≤ bI c.B d t0 0 := by
          unfold sI bI
          have := slot_mono (B := c.B) (s := t') (t := t0) (by omega)
          omega
        refine x1_congr2 _ _ _ _ t' b' (fun i hi => ?_) (fun s b'' hb'' hs' => ?_)
        · exact (hagree τ i (lt_of_lt_of_le hi hs)).trans (hagree 0 i (lt_of_lt_of_le hi hs)).symm
        · refine idealZ_eB_congr _ _ mo _ (by unfold eB; omega) (fun i hi => ?_)
          have hts : tOf c.B (eB c.B s b'' / 3) = s := by
            rw [show eB c.B s b'' / 3 = s * c.B + b'' by unfold eB; omega]
            exact tOf_slot hb''
          rw [hts] at hi
          have h2 : sI c.B d s ≤ sI c.B d t' := sI_mono hs'.le
          exact (hagree τ i (lt_of_lt_of_le hi (h2.trans hs))).trans
            (hagree 0 i (lt_of_lt_of_le hi (h2.trans hs))).symm
      have hderiv : ∀ b'' : ℕ, HasDerivAt (Hf a0 b'')
          (∑ j, c.xs b'' j * (-c.η * (lam j * sF a0 j))) 0 := by
        intro b''
        have hj : ∀ j : Fin d, HasDerivAt (fun τ : ℝ => c.xs b'' j * (hh0 j - c.η * adS c
            (fun r : Fin (t0 + 1) => if (r : ℕ) = t0 then τ * sF a0 j else oldF j r)))
            (c.xs b'' j * (-c.η * (lam j * sF a0 j))) 0 := by
          intro j
          have h2 : HasDerivAt (fun τ : ℝ => τ * sF a0 j) (sF a0 j) 0 := hasDerivAt_mul_const _
          have h3 := (hder j).comp_of_eq 0 h2 (by simp)
          have h4 := ((hasDerivAt_const (0 : ℝ) (hh0 j)).sub (h3.const_mul c.η)).const_mul (c.xs b'' j)
          exact h4.congr_deriv (by ring)
        exact HasDerivAt.fun_sum fun j _ => hj j
      have hmain := hkey ξτ (Hf a0) (fun b'' => ∑ j, c.xs b'' j * (-c.η * (lam j * sF a0 j)))
        hconstE (fun b'' hb'' τ => hHx b'' hb''.le τ) (fun τ => hHx b le_rfl τ) (fun b'' _ => hderiv b'')
      simp only [hHf0] at hmain
      have hκ : ∀ b'', ∑ j, c.xs b'' j * (-c.η * (lam j * sF a0 j))
          = (-c.η * D a0 / c.B) * ∑ j, c.xs b'' j * lam j * c.xs a0 j := by
        intro b''
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by rw [hsF]; ring
      simp only [hκ] at hmain
      have hκne : (-c.η * D a0 / c.B) ≠ 0 :=
        div_ne_zero (mul_ne_zero (neg_ne_zero.2 hη) (hdact _)) (Nat.cast_ne_zero.2 c.Bpos.ne')
      have e : ∑ i ∈ range b, β (fI c.B d (t0 + 1) i) * (c.dact (H0 i) * ((-c.η * D a0 / c.B)
            * ∑ j, c.xs i j * lam j * c.xs a0 j))
          = (-c.η * D a0 / c.B) * ∑ i ∈ range b, (β (fI c.B d (t0 + 1) i) * c.dact (H0 i))
            * (∑ j, c.xs i j * lam j * c.xs a0 j) := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun i _ => by ring
      rw [e] at hmain
      have h1 : (-c.η * D a0 / c.B) * (c.dact (H0 b) * (∑ j, c.xs b j * lam j * c.xs a0 j)
          - ∑ i ∈ range b, (β (fI c.B d (t0 + 1) i) * c.dact (H0 i)) * (∑ j, c.xs i j * lam j * c.xs a0 j)) = 0 := by
        calc _ = c.dact (H0 b) * ((-c.η * D a0 / c.B) * ∑ j, c.xs b j * lam j * c.xs a0 j)
              - (-c.η * D a0 / c.B) * ∑ i ∈ range b, (β (fI c.B d (t0 + 1) i) * c.dact (H0 i))
                * (∑ j, c.xs i j * lam j * c.xs a0 j) := by ring
          _ = 0 := hmain
      rcases mul_eq_zero.1 h1 with h | h
      · exact absurd h hκne
      · exact h
    set y : ℕ → ℝ := fun i =>
      if i = b then c.dact (H0 b) else if i < b then -(β (fI c.B d (t0 + 1) i) * c.dact (H0 i)) else 0 with hy
    have hrel := lam_finish lam hlam y fun a0 ha0 => by
      rw [hy, sum_ycoef c.B b hbB _ _ (fun i => ∑ j, c.xs i j * lam j * c.xs a0 j)]
      exact hE a0 ha0
    refine ⟨w, fun j => ?_, fun j => ?_⟩
    · have hZ : r0 j = Z j := by
        rw [hr0, piv_row_first c T Fs Gs (by have := j.isLt; omega) (by have := j.isLt; rw [hu]; unfold fI; omega)]
        simp [hξ0, hξZ]
      have e : w j - Z j = (hh0 j - r0 j) - c.η * adS c
          (fun r : Fin (t0 + 1) => if (r : ℕ) = t0 then 0 else oldF j r) := by rw [hZ, hw]; ring
      rw [e]
      refine (abs_sub _ _).trans (add_le_add (hR1 _ _ j) ?_)
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (hC _) (abs_nonneg _)
    · have := hrel j
      rw [hy, sum_ycoef c.B b hbB _ _ (fun i => c.xs i j)] at this
      rw [sub_eq_zero] at this
      exact this.trans (sum_congr rfl fun i _ => by ring)

end Rel

end TensorEngine.Programs.AdamBatch
