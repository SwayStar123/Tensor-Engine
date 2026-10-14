/- The limit pivots of all uses of W in the ideal batch Adam program for a batch with a NONSINGULAR input Gram matrix
   K = (⟨x_a, x_b⟩)_(a,b<B) (so d ≥ B), act differentiable with act' never 0, ℓ'_b never 0, act' not constant, η ≠ 0,
   0 ≤ β₁ < 1.

   Transposed uses: `pivot_bI_step` (Pivots.lean). Forward use of slot (t, b) (`pivot_fI_step_gram`): suppose its pivot
   were 0. Then (`GenX.limit_span_of_pivot_zero`) its limit input x1_(t,b) is, at every row, a fixed linear combination of
   the limit inputs of the earlier forward uses. Move the Gaussian coordinates of the transposed uses of the previous step
   (`GenX.MuonBatch.exists_coords`, their slopes being the transposed pivots of that step, already known) so that the
   newest gradient entry of the first-layer column j shifts by τ act'(h1_(t−1,a0)) x_(a0,j)/B (one parameter τ, one sample
   a0 at a time; at step 0 move the column coordinates of U_0 directly). The earlier stages' inputs do not move; the
   inputs of the forward uses of the step are act(H_b'(τ)). Differentiating the relation at τ = 0 (`span_deriv`) gives
   Σ_j λ_j x_(a0,j) (Σ_b' y_b' x_(b',j)) = 0 for every a0, with λ_j the (positive) derivative of Adam's update in its
   newest entry (`adS_newest_deriv`), y_b = act'(H_b) ≠ 0 and y_b' = −β_b' act'(H_b') for b' < b. Summing against y gives
   Σ_j λ_j (Σ_b' y_b' x_(b',j))² = 0, so Σ_b' y_b' x_b' = 0 and y = 0 (`dual_zero`, K nonsingular): contradiction. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AdamBatch.Diag
import TensorEngine.Proofs.AdamBatch.GramDefs
import TensorEngine.Proofs.AdamBatch.SpanDeriv
import TensorEngine.Proofs.MuonBatch.PivotGen
import TensorEngine.Proofs.Programs.Degenerate.Rank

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

lemma gram_finish (hK : (Matrix.of fun a b : Fin c.B => ∑ j, c.xs a j * c.xs b j).det ≠ 0) (lam : Fin d → ℝ)
    (hlam : ∀ j, 0 < lam j) {b : ℕ} (hb : b < c.B) (p : ℝ) (hp : p ≠ 0) (q : ℕ → ℝ)
    (hE : ∀ a0 < c.B, p * (∑ j, c.xs b j * lam j * c.xs a0 j)
      - ∑ i ∈ range b, q i * (∑ j, c.xs i j * lam j * c.xs a0 j) = 0) : False := by
  set y : ℕ → ℝ := fun i => if i = b then p else if i < b then -(q i) else 0 with hy
  have hE' : ∀ a0 < c.B, ∑ i ∈ range c.B, y i * (∑ j, c.xs i j * lam j * c.xs a0 j) = 0 := fun a0 ha0 => by
    rw [hy, sum_ycoef c.B b hb p q (fun i => ∑ j, c.xs i j * lam j * c.xs a0 j)]
    exact hE a0 ha0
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
  have hw0 : ∀ j, w j = 0 := by
    intro j
    have := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => mul_nonneg (hlam j).le (mul_self_nonneg (w j)))).1 hsum j
      (mem_univ j)
    have h2 : w j * w j = 0 := by
      rcases mul_eq_zero.1 this with h | h
      · exact absurd h (hlam j).ne'
      · exact h
    exact mul_self_eq_zero.1 h2
  have := dual_zero hK y (fun k => hw0 k) b hb
  rw [hy] at this
  simp only [if_true] at this
  exact hp this

/-! ### Rows of the limit below a coordinate -/

lemma pRow_congr_lt {u j : ℕ} (hj : j ≤ u) (ξ ξ' : Fin u → ℝ) (h : ∀ i : Fin u, (i : ℕ) < j → ξ' i = ξ i) :
    ∀ i < j, pRow c T Fs Gs u ξ' i = pRow c T Fs Gs u ξ i := by
  intro i hi
  have hiu : i < u := lt_of_lt_of_le hi hj
  simp only [eg, dif_pos hiu]
  exact GenX.MuonBatch.zG_congr_lt (aMat c.B d T) (aTr d) (fun _ => 1) (pTh c T Fs Gs u) ξ ξ' j h ⟨i, hiu⟩ hi

/-! ### The forward uses -/

section Gram

variable (hc : Reg c) (hF : OuterPL Fs) (hG : OuterPL Gs)
  (hK : (Matrix.of fun a b : Fin c.B => ∑ j, c.xs a j * c.xs b j).det ≠ 0)
  (hact : ∀ x, HasDerivAt c.act (c.dact x) x) (hη : c.η ≠ 0) (hdact : ∀ x, c.dact x ≠ 0)
  (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1)
include hc hF hG hK hact hη hdact hβ0 hβ1

/-- **One slot of the forward pivots** (nonsingular Gram): if the pivots of the transposed uses of the previous step are
    nonzero, so is that of the forward use. -/
theorem pivot_fI_step_gram {t b : ℕ} (htT : t ≤ T) (hbB : b < c.B)
    (hslope : ∀ t0, t = t0 + 1 → ∀ a < c.B, pPiv c T Fs Gs (bI c.B d t0 a)) :
    pPiv c T Fs Gs (fI c.B d t b) := by
  have hφ := jointPL_idealPhi hc hF hG
  have hFK : fI c.B d t b < K c.B d T := fI_lt_K htT hbB
  refine fun h0 => ?_
  obtain ⟨β, hβ⟩ := GenX.limit_span_of_pivot_zero (aMat c.B d T) (aTr d) (fun _ => 1) (idealPsi c Fs Gs) hφ hFK h0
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
        GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) (pTh c T Fs Gs (fI c.B d t b)) (fI c.B d t b) (fI c.B d t' b')
            (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (fI c.B d t b)
              (pTh c T Fs Gs (fI c.B d t b)) (ξτ τ))
          = GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) (pTh c T Fs Gs (fI c.B d t b)) (fI c.B d t b)
            (fI c.B d t' b') (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (fI c.B d t b)
              (pTh c T Fs Gs (fI c.B d t b)) (ξτ 0))) →
      (∀ b'' < b, ∀ τ,
        GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) (pTh c T Fs Gs (fI c.B d t b)) (fI c.B d t b) (fI c.B d t b'')
            (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (fI c.B d t b)
              (pTh c T Fs Gs (fI c.B d t b)) (ξτ τ)) = c.act (Hf b'' τ)) →
      (∀ τ, GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) (pTh c T Fs Gs (fI c.B d t b)) (fI c.B d t b) (fI c.B d t b)
            (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (fI c.B d t b)
              (pTh c T Fs Gs (fI c.B d t b)) (ξτ τ)) = c.act (Hf b τ)) →
      (∀ b'' ≤ b, HasDerivAt (Hf b'') (hd b'') 0) →
      c.dact (Hf b 0) * hd b - ∑ b'' ∈ range b, β (fI c.B d t b'') * (c.dact (Hf b'' 0) * hd b'') = 0 := by
    intro ξτ Hf hd hconstE hI hIu hH
    refine span_deriv (u := fI c.B d t b)
      (fun τ s => GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) (pTh c T Fs Gs (fI c.B d t b)) (fI c.B d t b) s
        (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (fI c.B d t b)
          (pTh c T Fs Gs (fI c.B d t b)) (ξτ τ)))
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
    have hσ : ∀ k : Fin d, (k : ℕ) < d + 1 := fun k => by have := k.isLt; omega
    have hku : ∀ k : Fin d, (k : ℕ) < fI c.B d 0 b := fun k => by have := k.isLt; unfold fI; omega
    have hdir : ∀ k0 : Fin d, c.dact 0 * c.xs b k0
        - ∑ b'' ∈ range b, β (fI c.B d 0 b'') * (c.dact 0 * c.xs b'' k0) = 0 := by
      intro k0
      set ξτ : ℝ → Fin (fI c.B d 0 b) → ℝ := fun τ => Function.update (fun _ => 0) ⟨k0, hku k0⟩ τ with hξτ
      have hrow : ∀ τ (j : Fin d), pRow c T Fs Gs (fI c.B d 0 b) (ξτ τ) j = if j = k0 then τ else 0 := by
        intro τ j
        rw [piv_row_first c T Fs Gs (hσ j) (hku j)]
        by_cases h : j = k0
        · subst h; simp [hξτ]
        · rw [if_neg h, hξτ]
          simp only
          rw [Function.update_of_ne]
          intro h'
          exact h (Fin.ext (by simpa using congrArg Fin.val h'))
      have hH : ∀ b'' ≤ b, ∀ τ,
          GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) (pTh c T Fs Gs (fI c.B d 0 b)) (fI c.B d 0 b) (fI c.B d 0 b'')
              (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) (fI c.B d 0 b)
                (pTh c T Fs Gs (fI c.B d 0 b)) (ξτ τ)) = c.act (c.xs b'' k0 * τ) := by
        intro b'' hb'' τ
        have hle : fI c.B d 0 b'' ≤ fI c.B d 0 b := by unfold fI; omega
        rw [inp_fwd c.Bpos (lt_of_le_of_lt hb'' hbB) hle (ξτ τ)]
        unfold x1 h1 h1of
        congr 1
        simp only [hh_zero, hrow]
        simp [mul_ite, mul_comm]
      have hder : ∀ b'' : ℕ, HasDerivAt (fun τ : ℝ => c.xs b'' k0 * τ) (c.xs b'' k0) 0 := fun b'' => by
        simpa using (hasDerivAt_id (0 : ℝ)).const_mul (c.xs b'' k0)
      have := hkey ξτ (fun b'' τ => c.xs b'' k0 * τ) (fun b'' => c.xs b'' k0)
        (fun τ t' b' h => absurd h (Nat.not_lt_zero _)) (fun b'' hb'' τ => hH b'' hb''.le τ)
        (fun τ => hH b le_rfl τ) (fun b'' _ => hder b'')
      simpa using this
    have hw : ∀ k0 : Fin d, ∑ i ∈ range c.B,
        (if i = b then c.dact 0 else if i < b then -(β (fI c.B d 0 i) * c.dact 0) else 0) * c.xs i k0 = 0 := by
      intro k0
      rw [sum_ycoef c.B b hbB (c.dact 0) (fun i => β (fI c.B d 0 i) * c.dact 0) (fun i => c.xs i k0)]
      have e : ∑ i ∈ range b, (β (fI c.B d 0 i) * c.dact 0) * c.xs i k0
          = ∑ i ∈ range b, β (fI c.B d 0 i) * (c.dact 0 * c.xs i k0) :=
        Finset.sum_congr rfl fun i _ => by ring
      beta_reduce
      rw [e]
      exact hdir k0
    have := dual_zero hK _ hw b hbB
    simp only [if_true] at this
    exact hdact 0 this
  · -- t = t0 + 1: move the G-vars of the transposed uses of step t0
    obtain ⟨t0, rfl⟩ : ∃ t0, t = t0 + 1 := ⟨t - 1, by omega⟩
    have hmul : (t0 + 1) * c.B = t0 * c.B + c.B := by ring
    have hJu : ∀ a, a < c.B → bI c.B d t0 a < fI c.B d (t0 + 1) b := fun a ha => by
      unfold bI fI; omega
    have hJm : StrictMono (fun a => bI c.B d t0 a) := fun a a' h => by show bI c.B d t0 a < bI c.B d t0 a'; unfold bI; omega
    have hsl : ∀ a < c.B, GenX.pg (pTh c T Fs Gs (fI c.B d (t0 + 1) b)) 0 (bI c.B d t0 a) (bI c.B d t0 a) ≠ 0 :=
      fun a ha => piv_slope_ne hφ (hJu a ha) (hslope t0 rfl a ha)
    set u := fI c.B d (t0 + 1) b with hu
    set ξ0 : Fin u → ℝ := fun _ => 0 with hξ0
    set mo := pMom c T Fs Gs u with hmo
    set r0 := pRow c T Fs Gs u ξ0 with hr0
    set hh0 : Fin d → ℝ := fun j => hh c r0 (idealZ c Fs Gs r0 mo) t0 j with hhh0
    set D : ℕ → ℝ := fun a => c.dact (h1of c (hh c r0 (idealZ c Fs Gs r0 mo) t0) a) with hD
    set oldF : Fin d → ℕ → ℝ := fun j r =>
      (∑ a ∈ range c.B, d1 c r0 (idealZ c Fs Gs r0 mo) r a * c.dact (h1of c (hh c r0 (idealZ c Fs Gs r0 mo) r) a) * c.xs a j) / c.B with hold
    choose lam hlam hder using fun j : Fin d =>
      adS_newest_deriv hc hβ0 hβ1 (fun r : Fin (t0 + 1) => oldF j r)
    set sF : ℕ → Fin d → ℝ := fun a0 j => D a0 * c.xs a0 j / c.B with hsF
    set Hf : ℕ → ℕ → ℝ → ℝ := fun a0 b'' τ => ∑ j, c.xs b'' j * (hh0 j - c.η * adS c
      (fun r : Fin (t0 + 1) => if (r : ℕ) = t0 then τ * sF a0 j else oldF j r)) with hHf
    set H0 : ℕ → ℝ := fun b'' => ∑ j, c.xs b'' j * (hh0 j - c.η * adS c
      (fun r : Fin (t0 + 1) => if (r : ℕ) = t0 then 0 else oldF j r)) with hH0
    have hHf0 : ∀ a0 b'', Hf a0 b'' 0 = H0 b'' := fun a0 b'' => by simp [hHf, hH0]
    have hE : ∀ a0 < c.B, c.dact (H0 b) * (∑ j, c.xs b j * lam j * c.xs a0 j)
        - ∑ i ∈ range b, (β (fI c.B d (t0 + 1) i) * c.dact (H0 i)) * (∑ j, c.xs i j * lam j * c.xs a0 j) = 0 := by
      intro a0 ha0
      obtain ⟨ξτ, hξ1, hξ2⟩ : ∃ ξτ : ℝ → Fin u → ℝ, (∀ τ (i : Fin u), (i : ℕ) < bI c.B d t0 0 → ξτ τ i = ξ0 i) ∧
          ∀ τ, ∀ a < c.B, pRow c T Fs Gs u (ξτ τ) (bI c.B d t0 a)
            = c.η * idealZ c Fs Gs r0 mo (eB c.B t0 a) + (if a = a0 then τ else 0) := by
        have := fun τ : ℝ => GenX.MuonBatch.exists_coords (aMat c.B d T) (aTr d) (fun _ => 1)
          (φ := idealPhi c Fs Gs) (pTh c T Fs Gs u) (fun a => bI c.B d t0 a) hJm c.B (fun a ha => hJu a ha) hsl ξ0
          (fun a => c.η * idealZ c Fs Gs r0 mo (eB c.B t0 a) + (if a = a0 then τ else 0))
        choose ξτ h1 h2 using this
        refine ⟨ξτ, fun τ i hi => h1 τ i (fun k hk hik => ?_), fun τ a ha => h2 τ a ha⟩
        have : bI c.B d t0 0 ≤ bI c.B d t0 k := by unfold bI; omega
        have hik' : (i : ℕ) = bI c.B d t0 k := hik
        omega
      have hb0u : bI c.B d t0 0 ≤ u := (hJu 0 c.Bpos).le
      have hagree : ∀ τ, ∀ i < bI c.B d t0 0, pRow c T Fs Gs u (ξτ τ) i = r0 i := fun τ =>
        pRow_congr_lt hb0u ξ0 (ξτ τ) (hξ1 τ)
      have hshift : ∀ τ (j : Fin d), hh c (pRow c T Fs Gs u (ξτ τ)) (idealZ c Fs Gs (pRow c T Fs Gs u (ξτ τ)) mo)
          (t0 + 1) j = hh0 j - c.η * adS c (fun r : Fin (t0 + 1) => if (r : ℕ) = t0 then τ * sF a0 j else oldF j r) := by
        intro τ j
        rw [hh_shift_gen r0 (pRow c T Fs Gs u (ξτ τ)) mo t0 (fun i hi => (hagree τ i hi).symm) j]
        congr 3
        funext r
        by_cases hr : (r : ℕ) = t0
        · simp only [if_pos hr, hsF]
          have hsum : ∀ a ∈ range c.B, (pRow c T Fs Gs u (ξτ τ) (bI c.B d t0 a) - c.η * idealZ c Fs Gs r0 mo (eB c.B t0 a))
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
          GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) (pTh c T Fs Gs u) u (fI c.B d (t0 + 1) b'')
              (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) u (pTh c T Fs Gs u) (ξτ τ))
            = c.act (Hf a0 b'' τ) := by
        intro b'' hb'' τ
        rw [inp_fwd c.Bpos (lt_of_le_of_lt hb'' hbB) (hle b'' hb'') (ξτ τ)]
        unfold x1 h1 h1of
        congr 1
        exact Finset.sum_congr rfl fun j _ => by rw [hshift τ j]
      have hconstE : ∀ τ t' b', t' < t0 + 1 → b' < c.B →
          GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) (pTh c T Fs Gs u) u (fI c.B d t' b')
              (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) u (pTh c T Fs Gs u) (ξτ τ))
            = GenX.inpM (fun _ => 1) (idealPhi c Fs Gs) (pTh c T Fs Gs u) u (fI c.B d t' b')
              (GenX.zG (aMat c.B d T) (aTr d) (fun _ => 1) (idealPhi c Fs Gs) u (pTh c T Fs Gs u) (ξτ 0)) := by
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
    exact gram_finish hK lam hlam hbB (c.dact (H0 b)) (hdact _) (fun i => β (fI c.B d (t0 + 1) i) * c.dact (H0 i)) hE

end Gram

end TensorEngine.Programs.AdamBatch
