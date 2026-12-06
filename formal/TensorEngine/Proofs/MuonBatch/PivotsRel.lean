/- The relation forced by a zero forward pivot of the batch Muon program, for any inputs (no Gram condition).

   If the pivot of the forward use of column p = t B + b were 0, its limit input act(h1_p) would be, at every row, a
   fixed combination (β) of the earlier forward uses' inputs (`limit_span_of_pivot_zero`). Fix Z ∈ ℝ^d as the
   coordinates of the columns of U_0. At step 0 move them by τ along e_k. At step t' + 1 move the G-vars of the
   transposed uses of step t' (their slopes are the transposed pivots, known by induction): U takes SGD steps, so h1 of
   column (t' + 1) B + i moves by −(η/B) Σ_a ⟨x_a, x_i⟩ δ_a act'(h1_(t' B + a)) (`h1B_shift`), and one choice of the
   moves cancels the whole first-layer update, h1 = ⟨x_i, Z⟩, while a further move τ of sample a0 shifts it by
   −(η/B) act'(h1_(t' B + a0)) ⟨x_a0, x_i⟩ τ; earlier steps' inputs do not move. Differentiating the relation at τ = 0
   (`AdamBatch.span_deriv`) gives ⟨w, x_a0⟩ = 0 for every a0, with w = act'(⟨Z, x_b⟩) x_b − Σ_(i<b) β_i act'(⟨Z, x_i⟩) x_i
   a combination of the inputs, so w = 0 for every Z (`mu_fwd_rel`): the `AdamBatch.RidgeSep` relation with R = 0. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AdamBatch.Ridge
import TensorEngine.Proofs.AdamBatch.SpanDeriv
import TensorEngine.Proofs.MuonBatch.PivotsFwd
import TensorEngine.Proofs.Programs.Degenerate.Rank

set_option linter.deprecated false

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open SpanBatch

/-- The input condition of the forward pivots: a nonsingular Gram matrix with act injective, or act' the derivative of
    act and separating the inputs (`AdamBatch.RidgeSep`, no rank condition). -/
def FwdCond (C : Cfg) (act dact : ℝ → ℝ) : Prop :=
  ((Matrix.of fun a b : Fin C.B => C.ker a b).det ≠ 0 ∧ Function.Injective act) ∨
    (AdamBatch.RidgeSep dact C.x C.B ∧ ∀ x, HasDerivAt act (dact x) x)

/-- ⟨w, x_a⟩ = 0 for every a < B, with w a combination of x_b and x_i (i < b < B), forces w = 0. -/
lemma comb_zero (C : Cfg) {b : ℕ} (hb : b < C.B) (p : ℝ) (q : ℕ → ℝ)
    (h : ∀ a < C.B, ∑ j, (p * C.x b j - ∑ i ∈ range b, q i * C.x i j) * C.x a j = 0) (j : Fin C.d) :
    p * C.x b j - ∑ i ∈ range b, q i * C.x i j = 0 := by
  set w : Fin C.d → ℝ := fun j => p * C.x b j - ∑ i ∈ range b, q i * C.x i j with hw
  have hw0 : ∀ a < C.B, ∑ j, w j * C.x a j = 0 := h
  have hsq : ∑ j, w j * w j = 0 := by
    calc ∑ j, w j * w j = ∑ j, (p * (w j * C.x b j) - ∑ i ∈ range b, q i * (w j * C.x i j)) := by
          refine sum_congr rfl fun j _ => ?_
          show w j * (p * C.x b j - ∑ i ∈ range b, q i * C.x i j) = _
          rw [mul_sub, mul_sum]
          congr 1
          · ring
          · exact sum_congr rfl fun i _ => by ring
      _ = p * ∑ j, w j * C.x b j - ∑ i ∈ range b, q i * ∑ j, w j * C.x i j := by
          rw [sum_sub_distrib, ← mul_sum, sum_comm]
          simp only [mul_sum]
      _ = 0 := by
          rw [hw0 b hb, sum_eq_zero fun i hi => by rw [hw0 i ((mem_range.1 hi).trans hb), mul_zero]]
          ring
  have := (sum_eq_zero_iff_of_nonneg fun j _ => mul_self_nonneg (w j)).1 hsq j (mem_univ j)
  exact mul_self_eq_zero.1 this

section Rel

variable {C : Cfg} {μ : ℝ} {ks : ℕ} {nz : ℝ → ℝ} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam : ℝ}

variable (hφ : JointPL (muPhi C μ ks nz act dact dl η lam)) (hB : 0 < C.B) (hη : η ≠ 0)
  (hdact : ∀ x, dact x ≠ 0) (hact : ∀ x, HasDerivAt act (dact x) x)
include hφ hB hη hdact hact

/-- **A zero forward pivot forces a ridge relation at every point** (any inputs): if the transposed uses of the
    previous step have nonzero slopes and the forward use of column p = t B + b has pivot 0, there are β with
    act'(⟨Z, x_b⟩) x_b = Σ_(i<b) β_i act'(⟨Z, x_i⟩) x_i for every Z ∈ ℝ^d. -/
theorem mu_fwd_rel {p : ℕ} (hp : p < C.lay.nb)
    (hsl : ∀ t', p / C.B = t' + 1 → ∀ a < C.B,
      pg (muTh C μ ks nz act dact dl η lam (C.lay.fIdx p)) 0 (C.lay.bIdx (t' * C.B + a)) (C.lay.bIdx (t' * C.B + a)) ≠ 0)
    (h0 : ¬ muPiv C μ ks nz act dact dl η lam (C.lay.fIdx p)) :
    ∃ β : ℕ → ℝ, ∀ (Z : Fin C.d → ℝ) (j : Fin C.d),
      dact (∑ k, C.x (p % C.B) k * Z k) * C.x (p % C.B) j
        = ∑ i ∈ range (p % C.B), β i * dact (∑ k, C.x i k * Z k) * C.x i j := by
  set u := C.lay.fIdx p with hu
  set b := p % C.B with hbdef
  set t := p / C.B with htdef
  have hb : b < C.B := Nat.mod_lt _ hB
  have hpt : p = t * C.B + b := by
    rw [htdef, hbdef]
    have := Nat.div_add_mod p C.B
    rw [mul_comm] at this
    omega
  have hFK : u < C.lay.tK := C.lay.fIdx_lt_tK hp
  obtain ⟨β, hβ⟩ := limit_span_of_pivot_zero C.lay.tMat C.lay.tTr (fun _ => 1) (muPsi C μ ks nz act dact dl η lam)
    hφ hFK (not_not.1 h0)
  refine ⟨fun i => β (C.lay.fIdx (t * C.B + i)), ?_⟩
  set I : (Fin u → ℝ) → ℕ → ℝ := fun ξ s => inpM (fun _ => 1) (muPhi C μ ks nz act dact dl η lam)
    (muTh C μ ks nz act dact dl η lam u) u s (zG C.lay.tMat C.lay.tTr (fun _ => 1)
      (muPhi C μ ks nz act dact dl η lam) u (muTh C μ ks nz act dact dl η lam u) ξ) with hI
  have hidx : ∀ b'' ≤ b, t * C.B + b'' < C.lay.nb := fun b'' hb'' => by omega
  -- the abstract derivative identity along a family of rows
  have hkey : ∀ (ξτ : ℝ → Fin u → ℝ) (Hf : ℕ → ℝ → ℝ) (hd : ℕ → ℝ),
      (∀ τ, ∀ p' < t * C.B, I (ξτ τ) (C.lay.fIdx p') = I (ξτ 0) (C.lay.fIdx p')) →
      (∀ b'' ≤ b, ∀ τ, act (h1B C μ ks nz act dact η lam (muRow C μ ks nz act dact dl η lam u (ξτ τ))
        (muMom C μ ks nz act dact dl η lam u) (t * C.B + b'')) = act (Hf b'' τ)) →
      (∀ b'' ≤ b, HasDerivAt (Hf b'') (hd b'') 0) →
      dact (Hf b 0) * hd b - ∑ b'' ∈ range b, β (C.lay.fIdx (t * C.B + b'')) * (dact (Hf b'' 0) * hd b'') = 0 := by
    intro ξτ Hf hd hconstE hH hder
    have hinp : ∀ b'' ≤ b, ∀ τ, I (ξτ τ) (C.lay.fIdx (t * C.B + b'')) = act (Hf b'' τ) := fun b'' hb'' τ => by
      rw [hI]
      simp only
      rw [inpM_fIdx (hidx b'' hb'') (C.lay.fIdx_le_fIdx (by omega)), hH b'' hb'' τ]
    refine AdamBatch.span_deriv (u := u) (fun τ s => I (ξτ τ) s)
      (fun s => cls C.lay.tMat C.lay.tTr s = cls C.lay.tMat C.lay.tTr u) β
      (fun b'' => C.lay.fIdx (t * C.B + b'')) b act dact hact (fun τ => hβ (ξτ τ)) ?_ ?_ ?_ ?_ Hf
      (fun b'' hb'' τ => hinp b'' hb''.le τ) (fun τ => ?_) hd hder
    · exact fun b'' hb'' => C.lay.fIdx_lt_fIdx (by omega)
    · intro b'' _
      exact (cls_eq_iff _ _).2 ⟨by rw [C.lay.tMat_fIdx, C.lay.tMat_fIdx], by rw [C.lay.tTr_fIdx, C.lay.tTr_fIdx]⟩
    · intro b1 b2 _ _ h
      have := C.lay.fIdx_inj h
      omega
    · intro s hs hne τ
      obtain ⟨p', hp'⟩ := C.lay.cls_eq_fwd (s.isLt.trans hFK) hs
      have hp'p : p' < p := by
        by_contra h
        exact absurd s.isLt (not_lt.2 (hp' ▸ C.lay.fIdx_le_fIdx (not_lt.1 h)))
      have hp't : p' < t * C.B := by
        by_contra h
        exact hne (p' - t * C.B) (by omega) (by rw [hp']; congr 1; omega)
      show I (ξτ τ) s = I (ξτ 0) s
      rw [hp']
      exact hconstE τ p' hp't
    · have := hinp b le_rfl τ
      rwa [← hpt] at this
  intro Z j
  -- the base rows: Z on the columns of U_0, 0 elsewhere
  set ξZ : Fin u → ℝ := fun i => if h : (i : ℕ) < C.d then Z ⟨i, h⟩ else 0 with hξZ
  have hed : C.lay.e = C.d + 1 := rfl
  have hdu : C.d < u := by have := C.lay.e_le_fIdx p; omega
  have hrowZ : ∀ (ξ : Fin u → ℝ), (∀ i : Fin u, (i : ℕ) < C.d → ξ i = ξZ i) →
      ∀ k : Fin C.d, muRow C μ ks nz act dact dl η lam u ξ k = Z k := fun ξ hξ k => by
    rw [muRow_first C μ ks nz act dact dl η lam (by omega) (by omega), hξ ⟨k, by omega⟩ k.isLt]
    simp [hξZ]
  -- for each a0: Σ_j w_j x_(a0,j) = 0 (step t' + 1) or the coordinate j0 of w (step 0)
  have hfin : ∀ a0 < C.B, ∑ j, (dact (∑ k, C.x b k * Z k) * C.x b j
      - ∑ i ∈ range b, β (C.lay.fIdx (t * C.B + i)) * dact (∑ k, C.x i k * Z k) * C.x i j) * C.x a0 j = 0 := by
    rcases Nat.eq_zero_or_pos t with h0t | hpos
    · -- step 0: move the first-layer columns of U_0 along x_(a0)
      intro a0 _
      set ξτ : ℝ → Fin u → ℝ := fun τ i => if h : (i : ℕ) < C.d then Z ⟨i, h⟩ + τ * C.x a0 ⟨i, h⟩ else 0 with hξτ
      have hrow : ∀ τ (k : Fin C.d), muRow C μ ks nz act dact dl η lam u (ξτ τ) k = Z k + τ * C.x a0 k := by
        intro τ k
        rw [muRow_first C μ ks nz act dact dl η lam (by omega) (by omega)]
        simp [hξτ]
      have hH : ∀ b'' ≤ b, ∀ τ, h1B C μ ks nz act dact η lam (muRow C μ ks nz act dact dl η lam u (ξτ τ))
          (muMom C μ ks nz act dact dl η lam u) (t * C.B + b'')
          = ∑ k, C.x b'' k * Z k + C.ker b'' a0 * τ := by
        intro b'' hb'' τ
        rw [h0t, zero_mul, zero_add, h1B_init _ _ (by omega)]
        simp only [hrow, Cfg.ker, mul_add, sum_add_distrib, sum_mul]
        congr 1
        exact sum_congr rfl fun k _ => by ring
      have hder : ∀ b'', HasDerivAt (fun τ => ∑ k, C.x b'' k * Z k + C.ker b'' a0 * τ) (C.ker b'' a0) 0 :=
        fun b'' => by simpa using ((hasDerivAt_id (0 : ℝ)).const_mul (C.ker b'' a0)).const_add (∑ k, C.x b'' k * Z k)
      have := hkey ξτ (fun b'' τ => ∑ k, C.x b'' k * Z k + C.ker b'' a0 * τ) (fun b'' => C.ker b'' a0)
        (fun τ p' hp' => absurd hp' (by rw [h0t, zero_mul]; exact Nat.not_lt_zero _))
        (fun b'' hb'' τ => by rw [hH b'' hb'' τ]) (fun b'' _ => hder b'')
      simp only [mul_zero, add_zero] at this
      rw [← this]
      simp only [Cfg.ker, sub_mul, sum_sub_distrib, mul_sum, sum_mul]
      congr 1
      · exact sum_congr rfl fun k _ => by ring
      · rw [sum_comm]
        exact sum_congr rfl fun i _ => sum_congr rfl fun k _ => by ring
    · -- step t' + 1: move the G-vars of the transposed uses of step t'
      obtain ⟨t', ht'⟩ : ∃ t', t = t' + 1 := ⟨t - 1, by omega⟩
      intro a0 ha0
      set mom := muMom C μ ks nz act dact dl η lam u with hmom
      set row0 := muRow C μ ks nz act dact dl η lam u ξZ with hrow0
      set D : ℕ → ℝ := fun a => dact (h1B C μ ks nz act dact η lam row0 mom (t' * C.B + a)) with hD
      set Cc : ℕ → ℝ := fun a => ∑ w : Fin (t' + 1), dx1B C μ ks nz act dact η lam row0 mom w a
        * dact (h1B C μ ks nz act dact η lam row0 mom (w * C.B + a)) with hCc
      set J : ℕ → ℕ := fun a => C.lay.bIdx (t' * C.B + a) with hJ
      have hJm : StrictMono J := fun a a' h => C.lay.bIdx_lt_bIdx (by omega)
      have hJu : ∀ i < C.B, J i < u := fun i hi => C.lay.bIdx_lt_fIdx (by
        have : (t' + 1) * C.B = t' * C.B + C.B := by ring
        rw [hpt, ht']
        omega)
      have hcoords := fun τ : ℝ => exists_coords C.lay.tMat C.lay.tTr (fun _ => 1)
        (φ := muPhi C μ ks nz act dact dl η lam) (muTh C μ ks nz act dact dl η lam u) J hJm C.B hJu
        (fun i hi => hsl t' ht' i hi) ξZ
        (fun a => row0 (J a) - Cc a / D a + if a = a0 then τ else 0)
      choose ξτ hξ1 hξ2 using hcoords
      have hagree : ∀ τ i, i < C.lay.bIdx (t' * C.B) →
          muRow C μ ks nz act dact dl η lam u (ξτ τ) i = row0 i := by
        intro τ i hi
        refine muRow_congr_lt C μ ks nz act dact dl η lam ξZ (ξτ τ) (C.lay.bIdx (t' * C.B)) (fun i' hi' => ?_) hi
        refine hξ1 τ i' fun k hk hik => ?_
        have : C.lay.bIdx (t' * C.B) ≤ C.lay.bIdx (t' * C.B + k) := C.lay.bIdx_le_bIdx (by omega)
        simp only [hJ] at hik
        omega
      have hfirst : ∀ i : Fin u, (i : ℕ) < C.d → ξτ 0 i = ξZ i := fun i hi => hξ1 0 i fun k hk hik => by
        have : C.lay.e ≤ J k := C.lay.e_le_bIdx _
        omega
      have hBr : (C.B : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hB.ne'
      have hH : ∀ b'' < C.B, ∀ τ, h1B C μ ks nz act dact η lam (muRow C μ ks nz act dact dl η lam u (ξτ τ)) mom
          ((t' + 1) * C.B + b'') = ∑ k, C.x b'' k * Z k + (-(η / C.B) * D a0 * C.ker a0 b'') * τ := by
        intro b'' hb'' τ
        rw [h1B_shift row0 _ mom t' hb'' (fun i hi => (hagree τ i hi).symm),
          h1B_col C μ ks nz act dact η lam row0 mom (t' + 1) hb'']
        have hrow : ∀ k : Fin C.d, row0 k = Z k := hrowZ ξZ (fun _ _ => rfl)
        simp only [hrow]
        have hmv : ∀ a : Fin C.B, muRow C μ ks nz act dact dl η lam u (ξτ τ) (C.lay.bIdx (t' * C.B + a))
            - row0 (C.lay.bIdx (t' * C.B + a)) = -(Cc a / D a) + if (a : ℕ) = a0 then τ else 0 := by
          intro a
          have := hξ2 τ a a.isLt
          simp only [hJ] at this
          show eg _ _ - _ = _
          rw [this]
          ring
        simp only [hmv]
        have e1 : ∀ a : Fin C.B, C.ker a b'' * ((-(Cc a / D a) + if (a : ℕ) = a0 then τ else 0)
            * dact (h1B C μ ks nz act dact η lam row0 mom (t' * C.B + a)))
            = -(C.ker a b'' * Cc a) + if (a : ℕ) = a0 then C.ker a0 b'' * D a0 * τ else 0 := by
          intro a
          rw [add_mul, neg_mul, div_mul_cancel₀ _ (hdact _)]
          split_ifs with h
          · rw [← h]
            ring
          · ring
        have e2 : ∀ a : Fin C.B, C.ker a b'' * Cc a = ∑ w : Fin (t' + 1), C.ker a b''
            * (dx1B C μ ks nz act dact η lam row0 mom w a * dact (h1B C μ ks nz act dact η lam row0 mom (w * C.B + a))) :=
          fun a => by rw [hCc, mul_sum]
        simp only [e1, sum_add_distrib, sum_neg_distrib, e2]
        rw [sum_comm (s := (univ : Finset (Fin C.B))) (t := (univ : Finset (Fin (t' + 1))))]
        rw [Fin.sum_univ_eq_sum_range (fun a => if a = a0 then C.ker a0 b'' * D a0 * τ else 0), sum_ite_eq' (range C.B),
          if_pos (mem_range.2 ha0)]
        ring
      have hder : ∀ b'', HasDerivAt (fun τ => ∑ k, C.x b'' k * Z k + (-(η / C.B) * D a0 * C.ker a0 b'') * τ)
          (-(η / C.B) * D a0 * C.ker a0 b'') 0 :=
        fun b'' => by simpa using ((hasDerivAt_id (0 : ℝ)).const_mul (-(η / C.B) * D a0 * C.ker a0 b'')).const_add (∑ k, C.x b'' k * Z k)
      have hconst : ∀ τ, ∀ p' < t * C.B, I (ξτ τ) (C.lay.fIdx p') = I (ξτ 0) (C.lay.fIdx p') := by
        intro τ p' hp'
        have hp'nb : p' < C.lay.nb := by omega
        rw [hI]
        simp only
        rw [inpM_fIdx hp'nb (C.lay.fIdx_le_fIdx (by omega)), inpM_fIdx hp'nb (C.lay.fIdx_le_fIdx (by omega))]
        have hdiv : p' / C.B ≤ t' := by
          have : p' < C.B * (t' + 1) := by rw [mul_comm, ← ht']; exact hp'
          have := Nat.div_lt_of_lt_mul this
          omega
        congr 1
        rw [← h1B_congr row0 _ mom (t' * C.B) (fun i hi => (hagree τ i hi).symm) p' (Nat.mul_le_mul_right _ hdiv),
          ← h1B_congr row0 _ mom (t' * C.B) (fun i hi => (hagree 0 i hi).symm) p' (Nat.mul_le_mul_right _ hdiv)]
      have := hkey ξτ (fun b'' τ => ∑ k, C.x b'' k * Z k + (-(η / C.B) * D a0 * C.ker a0 b'') * τ)
        (fun b'' => -(η / C.B) * D a0 * C.ker a0 b'') hconst
        (fun b'' hb'' τ => by rw [ht', hH b'' (by omega) τ]) (fun b'' _ => hder b'')
      simp only [mul_zero, add_zero] at this
      have hκ : -(η / C.B) * D a0 ≠ 0 := mul_ne_zero (neg_ne_zero.2 (div_ne_zero hη hBr)) (hdact _)
      have e : ∑ j, (dact (∑ k, C.x b k * Z k) * C.x b j
          - ∑ i ∈ range b, β (C.lay.fIdx (t * C.B + i)) * dact (∑ k, C.x i k * Z k) * C.x i j) * C.x a0 j
          = dact (∑ k, C.x b k * Z k) * C.ker a0 b
            - ∑ i ∈ range b, β (C.lay.fIdx (t * C.B + i)) * (dact (∑ k, C.x i k * Z k) * C.ker a0 i) := by
        simp only [Cfg.ker, sub_mul, sum_sub_distrib, mul_sum, sum_mul]
        congr 1
        · exact sum_congr rfl fun k _ => by ring
        · rw [sum_comm]
          exact sum_congr rfl fun i _ => sum_congr rfl fun k _ => by ring
      rw [e]
      refine (mul_eq_zero.1 (?_ : -(η / C.B) * D a0 * (dact (∑ k, C.x b k * Z k) * C.ker a0 b
        - ∑ i ∈ range b, β (C.lay.fIdx (t * C.B + i)) * (dact (∑ k, C.x i k * Z k) * C.ker a0 i)) = 0)).resolve_left hκ
      rw [← this, mul_sub, mul_sum]
      congr 1
      · ring
      · exact sum_congr rfl fun i _ => by ring
  have := comb_zero C hb (dact (∑ k, C.x b k * Z k))
    (fun i => β (C.lay.fIdx (t * C.B + i)) * dact (∑ k, C.x i k * Z k)) hfin j
  linarith

end Rel

end TensorEngine.Programs.GenX.MuonBatch
