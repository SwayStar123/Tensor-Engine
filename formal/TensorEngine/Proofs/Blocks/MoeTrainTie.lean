/- No ties between the step-1 logits of the trained top-k MoE layer in the limit (round 4, T10).

   r1 = r0 − η (f0* − y*) c_x* J0ᵀ w with w_e = Σ_c a_(e,c) act(u0_(e,c)). The readout adjoint a is a separate base row,
   so the limit coordinate j = 3 D² + D (df e) of a_(e,0) enters only w_e, linearly (`r1v_shift`): the difference
   r1_e' − r1_e is affine in that coordinate with slope −η (f0* − y*) c_x* (J_(e,e') − J_(e,e)) ℓ_j act(u0_(e,0)), and
   J_(e,e') − J_(e,e) = −g_e (1 − g_e + [e' ∈ A] g_e') < 0 when e is selected with another expert. Where neither
   e nor e' is selected with another expert the Jacobian columns of e and e' vanish and r1_e' − r1_e = r0_e' − r0_e,
   which has no ties (`mt_r0_noTie`). Hypotheses: df ≥ 1 and the zero set of act is Lebesgue-null (tanh, gelu, ...). -/
import TensorEngine.Proofs.Blocks.MoeTrain

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX Programs.GenX.NonSmooth
open Limits (PseudoLipschitz)

/-! ### The softmax on the selected set -/

section Gate

variable {N : ℕ}

lemma normGate_pos {A : Finset (Fin N)} {e : Fin N} (he : e ∈ A) (r : Fin N → ℝ) : 0 < normGate Real.exp A e r := by
  unfold normGate
  rw [if_pos he]
  exact div_pos (Real.exp_pos _) (Finset.sum_pos (fun a _ => Real.exp_pos _) ⟨e, he⟩)

lemma normGate_lt_one {A : Finset (Fin N)} {e a : Fin N} (he : e ∈ A) (ha : a ∈ A) (hae : a ≠ e) (r : Fin N → ℝ) :
    normGate Real.exp A e r < 1 := by
  unfold normGate
  rw [if_pos he, div_lt_one (Finset.sum_pos (fun a _ => Real.exp_pos _) ⟨e, he⟩)]
  have h2 : Real.exp (r e) + Real.exp (r a) ≤ ∑ b ∈ A, Real.exp (r b) := by
    rw [← Finset.sum_pair (f := fun b => Real.exp (r b)) hae.symm]
    exact Finset.sum_le_sum_of_subset_of_nonneg (by intro b hb; simp at hb; rcases hb with rfl | rfl <;> assumption)
      (fun _ _ _ => (Real.exp_pos _).le)
  linarith [Real.exp_pos (r a)]

lemma normGate_singleton (e : Fin N) (r : Fin N → ℝ) : normGate Real.exp {e} e r = 1 := by
  unfold normGate
  rw [if_pos (Finset.mem_singleton_self e), Finset.sum_singleton, div_self (Real.exp_pos _).ne']

/-- The Jacobian column of an expert that is not selected, or selected alone, vanishes. -/
lemma jacN_col_zero {A : Finset (Fin N)} {a : Fin N} (h : a ∉ A ∨ A = {a}) (e'' : Fin N) (r : Fin N → ℝ) :
    jacN A e'' a r = 0 := by
  unfold jacN
  rcases h with h | rfl
  · rw [if_neg (fun h' => h h'.2)]
  · by_cases h' : e'' ∈ ({a} : Finset (Fin N)) ∧ a ∈ ({a} : Finset (Fin N))
    · rw [if_pos h']
      have : e'' = a := Finset.mem_singleton.1 h'.1
      subst this
      rw [normGate_singleton, if_pos rfl]
      ring
    · rw [if_neg h']

/-- J_(e,e') − J_(e,e) < 0 when e is selected together with another expert. -/
lemma jacN_diff_neg {A : Finset (Fin N)} {e e' a : Fin N} (hne : e' ≠ e) (he : e ∈ A) (ha : a ∈ A) (hae : a ≠ e)
    (r : Fin N → ℝ) : jacN A e e' r - jacN A e e r < 0 := by
  have hg := normGate_pos he r
  have hg1 := normGate_lt_one he ha hae r
  have hee : jacN A e e r = normGate Real.exp A e r * (1 - normGate Real.exp A e r) := by
    unfold jacN
    rw [if_pos ⟨he, he⟩, if_pos rfl]
  rw [hee]
  unfold jacN
  by_cases h' : e ∈ A ∧ e' ∈ A
  · rw [if_pos h', if_neg (Ne.symm hne)]
    have := normGate_pos h'.2 r
    nlinarith
  · rw [if_neg h']
    nlinarith

end Gate

/-! ### Shifting one readout-adjoint coordinate -/

variable {ds df N : ℕ} {D : ℕ} (kk : ℕ) (η ys : ℝ) (act : ℝ → ℝ)

lemma hc_eq_iff (hdf : 0 < df) (e e'' : Fin N) (c : Fin df) :
    hc df N e'' c = hc df N e ⟨0, hdf⟩ ↔ e'' = e ∧ (c : ℕ) = 0 := by
  simp only [hc]
  constructor
  · intro h
    have hc' := c.isLt
    have h1 : (c : ℕ) = 0 := by
      have := congrArg (· % df) h
      simp only [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hc', zero_add, Nat.mul_mod_right] at this
      exact this
    refine ⟨Fin.ext ?_, h1⟩
    rw [h1, zero_add, zero_add] at h
    exact Nat.eq_of_mul_eq_mul_left hdf h
  · rintro ⟨rfl, h⟩
    simp [h]

/-- **The step-1 logits are affine in a_(e,0)** (all other readings fixed). -/
lemma r1v_shift (hdf : 0 < df) (e : Fin N) (δ : ℝ) (v v' : Fin (2 + 4 * D) → ℝ) (hm : ∀ i, jm v' i = jm v i)
    (h1 : ∀ ch, jr v' 1 ch = jr v 1 ch) (h2 : ∀ ch, jr v' 2 ch = jr v 2 ch)
    (h3 : ∀ ch, jr v' 3 ch = jr v 3 ch + if ch = hc df N e ⟨0, hdf⟩ then δ else 0) (e₁ : Fin N) :
    r1v df N kk η ys act v' e₁ = r1v df N kk η ys act v e₁
      - dFv η ys v * (jacN (topSet kk (r0v N v)) e e₁ (r0v N v) * (δ * act (jr v 2 (hc df N e ⟨0, hdf⟩)))) := by
  have hr0 : r0v N v' = r0v N v := funext fun a => h1 a
  have hdF : dFv η ys v' = dFv η ys v := by simp only [dFv, hm]
  have hw : ∀ e'', wv df N act v' e'' = wv df N act v e''
      + if e'' = e then δ * act (jr v 2 (hc df N e ⟨0, hdf⟩)) else 0 := by
    intro e''
    unfold wv
    simp only [h2, h3, add_mul, Finset.sum_add_distrib]
    congr 1
    by_cases he : e'' = e
    · subst he
      rw [if_pos rfl, Finset.sum_eq_single ⟨0, hdf⟩]
      · rw [if_pos rfl]
      · intro c _ hc0
        rw [if_neg (fun h => hc0 (Fin.ext ((hc_eq_iff hdf e'' e'' c).1 h).2)), zero_mul]
      · intro h
        exact absurd (Finset.mem_univ _) h
    · rw [if_neg he]
      refine Finset.sum_eq_zero fun c _ => ?_
      rw [if_neg (fun h => he ((hc_eq_iff hdf e e'' c).1 h).1), zero_mul]
  unfold r1v j0v
  rw [hr0, hdF]
  simp only [hw, mul_add, Finset.sum_add_distrib, mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, if_true]
  ring

/-! ### Diagonal rows under a coordinate update -/

section Rows

variable {n : ℕ} (ℓ : ℕ → ℝ)

/-- Channel ch of block row t of the diagonal limit row (0 beyond D). -/
def rowF (ξ : Fin n → ℝ) (t ch : ℕ) : ℝ :=
  if h : ch < D then asmRow D (diagRow ℓ ξ) t ⟨ch, h⟩ else 0

lemma rowF_upd_ne (ξ : Fin n → ℝ) (j : Fin n) (x : ℝ) (t ch : ℕ)
    (h : ch < D → ∀ b : Fin D, t * (D * D) + ((b : ℕ) + D * ch) ≠ j.val) :
    rowF (D := D) ℓ (Function.update ξ j x) t ch = rowF (D := D) ℓ ξ t ch := by
  unfold rowF
  split_ifs with hch
  · unfold asmRow
    refine Finset.sum_congr rfl fun b _ => ?_
    rw [rd_diag_update, if_neg (h hch b)]
  · rfl

lemma rowF_upd_self (ξ : Fin n → ℝ) (j : Fin n) (x : ℝ) (t ch : ℕ) (hch : ch < D)
    (hj : j.val = t * (D * D) + D * ch) :
    rowF (D := D) ℓ (Function.update ξ j x) t ch = rowF (D := D) ℓ (Function.update ξ j 0) t ch + ℓ j * x := by
  have hD : 0 < D := lt_of_le_of_lt (Nat.zero_le _) hch
  unfold rowF
  rw [dif_pos hch, dif_pos hch]
  unfold asmRow
  simp_rw [rd_diag_update]
  have hterm : ∀ b : Fin D, (if t * (D * D) + ((b : ℕ) + D * ch) = j.val then ℓ j * x
      else rd (diagRow ℓ ξ) (t * (D * D) + ((b : ℕ) + D * ch)))
      = (if t * (D * D) + ((b : ℕ) + D * ch) = j.val then ℓ j * 0
        else rd (diagRow ℓ ξ) (t * (D * D) + ((b : ℕ) + D * ch))) + (if b = ⟨0, hD⟩ then ℓ j * x else 0) := by
    intro b
    by_cases hb : (b : ℕ) = 0
    · have hb' : b = ⟨0, hD⟩ := Fin.ext hb
      rw [if_pos (by rw [hj, hb]; ring), if_pos (by rw [hj, hb]; ring), if_pos hb']
      ring
    · have hb' : b ≠ ⟨0, hD⟩ := fun h => hb (congrArg Fin.val h)
      rw [if_neg (by rw [hj]; omega), if_neg (by rw [hj]; omega), if_neg hb']
      ring
  simp_rw [hterm]
  rw [Finset.sum_add_distrib, Finset.sum_ite_eq']
  simp

end Rows

lemma bell_const {D : ℕ} (S : Spec D) {t : ℕ} (h0 : ∀ m u b, S.Φ t m u b = 1) (hσ : S.σ t = 1) (a b : Fin D) :
    bell S (t * (D * D) + ((b : ℕ) + D * (a : ℕ)))
      = if (a : ℕ) < S.outD t ∧ (b : ℕ) < S.inD t then 1 / Real.sqrt (S.dI (S.mat t)) else 0 := by
  have hσ' : eσ S (t * (D * D) + ((b : ℕ) + D * (a : ℕ))) = 1 / Real.sqrt (S.dI (S.mat t)) := by
    unfold eσ
    rw [block_div S.hD t a b, hσ]
  rw [bell_eq, hσ']
  simp_rw [eφ_block S t a b, h0]
  split_ifs
  · simp only [mul_one, integral_const, smul_eq_mul]
    simp only [probReal_univ, one_mul]
    rw [Real.sqrt_sq (by positivity)]
  · simp

/-! ### No ties between the limit step-1 logits -/

section Tie

variable (hds : 0 < ds) (hdf : 0 < df) {Ca : ℝ} (hCa : 0 ≤ Ca) (ha : ∀ x y, |act x - act y| ≤ Ca * |x - y|)
  (hact0 : volume {x : ℝ | act x = 0} = 0)

lemma continuous_of_lip {Ca : ℝ} (ha : ∀ x y, |act x - act y| ≤ Ca * |x - y|) : Continuous act := by
  refine (LipschitzWith.of_dist_le_mul (K := ⟨|Ca|, abs_nonneg _⟩) fun x y => ?_).continuous
  rw [Real.dist_eq, Real.dist_eq]
  exact (ha x y).trans (mul_le_mul_of_nonneg_right (le_abs_self _) (abs_nonneg _))

/-- Readings of the limit joint vector: the diagonal limit rows. -/
lemma jr_limit (μv : Fin 2 → ℝ) (ξ : Fin (4 * ((ds + N * df + N) * (ds + N * df + N))) → ℝ) (t : ℕ) (ht : t < 4)
    (ch : ℕ) :
    jr (joint μv (blockZ (mtSpec ds df N hds) 4 ξ)) t ch = rowF (D := ds + N * df + N) (bell (mtSpec ds df N hds)) ξ t ch := by
  rw [jr_joint]
  unfold rdc rowF
  rw [dif_pos ht]
  split_ifs with hch
  · rw [blockZ_singleUse (mt_singleUse hds) (mt_psi hds)]
  · rfl

lemma measurable_rowF {n : ℕ} (ℓ : ℕ → ℝ) (t ch : ℕ) : Measurable fun ξ : Fin n → ℝ => rowF (D := D) ℓ ξ t ch := by
  unfold rowF
  split_ifs with hch
  · exact ((measurable_pi_apply _).comp (measurable_asmRow (D := D) t)).comp (measurable_diagRow ℓ)
  · exact measurable_const

lemma measurable_blockZ_mt : Measurable (blockZ (mtSpec ds df N hds) 4) := by
  have e : blockZ (mtSpec ds df N hds) 4
      = fun ξ (t : Fin 4) => asmRow (ds + N * df + N) (diagRow (bell (mtSpec ds df N hds)) ξ) (t : ℕ) :=
    funext fun ξ => funext fun t => blockZ_singleUse (mt_singleUse hds) (mt_psi hds) ξ t
  rw [e]
  exact measurable_pi_iff.2 fun t => (measurable_asmRow (D := ds + N * df + N) t).comp (measurable_diagRow _)

lemma hc_lt (e : Fin N) : hc df N e ⟨0, hdf⟩ < N * df := by
  have := e.isLt
  simp only [hc, zero_add]
  nlinarith

include hdf in
lemma bell_adj_ne (e : Fin N) :
    bell (mtSpec ds df N hds) (3 * ((ds + N * df + N) * (ds + N * df + N)) + (ds + N * df + N) * hc df N e ⟨0, hdf⟩)
      ≠ 0 := by
  have hlt := hc_lt hdf e
  have hb := bell_const (mtSpec ds df N hds) (t := 3) (fun _ _ _ => rfl) rfl ⟨hc df N e ⟨0, hdf⟩, by omega⟩
    ⟨0, by omega⟩
  simp only [zero_add] at hb
  rw [hb, if_pos]
  · have : (0 : ℝ) < Real.sqrt ((mtSpec ds df N hds).dI ((mtSpec ds df N hds).mat 3)) := by
      apply Real.sqrt_pos.2
      simp only [mtSpec, moeMat, mgDI]
      simp
      exact_mod_cast Nat.mul_pos (lt_of_le_of_lt (Nat.zero_le _) e.isLt) hdf
    positivity
  · simp only [Spec.outD, Spec.inD, mtSpec, moeMat, mgDO, mgDI]
    simp
    exact ⟨hlt, hds⟩

include hdf in
lemma bell_up_ne (e : Fin N) :
    bell (mtSpec ds df N hds) (2 * ((ds + N * df + N) * (ds + N * df + N)) + (ds + N * df + N) * hc df N e ⟨0, hdf⟩)
      ≠ 0 := by
  have hlt := hc_lt hdf e
  have hb := bell_router (mtSpec ds df N hds) (t := 2) (by norm_num) rfl rfl (fun _ _ _ => rfl) rfl
    (by simp [mtSpec, moeMat, mgDI]) (by simp [mtSpec, moeMat, mgDO]; exact hds) (fun _ _ _ => rfl) rfl
    (by simp [mtSpec, moeMat, mgDI]; exact hds) ⟨hc df N e ⟨0, hdf⟩, by omega⟩
    (by simp only [mtSpec, moeMat, mgDO]; simp; exact hlt)
  simp only [zero_add] at hb
  rw [hb]
  have : (0 : ℝ) < 1 / ((mtSpec ds df N hds).dI ((mtSpec ds df N hds).mat 2) : ℝ) := by
    simp [mtSpec, moeMat, mgDI]
    exact hds
  exact (Real.sqrt_pos.2 this).ne'

end Tie

section Main

variable (hds : 0 < ds) (hdf : 0 < df) {Ca : ℝ} (hCa : 0 ≤ Ca) (ha : ∀ x y, |act x - act y| ≤ Ca * |x - y|)
  (hact0 : volume {x : ℝ | act x = 0} = 0)

/-- The readings after updating the coordinate j_a = 3 D² + D (df a) of the readout adjoint. -/
lemma upd_readings (μv : Fin 2 → ℝ) (a : Fin N) (ξ : Fin (4 * ((ds + N * df + N) * (ds + N * df + N))) → ℝ)
    (j : Fin (4 * ((ds + N * df + N) * (ds + N * df + N))))
    (hjv : j.val = 3 * ((ds + N * df + N) * (ds + N * df + N)) + (ds + N * df + N) * hc df N a ⟨0, hdf⟩) (x : ℝ) :
    (∀ i, jm (joint μv (blockZ (mtSpec ds df N hds) 4 (Function.update ξ j x))) i
      = jm (joint μv (blockZ (mtSpec ds df N hds) 4 (Function.update ξ j 0))) i) ∧
    (∀ ch, jr (joint μv (blockZ (mtSpec ds df N hds) 4 (Function.update ξ j x))) 1 ch
      = jr (joint μv (blockZ (mtSpec ds df N hds) 4 (Function.update ξ j 0))) 1 ch) ∧
    (∀ ch, jr (joint μv (blockZ (mtSpec ds df N hds) 4 (Function.update ξ j x))) 2 ch
      = jr (joint μv (blockZ (mtSpec ds df N hds) 4 (Function.update ξ j 0))) 2 ch) ∧
    (∀ ch, jr (joint μv (blockZ (mtSpec ds df N hds) 4 (Function.update ξ j x))) 3 ch
      = jr (joint μv (blockZ (mtSpec ds df N hds) 4 (Function.update ξ j 0))) 3 ch
        + if ch = hc df N a ⟨0, hdf⟩ then bell (mtSpec ds df N hds) j * x else 0) := by
  have hlt := hc_lt hdf a
  have hDt : N * df < ds + N * df + N := by omega
  have hrow : ∀ t (ht : t < 3) (ξ' : Fin (4 * ((ds + N * df + N) * (ds + N * df + N))) → ℝ) (y : ℝ) ch,
      rowF (D := (ds + N * df + N)) (bell (mtSpec ds df N hds)) (Function.update ξ' j y) t ch
        = rowF (D := (ds + N * df + N)) (bell (mtSpec ds df N hds)) ξ' t ch := by
    intro t ht ξ' y ch
    refine rowF_upd_ne _ _ _ _ _ _ fun hch b => ?_
    rw [hjv]
    have : (b : ℕ) + (ds + N * df + N) * ch < (ds + N * df + N) * (ds + N * df + N) := by
      have := b.isLt
      nlinarith
    have : t * ((ds + N * df + N) * (ds + N * df + N)) + (ds + N * df + N) * (ds + N * df + N) ≤ 3 * ((ds + N * df + N) * (ds + N * df + N)) := by nlinarith
    omega
  refine ⟨fun i => by simp only [jm_joint], fun ch => ?_, fun ch => ?_, fun ch => ?_⟩
  · rw [jr_limit hds μv _ 1 (by norm_num), jr_limit hds μv _ 1 (by norm_num), hrow 1 (by norm_num),
      hrow 1 (by norm_num)]
  · rw [jr_limit hds μv _ 2 (by norm_num), jr_limit hds μv _ 2 (by norm_num), hrow 2 (by norm_num),
      hrow 2 (by norm_num)]
  · rw [jr_limit hds μv _ 3 (by norm_num), jr_limit hds μv _ 3 (by norm_num)]
    split_ifs with hch
    · subst hch
      exact rowF_upd_self _ _ _ _ _ _ (by omega) hjv
    · have key : ∀ y, rowF (D := (ds + N * df + N)) (bell (mtSpec ds df N hds)) (Function.update ξ j y) 3 ch
          = rowF (D := (ds + N * df + N)) (bell (mtSpec ds df N hds)) ξ 3 ch := by
        intro y
        refine rowF_upd_ne _ _ _ _ _ _ fun hch' b => ?_
        rw [hjv]
        intro h
        have h' : (b : ℕ) + (ds + N * df + N) * ch = (ds + N * df + N) * hc df N a ⟨0, hdf⟩ := by omega
        have hb := b.isLt
        have h1 : (b : ℕ) = 0 := by
          have := congrArg (· % (ds + N * df + N)) h'
          simp only [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hb, Nat.mul_mod_right] at this
          exact this
        rw [h1, zero_add] at h'
        exact hch (Nat.eq_of_mul_eq_mul_left (by omega) h')
      rw [add_zero, key, key]

end Main

end TensorEngine.Blocks
