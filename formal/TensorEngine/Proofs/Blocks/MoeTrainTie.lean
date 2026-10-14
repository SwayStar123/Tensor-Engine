/- No ties between the step-1 logits of the trained top-k MoE layer in the limit (round 4, T10).

   r1 = r0 − η (f0* − y*) c_x* J0ᵀ w with w_e = Σ_c a_(e,c) act(u0_(e,c)). The readout adjoint a is a separate base row,
   so the limit coordinate j = 3 D² + D (df e) of a_(e,0) enters only w_e, linearly (`r1v_shift`): the difference
   r1_e' − r1_e is affine in that coordinate with slope −η (f0* − y*) c_x* (J_(e,e') − J_(e,e)) ℓ_j act(u0_(e,0)), and
   J_(e,e') − J_(e,e) = −g_e (1 − g_e + [e' ∈ A] g_e') < 0 when e is selected with another expert. Where neither
   e nor e' is selected with another expert the Jacobian columns of e and e' vanish and r1_e' − r1_e = r0_e' − r0_e,
   which has no ties (`mt_r0_noTie`). Hypotheses: df ≥ 1 and the zero set of act is Lebesgue-null (tanh, gelu, ...). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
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


lemma measurable_jr_limit (μv : Fin 2 → ℝ) (t ch : ℕ) :
    Measurable fun ξ : Fin (4 * ((ds + N * df + N) * (ds + N * df + N))) → ℝ =>
      jr (joint μv (blockZ (mtSpec ds df N hds) 4 ξ)) t ch := by
  have hu : Measurable fun ξ : Fin (4 * ((ds + N * df + N) * (ds + N * df + N))) → ℝ =>
      joint μv (blockZ (mtSpec ds df N hds) 4 ξ) :=
    measurable_joint.comp (measurable_const.prodMk (measurable_blockZ_mt hds))
  unfold jr rdc
  split_ifs
  · exact (measurable_pi_apply _).comp hu
  · exact measurable_const
  · exact measurable_const

include hdf hCa ha hact0 in
/-- **No ties between the limit step-1 logits** (at every moment vector). -/
theorem mt_r1_noTie (μv : Fin 2 → ℝ) :
    R1NoTie (N := N) (act := act) df kk η ys (stdPi (4 * ((ds + N * df + N) * (ds + N * df + N))))
      (fun ξ => joint μv (blockZ (mtSpec ds df N hds) 4 ξ)) := by
  intro e e' hne
  set n := 4 * ((ds + N * df + N) * (ds + N * df + N)) with hn
  have hcont := continuous_of_lip act ha
  have hu : Measurable fun ξ : Fin n → ℝ => joint μv (blockZ (mtSpec ds df N hds) 4 ξ) :=
    measurable_joint.comp (measurable_const.prodMk (measurable_blockZ_mt hds))
  have hr1m : ∀ a, Measurable fun ξ : Fin n → ℝ => r1v df N kk η ys act (joint μv (blockZ (mtSpec ds df N hds) 4 ξ)) a :=
    fun a => by
      have := (PExpr.measurable_eval _ (wf_r1E df kk η ys hCa ha a)).comp hu
      simpa only [Function.comp_def, eval_r1E] using this
  have hselm : ∀ a, MeasurableSet {ξ : Fin n → ℝ |
      a ∈ topSet kk (r0v N (joint μv (blockZ (mtSpec ds df N hds) 4 ξ)))} := by
    intro a
    have hm := (PExpr.measurable_eval _ (wf_selPE kk (fun a => wf_fnE (plx_jr (D := ds + N * df + N) 1 a)) a)).comp hu
    have e1 : {ξ : Fin n → ℝ | a ∈ topSet kk (r0v N (joint μv (blockZ (mtSpec ds df N hds) 4 ξ)))}
        = (fun ξ => (s0E N kk a).eval (joint μv (blockZ (mtSpec ds df N hds) 4 ξ))) ⁻¹' {1} := by
      ext ξ
      simp only [Set.mem_setOf_eq, Set.mem_preimage, Set.mem_singleton_iff, eval_s0E, selInd]
      split_ifs <;> simp_all
    rw [e1]
    exact hm (measurableSet_singleton 1)
  -- the coefficient of the step
  set dF0 := η * (μv 1 - ys) * μv 0 with hdF0
  have hdFv : ∀ ξ : Fin n → ℝ, dFv η ys (joint μv (blockZ (mtSpec ds df N hds) 4 ξ)) = dF0 := fun ξ => by
    simp only [dFv, jm_joint, hdF0]
  have hr0e : ∀ ξ : Fin n → ℝ, {ξ | jr (joint μv (blockZ (mtSpec ds df N hds) 4 ξ)) 1 e'
      + (-1) * jr (joint μv (blockZ (mtSpec ds df N hds) 4 ξ)) 1 e = 0} = _ := fun _ => rfl
  have hZ0 := mt_r0_noTie (hds := hds) (df := df) (N := N) μv e e' hne
  by_cases hdF : dF0 = 0
  · -- no step: r1 = r0
    refine measure_mono_null (fun ξ hξ => ?_) hZ0
    simp only [Set.mem_setOf_eq] at hξ ⊢
    simp only [r1v, hdFv, hdF, zero_mul, sub_zero] at hξ
    exact hξ
  -- the null pieces
  have hZact : ∀ a : Fin N, stdPi n {ξ : Fin n → ℝ |
      act (jr (joint μv (blockZ (mtSpec ds df N hds) 4 ξ)) 2 (hc df N a ⟨0, hdf⟩)) = 0} = 0 := by
    intro a
    have hlt := hc_lt hdf a
    have hju : 2 * ((ds + N * df + N) * (ds + N * df + N)) + (ds + N * df + N) * hc df N a ⟨0, hdf⟩ < n := by
      have : (ds + N * df + N) * hc df N a ⟨0, hdf⟩ < (ds + N * df + N) * (ds + N * df + N) :=
        Nat.mul_lt_mul_of_pos_left (by omega) (by omega)
      omega
    have hset : {ξ : Fin n → ℝ | act (jr (joint μv (blockZ (mtSpec ds df N hds) 4 ξ)) 2 (hc df N a ⟨0, hdf⟩)) = 0}
        = (fun ξ => jr (joint μv (blockZ (mtSpec ds df N hds) 4 ξ)) 2 (hc df N a ⟨0, hdf⟩)) ⁻¹' {y | act y = 0} := rfl
    rw [hset]
    refine NonSmooth.stdPi_preimage_null_of_affine ⟨_, hju⟩ (measurable_jr_limit hds μv 2 _) (fun ξ => ?_)
      (isClosed_eq hcont continuous_const).measurableSet hact0
    refine ⟨bell (mtSpec ds df N hds) (2 * ((ds + N * df + N) * (ds + N * df + N))
      + (ds + N * df + N) * hc df N a ⟨0, hdf⟩), jr (joint μv (blockZ (mtSpec ds df N hds) 4
        (Function.update ξ ⟨_, hju⟩ 0))) 2 (hc df N a ⟨0, hdf⟩), bell_up_ne hds hdf a, fun x => ?_⟩
    rw [jr_limit hds μv _ 2 (by norm_num), jr_limit hds μv _ 2 (by norm_num),
      rowF_upd_self _ _ _ _ _ _ (by omega) rfl]
    ring
  have hT : ∀ a b : Fin N, b ≠ a → stdPi n {ξ : Fin n → ℝ |
      r1v df N kk η ys act (joint μv (blockZ (mtSpec ds df N hds) 4 ξ)) b
        + (-1) * r1v df N kk η ys act (joint μv (blockZ (mtSpec ds df N hds) 4 ξ)) a = 0 ∧
      a ∈ topSet kk (r0v N (joint μv (blockZ (mtSpec ds df N hds) 4 ξ))) ∧
      (∃ c, c ∈ topSet kk (r0v N (joint μv (blockZ (mtSpec ds df N hds) 4 ξ))) ∧ c ≠ a) ∧
      act (jr (joint μv (blockZ (mtSpec ds df N hds) 4 ξ)) 2 (hc df N a ⟨0, hdf⟩)) ≠ 0} = 0 := by
    intro a b hba
    have hlt := hc_lt hdf a
    have hj : 3 * ((ds + N * df + N) * (ds + N * df + N)) + (ds + N * df + N) * hc df N a ⟨0, hdf⟩ < n := by
      have : (ds + N * df + N) * hc df N a ⟨0, hdf⟩ < (ds + N * df + N) * (ds + N * df + N) :=
        Nat.mul_lt_mul_of_pos_left (by omega) (by omega)
      omega
    set j : Fin n := ⟨_, hj⟩ with hjdef
    have hmeas : MeasurableSet {ξ : Fin n → ℝ |
        r1v df N kk η ys act (joint μv (blockZ (mtSpec ds df N hds) 4 ξ)) b
          + (-1) * r1v df N kk η ys act (joint μv (blockZ (mtSpec ds df N hds) 4 ξ)) a = 0 ∧
        a ∈ topSet kk (r0v N (joint μv (blockZ (mtSpec ds df N hds) 4 ξ))) ∧
        (∃ c, c ∈ topSet kk (r0v N (joint μv (blockZ (mtSpec ds df N hds) 4 ξ))) ∧ c ≠ a) ∧
        act (jr (joint μv (blockZ (mtSpec ds df N hds) 4 ξ)) 2 (hc df N a ⟨0, hdf⟩)) ≠ 0} := by
      refine MeasurableSet.inter ?_ (MeasurableSet.inter (hselm a) (MeasurableSet.inter ?_ ?_))
      · exact ((hr1m b).add ((hr1m a).const_mul _)) (measurableSet_singleton 0)
      · have e1 : {ξ : Fin n → ℝ | ∃ c ∈ topSet kk (r0v N (joint μv (blockZ (mtSpec ds df N hds) 4 ξ))), c ≠ a}
            = ⋃ c : Fin N, ({ξ : Fin n → ℝ | c ∈ topSet kk (r0v N (joint μv
              (blockZ (mtSpec ds df N hds) 4 ξ)))} ∩ {_ξ | c ≠ a}) := by
          ext ξ
          simp
        show MeasurableSet {ξ : Fin n → ℝ | ∃ c ∈ topSet kk (r0v N (joint μv (blockZ (mtSpec ds df N hds) 4 ξ))), c ≠ a}
        rw [e1]
        exact MeasurableSet.iUnion fun c => (hselm c).inter (MeasurableSet.const _)
      · exact (measurableSet_singleton 0).compl.preimage (hcont.measurable.comp (measurable_jr_limit hds μv 2 _))
    refine NonSmooth.stdPi_null_of_affine j hmeas fun ξ => ?_
    -- readings at the base point ξ0 = update ξ j 0
    set v0 := joint μv (blockZ (mtSpec ds df N hds) 4 (Function.update ξ j 0)) with hv0
    have hshift : ∀ x (e₁ : Fin N), r1v df N kk η ys act (joint μv (blockZ (mtSpec ds df N hds) 4
        (Function.update ξ j x))) e₁ = r1v df N kk η ys act v0 e₁ - dFv η ys v0 * (jacN (topSet kk (r0v N v0)) a e₁
          (r0v N v0) * (bell (mtSpec ds df N hds) j * x * act (jr v0 2 (hc df N a ⟨0, hdf⟩)))) := by
      intro x e₁
      obtain ⟨hm1, h1, h2, h3⟩ := upd_readings hds hdf μv a ξ j rfl x
      exact r1v_shift kk η ys act hdf a _ v0 _ hm1 h1 h2 h3 e₁
    have hsame : ∀ x, r0v N (joint μv (blockZ (mtSpec ds df N hds) 4 (Function.update ξ j x))) = r0v N v0 ∧
        jr (joint μv (blockZ (mtSpec ds df N hds) 4 (Function.update ξ j x))) 2 (hc df N a ⟨0, hdf⟩)
          = jr v0 2 (hc df N a ⟨0, hdf⟩) := by
      intro x
      obtain ⟨-, h1, h2, -⟩ := upd_readings hds hdf μv a ξ j rfl x
      exact ⟨funext fun e => h1 e, h2 _⟩
    by_cases hc : a ∈ topSet kk (r0v N v0) ∧ (∃ c, c ∈ topSet kk (r0v N v0) ∧ c ≠ a) ∧
        act (jr v0 2 (hc df N a ⟨0, hdf⟩)) ≠ 0
    · obtain ⟨haA, ⟨c, hcA, hca⟩, hact⟩ := hc
      have hJ := jacN_diff_neg hba haA hcA hca (r0v N v0)
      refine ⟨-(dFv η ys v0 * (jacN (topSet kk (r0v N v0)) a b (r0v N v0) - jacN (topSet kk (r0v N v0)) a a (r0v N v0))
        * bell (mtSpec ds df N hds) j * act (jr v0 2 (hc df N a ⟨0, hdf⟩))),
        r1v df N kk η ys act v0 b + (-1) * r1v df N kk η ys act v0 a, ?_, fun x hx => ?_⟩
      · have h1 : dFv η ys v0 ≠ 0 := by rw [hdFv]; exact hdF
        have h2 := bell_adj_ne hds hdf a
        exact neg_ne_zero.2 (mul_ne_zero (mul_ne_zero (mul_ne_zero h1 hJ.ne) h2) hact)
      · have := hx.1
        rw [hshift x b, hshift x a] at this
        linear_combination this
    · refine ⟨1, 0, one_ne_zero, fun x hx => absurd ?_ hc⟩
      obtain ⟨-, h2, h3, h4⟩ := hx
      obtain ⟨hr0, hu0⟩ := hsame x
      rw [hr0] at h2 h3
      rw [hu0] at h4
      exact ⟨h2, h3, h4⟩
  -- the cover
  refine measure_mono_null (fun ξ hξ => ?_) (measure_union_null (measure_union_null (measure_union_null
    (measure_union_null hZ0 (hZact e)) (hZact e')) (hT e e' hne)) (hT e' e hne.symm))
  simp only [Set.mem_setOf_eq] at hξ
  simp only [Set.mem_union, Set.mem_setOf_eq]
  by_contra hcon
  push Not at hcon
  obtain ⟨⟨⟨⟨hz0, hza⟩, hza'⟩, hte⟩, hte'⟩ := hcon
  have hcol : ∀ a : Fin N, ¬ (a ∈ topSet kk (r0v N (joint μv (blockZ (mtSpec ds df N hds) 4 ξ))) ∧
      ∃ c, c ∈ topSet kk (r0v N (joint μv (blockZ (mtSpec ds df N hds) 4 ξ))) ∧ c ≠ a) →
      r1v df N kk η ys act (joint μv (blockZ (mtSpec ds df N hds) 4 ξ)) a
        = r0v N (joint μv (blockZ (mtSpec ds df N hds) 4 ξ)) a := by
    intro a ha
    have hz : a ∉ topSet kk (r0v N (joint μv (blockZ (mtSpec ds df N hds) 4 ξ))) ∨
        topSet kk (r0v N (joint μv (blockZ (mtSpec ds df N hds) 4 ξ))) = {a} := by
      by_cases haA : a ∈ topSet kk (r0v N (joint μv (blockZ (mtSpec ds df N hds) 4 ξ)))
      · right
        refine Finset.eq_singleton_iff_unique_mem.2 ⟨haA, fun c hc => ?_⟩
        by_contra hca
        exact ha ⟨haA, c, hc, hca⟩
      · exact Or.inl haA
    unfold r1v j0v
    rw [Finset.sum_eq_zero fun e'' _ => by rw [jacN_col_zero hz, zero_mul], mul_zero, sub_zero]
  have hne1 : ¬ (e ∈ topSet kk (r0v N (joint μv (blockZ (mtSpec ds df N hds) 4 ξ))) ∧
      ∃ c, c ∈ topSet kk (r0v N (joint μv (blockZ (mtSpec ds df N hds) 4 ξ))) ∧ c ≠ e) := by
    rintro ⟨h1, h2⟩
    exact hte ⟨hξ, h1, h2, hza⟩
  have hne2 : ¬ (e' ∈ topSet kk (r0v N (joint μv (blockZ (mtSpec ds df N hds) 4 ξ))) ∧
      ∃ c, c ∈ topSet kk (r0v N (joint μv (blockZ (mtSpec ds df N hds) 4 ξ))) ∧ c ≠ e') := by
    rintro ⟨h1, h2⟩
    exact hte' ⟨by linarith, h1, h2, hza'⟩
  rw [hcol e hne1, hcol e' hne2] at hξ
  exact hz0 hξ

end Main

end TensorEngine.Blocks

namespace TensorEngine.Blocks

open Programs Programs.GenX Programs.GenX.NonSmooth

section Limit

variable {ds df N : ℕ} (kk : ℕ) (η ys : ℝ) {act act' : ℝ → ℝ} (hds : 0 < ds) (hdf : 0 < df) {Ca Cd : ℝ}
  (hCa : 0 ≤ Ca) (ha : ∀ x y, |act x - act y| ≤ Ca * |x - y|) (hact0 : volume {x : ℝ | act x = 0} = 0)
  (hCd : 0 ≤ Cd) (hd : ∀ x y, |act' x - act' y| ≤ Cd * |x - y|)

include hdf hCa ha hact0 hCd hd in
/-- **One SGD step of the top-k MoE layer, block-local level: the step-1 output converges** (every hypothesis of the
    piecewise statistics theorem discharged). -/
theorem moe_train_f1_limit :
    BCvP (mtSpec ds df N hds) (fun m W => (∑ j, f1v (ds := ds) df N kk η ys act act'
        (joint (mtMom (ds := ds) (df := df) (N := N) (kk := kk) (act := act) m (bvars (mtSpec ds df N hds) m W 4))
          (bvars (mtSpec ds df N hds) m W 4 j))) / m)
      (∫ ξ, f1v (ds := ds) df N kk η ys act act' (joint (mtMomLim (hds := hds) (df := df) (N := N) (kk := kk)
        (act := act)) (blockZ (mtSpec ds df N hds) 4 ξ)) ∂(stdPi (4 * ((ds + N * df + N) * (ds + N * df + N))))) :=
  mt_f1_limit hds df N kk η ys act hCa ha hCd hd
    (mt_r1_noTie (hds := hds) (kk := kk) (η := η) (ys := ys) (act := act) hdf hCa ha hact0 _)

include hdf hCa ha hact0 in
/-- **The step-1 selection frequency converges**: the fraction of groups in which expert e0 is among the top k of the
    TRAINED logits r1. -/
theorem moe_train_sel_limit (e0 : Fin N) :
    BCvP (mtSpec ds df N hds) (fun m W => (∑ j, selInd kk (r1v df N kk η ys act
        (joint (mtMom (ds := ds) (df := df) (N := N) (kk := kk) (act := act) m (bvars (mtSpec ds df N hds) m W 4))
          (bvars (mtSpec ds df N hds) m W 4 j))) e0) / m)
      (∫ ξ, selInd kk (r1v df N kk η ys act (joint (mtMomLim (hds := hds) (df := df) (N := N) (kk := kk)
        (act := act)) (blockZ (mtSpec ds df N hds) 4 ξ))) e0 ∂(stdPi (4 * ((ds + N * df + N) * (ds + N * df + N))))) := by
  have h := block_master_stat_pw _ (mtPW hds) 4 2 (mt_rankStable hds) (mt_kinks hds 4)
    (selPE kk (r1E df N kk η ys act) e0) (wf_selPE kk (fun e => wf_r1E df kk η ys hCa ha e) e0)
    (mtMomLim (hds := hds) (df := df) (N := N) (kk := kk) (act := act))
    (noKink_selPE _ _ kk (fun e => noKink_r1E df kk η ys (mt_r0_noTie (hds := hds) (df := df) (N := N) _) e) e0
      fun e' he => by
        simp only [eval_r1E]
        exact mt_r1_noTie (hds := hds) (kk := kk) (η := η) (ys := ys) (act := act) hdf hCa ha hact0 _ e0 e' he)
    (mtMom (ds := ds) (df := df) (N := N) (kk := kk) (act := act))
    (measurable_mtMom (ds := ds) (df := df) (N := N) (kk := kk) act hCa ha)
    (mtMom_bcvp (hds := hds) (df := df) (N := N) (kk := kk) act hCa ha)
  simp only [eval_selPE, eval_r1E] at h
  exact h

end Limit

end TensorEngine.Blocks
