/- Top-k selection and top-k gates as piecewise expressions (round 4, T10).

   * `topCnt r e` = #{e' : r_e < r_e'}, `topSet k r` = {e : topCnt r e < k} (the k largest logits when there are no
     ties), `selInd` its indicator. torch's `topk` agrees with `topSet` whenever the logits have no ties.
   * A gate family h A e r (the gate of expert e when the selected set is A): `normGate w` = w(r_e) / Σ_(a ∈ A) w(r_a)
     (w = exp: softmax over the selected logits, as `torch_ops.route(softmax(r), normalize=True)`; w = sigmoid:
     normalised sigmoid scores, DeepSeek-V3), `plainGate w` = w(r_e) (unnormalised, `route(sigmoid(r),
     normalize=False)`). Both are Lipschitz in r (`normGate_lip` for every positive w with log w Lipschitz).
   * The top-k gate as a piecewise expression: the selection is
     s_e = 1[k - 1/2 - Σ_(e' ≠ e) 1[r_e' - r_e > 0] > 0] (`selE`, exact for every r), and the gate is
     Σ_A χ_A(s) h A e r with χ_A(s) = Π_(a ∈ A) s_a Π_(a ∉ A) (1 - s_a) (`gateMix`, a pseudo-Lipschitz function of
     (s, r)), which equals h (topSet k r) e r (`gateMix_sel`). The only kinks are the steps 1[r_e' - r_e > 0] (no
     atom iff no ties) and the outer step, whose argument k - 1/2 - (integer) never vanishes. -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.SingleUse
import TensorEngine.Proofs.Blocks.MoeGroup

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX Programs.GenX.NonSmooth
open Limits (PseudoLipschitz)

lemma PLx.prod {n : ℕ} {ι : Type*} (s : Finset ι) {f : ι → (Fin n → ℝ) → ℝ} (hf : ∀ i ∈ s, PLx (f i)) :
    PLx (fun v => ∏ i ∈ s, f i v) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using PLx.const (n := n) 1
  | insert j s hj ih =>
      simp_rw [Finset.prod_insert hj]
      exact (hf j (Finset.mem_insert_self j s)).mul (ih fun i hi => hf i (Finset.mem_insert_of_mem hi))

lemma PLx.one_sub_coord {n : ℕ} (i : Fin n) : PLx (fun v : Fin n → ℝ => 1 - v i) := by
  have e : (fun v : Fin n → ℝ => 1 - v i) = fun v => 1 + (-1) * v i := by
    funext v
    ring
  rw [e]
  exact (PLx.const 1).add ((PLx.coord i).const_mul (-1))

/-! ### Top-k selection -/

variable {N : ℕ}

/-- The number of strictly larger logits. -/
def topCnt (r : Fin N → ℝ) (e : Fin N) : ℕ := (Finset.univ.filter fun e' => r e < r e').card

/-- The selected set: fewer than k strictly larger logits (the top k when there are no ties). -/
def topSet (k : ℕ) (r : Fin N → ℝ) : Finset (Fin N) := Finset.univ.filter fun e => topCnt r e < k

/-- The selection indicator. -/
def selInd (k : ℕ) (r : Fin N → ℝ) (e : Fin N) : ℝ := if e ∈ topSet k r then 1 else 0

/-- The indicator of "the selected set is A" as a polynomial in the selection indicators. -/
def chiA (A : Finset (Fin N)) (s : Fin N → ℝ) : ℝ := (∏ a ∈ A, s a) * ∏ a ∈ Aᶜ, (1 - s a)

lemma chiA_ind (A B : Finset (Fin N)) : chiA A (fun a => if a ∈ B then 1 else 0) = if A = B then 1 else 0 := by
  unfold chiA
  split_ifs with h
  · subst h
    rw [Finset.prod_eq_one (fun a ha => if_pos ha), Finset.prod_eq_one (fun a ha => by
      simp only [if_neg (Finset.mem_compl.1 ha)]; ring)]
    ring
  · by_cases hAB : A ⊆ B
    · obtain ⟨b, hbB, hbA⟩ : ∃ b ∈ B, b ∉ A := by
        by_contra hc
        push Not at hc
        exact h (Finset.Subset.antisymm hAB hc)
      rw [Finset.prod_eq_zero (i := b) (Finset.mem_compl.2 hbA) (by simp only [if_pos hbB]; ring), mul_zero]
    · obtain ⟨a, haA, haB⟩ := Finset.not_subset.1 hAB
      rw [Finset.prod_eq_zero haA (if_neg haB), zero_mul]

/-- The gate of expert e as a function of (selection indicators, logits). -/
def gateMix (h : Finset (Fin N) → Fin N → (Fin N → ℝ) → ℝ) (e : Fin N) (x : Fin (N + N) → ℝ) : ℝ :=
  ∑ A : Finset (Fin N), chiA A (fun a => x (Fin.castAdd N a)) * h A e (fun a => x (Fin.natAdd N a))

lemma gateMix_sel (h : Finset (Fin N) → Fin N → (Fin N → ℝ) → ℝ) (k : ℕ) (r : Fin N → ℝ) (e : Fin N) :
    gateMix h e (Fin.append (selInd k r) r) = h (topSet k r) e r := by
  unfold gateMix
  simp only [Fin.append_left, Fin.append_right, selInd, chiA_ind, ite_mul, one_mul, zero_mul]
  rw [Finset.sum_ite_eq']
  simp

lemma plx_gateMix (h : Finset (Fin N) → Fin N → (Fin N → ℝ) → ℝ)
    (hh : ∀ A e, ∃ C, ∀ r r', |h A e r - h A e r'| ≤ C * ‖r - r'‖) (e : Fin N) : PLx (gateMix h e) := by
  unfold gateMix
  refine PLx.sum _ fun A _ => PLx.mul ?_ ?_
  · unfold chiA
    exact (PLx.prod _ fun a _ => PLx.coord _).mul
      (PLx.prod _ fun a _ => PLx.one_sub_coord _)
  · obtain ⟨C, hC⟩ := hh A e
    exact PLx.comp_lip (g := h A e) (s := fun a x => x (Fin.natAdd N a)) C hC fun a => PLx.coord _

/-! ### Gate families -/

/-- Normalised gate: w(r_e) / Σ_(a ∈ A) w(r_a) on the selected set A (w = exp: softmax over the selected logits;
    w = sigmoid: normalised sigmoid scores). -/
def normGate (w : ℝ → ℝ) (A : Finset (Fin N)) (e : Fin N) (r : Fin N → ℝ) : ℝ :=
  if e ∈ A then w (r e) / ∑ a ∈ A, w (r a) else 0

/-- Unnormalised gate: w(r_e) on the selected set. -/
def plainGate (w : ℝ → ℝ) (A : Finset (Fin N)) (e : Fin N) (r : Fin N → ℝ) : ℝ :=
  if e ∈ A then w (r e) else 0

lemma w_le_exp {w : ℝ → ℝ} (hw : ∀ x, 0 < w x) {c : ℝ}
    (hlog : ∀ x y, |Real.log (w x) - Real.log (w y)| ≤ c * |x - y|) (x y : ℝ) :
    w x ≤ Real.exp (c * |x - y|) * w y := by
  have h1 : Real.log (w x) ≤ Real.log (w y) + c * |x - y| := by
    have := hlog x y
    linarith [le_abs_self (Real.log (w x) - Real.log (w y))]
  calc w x = Real.exp (Real.log (w x)) := (Real.exp_log (hw x)).symm
    _ ≤ Real.exp (Real.log (w y) + c * |x - y|) := Real.exp_le_exp.2 h1
    _ = Real.exp (c * |x - y|) * w y := by rw [Real.exp_add, Real.exp_log (hw y)]; ring

/-- Two numbers in [0, 1] within a factor e^x of each other differ by at most e x. -/
lemma ratio_bound {f f' x : ℝ} (hf0 : 0 ≤ f) (hf1 : f ≤ 1) (hf'0 : 0 ≤ f') (hf'1 : f' ≤ 1) (hx : 0 ≤ x)
    (h1 : f' ≤ Real.exp x * f) (h2 : f ≤ Real.exp x * f') : |f - f'| ≤ Real.exp 1 * x := by
  have he1 : 1 ≤ Real.exp 1 := by have := Real.add_one_le_exp 1; linarith
  rcases le_or_gt 1 x with hx1 | hx1
  · have : |f - f'| ≤ 1 := by rw [abs_le]; constructor <;> linarith
    nlinarith
  · have hA : Real.exp x - 1 ≤ x * Real.exp x := by
      have h3 := Real.add_one_le_exp (-x)
      have hpos := Real.exp_pos x
      have h4 : Real.exp (-x) * Real.exp x = 1 := by rw [← Real.exp_add]; simp
      nlinarith
    have hB : x * Real.exp x ≤ x * Real.exp 1 := mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 hx1.le) hx
    have hexp1 : 0 ≤ Real.exp x - 1 := by have := Real.add_one_le_exp x; linarith
    rw [abs_le]
    constructor
    · have h5 : (Real.exp x - 1) * f ≤ Real.exp x - 1 := by nlinarith
      nlinarith
    · have h5 : (Real.exp x - 1) * f' ≤ Real.exp x - 1 := by nlinarith
      nlinarith

/-- **The normalised gate is Lipschitz** for every positive score function w with log w c-Lipschitz. -/
lemma normGate_lip (w : ℝ → ℝ) (hw : ∀ x, 0 < w x) {c : ℝ} (hc : 0 ≤ c)
    (hlog : ∀ x y, |Real.log (w x) - Real.log (w y)| ≤ c * |x - y|) (A : Finset (Fin N)) (e : Fin N)
    (r r' : Fin N → ℝ) : |normGate w A e r - normGate w A e r'| ≤ Real.exp 1 * (2 * c) * ‖r - r'‖ := by
  unfold normGate
  split_ifs with he
  swap
  · simp only [sub_self, abs_zero]
    positivity
  set δ := ‖r - r'‖ with hδ
  have hcoord : ∀ a, |r a - r' a| ≤ δ := fun a => by
    have := norm_le_pi_norm (r - r') a
    simpa [Real.norm_eq_abs] using this
  set E := Real.exp (c * δ) with hE
  have hEpos : 0 < E := Real.exp_pos _
  have hup : ∀ a, w (r' a) ≤ E * w (r a) := fun a =>
    (w_le_exp hw hlog _ _).trans (mul_le_mul_of_nonneg_right (Real.exp_le_exp.2
      (mul_le_mul_of_nonneg_left (by rw [abs_sub_comm]; exact hcoord a) hc)) (hw _).le)
  have hdn : ∀ a, w (r a) ≤ E * w (r' a) := fun a =>
    (w_le_exp hw hlog _ _).trans (mul_le_mul_of_nonneg_right (Real.exp_le_exp.2
      (mul_le_mul_of_nonneg_left (hcoord a) hc)) (hw _).le)
  set Z := ∑ a ∈ A, w (r a) with hZdef
  set Z' := ∑ a ∈ A, w (r' a) with hZ'def
  have hZ : 0 < Z := Finset.sum_pos (fun a _ => hw _) ⟨e, he⟩
  have hZ' : 0 < Z' := Finset.sum_pos (fun a _ => hw _) ⟨e, he⟩
  have hZZ : Z' ≤ E * Z := by rw [Finset.mul_sum]; exact Finset.sum_le_sum fun a _ => hup a
  have hZZ' : Z ≤ E * Z' := by rw [Finset.mul_sum]; exact Finset.sum_le_sum fun a _ => hdn a
  have hwe : w (r e) ≤ Z := Finset.single_le_sum (f := fun a => w (r a)) (fun a _ => (hw _).le) he
  have hwe' : w (r' e) ≤ Z' := Finset.single_le_sum (f := fun a => w (r' a)) (fun a _ => (hw _).le) he
  have hE2 : Real.exp (2 * c * δ) = E * E := by rw [hE, ← Real.exp_add]; ring_nf
  have key : ∀ {u u' V V' : ℝ}, 0 < u → 0 < V → 0 < V' → u' ≤ E * u → V ≤ E * V' →
      u' / V' ≤ Real.exp (2 * c * δ) * (u / V) := by
    intro u u' V V' hu hV hV' h1 h2
    rw [hE2, div_le_iff₀ hV']
    calc u' ≤ E * u := h1
      _ = E * E * (u / V) * (V / E) := by field_simp
      _ ≤ E * E * (u / V) * V' := by
          gcongr
          rw [div_le_iff₀ hEpos]
          linarith
  have h1 := key (hw (r e)) hZ hZ' (hup e) hZZ'
  have h2 := key (hw (r' e)) hZ' hZ (hdn e) hZZ
  have hb := ratio_bound (div_nonneg (hw _).le hZ.le) ((div_le_one hZ).2 hwe) (div_nonneg (hw _).le hZ'.le)
    ((div_le_one hZ').2 hwe') (by positivity) h1 h2
  calc |w (r e) / Z - w (r' e) / Z'| ≤ Real.exp 1 * (2 * c * δ) := hb
    _ = Real.exp 1 * (2 * c) * δ := by ring

lemma plainGate_lip (w : ℝ → ℝ) {C : ℝ} (hC : 0 ≤ C) (hw : ∀ x y, |w x - w y| ≤ C * |x - y|)
    (A : Finset (Fin N)) (e : Fin N) (r r' : Fin N → ℝ) :
    |plainGate w A e r - plainGate w A e r'| ≤ C * ‖r - r'‖ := by
  unfold plainGate
  split_ifs
  · refine (hw _ _).trans (mul_le_mul_of_nonneg_left ?_ hC)
    have := norm_le_pi_norm (r - r') e
    simpa [Real.norm_eq_abs] using this
  · simp only [sub_self, abs_zero]
    positivity

/-- The logistic sigmoid. -/
def sigm (x : ℝ) : ℝ := 1 / (1 + Real.exp (-x))

lemma sigm_pos (x : ℝ) : 0 < sigm x := by unfold sigm; positivity

lemma log_one_add_exp_lip (x y : ℝ) (hxy : x ≤ y) :
    0 ≤ Real.log (1 + Real.exp (-x)) - Real.log (1 + Real.exp (-y)) ∧
      Real.log (1 + Real.exp (-x)) - Real.log (1 + Real.exp (-y)) ≤ y - x := by
  have hpy : 0 < 1 + Real.exp (-y) := by positivity
  constructor
  · have : 1 + Real.exp (-y) ≤ 1 + Real.exp (-x) := by
      have := Real.exp_le_exp.2 (neg_le_neg hxy)
      linarith
    linarith [Real.log_le_log hpy this]
  · have h1 : 1 + Real.exp (-x) ≤ Real.exp (y - x) * (1 + Real.exp (-y)) := by
      have h2 : Real.exp (y - x) * Real.exp (-y) = Real.exp (-x) := by rw [← Real.exp_add]; ring_nf
      have h3 : 1 ≤ Real.exp (y - x) := Real.one_le_exp (by linarith)
      nlinarith
    have h4 := Real.log_le_log (by positivity) h1
    rw [Real.log_mul (Real.exp_pos _).ne' hpy.ne', Real.log_exp] at h4
    linarith

/-- log sigmoid is 1-Lipschitz. -/
lemma log_sigm_lip (x y : ℝ) : |Real.log (sigm x) - Real.log (sigm y)| ≤ 1 * |x - y| := by
  have e : ∀ z, Real.log (sigm z) = - Real.log (1 + Real.exp (-z)) := fun z => by
    unfold sigm
    rw [one_div, Real.log_inv]
  rw [e, e, one_mul]
  rcases le_total x y with h | h
  · obtain ⟨h1, h2⟩ := log_one_add_exp_lip x y h
    rw [abs_le, abs_of_nonpos (by linarith)]
    constructor <;> linarith
  · obtain ⟨h1, h2⟩ := log_one_add_exp_lip y x h
    rw [abs_le, abs_of_nonneg (by linarith)]
    constructor <;> linarith

lemma log_exp_lip (x y : ℝ) : |Real.log (Real.exp x) - Real.log (Real.exp y)| ≤ 1 * |x - y| := by
  rw [Real.log_exp, Real.log_exp, one_mul]

/-! ### The top-k gate as a piecewise expression -/

/-- A function node over the variables. -/
def fnE {d : ℕ} (g : (Fin d → ℝ) → ℝ) : PExpr d := .comp g PExpr.var

lemma wf_fnE {d : ℕ} {g : (Fin d → ℝ) → ℝ} (hg : PLx g) : (fnE g).WF := ⟨hg, fun _ => trivial⟩

lemma noKink_fnE {d : ℕ} {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (u : Ω → Fin d → ℝ)
    (g : (Fin d → ℝ) → ℝ) : (fnE g).NoKinkAtom μ u := fun _ => trivial

/-- The selection indicator of expert e from the logits lg (functions of the variables):
    1[k - 1/2 - Σ_(e' ≠ e) 1[lg_e' - lg_e > 0] > 0]. -/
def selE {d : ℕ} (k : ℕ) (lg : Fin N → (Fin d → ℝ) → ℝ) (e : Fin N) : PExpr d :=
  .step (.comp (fun c : Fin N → ℝ => ((k : ℝ) - 1 / 2) + (-1) * ∑ e' ∈ Finset.univ, c e')
    (fun e' => if e' = e then zeroE else .step (fnE (fun v => lg e' v + (-1) * lg e v))))

/-- The top-k gate of expert e (gate family h) from the logits lg. -/
def gateE {d : ℕ} (k : ℕ) (h : Finset (Fin N) → Fin N → (Fin N → ℝ) → ℝ) (lg : Fin N → (Fin d → ℝ) → ℝ)
    (e : Fin N) : PExpr d :=
  .comp (gateMix h e) (Fin.append (fun a => selE k lg a) (fun a => fnE (lg a)))

lemma heav_diff (x y : ℝ) : heav (y + (-1) * x) = if x < y then 1 else 0 := by
  unfold heav
  by_cases h : x < y
  · rw [if_pos h, if_pos (by linarith)]
  · rw [if_neg h, if_neg (by linarith)]

lemma sum_steps_cnt (r : Fin N → ℝ) (e : Fin N) :
    (∑ e', if e' = e then (0 : ℝ) else heav (r e' + (-1) * r e)) = (topCnt r e : ℝ) := by
  have : ∀ e', (if e' = e then (0 : ℝ) else heav (r e' + (-1) * r e)) = if r e < r e' then 1 else 0 := by
    intro e'
    by_cases h : e' = e
    · subst h
      simp
    · rw [if_neg h, heav_diff]
  simp_rw [this]
  rw [Finset.sum_boole]
  rfl

lemma heav_half (k t : ℕ) : heav (((k : ℝ) - 1 / 2) + (-1) * t) = if t < k then 1 else 0 := by
  unfold heav
  by_cases h : t < k
  · rw [if_pos h, if_pos]
    have : (t : ℝ) + 1 ≤ k := by exact_mod_cast h
    linarith
  · rw [if_neg h, if_neg]
    have : (k : ℝ) ≤ t := by exact_mod_cast (not_lt.1 h)
    linarith

lemma half_ne (k t : ℕ) : ((k : ℝ) - 1 / 2) + (-1) * t ≠ 0 := by
  intro h
  have h2 : (2 * k : ℝ) = 2 * t + 1 := by linarith
  have h3 : 2 * k = 2 * t + 1 := by exact_mod_cast h2
  omega

lemma eval_selE_inner {d : ℕ} (k : ℕ) (lg : Fin N → (Fin d → ℝ) → ℝ) (e : Fin N) (v : Fin d → ℝ) :
    (PExpr.comp (fun c : Fin N → ℝ => ((k : ℝ) - 1 / 2) + (-1) * ∑ e' ∈ Finset.univ, c e')
      (fun e' => if e' = e then zeroE else .step (fnE (fun v => lg e' v + (-1) * lg e v)))).eval v
      = ((k : ℝ) - 1 / 2) + (-1) * (topCnt (fun a => lg a v) e : ℝ) := by
  simp only [PExpr.eval]
  rw [← sum_steps_cnt (fun a => lg a v) e]
  congr 2
  refine Finset.sum_congr rfl fun e' _ => ?_
  by_cases h : e' = e
  · simp only [if_pos h]
    rfl
  · simp only [if_neg h]
    rfl

lemma eval_selE {d : ℕ} (k : ℕ) (lg : Fin N → (Fin d → ℝ) → ℝ) (e : Fin N) (v : Fin d → ℝ) :
    (selE k lg e).eval v = selInd k (fun a => lg a v) e := by
  show heav (PExpr.eval _ v) = _
  rw [eval_selE_inner, heav_half]
  simp [selInd, topSet]

lemma eval_gateE {d : ℕ} (k : ℕ) (h : Finset (Fin N) → Fin N → (Fin N → ℝ) → ℝ) (lg : Fin N → (Fin d → ℝ) → ℝ)
    (e : Fin N) (v : Fin d → ℝ) :
    (gateE k h lg e).eval v = h (topSet k (fun a => lg a v)) e (fun a => lg a v) := by
  rw [← gateMix_sel h k (fun a => lg a v) e]
  show gateMix h e (fun i => (Fin.append (fun a => selE k lg a) (fun a => fnE (lg a)) i).eval v) = _
  congr 1
  funext i
  refine Fin.addCases (fun a => ?_) (fun a => ?_) i
  · simp only [Fin.append_left, eval_selE]
  · simp only [Fin.append_right]
    rfl

lemma wf_selE {d : ℕ} (k : ℕ) {lg : Fin N → (Fin d → ℝ) → ℝ} (hlg : ∀ e, PLx (lg e)) (e : Fin N) :
    (selE k lg e).WF := by
  refine ⟨(PLx.const _).add ((PLx.sum _ fun i _ => PLx.coord i).const_mul (-1)), fun e' => ?_⟩
  by_cases h : e' = e
  · simp only [if_pos h]
    exact wf_zeroE
  · simp only [if_neg h]
    exact wf_fnE ((hlg e').add ((hlg e).const_mul (-1)))

lemma wf_gateE {d : ℕ} (k : ℕ) {h : Finset (Fin N) → Fin N → (Fin N → ℝ) → ℝ}
    (hh : ∀ A e, ∃ C, ∀ r r', |h A e r - h A e r'| ≤ C * ‖r - r'‖) {lg : Fin N → (Fin d → ℝ) → ℝ}
    (hlg : ∀ e, PLx (lg e)) (e : Fin N) : (gateE k h lg e).WF := by
  refine ⟨plx_gateMix h hh e, fun i => ?_⟩
  refine Fin.addCases (fun a => ?_) (fun a => ?_) i
  · simp only [Fin.append_left]
    exact wf_selE k hlg a
  · simp only [Fin.append_right]
    exact wf_fnE (hlg a)

/-- The kinks of the selection are the ties: no atom when no two logits tie with positive probability. -/
lemma noKink_selE {d : ℕ} {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (u : Ω → Fin d → ℝ) (k : ℕ)
    (lg : Fin N → (Fin d → ℝ) → ℝ) (e : Fin N)
    (hties : ∀ e', e' ≠ e → μ {ω | lg e' (u ω) + (-1) * lg e (u ω) = 0} = 0) :
    (selE k lg e).NoKinkAtom μ u := by
  refine ⟨fun e' => ?_, ?_⟩
  · by_cases h : e' = e
    · simp only [if_pos h]
      exact noKink_zeroE _ _
    · simp only [if_neg h]
      exact ⟨noKink_fnE _ _ _, hties e' h⟩
  · have : {ω | (PExpr.comp (fun c : Fin N → ℝ => ((k : ℝ) - 1 / 2) + (-1) * ∑ e' ∈ Finset.univ, c e')
        (fun e' => if e' = e then zeroE else .step (fnE (fun v => lg e' v + (-1) * lg e v)))).eval (u ω) = 0}
        = ∅ := by
      ext ω
      simp only [Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false]
      rw [eval_selE_inner]
      exact half_ne _ _
    rw [this, measure_empty]

lemma noKink_gateE {d : ℕ} {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (u : Ω → Fin d → ℝ) (k : ℕ)
    (h : Finset (Fin N) → Fin N → (Fin N → ℝ) → ℝ) (lg : Fin N → (Fin d → ℝ) → ℝ) (e : Fin N)
    (hties : ∀ a e', e' ≠ a → μ {ω | lg e' (u ω) + (-1) * lg a (u ω) = 0} = 0) :
    (gateE k h lg e).NoKinkAtom μ u := by
  intro i
  refine Fin.addCases (fun a => ?_) (fun a => ?_) i
  · simp only [Fin.append_left]
    exact noKink_selE μ u k lg a (hties a)
  · simp only [Fin.append_right]
    exact noKink_fnE _ _ _

/-- A strict maximum is selected (no larger logit). -/
lemma topCnt_of_max {r : Fin N → ℝ} {e0 : Fin N} (h : ∀ e, e ≠ e0 → r e < r e0) : topCnt r e0 = 0 := by
  unfold topCnt
  rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
  intro e _ hlt
  by_cases he : e = e0
  · subst he
    exact lt_irrefl _ hlt
  · exact lt_asymm hlt (h e he)

/-- A strict minimum has N - 1 larger logits. -/
lemma topCnt_of_min {r : Fin N → ℝ} {e0 : Fin N} (h : ∀ e, e ≠ e0 → r e0 < r e) : topCnt r e0 = N - 1 := by
  unfold topCnt
  have : (Finset.univ.filter fun e' => r e0 < r e') = Finset.univ.erase e0 := by
    ext e
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_erase, and_true]
    constructor
    · intro hlt he
      subst he
      exact lt_irrefl _ hlt
    · exact h e
  rw [this, Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_univ, Fintype.card_fin]

lemma selInd_of_max {k : ℕ} (hk : 1 ≤ k) {r : Fin N → ℝ} {e0 : Fin N} (h : ∀ e, e ≠ e0 → r e < r e0) :
    selInd k r e0 = 1 := by
  simp only [selInd, topSet, Finset.mem_filter, Finset.mem_univ, true_and, topCnt_of_max h]
  rw [if_pos (by omega)]

lemma selInd_of_min {k : ℕ} (hk : k ≤ N - 1) {r : Fin N → ℝ} {e0 : Fin N} (h : ∀ e, e ≠ e0 → r e0 < r e) :
    selInd k r e0 = 0 := by
  simp only [selInd, topSet, Finset.mem_filter, Finset.mem_univ, true_and, topCnt_of_min h]
  rw [if_neg (by omega)]

lemma selInd_mem (k : ℕ) (r : Fin N → ℝ) (e : Fin N) : 0 ≤ selInd k r e ∧ selInd k r e ≤ 1 := by
  unfold selInd
  split_ifs <;> norm_num

end TensorEngine.Blocks
