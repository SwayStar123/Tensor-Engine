import TensorEngine.Core.Transition
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Sigmoid
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Module

namespace TensorEngine.Core.Transition
noncomputable section

abbrev Vec (d : ℕ) := EuclideanSpace ℝ (Fin d)
abbrev Trace (d : ℕ) := ℕ → Vec d → Vec d

variable {d : ℕ}

def fill (a : ℝ) : Vec d := WithLp.toLp 2 (fun _ => a)
def point (g : ℝ → ℝ) (x : Vec d) : Vec d := WithLp.toLp 2 (fun i => g (x i))
def diag (g x : Vec d) : Vec d := WithLp.toLp 2 (fun i => g i * x i)
def total (x : Vec d) : Vec d := fill (∑ i, x i)

def InBand (y : Vec d) (l h : ℚ) : Prop := ∀ i, (l : ℝ) ≤ y i ∧ y i ≤ (h : ℝ)
def Flat (y : Vec d) : Prop := ∃ a, y = fill a

/-- At fixed coordinates off the active label: the step's real node equations,
    with absent coordinates broadcast. Unknown nodes are unconstrained. -/
def Equation (v : Trace d) (f : Vec d → Vec d) : Op → Prop
  | .unknown => True
  | .state => f = id
  | .slot flat unit band =>
    (∀ x, f x = f 0) ∧ (flat → Flat (f 0)) ∧ (unit → ‖f 0‖ ≤ 1) ∧
      ∀ l h, band = some (l,h) → InBand (f 0) l h
  | .literal q => f = fun _ => fill q
  | .alias i => f = v i
  | .permute i => ∃ σ : Equiv.Perm (Fin d), ∀ x j, f x j = v i x (σ j)
  | .select g i j => ∀ x l, f x l = if v g x l = 0 then v j x l else v i x l
  | .sigmoid i => f = fun x => point Real.sigmoid (v i x)
  | .tanh i => f = fun x => point Real.tanh (v i x)
  | .neg i => f = fun x => -v i x
  | .square i => f = fun x => diag (v i x) (v i x)
  | .sum i => f = fun x => total (v i x)
  | .invRoot i => f = fun x => point (fun z => 1 / Real.sqrt z) (v i x)
  | .add i j => f = fun x => v i x + v j x
  | .sub i j => f = fun x => v i x - v j x
  | .mul i j => f = fun x => diag (v i x) (v j x)
  | .dot i j => f = fun x => total (diag (v i x) (v j x))

def Executes (b : Body) (v : Trace d) : Prop :=
  ∀ i op, b.ops.toList[i]? = some op → Equation v (v i) op

/-- The linear map and offset are fixed before the incoming state is chosen. -/
def Cap (f : Vec d → Vec d) (r : ℝ) : Prop :=
  0 ≤ r ∧ ∃ A : Vec d →ₗ[ℝ] Vec d, (∀ x, f x = A x + f 0) ∧ ∀ x, ‖A x‖ ≤ r * ‖x‖

variable {f g : Vec d → Vec d} {r s : ℝ}

private lemma constant (h : ∀ x, f x = f 0) : Cap f 0 :=
  ⟨le_rfl, 0, fun x => by simpa using h x, by simp⟩

private lemma Cap.add (hf : Cap f r) (hg : Cap g s) : Cap (fun x => f x + g x) (r+s) := by
  obtain ⟨hr, A, ha, hA⟩ := hf
  obtain ⟨hs, B, hb, hB⟩ := hg
  refine ⟨add_nonneg hr hs, A+B, fun x => ?_, fun x => ?_⟩
  · dsimp only
    rw [ha x, hb x, LinearMap.add_apply]
    abel
  · rw [add_mul]
    exact (norm_add_le _ _).trans (add_le_add (hA x) (hB x))

private lemma Cap.neg (hf : Cap f r) : Cap (fun x => -f x) r := by
  obtain ⟨hr, A, ha, hA⟩ := hf
  refine ⟨hr, -A, fun x => ?_, fun x => ?_⟩
  · dsimp only
    rw [ha x, LinearMap.neg_apply, neg_add]
  · simpa using hA x

private lemma Cap.mono (hf : Cap f r) (le : r ≤ s) : Cap f s := by
  obtain ⟨hr, A, ha, hA⟩ := hf
  exact ⟨hr.trans le, A, ha, fun x => (hA x).trans (mul_le_mul_of_nonneg_right le (norm_nonneg _))⟩

private lemma Cap.after (hf : Cap f r) (B : Vec d →ₗ[ℝ] Vec d)
    (hs : 0 ≤ s) (hB : ∀ x, ‖B x‖ ≤ s * ‖x‖) : Cap (fun x => B (f x)) (s*r) := by
  obtain ⟨hr, A, ha, hA⟩ := hf
  refine ⟨mul_nonneg hs hr, B.comp A, fun x => ?_, fun x => ?_⟩
  · dsimp only
    rw [ha x, map_add, LinearMap.comp_apply]
  · rw [mul_assoc]
    exact (hB _).trans (mul_le_mul_of_nonneg_left (hA x) hs)

private lemma Cap.smul (hf : Cap f r) (c : ℝ) (hc : 0 ≤ c) :
    Cap (fun x => c • f x) (c*r) := by
  refine hf.after (c • LinearMap.id) hc ?_
  intro x
  simp [norm_smul, abs_of_nonneg hc]

private lemma Cap.permute (hf : Cap f r) (σ : Equiv.Perm (Fin d))
    (h : ∀ x i, g x i = f x (σ i)) : Cap g r := by
  let P : Vec d →ₗ[ℝ] Vec d := {
    toFun := fun x => WithLp.toLp 2 (fun i => x (σ i))
    map_add' := by intros; rfl
    map_smul' := by intros; rfl }
  rw [show g = fun x => P (f x) by ext; apply h, ← one_mul r]
  apply hf.after P zero_le_one
  intro x
  rw [one_mul, ← sq_le_sq₀ (norm_nonneg _) (norm_nonneg _),
      EuclideanSpace.real_norm_sq_eq, EuclideanSpace.real_norm_sq_eq]
  exact le_of_eq (Equiv.sum_comp σ fun i => x i ^ 2)

private lemma Cap.diagonal [NeZero d] (hf : Cap f r) (y : Vec d) {l h : ℚ}
    (hy : InBand y l h) : Cap (fun x => diag y (f x)) (↑(max (-l) h) * r) := by
  push_cast
  let B : Vec d →ₗ[ℝ] Vec d := {
    toFun := diag y
    map_add' := by intros; ext; exact mul_add _ _ _
    map_smul' := by intros; ext; simp [diag, mul_left_comm] }
  have hy' (i) : |y i| ≤ max (-(l : ℝ)) h :=
    abs_le.mpr ⟨neg_le.mp ((neg_le_neg (hy i).1).trans (le_max_left _ _)),
      (hy i).2.trans (le_max_right _ _)⟩
  have hn := (abs_nonneg _).trans (hy' 0)
  apply hf.after B hn
  intro x
  rw [← sq_le_sq₀ (norm_nonneg _) (mul_nonneg hn (norm_nonneg _)), mul_pow,
    EuclideanSpace.real_norm_sq_eq, EuclideanSpace.real_norm_sq_eq, Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  change (y i * x i)^2 ≤ _
  rw [mul_pow]
  exact mul_le_mul_of_nonneg_right (by simpa using pow_le_pow_left₀ (abs_nonneg _) (hy' i) 2) (sq_nonneg _)

private lemma Cap.erase (hf : Cap f r) (k : Vec d) (β : ℝ)
    (hk : ‖k‖ ≤ 1) (hl : 0 ≤ β) (hu : β ≤ 2) :
    Cap (fun x => f x - (β * inner ℝ k (f x)) • k) r := by
  let B : Vec d →ₗ[ℝ] Vec d := {
    toFun := fun x => x - (β * inner ℝ k x) • k
    map_add' := by intros; rw [inner_add_right]; module
    map_smul' := by intros; rw [real_inner_smul_right, RingHom.id_apply]; module }
  rw [← one_mul r]
  apply hf.after B zero_le_one
  intro x
  rw [one_mul, ← sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)]
  change ‖x - (β * inner ℝ k x) • k‖ ^ 2 ≤ _
  rw [norm_sub_sq_real, norm_smul, Real.norm_eq_abs, real_inner_smul_right,
    real_inner_comm k x, mul_pow, sq_abs]
  have h : β * ‖k‖ ^ 2 ≤ 2 := (mul_le_of_le_one_right hl
    (pow_le_one₀ (norm_nonneg _) hk)).trans hu
  linarith [mul_nonneg (mul_nonneg hl (sub_nonneg.mpr h)) (sq_nonneg (inner ℝ k x))]

variable {v : Trace d} {i j : Nat}

def Detail (v : Trace d) (y : Vec d) : Data → Prop
  | .raw f => f → Flat y
  | .band f l h => (f → Flat y) ∧ InBand y l h
  | .square a => y = diag (v a 0) (v a 0)
  | .energy a pos => ∀ i, ‖v a 0‖ ^ 2 ≤ y i ∧ (pos → 0 < y i)
  | .inverse a => ∀ i, 0 ≤ y i ∧ y i * ‖v a 0‖ ≤ 1
  | .unit => ‖y‖ ≤ 1
  | .complement a => ∃ c : ℝ, v a 0 = fill c ∧ 0 ≤ c ∧ c ≤ 1 ∧ y = fill (1-c)
  | .scaled k => ∃ β : ℝ, 0 ≤ β ∧ β ≤ 2 ∧ y = β • v k 0

def Holds (v : Trace d) (f : Vec d → Vec d) : Fact → Prop
  | .unknown => True
  | .fixed a => (∀ x, f x = f 0) ∧ Detail v (f 0) a
  | .affine r => Cap f r
  | .part a flip r => 0 ≤ (r : ℝ) ∧ ∃ c : ℝ, v a 0 = fill c ∧ 0 ≤ c ∧ c ≤ 1 ∧
      Cap f ((if flip then 1-c else c) * r)
  | .probe k b => ‖v k 0‖ ≤ 1 ∧ ∀ x, f x = fill (inner ℝ (v k 0) (v b x))
  | .rank b => ∃ (k : Vec d) (β : ℝ), ‖k‖ ≤ 1 ∧ 0 ≤ β ∧ β ≤ 2 ∧
      ∀ x, f x = (β * inner ℝ k (v b x)) • k

private lemma diag_comm (x y : Vec d) : diag x y = diag y x := by
  ext i
  exact mul_comm _ _

private lemma diag_fill (x : Vec d) (c : ℝ) : diag (fill c) x = c • x := rfl

private lemma inner_sum (x y : Vec d) : total (diag x y) = fill (inner ℝ x y) := by
  simp [total, diag, PiLp.inner_apply, mul_comm]

private lemma normalized (y z : Vec d) (h : ∀ i, 0 ≤ y i ∧ y i * ‖z‖ ≤ 1) :
    ‖diag y z‖ ≤ 1 := by
  by_cases hz : z = 0
  · have : diag y z = 0 := by ext; simp [diag, hz]
    simp [this]
  have hp := norm_pos_iff.mpr hz
  rw [← sq_le_sq₀ (norm_nonneg _) zero_le_one]
  apply le_of_mul_le_mul_right _ (pow_pos hp 2)
  rw [EuclideanSpace.real_norm_sq_eq, Finset.sum_mul, one_pow, one_mul]
  calc
    _ ≤ ∑ i, (z i)^2 := by
      refine Finset.sum_le_sum fun i _ => ?_
      change (y i * z i)^2 * ‖z‖^2 ≤ _
      rw [← mul_pow, mul_right_comm, mul_pow]
      exact mul_le_of_le_one_left (sq_nonneg _)
        (pow_le_one₀ (mul_nonneg (h i).1 hp.le) (h i).2)
    _ = _ := (EuclideanSpace.real_norm_sq_eq z).symm

private lemma Detail.flat {a : Data} {y : Vec d} (h : Detail v y a) (hf : a.flat) : Flat y := by
  cases a <;> simp only [Data.flat, Detail, Bool.false_eq_true] at *
  all_goals first | contradiction | exact h hf | exact h.1 hf

private lemma Detail.sum {a : Data} {y : Vec d} (h : Detail v y a) :
    Holds v (fun _ => total y) (reduce (.fixed a)) := by
  cases a <;> try exact ⟨fun _ => rfl, fun _ => ⟨_, rfl⟩⟩
  rename_i i
  change y = _ at h
  subst y
  refine ⟨fun _ => rfl, fun j => ?_⟩
  rw [EuclideanSpace.real_norm_sq_eq]
  simp [total, fill, diag, sq]

private lemma Detail.inverse {y : Vec d} (h : Detail v y (.energy i true)) :
    Detail v (point (fun z => 1 / Real.sqrt z) y) (.inverse i) := by
  intro j
  change 0 ≤ 1 / Real.sqrt (y j) ∧ 1 / Real.sqrt (y j) * ‖v i 0‖ ≤ 1
  refine ⟨by positivity, ?_⟩
  have hn := Real.sqrt_le_sqrt (h j).1
  rw [Real.sqrt_sq (norm_nonneg _)] at hn
  exact (mul_le_mul_of_nonneg_left hn (by positivity : 0 ≤ 1 / Real.sqrt (y j))).trans
    (by rw [one_div]; exact inv_mul_le_one)

private lemma Detail.add {x y : Vec d} {a b : Data} (ha : Detail v x a) (hb : Detail v y b) :
    Detail v (x + y) (fixedAdd a b) := by
  unfold fixedAdd
  split <;> try split
  all_goals try exact fun h => by contradiction
  all_goals
    rename_i h
    have hl : (0 : ℝ) < _ := Rat.cast_pos.mpr h
    intro i
    first
    | have h1 := (ha i).1
      have h2 := hl.trans_le (hb.2 i).1
      exact ⟨h1.trans (le_add_of_nonneg_right h2.le), fun _ => add_pos_of_nonneg_of_pos
        ((sq_nonneg _).trans h1) h2⟩
    | have h1 := (hb i).1
      have h2 := hl.trans_le (ha.2 i).1
      exact ⟨h1.trans (le_add_of_nonneg_left h2.le), fun _ => add_pos_of_pos_of_nonneg h2
        ((sq_nonneg _).trans h1)⟩

private lemma scaled [NeZero d] {l h : ℚ} {y : Vec d} (hy : Detail v y (.band true l h))
    (ok : 0 ≤ l ∧ h ≤ 2) : Detail v (diag y (v j 0)) (.scaled j) := by
  obtain ⟨hf, hb⟩ := hy
  obtain ⟨c, rfl⟩ := hf rfl
  have p : (l : ℝ) ≤ c ∧ c ≤ (h : ℝ) := hb 0
  exact ⟨c, le_trans (by exact_mod_cast ok.1) p.1, p.2.trans (by exact_mod_cast ok.2), rfl⟩

private lemma Detail.mul [NeZero d] {a b : Data} (ha : Detail v (v i 0) a) (hb : Detail v (v j 0) b) :
    Detail v (diag (v i 0) (v j 0)) (fixedMul i j a b) := by
  unfold fixedMul
  split <;> try split
  all_goals try exact fun h => by contradiction
  all_goals subst_vars
  · exact normalized _ _ ha
  · rw [diag_comm]
    exact normalized _ _ hb
  · exact scaled ha (by assumption)
  · rw [diag_comm]
    exact scaled hb (by assumption)

variable {a b : Fact}

private lemma Holds.forget (h : Holds v f a) : Holds v f a.forget := by
  cases a <;> try exact h
  obtain ⟨hr, c, _, hl, hu, hc⟩ := h
  exact hc.mono (mul_le_of_le_one_left hr (by split <;> linarith))

private lemma Holds.radius (h : Holds v f a) {q : ℚ} (hq : a.radius = some q) : Cap f q := by
  cases a <;> simp [Fact.radius] at hq <;> subst q
  · simpa using constant h.1
  · exact h
  · exact h.forget

private lemma Holds.plus (ha : Holds v f a) (hb : Holds v g b) :
    Holds v (fun x => f x + g x) (plus a b) := by
  unfold Transition.plus
  split
  · exact ⟨fun x => congrArg₂ (· + ·) (ha.1 x) (hb.1 x), ha.2.add hb.2⟩
  split
  · rename_i h1 h2
    simpa only [Holds, Rat.cast_add] using (ha.radius h1).add (hb.radius h2)
  · trivial

private lemma Holds.mix [NeZero d] (ha : Holds v f a) (hb : Holds v g b) :
    Holds v (fun x => f x + g x) (mix a b) := by
  unfold Transition.mix
  split
  · split
    · rename_i i left r j right s h
      obtain ⟨rfl, ne⟩ := h
      obtain ⟨_, c, hc, hl, hu, hf⟩ := ha
      obtain ⟨_, c', hc', _, _, hg⟩ := hb
      have eq : c = c' := congrArg (fun z : Vec d => z 0) (hc.symm.trans hc')
      subst c'
      simp only [Holds, Rat.cast_max]
      apply (hf.add hg).mono
      have h₁ := mul_le_mul_of_nonneg_left (le_max_left (r : ℝ) s) hl
      have h₂ := mul_le_mul_of_nonneg_left (le_max_right (r : ℝ) s) (sub_nonneg.mpr hu)
      have h₃ := mul_le_mul_of_nonneg_left (le_max_left (r : ℝ) s) (sub_nonneg.mpr hu)
      have h₄ := mul_le_mul_of_nonneg_left (le_max_right (r : ℝ) s) hl
      cases left <;> cases right <;> try contradiction
      · exact (add_le_add h₁ h₂).trans (le_of_eq (by ring))
      · exact (add_le_add h₃ h₄).trans (le_of_eq (by ring))
    · exact ha.plus hb
  · exact ha.plus hb

private lemma Holds.neg (ha : Holds v f a) : Holds v (fun x => -f x) (neg a) := by
  cases a <;> try trivial
  · exact ⟨fun x => congrArg Neg.neg (ha.1 x), fun h => by contradiction⟩
  · exact Cap.neg ha

private lemma Holds.minus [NeZero d] (ha : Holds v (v i) a) (hb : Holds v (v j) b) :
    Holds v (fun x => v i x - v j x) (minus i j a b) := by
  unfold Transition.minus
  split
  · obtain ⟨hf, _, h1⟩ := ha
    obtain ⟨hg, hflat, h2⟩ := hb
    have fixed := fun x => congrArg₂ (· - ·) (hf x) (hg x)
    split
    · rename_i h
      obtain ⟨rfl, rfl, hl, hu⟩ := h
      obtain ⟨c, hc⟩ := hflat rfl
      have p := h2 0
      rw [hc] at p
      refine ⟨fixed, c, hc, le_trans (by exact_mod_cast hl) p.1, p.2.trans (by simpa using (Rat.cast_le (K := ℝ)).mpr hu), ?_⟩
      dsimp only
      rw [hc]
      ext l
      exact congrArg (· - c) (by simpa using le_antisymm (h1 l).2 (h1 l).1)
    · exact ⟨fixed, fun h => by contradiction⟩
  · split
    · subst_vars
      obtain ⟨k, β, hk, hl, hu, he⟩ := hb
      simp_rw [he]
      exact Cap.erase ha k β hk hl hu
    · trivial
  · simpa only [sub_eq_add_neg] using ha.plus hb.neg

private lemma Holds.scale [NeZero d] {u : Data} (ha : Holds v (v i) (.fixed u)) (hb : Holds v g b) :
    Holds v (fun x => diag (v i x) (g x)) (scale i u b) := by
  obtain ⟨hf, hu⟩ := ha
  have he : (fun x => diag (v i x) (g x)) = fun x => diag (v i 0) (g x) :=
    funext fun x => congrArg (diag · (g x)) (hf x)
  rw [he]
  unfold Transition.scale
  split
  · split
    · rename_i h
      obtain ⟨rfl, rfl, rfl⟩ := h
      obtain ⟨c, hc⟩ := hu.1 rfl
      have bounds := hu.2 0
      rw [hc] at bounds
      have h : 0 ≤ c ∧ c ≤ 1 := by simpa [fill] using bounds
      rw [hc]
      exact ⟨(show Cap g _ from hb).1, c, hc, h.1, h.2, Cap.smul hb c h.1⟩
    · simp only [Holds, Rat.cast_mul]
      exact Cap.diagonal hb _ hu.2
  · obtain ⟨c, hc, hl, hh, hw⟩ := hu
    rw [hw]
    exact ⟨(show Cap g _ from hb).1, c, hc, hl, hh, Cap.smul hb _ (sub_nonneg.mpr hh)⟩
  · split
    · subst_vars
      obtain ⟨hk, hp⟩ := hb
      refine ⟨_, 1, hk, by norm_num, by norm_num, fun x => ?_⟩
      simp only [hp, one_mul]
      rw [diag_comm, diag_fill]
    · trivial
  · split
    · subst_vars
      obtain ⟨hk, hp⟩ := hb
      obtain ⟨β, hl, hh, hw⟩ := hu
      refine ⟨_, β, hk, hl, hh, fun x => ?_⟩
      simp only [hp, hw]
      rw [diag_comm, diag_fill, smul_smul, mul_comm]
    · trivial
  · trivial

private lemma Holds.times [NeZero d] (ha : Holds v (v i) a) (hb : Holds v (v j) b) :
    Holds v (fun x => diag (v i x) (v j x)) (times i j a b) := by
  unfold Transition.times
  split
  · exact ⟨fun x => congrArg₂ diag (ha.1 x) (hb.1 x), ha.2.mul hb.2⟩
  · exact ha.scale hb
  · simp_rw [show ∀ x, diag (v i x) (v j x) = diag (v j x) (v i x) from fun _ => diag_comm _ _]
    exact hb.scale ha
  · trivial

private lemma Holds.dot (ha : Holds v (v i) a) (hb : Holds v (v j) b) :
    Holds v (fun x => total (diag (v i x) (v j x))) (dot i j a b) := by
  unfold Transition.dot
  split
  · exact ⟨fun x => congrArg total (congrArg₂ diag (ha.1 x) (hb.1 x)), fun _ => ⟨_, rfl⟩⟩
  · refine ⟨ha.2, fun x => ?_⟩
    simp only [inner_sum, ha.1 x]
  · refine ⟨hb.2, fun x => ?_⟩
    simp only [inner_sum, hb.1 x, real_inner_comm (v j 0)]
  · trivial

private lemma gate_sound {a : Data} {l h : ℚ} (φ : ℝ → ℝ)
    (bounds : ∀ t, (l : ℝ) ≤ φ t ∧ φ t ≤ (h : ℝ)) (hf : Holds v f (.fixed a)) :
    Holds v (fun x => point φ (f x)) (.fixed (.band a.flat l h)) := by
  refine ⟨fun x => congrArg _ (hf.1 x), fun h => ?_, fun _ => bounds _⟩
  obtain ⟨c, he⟩ := hf.2.flat h
  exact ⟨φ c, congrArg (point φ) he⟩

private lemma step_sound [NeZero d] (get : Nat → Fact) (op : Op) (h : Equation v f op)
    (prev : ∀ i, Holds v (v i) (get i)) : Holds v f (step get op) := by
  cases op <;> simp only [Equation, step] at * <;> try subst f
  case unknown => trivial
  case state =>
    simp only [Holds, Rat.cast_one]
    exact ⟨zero_le_one, LinearMap.id, by simp, by simp⟩
  case slot flat unit band =>
    obtain ⟨hf, hu, hk, hb⟩ := h
    refine ⟨hf, ?_⟩
    unfold slot
    split
    · exact hk (by assumption)
    · split
      · exact hu
      · exact ⟨hu, hb _ _ rfl⟩
  case literal => exact ⟨fun _ => rfl, fun _ => ⟨_, rfl⟩, fun _ => ⟨le_rfl, le_rfl⟩⟩
  case «alias» => exact prev _
  case permute i =>
    obtain ⟨σ, he⟩ := h
    unfold permute
    split
    · exact ((prev i).radius (by assumption)).permute σ he
    · trivial
  case select m i j =>
    have hg := prev m
    generalize get m = a at hg ⊢
    unfold select
    split
    · split
      · obtain ⟨c, hc⟩ := hg.2.flat (by assumption)
        have eq : f = if c = 0 then v j else v i := by
          ext x l
          rw [h, hg.1 x, hc]
          by_cases h : c = 0 <;> simp [fill, h]
        rw [eq]
        simp only [Holds, Rat.cast_max]
        split
        · exact ((prev j).radius (by assumption)).mono (le_max_right _ _)
        · exact ((prev i).radius (by assumption)).mono (le_max_left _ _)
      · trivial
    · trivial
  case sigmoid i =>
    have hi := prev i
    generalize get i = a at hi ⊢
    cases a <;> try trivial
    exact gate_sound (l := 0) (h := 1) Real.sigmoid
      (fun z => by simpa using And.intro (Real.sigmoid_nonneg z) (Real.sigmoid_le_one z)) hi
  case tanh i =>
    have hi := prev i
    generalize get i = a at hi ⊢
    cases a <;> try trivial
    exact gate_sound (l := -1) (h := 1) Real.tanh
      (fun z => by simpa using abs_le.mp (Real.abs_tanh_lt_one z).le) hi
  case neg => exact (prev _).forget.neg
  case square i =>
    have hi := prev i
    generalize get i = a at hi ⊢
    cases a <;> try trivial
    exact ⟨fun x => congrArg₂ diag (hi.1 x) (hi.1 x), rfl⟩
  case sum i =>
    have hi := prev i
    generalize get i = a at hi ⊢
    cases a <;> try trivial
    have e : (fun x => total (v i x)) = fun _ => total (v i 0) :=
      funext fun x => congrArg total (hi.1 x)
    rw [e]
    exact hi.2.sum
  case invRoot i =>
    have hi := prev i
    generalize get i = a at hi ⊢
    unfold invRoot
    split
    · exact ⟨fun x => congrArg _ (hi.1 x), hi.2.inverse⟩
    · trivial
  case add => exact (prev _).mix (prev _)
  case sub => exact (prev _).forget.minus (prev _).forget
  case mul => exact (prev _).forget.times (prev _).forget
  case dot => exact (prev _).forget.dot (prev _).forget

private lemma fold_sound [NeZero d] (ops : List Op) (fs : Array Fact)
    (run : ∀ i op, ops[i]? = some op → Equation v (v (fs.size + i)) op)
    (prev : ∀ i, Holds v (v i) (fs.getD i .unknown)) :
    ∀ i, Holds v (v i) ((ops.foldl push fs).getD i .unknown) := by
  induction ops generalizing fs with
  | nil => exact prev
  | cons op ops ih =>
    apply ih
    · intro i o h
      simpa only [push, Array.size_push, Nat.add_assoc, Nat.add_comm 1] using run (i+1) o h
    intro i
    by_cases hi : i = fs.size
    · subst i
      simp [push, Array.getD]
      apply step_sound _ _ _ prev
      simpa using run 0 op rfl
    · unfold push
      rw [show ∀ x : Fact, (fs.push x).getD i .unknown = fs.getD i .unknown by
            intro x
            by_cases h : i < fs.size
            · simp [Array.getD, h, h.le, Array.getElem_push]
            · have h2 : ¬ i ≤ fs.size := by omega
              simp [Array.getD, h, h2]]
      exact prev i

private lemma output_sound [NeZero d] {b : Body} (run : Executes b v) :
    Holds v (v b.next) (output b) :=
  fold_sound b.ops.toList #[] (v := v)
    (fun i op he => by simpa using run i op he) (by simp [Array.getD, Holds]) b.next

theorem unitBall_sound {t : Term.Valued} {xs : Array Term.Dims} {out dst : Term.Dims}
    (h : unitBall t xs out dst) :
    ∃ b, producer t xs out dst = some b ∧
      ∀ {d : ℕ} [NeZero d] (v : Trace d), Executes b v → ∀ x, ‖v b.next x‖ ≤ 1 := by
  unfold unitBall at h
  split at h
  · rename_i he
    obtain ⟨b, hb, ho⟩ := Option.map_eq_some_iff.mp he
    refine ⟨b, hb, fun v run x => ?_⟩
    have hu := output_sound run
    rw [ho] at hu
    rw [hu.1 x]
    exact hu.2
  · contradiction

theorem check_sound {t : Term.Valued} {inputs : Array Port} {r : ℚ} (h : check t inputs = some r) :
    0 ≤ r ∧ r ≤ 1 ∧ ∃ b, body t inputs = some b ∧
      ∀ {d : ℕ} [NeZero d] (v : Trace d), Executes b v → Cap (v b.next) r := by
  unfold check radius at h
  simp only [bind, Option.bind_eq_some_iff] at h
  obtain ⟨b, hb, q, hq, hg⟩ := h
  by_cases ok : 0 ≤ q ∧ q ≤ 1
  · have eq : q = r := by simpa [guard, ok] using hg
    subst q
    refine ⟨ok.1, ok.2, b, hb, fun v run => ?_⟩
    exact (output_sound run).radius hq
  · simp [guard, ok] at hg

/-- Frobenius lift, including different blocks with a common upper radius
    (take the maximum); no factor for the number of columns. -/
theorem directSum_sound {ι : Type} [Fintype ι] (f : ι → Vec d → Vec d) (r : ι → ℝ) (R : ℝ)
    (h : ∀ j, Cap (f j) (r j)) (le : ∀ j, r j ≤ R) (x : ι → Vec d) :
    ∑ j, ‖f j (x j) - f j 0‖^2 ≤ R^2 * ∑ j, ‖x j‖^2 := by
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun j _ => ?_
  obtain ⟨_, A, he, ha⟩ := h j
  rw [he (x j), add_sub_cancel_right, ← mul_pow]
  exact pow_le_pow_left₀ (norm_nonneg _)
    ((ha _).trans (mul_le_mul_of_nonneg_right (le j) (norm_nonneg _))) _

end
end TensorEngine.Core.Transition
