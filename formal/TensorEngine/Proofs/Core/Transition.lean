import TensorEngine.Core.Transition
import TensorEngine.Proofs.Core.TermEval
import TensorEngine.Proofs.Transition
import TensorEngine.Proofs.Core.NetsorTermFwd
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Sigmoid
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv

namespace TensorEngine.Core.Transition
noncomputable section

abbrev Vec (d : ℕ) := EuclideanSpace ℝ (Fin d)
abbrev State := Term.Tensor ℝ
abbrev Trace (d : ℕ) := ℕ → State → Vec d

variable {d : ℕ}

def fill (a : ℝ) : Vec d := WithLp.toLp 2 (fun _ => a)
def point (g : ℝ → ℝ) (x : Vec d) : Vec d := WithLp.toLp 2 (fun i => g (x i))
def diag (g x : Vec d) : Vec d := WithLp.toLp 2 (fun i => g i * x i)
def total (x : Vec d) : Vec d := fill (∑ i, x i)

def InBand (y : Vec d) (l h : ℚ) : Prop := ∀ i, (l : ℝ) ≤ y i ∧ y i ≤ (h : ℝ)
def Flat (y : Vec d) : Prop := ∃ a, y = fill a

/-- At fixed coordinates off the active label: the step's real node equations,
    with absent coordinates broadcast. Unknown nodes are unconstrained. -/
def Equation (p : State →ₗ[ℝ] Vec d) (v : Trace d) (f : State → Vec d) : Op → Prop
  | .unknown => True
  | .state => f = p
  | .slot flat cap band =>
    (∀ x, f x = f 0) ∧ (flat → Flat (f 0)) ∧ (∀ c, cap = some c → ‖f 0‖ ^ 2 ≤ (c : ℝ)) ∧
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

def Executes (p : State →ₗ[ℝ] Vec d) (b : Body) (v : Trace d) : Prop :=
  ∀ i op, b.ops.toList[i]? = some op → Equation p v (v i) op

/-- The linear map and offset are fixed before the incoming state is chosen. -/
def Cap {S : Type} [AddCommMonoid S] [Module ℝ S] (p : S →ₗ[ℝ] Vec d) (f : S → Vec d) (r : ℝ) : Prop :=
  0 ≤ r ∧ ∃ A : Vec d →ₗ[ℝ] Vec d, (∀ x, f x = A (p x) + f 0) ∧ ∀ x, ‖A x‖ ≤ r * ‖x‖

variable {p : State →ₗ[ℝ] Vec d} {f g : State → Vec d} {r s : ℝ}

private lemma constant (h : ∀ x, f x = f 0) : Cap p f 0 :=
  ⟨le_rfl, 0, fun x => by simpa using h x, by simp⟩

private lemma Cap.add (hf : Cap p f r) (hg : Cap p g s) : Cap p (fun x => f x + g x) (r+s) := by
  obtain ⟨hr, A, ha, hA⟩ := hf
  obtain ⟨hs, B, hb, hB⟩ := hg
  refine ⟨add_nonneg hr hs, A+B, fun x => ?_, fun x => ?_⟩
  · dsimp only
    rw [ha x, hb x, LinearMap.add_apply]
    abel
  · rw [add_mul]
    exact (norm_add_le _ _).trans (add_le_add (hA x) (hB x))

private lemma Cap.neg (hf : Cap p f r) : Cap p (fun x => -f x) r := by
  obtain ⟨hr, A, ha, hA⟩ := hf
  refine ⟨hr, -A, fun x => ?_, fun x => ?_⟩
  · dsimp only
    rw [ha x, LinearMap.neg_apply, neg_add]
  · simpa using hA x

private lemma Cap.mono (hf : Cap p f r) (le : r ≤ s) : Cap p f s := by
  obtain ⟨hr, A, ha, hA⟩ := hf
  exact ⟨hr.trans le, A, ha, fun x => (hA x).trans (mul_le_mul_of_nonneg_right le (norm_nonneg _))⟩

private lemma Cap.after (hf : Cap p f r) (B : Vec d →ₗ[ℝ] Vec d)
    (hs : 0 ≤ s) (hB : ∀ x, ‖B x‖ ≤ s * ‖x‖) : Cap p (fun x => B (f x)) (s*r) := by
  obtain ⟨hr, A, ha, hA⟩ := hf
  refine ⟨mul_nonneg hs hr, B.comp A, fun x => ?_, fun x => ?_⟩
  · dsimp only
    rw [ha x, map_add, LinearMap.comp_apply]
  · rw [mul_assoc]
    exact (hB _).trans (mul_le_mul_of_nonneg_left (hA x) hs)

private lemma Cap.smul (hf : Cap p f r) (c : ℝ) (hc : 0 ≤ c) :
    Cap p (fun x => c • f x) (c*r) := by
  refine hf.after (c • LinearMap.id) hc ?_
  intro x
  simp [norm_smul, abs_of_nonneg hc]

private lemma Cap.permute (hf : Cap p f r) (σ : Equiv.Perm (Fin d))
    (h : ∀ x i, g x i = f x (σ i)) : Cap p g r := by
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

private lemma Cap.diagonal [NeZero d] (hf : Cap p f r) (y : Vec d) {l h : ℚ}
    (hy : InBand y l h) : Cap p (fun x => diag y (f x)) (↑(max (-l) h) * r) := by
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

/-- Erasure preserves the incoming affine gain, including any certified diagonal
    decay. The key can be rounded, and an absent strength is β = 1. -/
theorem Cap.erase (hf : Cap p f r) (k : Vec d) (β c : ℝ)
    (hk : ‖k‖ ^ 2 ≤ c) (hl : 0 ≤ β) (hu : β * c ≤ 2) :
    Cap p (fun x => f x - (β * inner ℝ k (f x)) • k) r := by
  let B : Vec d →ₗ[ℝ] Vec d := {
    toFun := fun x => x - (β * inner ℝ k x) • k
    map_add' := by intros; rw [inner_add_right]; module
    map_smul' := by intros; rw [real_inner_smul_right, RingHom.id_apply]; module }
  rw [← one_mul r]
  apply hf.after B zero_le_one
  intro x
  rw [one_mul, ← sq_le_sq₀ (norm_nonneg _) (norm_nonneg _)]
  change ‖x - (β * inner ℝ k x) • k‖ ^ 2 ≤ _
  have step := tied_write_identity_holds x k β 0
  simp only [mul_zero, zero_smul, add_zero, zero_sub, mul_neg, neg_sq, mul_pow] at step
  rw [step]
  have h := (mul_le_mul_of_nonneg_left hk hl).trans hu
  linarith [mul_nonneg (mul_nonneg hl (sub_nonneg.mpr h)) (sq_nonneg (inner ℝ k x))]

variable {v : Trace d} {i j : Nat}

def Detail (v : Trace d) (y : Vec d) : Data → Prop
  | .raw f => f → Flat y
  | .band f l h => (f → Flat y) ∧ InBand y l h
  | .square a => y = diag (v a 0) (v a 0)
  | .energy a pos => ∀ i, ‖v a 0‖ ^ 2 ≤ y i ∧ (pos → 0 < y i)
  | .inverse a => ∀ i, 0 ≤ y i ∧ y i * ‖v a 0‖ ≤ 1
  | .key c => ‖y‖ ^ 2 ≤ (c : ℝ)
  | .complement a => ∃ c : ℝ, v a 0 = fill c ∧ 0 ≤ c ∧ c ≤ 1 ∧ y = fill (1-c)
  | .scaled k => ∃ β c : ℝ, ‖v k 0‖ ^ 2 ≤ c ∧ 0 ≤ β ∧ β * c ≤ 2 ∧ y = β • v k 0

def Holds (p : State →ₗ[ℝ] Vec d) (v : Trace d) (f : State → Vec d) : Fact → Prop
  | .unknown => True
  | .fixed a => (∀ x, f x = f 0) ∧ Detail v (f 0) a
  | .affine r => Cap p f r
  | .part a flip r => 0 ≤ (r : ℝ) ∧ ∃ c : ℝ, v a 0 = fill c ∧ 0 ≤ c ∧ c ≤ 1 ∧
      Cap p f ((if flip then 1-c else c) * r)
  | .probe k b => ∀ x, f x = fill (inner ℝ (v k 0) (v b x))
  | .rank b => ∃ (k : Vec d) (β c : ℝ), ‖k‖ ^ 2 ≤ c ∧ 0 ≤ β ∧ β * c ≤ 2 ∧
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
    Holds p v (fun _ => total y) (reduce (.fixed a)) := by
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

private lemma covers_sound {c l h : ℚ} (ok : covers c l h) {β : ℝ}
    (lo : l ≤ β) (hi : β ≤ h) : 0 ≤ β ∧ β * c ≤ 2 := by
  simp only [covers, decide_eq_true_eq] at ok
  obtain ⟨hc, hl, _, hu⟩ := ok
  exact ⟨le_trans (by exact_mod_cast hl) lo,
    (mul_le_mul_of_nonneg_right hi (by exact_mod_cast hc)).trans (by exact_mod_cast hu)⟩

private lemma scaled [NeZero d] {c l h : ℚ} {y : Vec d} (hy : Detail v y (.band true l h))
    (hk : Detail v (v j 0) (.key c)) (ok : covers c l h) :
    Detail v (diag y (v j 0)) (.scaled j) := by
  obtain ⟨hf, hb⟩ := hy
  obtain ⟨β, rfl⟩ := hf rfl
  have p : (l : ℝ) ≤ β ∧ β ≤ (h : ℝ) := hb 0
  obtain ⟨hl, hu⟩ := covers_sound ok p.1 p.2
  exact ⟨β, c, hk, hl, hu, rfl⟩

private lemma Detail.mul [NeZero d] {a b : Data} (ha : Detail v (v i 0) a) (hb : Detail v (v j 0) b) :
    Detail v (diag (v i 0) (v j 0)) (fixedMul i j a b) := by
  unfold fixedMul
  split <;> try split
  all_goals try exact fun h => by contradiction
  all_goals subst_vars
  · simpa only [Detail, Rat.cast_one] using pow_le_one₀ (norm_nonneg _) (normalized _ _ ha) (n := 2)
  · rw [diag_comm]
    simpa only [Detail, Rat.cast_one] using pow_le_one₀ (norm_nonneg _) (normalized _ _ hb) (n := 2)
  · exact scaled ha hb (by assumption)
  · rw [diag_comm]
    exact scaled hb ha (by assumption)

variable {a b : Fact}

private lemma Holds.forget (h : Holds p v f a) : Holds p v f a.forget := by
  cases a <;> try exact h
  obtain ⟨hr, c, _, hl, hu, hc⟩ := h
  exact hc.mono (mul_le_of_le_one_left hr (by split <;> linarith))

private lemma Holds.radius (h : Holds p v f a) {q : ℚ} (hq : a.radius = some q) : Cap p f q := by
  cases a <;> simp [Fact.radius] at hq <;> subst q
  · simpa using constant (p := p) h.1
  · exact h
  · exact h.forget

private lemma Holds.plus (ha : Holds p v f a) (hb : Holds p v g b) :
    Holds p v (fun x => f x + g x) (plus a b) := by
  unfold Transition.plus
  split
  · exact ⟨fun x => congrArg₂ (· + ·) (ha.1 x) (hb.1 x), ha.2.add hb.2⟩
  split
  · rename_i h1 h2
    simpa only [Holds, Rat.cast_add] using (ha.radius h1).add (hb.radius h2)
  · trivial

private lemma Holds.mix [NeZero d] (ha : Holds p v f a) (hb : Holds p v g b) :
    Holds p v (fun x => f x + g x) (mix a b) := by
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

private lemma Holds.neg (ha : Holds p v f a) : Holds p v (fun x => -f x) (neg a) := by
  cases a <;> try trivial
  · exact ⟨fun x => congrArg Neg.neg (ha.1 x), fun h => by contradiction⟩
  · exact Cap.neg ha

private lemma Holds.minus [NeZero d] (ha : Holds p v (v i) a) (hb : Holds p v (v j) b) :
    Holds p v (fun x => v i x - v j x) (minus i j a b) := by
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
      obtain ⟨k, β, c, hk, hl, hu, he⟩ := hb
      simp_rw [he]
      exact Cap.erase ha k β c hk hl hu
    · trivial
  · simpa only [sub_eq_add_neg] using ha.plus hb.neg

private lemma Holds.scale [NeZero d] {u : Data} (ha : Holds p v (v i) (.fixed u)) (hb : Holds p v g b) :
    Holds p v (fun x => diag (v i x) (g x)) (scale i u b) := by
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
      exact ⟨(show Cap p g _ from hb).1, c, hc, h.1, h.2, Cap.smul hb c h.1⟩
    · simp only [Holds, Rat.cast_mul]
      exact Cap.diagonal hb _ hu.2
  · obtain ⟨c, hc, hl, hh, hw⟩ := hu
    rw [hw]
    exact ⟨(show Cap p g _ from hb).1, c, hc, hl, hh, Cap.smul hb _ (sub_nonneg.mpr hh)⟩
  · split
    · rename_i c k base ok
      obtain ⟨rfl, hc⟩ := ok
      have ⟨hl, hh⟩ := covers_sound hc (β := 1) (by norm_num) (by norm_num)
      refine ⟨_, 1, c, hu, hl, hh, fun x => ?_⟩
      simp only [hb x, one_mul]
      rw [diag_comm, diag_fill]
    · trivial
  · split
    · subst_vars
      obtain ⟨β, c, hk, hl, hh, hw⟩ := hu
      refine ⟨_, β, c, hk, hl, hh, fun x => ?_⟩
      simp only [hb x, hw]
      rw [diag_comm, diag_fill, smul_smul, mul_comm]
    · trivial
  · trivial

private lemma Holds.times [NeZero d] (ha : Holds p v (v i) a) (hb : Holds p v (v j) b) :
    Holds p v (fun x => diag (v i x) (v j x)) (times i j a b) := by
  unfold Transition.times
  split
  · exact ⟨fun x => congrArg₂ diag (ha.1 x) (hb.1 x), ha.2.mul hb.2⟩
  · exact ha.scale hb
  · simp_rw [show ∀ x, diag (v i x) (v j x) = diag (v j x) (v i x) from fun _ => diag_comm _ _]
    exact hb.scale ha
  · trivial

private lemma Holds.dot (ha : Holds p v (v i) a) (hb : Holds p v (v j) b) :
    Holds p v (fun x => total (diag (v i x) (v j x))) (dot i j a b) := by
  unfold Transition.dot
  split
  · exact ⟨fun x => congrArg total (congrArg₂ diag (ha.1 x) (hb.1 x)), fun _ => ⟨_, rfl⟩⟩
  · intro x
    simp only [inner_sum, ha.1 x]
  · intro x
    simp only [inner_sum, hb.1 x, real_inner_comm (v j 0)]
  · trivial

private lemma gate_sound {a : Data} {l h : ℚ} (φ : ℝ → ℝ)
    (bounds : ∀ t, (l : ℝ) ≤ φ t ∧ φ t ≤ (h : ℝ)) (hf : Holds p v f (.fixed a)) :
    Holds p v (fun x => point φ (f x)) (.fixed (.band a.flat l h)) := by
  refine ⟨fun x => congrArg _ (hf.1 x), fun h => ?_, fun _ => bounds _⟩
  obtain ⟨c, he⟩ := hf.2.flat h
  exact ⟨φ c, congrArg (point φ) he⟩

private lemma step_sound [NeZero d] (get : Nat → Fact) (op : Op) (h : Equation p v f op)
    (prev : ∀ i, Holds p v (v i) (get i)) : Holds p v f (step get op) := by
  cases op <;> simp only [Equation, step] at * <;> try subst f
  case unknown => trivial
  case state =>
    simp only [Holds, Rat.cast_one]
    exact ⟨zero_le_one, LinearMap.id, by simp, by simp⟩
  case slot flat cap band =>
    obtain ⟨hf, hu, hk, hb⟩ := h
    refine ⟨hf, ?_⟩
    unfold slot
    split
    · exact hk _ rfl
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
    (run : ∀ i op, ops[i]? = some op → Equation p v (v (fs.size + i)) op)
    (prev : ∀ i, Holds p v (v i) (fs.getD i .unknown)) :
    ∀ i, Holds p v (v i) ((ops.foldl push fs).getD i .unknown) := by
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

private lemma output_sound [NeZero d] {b : Body} (run : Executes p b v) :
    Holds p v (v b.next) (output b) :=
  fold_sound b.ops.toList #[] (v := v)
    (fun i op he => by simpa using run i op he) (by simp [Array.getD, Holds]) b.next

/-! ### The decoder equations follow from TermEval, not a supplied trace. -/

open Term (Coord Env Valued Node Dims)

/-- All coordinates other than the active one are fixed. -/
def fibre (env : Env ℝ) (axis : Nat) (c : Coord) : State →ₗ[ℝ] Vec (env.ext axis) where
  toFun x := WithLp.toLp 2 fun i => x (c.set axis i)
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

def InBox (t : Valued) (env : Env ℝ) (c : Coord) : Prop :=
  ∀ l < t.term.labels.size, c l < env.ext l

private lemma flat_of_absent {ls : List Nat} (h : (!ls.contains axis) = true)
    (env : Env ℝ) (c : Coord) (g : List Nat → ℝ) :
    Flat (fibre env axis c (fun z => g (ls.map z))) := by
  refine ⟨g (ls.map c), ?_⟩
  ext i
  exact congrArg g (List.map_congr_left fun l hl =>
    Term.Coord.set_ne _ _ (by rintro rfl; simp [hl] at h))

private lemma fibre_sum (env : Env ℝ) (axis : Nat) (c : Coord) (x : State) :
    fibre env axis c (Term.boxSum env.ext [axis] x) = total (fibre env axis c x) := by
  ext i
  change Term.boxSum env.ext [axis] x (c.set axis i) =
    ∑ j : Fin (env.ext axis), x (c.set axis j)
  rw [Term.boxSum_cons]
  simp only [Term.boxSum_nil, Term.Coord.set_set]
  exact (Fin.sum_univ_eq_sum_range (fun j => x (c.set axis j)) _).symm

/-- A roll reads (j − shift) mod d, a bijection even for negative or oversized shifts. -/
private def shifted [NeZero d] (s : ℤ) (j : Fin d) : Fin d :=
  ⟨((j.val - s) % (d : ℤ)).toNat, by
    have hd : (0 : ℤ) < d := by exact_mod_cast NeZero.pos d
    have := Int.emod_lt_of_pos ((j.val : ℤ) - s) hd
    omega⟩

private lemma shifted_val [NeZero d] (s : ℤ) (j : Fin d) :
    ((shifted s j).val : ℤ) = ((j.val : ℤ) - s) % d :=
  Int.toNat_of_nonneg (Int.emod_nonneg _ (by exact_mod_cast NeZero.ne d))

private lemma shifted_inj [NeZero d] (s : ℤ) : Function.Injective (shifted (d := d) s) := by
  intro i j h
  have he := congrArg (fun k : Fin d => (k.val : ℤ)) h
  simp only [shifted_val] at he
  rw [Int.emod_sub_cancel_right, Int.emod_eq_of_lt (by omega) (by omega),
    Int.emod_eq_of_lt (by omega) (by omega)] at he
  exact Fin.ext (by omega)

private lemma pull_roll (t : Valued) (env : Env ℝ) (axis n i : Nat) [NeZero (env.ext axis)]
    (s : Term.Size) (c : Coord) (hc : ∀ l ∈ t.labelsOf i, c l < env.ext l) (j : Fin (env.ext axis)) :
    t.pull env.ext n i [axis] (.roll axis s false) (c.set axis j) =
      some (c.set axis (shifted ((s.eval env.ext).getD 0) j)) := by
  let k := shifted ((s.eval env.ext).getD 0) j
  have good : (t.labelsOf i).all (fun l => decide (c.set axis k l < env.ext l)) := by
    refine List.all_eq_true.mpr fun l hl => decide_eq_true ?_
    by_cases h : l = axis
    · subst l
      simp
    · rw [Term.Coord.set_ne _ _ h]
      exact hc l hl
  have nn := Int.emod_nonneg ((j.val : ℤ) - (s.eval env.ext).getD 0)
    (show (env.ext axis : ℤ) ≠ 0 by exact_mod_cast NeZero.ne (env.ext axis))
  simp only [Valued.pull, Term.Action.index, Term.Action.reads, List.map_cons, List.map_nil,
    List.headD_cons, Term.Coord.set_same, Int.fmod_eq_emod_of_nonneg _ (Int.natCast_nonneg _),
    Term.natOf?, nn, ↓reduceIte, Option.map_some, Option.bind_some, Term.Coord.put,
    Term.Coord.set_set]
  exact ite_eq_left good

variable {t : Valued} {xs : List Dims} {out : Dims}

private lemma node_valid (ht : Term.wellFormed t.term xs out) {n : Nat} (hn : n < t.term.nodes.size) :
    (∀ l ∈ t.labelsOf n, l < t.term.labels.size) ∧ (∀ i ∈ (t.nd n).refs, i < n) := by
  have hm : (t.nd n, n) ∈ t.term.nodes.toList.zipIdx := by
    apply List.mem_zipIdx_iff_getElem?.mpr
    simp [Valued.nd, Term.node, Array.getD, hn]
  have h := List.all_eq_true.mp (Bool.and_eq_true_iff.mp ht).2 _ hm
  simp only [Term.Node.valid, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1.1, h.1.1.2⟩

private lemma root_lt (ht : Term.wellFormed t.term xs out) : t.term.root < t.term.nodes.size := by
  simp only [Term.wellFormed, Bool.and_eq_true, beq_iff_eq] at ht
  omega

private lemma step_agrees (ht : Term.wellFormed t.term xs out) (env : Env ℝ)
    (n : Nat) (hn : n < t.term.nodes.size) (f g : Nat → State) (h : ∀ i < n, f i = g i) :
    t.step env f n = t.step env g n :=
  t.step_congr env n fun i hi => h i ((node_valid ht hn).2 i (Valued.refs_of_operands hi))

private def stepValue (t : Valued) (env : Env ℝ) (slots : Nat → List Nat → ℝ)
    (state : Nat) (x : State) (n : Nat) : State :=
  (t.stepValues env slots state x).getD n (fun _ => 0)

private lemma stepValue_eq (ht : Term.wellFormed t.term xs out) (env : Env ℝ)
    (slots : Nat → List Nat → ℝ) (state : Nat) (x : State) {n : Nat} (hn : n < t.term.nodes.size) :
    stepValue t env slots state x n =
      t.bindSlot slots state x n (t.step env (stepValue t env slots state x) n) :=
  Term.build_eq (fun _ => 0) (fun f m => t.bindSlot slots state x m (t.step env f m))
    t.term.nodes.size (fun m hm f g h => congrArg _ (step_agrees ht env m hm f g h)) hn

private def trace (p : State →ₗ[ℝ] Vec d) (u : State → Nat → State) : Trace d :=
  fun i x => p (u x i)

private lemma fibre_apply (env : Env ℝ) (axis : Nat) (c : Coord) (x : State) (i : Fin (env.ext axis)) :
    fibre env axis c x i = x (c.set axis i) := rfl

private lemma coordinate_eq (env : Env ℝ) (axis : Nat) (c : Coord) (u : State → Nat → State)
    (fn : Option Term.Fn) (args : List Nat) :
    Equation (fibre env axis c) (trace (fibre env axis c) u)
      (fun x => fibre env axis c (match fn with
        | some g => fun z => g.apply (args.map (u x · z))
        | none => fun _ => 0))
      (coordinate fn args) := by
  cases fn <;> try trivial
  dsimp only
  unfold coordinate
  split
  all_goals try (rename_i h; cases Option.some.inj h)
  all_goals try rfl
  · intro x l
    simp [trace, Term.Fn.apply, Term.nonzero, ite_not, fibre_apply]
    exact ite_congr rfl (fun _ => rfl) (fun _ => rfl)
  · simp only [Equation]
    ext x l
    simp [fibre_apply, trace, Term.Fn.apply, point, Ops.sigmoid_real]
  · split
    · subst_vars
      rfl
    · rfl
  · trivial

private lemma ordinary_eq (ht : Term.wellFormed t.term xs out) (env : Env ℝ) (axis : Nat)
    [NeZero (env.ext axis)] {c : Coord} (hc : InBox t env c)
    (u : State → Nat → State) {n : Nat} (hn : n < t.term.nodes.size)
    (he : ∀ x, u x n = t.step env (u x) n) :
    Equation (fibre env axis c) (trace (fibre env axis c) u)
      (trace (fibre env axis c) u n) (ordinary t axis n) := by
  rw [show trace (fibre env axis c) u n = (fun x => fibre env axis c (t.step env (u x) n)) from
    funext fun x => congrArg _ (he x)]
  unfold ordinary
  split
  · rename_i h
    split
    · rename_i q hq
      simp only [Valued.step, h, hq, Netsor.ofRat_real]
      rfl
    · trivial
  · rename_i ls i l o shift h
    split
    · rename_i ok
      simp only [Bool.and_eq_true, beq_iff_eq] at ok
      obtain ⟨⟨⟨_, rfl⟩, rfl⟩, hl⟩ := ok
      have valid : ∀ z ∈ t.labelsOf i, c z < env.ext z := by
        intro z hz
        apply hc
        apply (node_valid ht hn).1 z
        rw [Valued.labelsOf, h, Node.labels, hl]
        exact hz
      let s := (shift.eval env.ext).getD 0
      refine ⟨Equiv.ofBijective (shifted s) (Finite.injective_iff_bijective.mp (shifted_inj s)), ?_⟩
      intro x j
      simp only [Valued.step, h, fibre_apply,
        Term.readAt, pull_roll t env _ n i shift c valid j]
      rfl
    · trivial
  · rename_i ls name args h
    simp only [Valued.step, h]
    exact coordinate_eq env axis c u _ _
  · rename_i ls i j h
    simp only [Valued.step, h, Term.prodList_eq, List.map_cons, List.map_nil,
      List.prod_cons, List.prod_nil, mul_one]
    split
    · rename_i hl
      simp only [hl, Term.boxSum_nil]
      rfl
    · rename_i a ha
      split
      · subst_vars
        simp only [ha, fibre_sum]
        rfl
      · trivial
    · trivial
  · rename_i ls a i h
    split
    · rename_i ok
      simp only [Bool.and_eq_true, beq_iff_eq] at ok
      obtain ⟨⟨rfl, _⟩, hw⟩ := ok
      have w : t.val n = .how .sum := by
        cases hh : t.val n <;> rw [hh] at hw <;> try contradiction
        rename_i k
        cases k <;> first | rfl | contradiction
      simp only [Valued.step, h, w, fibre_sum]
      rfl
    · trivial
  · trivial

/-- The only numerical hypotheses are on current input slices. They are indexed
    by the actual argument/slot pairs of the recurrence, not by decoder ops. -/
def InputsAt (t : Valued) (inputs : Array Port) (args ats : List Nat)
    (env : Env ℝ) (axis : Nat) (slots : Nat → List Nat → ℝ) (c : Coord) : Prop :=
  ∀ a n, (a,n) ∈ args.zip ats → ∀ i ls, t.nd a = .input i ls →
    let port := inputs.getD i {}
    let y := fibre env axis c fun z => slots n ((t.labelsOf n).map z)
    (∀ bound, port.capOn axis (t.labelsOf n) = some bound → ‖y‖ ^ 2 ≤ (bound : ℝ)) ∧
    ∀ l h, port.band = some (l,h) → InBand y l h

private lemma bindPorts_mem {ins : Array Port} {pairs : List (Nat × Nat)} {n : Nat} {port : Port}
    (h : (bindPorts t ins pairs).getD n none = some port) :
    ∃ a i ls, (a,n) ∈ pairs ∧ t.nd a = .input i ls ∧ ins.getD i {} = port := by
  induction pairs using List.reverseRecOn with
  | nil => simp [bindPorts, Array.getD, Array.getElem_replicate] at h
  | append_singleton ps pair ih =>
    obtain ⟨a, k⟩ := pair
    simp only [bindPorts, List.foldl_append, List.foldl_cons, List.foldl_nil,
      Array.getD_eq_getD_getElem?, Array.getElem?_setIfInBounds] at h
    split at h
    · subst k
      split at h
      · change portOf t ins a = some port at h
        unfold portOf at h
        split at h
        · rename_i i ls he
          exact ⟨a, i, ls, by simp, he, Option.some.inj h⟩
        · contradiction
      · contradiction
    · obtain ⟨b, i, ls, hm, he, hp⟩ := ih (by rw [Array.getD_eq_getD_getElem?]; exact h)
      exact ⟨b, i, ls, by simp [hm], he, hp⟩

private lemma decode_eq (ht : Term.wellFormed t.term xs out) (env : Env ℝ) (axis state : Nat)
    [NeZero (env.ext axis)] {c : Coord} (hc : InBox t env c)
    {ins : Array Port} {args ats : List Nat} {slots : Nat → List Nat → ℝ}
    (hs : InputsAt t ins args ats env axis slots c) {n : Nat} (hn : n < t.term.nodes.size) :
    let v := trace (fibre env axis c) (stepValue t env slots state)
    Equation (fibre env axis c) v (v n) (decode t axis state (bindPorts t ins (args.zip ats)) n) := by
  dsimp only
  unfold decode
  split
  · rename_i ls he
    have eq (x) := stepValue_eq ht env slots state x hn
    simp only [Valued.bindSlot, he] at eq
    split
    · rename_i h
      subst n
      simp only [↓reduceIte] at eq
      exact funext fun x => congrArg (fibre env axis c) (eq x)
    · rename_i h
      simp only [h, ↓reduceIte] at eq
      split
      · trivial
      · rename_i port hp
        obtain ⟨a, i, labs, hm, ha, rfl⟩ := bindPorts_mem hp
        have hport := hs a n hm i labs ha
        simp only [Valued.labelsOf, he, Node.labels] at hport
        simp only [trace, eq, Equation]
        exact ⟨fun _ => trivial, fun hf => flat_of_absent hf env c _, hport.1, hport.2⟩
  · apply ordinary_eq ht env axis hc _ hn
    intro x
    rw [stepValue_eq ht env slots state x hn]
    unfold Valued.bindSlot
    split
    · grind
    · rfl

private lemma range_executes {axis next size : Nat} {code : Nat → Op}
    (h : ∀ i < size, Equation p v (v i) (code i)) :
    Executes p ⟨axis, next, ((List.range size).map code).toArray⟩ v := by
  intro i op hi
  simp only [List.getElem?_map] at hi
  by_cases lt : i < size
  · rw [List.getElem?_range lt, Option.map_some, Option.some.injEq] at hi
    subst op
    exact h i lt
  · simp [List.getElem?_eq_none (show (List.range size).length ≤ i by simpa using Nat.le_of_not_gt lt)] at hi

/-- A producer verdict bounds the actual Valued.eval on its final output axis. -/
theorem unitBall_sound {t : Valued} {xs : Array Dims} {out dst : Dims}
    (ht : Term.wellFormed t.term xs.toList out) (h : unitBall t xs out dst) :
    ∃ name axis, out.getLast? = some (name, axis) ∧
      ∀ (env : Env ℝ) [NeZero (env.ext axis)] (c : Coord), InBox t env c →
        ‖fibre env axis c (t.eval env)‖ ≤ 1 := by
  unfold unitBall at h
  split at h
  · rename_i he
    obtain ⟨b, hb, ho⟩ := Option.map_eq_some_iff.mp he
    unfold producer at hb
    split at hb <;> try contradiction
    rename_i name axis hlast
    simp only [guard] at hb
    split at hb <;> try contradiction
    simp only [bind, Option.bind_some, pure, Option.some.injEq] at hb
    refine ⟨name, axis, hlast, ?_⟩
    intro env hd c hc
    suffices run : Executes (fibre env axis c) b (trace (fibre env axis c) (fun _ => t.v env)) by
      have hh := output_sound run
      rw [ho, ← hb] at hh
      have hsq : ‖fibre env axis c (t.eval env)‖ ^ 2 ≤ ((1 : ℚ) : ℝ) := hh.2
      simpa using hsq
    rw [← hb]
    apply range_executes
    intro n hn
    have fix : t.v env n = t.step env (t.v env) n :=
      Term.build_eq _ _ _ (step_agrees ht env) hn
    split
    · rename_i i ls he
      split
      · simp only [Valued.step, he] at fix
        simp only [Equation, trace, fix]
        exact ⟨fun _ => trivial, fun hf => flat_of_absent hf env c _,
          fun _ h => by contradiction, fun _ _ h => by contradiction⟩
      · trivial
    · exact ordinary_eq ht env axis hc (fun _ => t.v env) hn (fun _ => fix)
  · contradiction

/-- Frobenius lift, including different blocks with a common upper radius
    (take the maximum); no factor for the number of columns. -/
theorem directSum_sound {ι S : Type} [Fintype ι] [AddCommMonoid S] [Module ℝ S]
    (read : ι → S →ₗ[ℝ] Vec d) (f : ι → S → Vec d) (r : ι → ℝ) (R : ℝ)
    (h : ∀ j, Cap (read j) (f j) (r j)) (le : ∀ j, r j ≤ R) (x : S) :
    ∑ j, ‖f j x - f j 0‖^2 ≤ R^2 * ∑ j, ‖read j x‖^2 := by
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun j _ => ?_
  obtain ⟨_, A, he, ha⟩ := h j
  rw [he x, add_sub_cancel_right, ← mul_pow]
  exact pow_le_pow_left₀ (norm_nonneg _)
    ((ha _).trans (mul_le_mul_of_nonneg_right (le j) (norm_nonneg _))) _

/-- The premise needs the sign even at a zero key. It uses the executed
    cap and strength band of the requested ports, never a real-only bound. -/
def ErasureSafe (inputs : Array Port) (request : Option Erasure) : Prop :=
  ∀ e, request = some e → ∃ c l h,
    (inputs.getD e.key {}).key = some (.guarded c) ∧ e.band inputs = some (l, h) ∧
    ∀ (d : ℕ) (k : Vec d) (β : ℝ), ‖k‖ ^ 2 ≤ (c : ℝ) → l ≤ β → β ≤ h →
      0 ≤ β ∧ β * c ≤ 2 ∧ |1 - β * ‖k‖ ^ 2| ≤ 1

private lemma erasure_safe {inputs : Array Port} {request : Option Erasure}
    (ok : erasureOK inputs request) : ErasureSafe inputs request := by
  intro e eq
  subst request
  simp only [erasureOK] at ok
  split at ok
  · rename_i c l h hk hb
    refine ⟨c, l, h, hk, hb, ?_⟩
    intro d k β hsq lo hi
    obtain ⟨hl, hu⟩ := covers_sound ok lo hi
    refine ⟨hl, hu, abs_le.mpr ⟨?_, ?_⟩⟩
    · linarith [(mul_le_mul_of_nonneg_left hsq hl).trans hu]
    · exact sub_le_self _ (mul_nonneg hl (sq_nonneg _))
  · contradiction

/-- For each position and each in-box fibre, the actual slot evaluation is
    affine in that fibre of the incoming state, uniformly over *all* old states. -/
theorem check_sound {t : Valued} {inputs : Array Port} {out : Dims} {r : ℚ}
    {request : Option Erasure}
    (ht : Term.wellFormed t.term (inputs.toList.map Port.features) out)
    (h : check t inputs request = some r) :
    ErasureSafe inputs request ∧
    0 ≤ r ∧ r ≤ 1 ∧ ∃ ls args state ats next read axis,
      t.nd t.term.root = .recur ls args state ats next read ∧ axis ∈ t.labelsOf state ∧
      ∀ (env : Env ℝ) [NeZero (env.ext axis)] (slots : Nat → List Nat → ℝ),
        (∀ c, InBox t env c → InputsAt t inputs args ats env axis slots c →
          Cap (fibre env axis c) (fun x => fibre env axis c (t.evalStep env slots x)) r) ∧
        ∀ {ι : Type} [Fintype ι] (cs : ι → Coord), (∀ i, InBox t env (cs i)) →
          (∀ i, InputsAt t inputs args ats env axis slots (cs i)) → ∀ x : State,
          ∑ i, ‖fibre env axis (cs i) (t.evalStep env slots x) -
                fibre env axis (cs i) (t.evalStep env slots 0)‖^2 ≤
            (r : ℝ)^2 * ∑ i, ‖fibre env axis (cs i) x‖^2 := by
  unfold check at h
  split at h <;> try contradiction
  refine ⟨erasure_safe (by assumption), ?_⟩
  unfold radius at h
  simp only [bind, Option.bind_eq_some_iff] at h
  obtain ⟨b, hb, q, hq, hg⟩ := h
  by_cases ok : 0 ≤ q ∧ q ≤ 1
  · have eq : q = r := by simpa [guard, ok] using hg
    subst q
    unfold body at hb
    split at hb <;> try contradiction
    rename_i ls args state ats next read he
    simp only [bind, Option.bind_eq_some_iff, pure, Option.some.injEq] at hb
    obtain ⟨_, _, axis, _, _, _, _, hm, _, _, rfl⟩ := hb
    have haxis : axis ∈ t.labelsOf state := by
      by_contra ha
      simp [guard, ha] at hm
    refine ⟨ok.1, ok.2, ls, args, state, ats, next, read, axis, he, haxis, ?_⟩
    intro env hd slots
    refine (and_iff_left_of_imp ?_).mpr ?_
    · intro cap ι _ cs hc hs x
      exact directSum_sound (fun i => fibre env axis (cs i))
        (fun i y => fibre env axis (cs i) (t.evalStep env slots y))
        (fun _ => (r : ℝ)) r (fun i => cap _ (hc i) (hs i)) (fun _ => le_rfl) x
    intro c hc hs
    have hn : next < t.term.nodes.size := by
      apply lt_trans _ (root_lt ht)
      apply (node_valid ht (root_lt ht)).2
      simp [he, Node.refs]
    have run := fun i (hi : i < next + 1) =>
      decode_eq ht env axis state hc hs (n := i) (lt_of_lt_of_le hi hn)
    simp only [Valued.evalStep, he]
    exact (output_sound (range_executes (axis := axis) (next := next) run)).radius hq
  · simp [guard, ok] at hg


end
end TensorEngine.Core.Transition
