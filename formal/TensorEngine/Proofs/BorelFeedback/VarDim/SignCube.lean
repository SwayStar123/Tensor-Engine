import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Degenerate.BPLike

open Finset
open scoped Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.SignCube

open Programs

abbrev Cube (ι : Type) := ι → Bool

variable {ι : Type}

/-- The degree upper bound retains the available coordinates for one-bit conditioning. -/
inductive Degree (s : Finset ι) : ℕ → (Cube ι → ℝ) → Prop
  | const (d : ℕ) (c : ℝ) : Degree s d (fun _ => c)
  | add {d f g} : Degree s d f → Degree s d g → Degree s d (fun x => f x + g x)
  | step {d f} {i : ι} : i ∈ s → Degree s d f → Degree s (d+1) (fun x => pm (x i) * f x)

variable {s : Finset ι} {d e : ℕ} {f g : Cube ι → ℝ}

lemma Degree.weaken (h : Degree s d f) (hle : d ≤ e) : Degree s e f := by
  induction h generalizing e with
  | const => exact .const _ _
  | add _ _ h₁ h₂ => exact .add (h₁ hle) (h₂ hle)
  | step hi _ ih =>
    cases e with
    | zero => omega
    | succ e => exact .step hi (ih (Nat.le_of_succ_le_succ hle))

lemma Degree.scale (hf : Degree s d f) (c : ℝ) : Degree s d (fun x => c * f x) := by
  induction hf with
  | const => exact .const _ _
  | add _ _ h₁ h₂ =>
    simp only [mul_add]
    exact .add h₁ h₂
  | step hi _ ih =>
    simp only [mul_left_comm c]
    exact .step hi ih

lemma Degree.mul (hf : Degree s d f) (hg : Degree s e g) :
    Degree s (d+e) (fun x => f x * g x) := by
  induction hf with
  | const _ c => exact (hg.scale c).weaken (Nat.le_add_left _ _)
  | add _ _ h₁ h₂ =>
    simp only [add_mul]
    exact .add h₁ h₂
  | step hi _ ih =>
    rw [Nat.succ_add]
    simp only [mul_assoc]
    exact .step hi ih

lemma Degree.sum {α : Type*} (t : Finset α) {F : α → Cube ι → ℝ} (h : ∀ i ∈ t, Degree s d (F i)) :
    Degree s d (fun x => ∑ i ∈ t, F i x) := by
  induction t using Finset.induction_on with
  | empty => simpa using Degree.const (s := s) d 0
  | @insert a t ha ih =>
    simp only [Finset.sum_insert ha]
    exact .add (h a (mem_insert_self ..)) (ih fun i hi => h i (mem_insert_of_mem hi))

lemma Degree.eq_const (h : Degree s d f) (hem : s = ∅ ∨ d = 0) : ∃ c, f = fun _ => c := by
  induction h with
  | const _ c => exact ⟨c,rfl⟩
  | add _ _ h₁ h₂ =>
    obtain ⟨c,rfl⟩ := h₁ hem
    obtain ⟨b,rfl⟩ := h₂ hem
    exact ⟨c+b,rfl⟩
  | step hi =>
    rcases hem with rfl|h
    · simp at hi
    · omega

lemma pm_square (b : Bool) : pm b * pm b = 1 := by cases b <;> simp [pm]

variable [DecidableEq ι]

private lemma Degree.separate (h : Degree s d f) (j : ι) :
    ∃ a b, Degree (s.erase j) d a ∧ Degree (s.erase j) (d-1) b ∧
      (d = 0 → b = fun _ => 0) ∧ ∀ x, f x = a x + pm (x j)*b x := by
  induction h with
  | const d c =>
    exact ⟨_,_,.const d c,.const _ 0,fun _ => rfl,fun _ => by simp⟩
  | @add d f g _ _ ih₁ ih₂ =>
    obtain ⟨a,b,ha,hb,hb₀,hf⟩ := ih₁
    obtain ⟨u,v,hu,hv,hv₀,hg⟩ := ih₂
    refine ⟨_,_,.add ha hu,.add hb hv,?_,?_⟩
    · intro hd
      simp [hb₀ hd,hv₀ hd]
    · intro x
      dsimp only
      rw [hf,hg]
      ring
  | @step d f i hi _ ih =>
    obtain ⟨a,b,ha,hb,hb₀,hf⟩ := ih
    by_cases hij : i = j
    · subst i
      refine ⟨b,a,hb.weaken (by omega),ha,by omega,?_⟩
      intro x
      dsimp only
      rw [hf,mul_add,← mul_assoc,pm_square,one_mul,add_comm]
    have hi' := mem_erase.mpr ⟨hij,hi⟩
    have hh : Degree (s.erase j) d (fun x => pm (x i)*b x) := by
      by_cases hd : d = 0
      · simp only [hb₀ hd,mul_zero]
        exact .const _ _
      · exact (Degree.step hi' hb).weaken (by omega)
    refine ⟨_,_,.step hi' ha,hh,by omega,?_⟩
    intro x
    dsimp only
    rw [hf]
    ring

def toggle (j : ι) (x : Cube ι) := Function.update x j (!x j)

lemma toggle_sign (j : ι) (x : Cube ι) : pm (toggle j x j) = -pm (x j) := by
  cases h : x j <;> simp [toggle,pm,h]

private lemma Degree.toggle {j : ι} (h : Degree (s.erase j) d f) (x : Cube ι) :
    f (SignCube.toggle j x) = f x := by
  induction h with
  | const => rfl
  | add _ _ h₁ h₂ => simp only [h₁,h₂]
  | step hi _ ih =>
    dsimp only
    rw [ih]
    simp [SignCube.toggle,(mem_erase.mp hi).1]

variable [Fintype ι]

def av (f : Cube ι → ℝ) := (Fintype.card (Cube ι) : ℝ)⁻¹ * ∑ x, f x

lemma av_const (c : ℝ) : av (ι := ι) (fun _ => c) = c := by
  simp [av,inv_mul_cancel_left₀ (by positivity : (Fintype.card (Cube ι):ℝ) ≠ 0)]

lemma av_add (f g : Cube ι → ℝ) : av (fun x => f x + g x) = av f + av g := by
  simp only [av,sum_add_distrib,mul_add]

lemma av_scale (c : ℝ) (f : Cube ι → ℝ) : av (fun x => c * f x) = c * av f := by
  rw [av,av,← Finset.mul_sum,mul_left_comm]

lemma av_sum {α : Type*} (s : Finset α) (F : α → Cube ι → ℝ) :
    av (fun x => ∑ i ∈ s, F i x) = ∑ i ∈ s, av (F i) := by
  simp only [av,Finset.mul_sum]
  exact Finset.sum_comm

lemma av_toggle (j : ι) (f : Cube ι → ℝ) : av (fun x => f (toggle j x)) = av f := by
  have hh : Function.Involutive (toggle j) := by
    intro x
    funext i
    by_cases hi : i = j <;> simp [toggle,hi]
  unfold av
  exact congrArg (_ * ·) (Equiv.sum_comp hh.toPerm f)

lemma av_sq_nonneg (f : Cube ι → ℝ) : 0 ≤ av (fun x => f x ^ 2) := by
  unfold av
  positivity

private lemma av_cauchy (f g : Cube ι → ℝ) :
    av (fun x => f x ^ 2 * g x ^ 2) ^ 2 ≤
      av (fun x => f x ^ 4) * av (fun x => g x ^ 4) := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun x => f x^2) (fun x => g x^2)
  simp only [← pow_mul,show 2*2 = 4 from rfl] at h
  unfold av
  rw [mul_pow,mul_mul_mul_comm _ (∑ x, f x ^ 4),← sq]
  exact mul_le_mul_of_nonneg_left h (sq_nonneg _)

private lemma split_moments (j : ι) {a b : Cube ι → ℝ}
    (ha : Degree (s.erase j) d a) (hb : Degree (s.erase j) e b)
    (he : ∀ x, f x = a x + pm (x j) * b x) :
    av (fun x => f x ^ 2) = av (fun x => a x ^ 2) + av (fun x => b x ^ 2) ∧
    av (fun x => f x ^ 4) =
      av (fun x => a x ^ 4) + 6 * av (fun x => a x ^ 2 * b x ^ 2) + av (fun x => b x ^ 4) := by
  have hf (x) : f (toggle j x) = a x - pm (x j)*b x := by
    rw [he,ha.toggle,hb.toggle,toggle_sign,neg_mul,sub_eq_add_neg]
  have h2 (x) : f x ^ 2 + f (toggle j x)^2 = 2 * (a x^2 + b x^2) := by
    rw [hf,he]
    cases h : x j <;> norm_num [pm] <;> ring
  have h4 (x) : f x ^ 4 + f (toggle j x)^4 = 2 * (a x^4 + 6*(a x^2*b x^2) + b x^4) := by
    rw [hf,he]
    cases h : x j <;> norm_num [pm] <;> ring
  constructor
  · have hh := congrArg av (funext h2)
    rw [av_add,av_toggle j (fun x => f x^2),av_scale,av_add] at hh
    linarith
  · have hh := congrArg av (funext h4)
    rw [av_add,av_toggle j (fun x => f x^4),av_scale,av_add,av_add,av_scale] at hh
    linarith

/-- Two-point fourth-moment inequality, tensorized by separating one sign at a time. -/
theorem Degree.fourth (hf : Degree s d f) :
    av (fun x => f x ^ 4) ≤ (3^d * av (fun x => f x ^ 2))^2 := by
  induction s using Finset.induction_on generalizing d f with
  | empty =>
    obtain ⟨c,rfl⟩ := hf.eq_const (.inl rfl)
    rw [av_const,av_const,mul_pow,← pow_mul c]
    exact le_mul_of_one_le_left (by positivity) (one_le_pow₀ (one_le_pow₀ (by norm_num)))
  | @insert j s hj ih =>
    cases d with
    | zero =>
      obtain ⟨c,rfl⟩ := hf.eq_const (.inr rfl)
      rw [av_const,av_const,pow_zero,one_mul]
      exact le_of_eq (by ring)
    | succ d =>
      obtain ⟨a,b,ha,hb,_,he⟩ := hf.separate j
      obtain ⟨h2,h4⟩ := split_moments j ha hb he
      simp only [Finset.erase_insert hj,Nat.add_sub_cancel] at ha hb
      let A := 3^(d+1) * av (fun x => a x^2)
      let B := 3^d * av (fun x => b x^2)
      have hA : 0 ≤ A := mul_nonneg (by positivity) (av_sq_nonneg _)
      have hB : 0 ≤ B := mul_nonneg (by positivity) (av_sq_nonneg _)
      have hA' : av (fun x => a x^4) ≤ A^2 := ih ha
      have hB' : av (fun x => b x^4) ≤ B^2 := ih hb
      have hc : av (fun x => a x^2*b x^2) ≤ A*B := by
        apply le_of_sq_le_sq _ (mul_nonneg hA hB)
        rw [mul_pow]
        have hn : 0 ≤ av (fun x => b x^4) := by unfold av; positivity
        exact (av_cauchy a b).trans (mul_le_mul hA' hB' hn (sq_nonneg _))
      rw [h2,h4,mul_add,show 3^(d+1) * av (fun x => b x^2) = 3*B by unfold B; ring]
      change _ ≤ (A+3*B)^2
      nlinarith [sq_nonneg B]

end TensorEngine.BorelFeedback.VarDim.SignCube
