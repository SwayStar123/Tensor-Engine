-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.RemainderFit

open MeasureTheory Finset
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- Append one parameter row, retaining the already fitted prefix and zeroing the unused suffix. -/
def appendParams (θ : P.Params) (t : Fin P.T)
    (a γ : Fin P.T → ℝ) (μ : ℝ) : P.Params where
  a := fun s r => if s < t then θ.a s r else if s = t then a r else 0
  gamma := fun s r => if s < t then θ.gamma s r else if s = t then γ r else 0
  mu := fun s => if s < t then θ.mu s else if s = t then μ else 0

theorem appendParams_of_lt (θ : P.Params) (t s r : Fin P.T) (hs : s < t)
    (a γ : Fin P.T → ℝ) (μ : ℝ) :
    (P.appendParams θ t a γ μ).a s r = θ.a s r ∧
      (P.appendParams θ t a γ μ).gamma s r = θ.gamma s r ∧
      (P.appendParams θ t a γ μ).mu s = θ.mu s := by simp [appendParams,hs]

theorem appendParams_self (θ : P.Params) (t r : Fin P.T) (a γ : Fin P.T → ℝ) (μ : ℝ) :
    (P.appendParams θ t a γ μ).a t r = a r ∧
      (P.appendParams θ t a γ μ).gamma t r = γ r ∧
      (P.appendParams θ t a γ μ).mu t = μ := by simp [appendParams]

theorem trim_appendParams (θ : P.Params) (t : Fin P.T)
    (a γ : Fin P.T → ℝ) (μ : ℝ) :
    (P.appendParams θ t a γ μ).trim t.val = θ.trim t.val := by
  unfold Params.trim
  congr 1 <;> funext j <;> by_cases hj : j < t <;> simp [appendParams,hj]

/-- The causal fit of the previous outputs and of the present input survives an append. -/
theorem appendParams_rows (θ : P.Params) (t s : Fin P.T) (z : Fin P.T → ℝ)
    (a γ : Fin P.T → ℝ) (μ : ℝ) :
    (s < t → P.rowG (P.appendParams θ t a γ μ) z s = P.rowG θ z s) ∧
    (s ≤ t → P.rowH (P.appendParams θ t a γ μ) z s = P.rowH θ z s) := by
  have he := P.trim_appendParams θ t a γ μ
  constructor
  · intro hs
    rw [← (P.row_trim (P.appendParams θ t a γ μ) t z s).1 hs,he,
      (P.row_trim θ t z s).1 hs]
  · intro hs
    rw [← (P.row_trim (P.appendParams θ t a γ μ) t z s).2 hs,he,
      (P.row_trim θ t z s).2 hs]

/-- Earlier exact Stein rows remain valid under a causal append. -/
theorem appendParams_stein (ρ : C → ℝ) (θ : P.Params) (t s : Fin P.T) (hs : s < t)
    (a γ : Fin P.T → ℝ) (μ : ℝ) (he : P.SteinAt ρ θ s) :
    P.SteinAt ρ (P.appendParams θ t a γ μ) s := by
  intro i hi
  simp_rw [(P.appendParams_rows θ t s _ a γ μ).2 hs.le]
  refine (he i hi).trans ?_
  refine sum_congr rfl fun j hj => ?_
  have hjs : j < s := (mem_filter.mp hj).2.1
  rw [(P.appendParams_of_lt θ t j i (hjs.trans hs) a γ μ).1,
    (P.appendParams_of_lt θ t s j hs a γ μ).2.1]

/-- A solution can be chosen within one unit of the minimal sup radius, with zero inactive coefficients. -/
theorem gamma_near_minimum (θ : P.Params) (t : Fin P.T) (b : Fin P.T → ℝ)
    (h : ∃ γ : Fin P.T → ℝ, ∀ s ∈ P.opposite t,
      (∑ i ∈ P.opposite t, (if s ≤ i then θ.a i s else 0)*γ i) = b s) :
    ∃ γ : Fin P.T → ℝ,
      (∀ s ∉ P.opposite t, γ s = 0) ∧
      (∀ s ∈ P.opposite t, (∑ i ∈ P.opposite t, (if s ≤ i then θ.a i s else 0)*γ i) = b s) ∧
      ∀ s ∈ P.opposite t, |γ s| ≤
        sInf {B : ℝ | 0 ≤ B ∧ ∃ g : Fin P.T → ℝ, (∀ j, |g j| ≤ B) ∧
          ∀ r ∈ P.opposite t,
          (∑ i ∈ P.opposite t, (if r ≤ i then θ.a i r else 0)*g i) =
          (∑ i ∈ P.opposite t, (if r ≤ i then θ.a i r else 0)*γ i)} + 1 := by
  let S := {B : ℝ | 0 ≤ B ∧ ∃ g : Fin P.T → ℝ, (∀ j, |g j| ≤ B) ∧
    ∀ r ∈ P.opposite t, (∑ i ∈ P.opposite t, (if r ≤ i then θ.a i r else 0)*g i) = b r}
  have hS : S.Nonempty := by
    obtain ⟨γ,hγ⟩ := h
    refine ⟨∑ r, |γ r|,sum_nonneg (fun _ _ => abs_nonneg _),γ,fun r => ?_,hγ⟩
    exact single_le_sum (f := fun i : Fin P.T => |γ i|) (fun _ _ => abs_nonneg _) (mem_univ r)
  have hLb : BddBelow S := ⟨0,fun _ h => h.1⟩
  obtain ⟨B,hB,hB'⟩ := exists_lt_of_csInf_lt hS (lt_add_of_pos_right (sInf S) zero_lt_one)
  obtain ⟨hB₀,g,hg,hg'⟩ := hB
  let γ (s : Fin P.T) := if s ∈ P.opposite t then g s else 0
  have he (s : Fin P.T) (hs : s ∈ P.opposite t) :
      (∑ i ∈ P.opposite t, (if s ≤ i then θ.a i s else 0)*γ i) = b s := by
    refine (sum_congr rfl fun i hi => ?_).trans (hg' s hs)
    simp only [γ,if_pos hi]
  refine ⟨γ,fun s hs => if_neg hs,he,fun s hs => ?_⟩
  have hset : {D : ℝ | 0 ≤ D ∧ ∃ f : Fin P.T → ℝ, (∀ j, |f j| ≤ D) ∧
      ∀ r ∈ P.opposite t, (∑ i ∈ P.opposite t, (if r ≤ i then θ.a i r else 0)*f i) =
        (∑ i ∈ P.opposite t, (if r ≤ i then θ.a i r else 0)*γ i)} = S := by
    ext D
    change (0 ≤ D ∧ _) ↔ (0 ≤ D ∧ _)
    apply and_congr_right
    intro _
    refine exists_congr fun f => and_congr_right fun _ => ?_
    constructor <;> intro H r hr <;> simpa only [he r hr] using H r hr
  rw [hset]
  simp only [γ,if_pos hs]
  exact (hg s).trans hB'.le

/-- Unpadding the inner product of two class vectors. -/
theorem inner_embed (n : C → ℕ) (c : C) (u v : Fin (n c) → ℝ) :
    ⟪embed n c u,embed n c v⟫_ℝ = ∑ i, u i*v i := by
  simp only [PiLp.inner_apply, RCLike.inner_apply, conj_trivial,embed,WithLp.ofLp_toLp]
  rw [Fintype.sum_sigma,sum_eq_single c]
  · refine sum_congr rfl fun i _ => ?_
    simp [mul_comm]
  · intro d _ hd
    simp [hd]
  · simp

/-- At its actual class, the padded G-error is exactly the scalar history discrepancy. -/
theorem fitted_gError_coord (n : C → ℕ) (x : P.Sample n) (θ : P.Params)
    {k : ℕ} (hk : k ≤ P.T) (j : Fin k) (c : C) (hc : P.spec.outputClass j = c)
    (i : Fin (n c)) :
    (P.gError n x θ (Fin.castLE hk j)).ofLp ⟨c,i⟩ =
      history P.spec c (execute P.spec n x.1 k) i j -
        P.rowG θ (P.gaussianRow n x c i) (Fin.castLE hk j) := by
  subst c
  unfold gError
  rw [WithLp.ofLp_sub,Pi.sub_apply,P.output_execute]
  simp only [embed,Fin.val_castLE,WithLp.ofLp_toLp,dite_true,history,if_true,execute_at,Fin.val_last]

end TensorEngine.VardimReal.BetaStar.Program
