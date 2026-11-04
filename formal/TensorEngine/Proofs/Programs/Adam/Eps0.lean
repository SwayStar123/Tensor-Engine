/- Adam at ε = 0 after one step from zero moments is the sign update (bias correction cancels the moments' scale), so
   the executed readout moves by η sign(f_0 act(h2_0,i)) per neuron: the exact formula behind the failure of the
   ε → 0 limits (`Eps0Limit.lean`). -/
import Mathlib.Basic.Real.Sign
import TensorEngine.Proofs.NetLaw.Adam

open Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX

/-- Adam's first update from zero moments: g/(|g| + ε) (bias correction cancels the moments' scale). -/
lemma adamUpd_one {β₁ β₂ : ℝ} (hβ₁ : β₁ ≠ 1) (hβ₂ : β₂ ≠ 1) (e g : ℝ) :
    Training.adamUpd β₁ β₂ e 1 ((1 - β₁) * g) ((1 - β₂) * (g * g)) = g / (|g| + e) := by
  have h₁ : 1 - β₁ ≠ 0 := sub_ne_zero.2 hβ₁.symm
  have h₂ : 1 - β₂ ≠ 0 := sub_ne_zero.2 hβ₂.symm
  unfold Training.adamUpd
  rw [pow_one, pow_one, mul_div_cancel_left₀ _ h₁, mul_div_cancel_left₀ _ h₂, Real.sqrt_mul_self_eq_abs]

/-- At ε = 0 it is the sign of the gradient (0/0 read as 0). -/
lemma div_abs_eq_sign (g : ℝ) : g / (|g| + 0) = Real.sign g := by
  rw [add_zero]
  rcases lt_trichotomy g 0 with h | rfl | h
  · rw [abs_of_neg h, Real.sign_of_neg h, div_neg, div_self h.ne]
  · simp
  · rw [abs_of_pos h, Real.sign_of_pos h, div_self h.ne']

lemma sign_pos_mul {k : ℝ} (hk : 0 < k) (z : ℝ) : Real.sign (k * z) = Real.sign z := by
  rcases lt_trichotomy z 0 with h | rfl | h
  · rw [Real.sign_of_neg h, Real.sign_of_neg (mul_neg_of_pos_of_neg hk h)]
  · simp
  · rw [Real.sign_of_pos h, Real.sign_of_pos (mul_pos hk h)]

lemma sign_mul_mul_self (f a : ℝ) : Real.sign (f * a) * a = Real.sign f * |a| := by
  rcases lt_trichotomy f 0 with hf | rfl | hf
  · rcases lt_trichotomy a 0 with ha | rfl | ha
    · rw [Real.sign_of_pos (mul_pos_of_neg_of_neg hf ha), Real.sign_of_neg hf, abs_of_neg ha]
      ring
    · simp
    · rw [Real.sign_of_neg (mul_neg_of_neg_of_pos hf ha), Real.sign_of_neg hf, abs_of_pos ha]
  · simp
  · rcases lt_trichotomy a 0 with ha | rfl | ha
    · rw [Real.sign_of_neg (mul_neg_of_pos_of_neg hf ha), Real.sign_of_pos hf, abs_of_neg ha]
      ring
    · simp
    · rw [Real.sign_of_pos (mul_pos hf ha), Real.sign_of_pos hf, abs_of_pos ha]

variable {c : Cfg}

/-- **One executed Adam step from zero moments moves each readout weight by η g/(|g| + ε/n)**, g the gradient. -/
lemma run_one_v (hβ₁ : c.β₁ ≠ 1) (hβ₂ : c.β₂ ≠ 1) {n : ℕ}
    (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) (i : Fin n) :
    (run c (networkState θ) 1).v i = θ.2.2 i - c.η *
      (netGradV c.act c.dl θ.2.1 θ.1 θ.2.2 x0 i / (|netGradV c.act c.dl θ.2.1 θ.1 θ.2.2 x0 i| + c.ε / n)) := by
  simp only [run, step, networkState, Pi.zero_apply, mul_zero, zero_add]
  rw [adamUpd_one hβ₁ hβ₂]

/-! ### The ε-failure configuration and its test: the readout's sign step through (v_0 − v_1) tanh(h2_0) -/

/-- tanh with the squared loss (ℓ' = id), any η, β₁, β₂, ε. -/
def eps0Cfg (η β₁ β₂ ε : ℝ) : Cfg := ⟨Real.tanh, fun y => 1 - Real.tanh y ^ 2, id, η, β₁, β₂, ε⟩

/-- The selected quantities: v_0, v_1, h2_0. -/
def eps0Sel : Fin 3 → Fin 5 × ℕ := ![(3, 0), (3, 1), (2, 0)]

/-- The test function (v_0 − v_1) tanh(h2_0). -/
def eps0Test (u : Fin 3 → ℝ) : ℝ := (u 0 - u 1) * Real.tanh (u 2)

/-- The average of the test over the neurons after 0 and 1 steps. -/
def eps0Avg (c : Cfg) {n : ℕ} (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) : ℝ :=
  (∑ i, eps0Test fun d => stateQ c (run c (networkState θ) (eps0Sel d).2) (eps0Sel d).1 i) / n

/-- The average of |tanh h2_0|. -/
def absTanhAvg {n : ℕ} (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) : ℝ :=
  (∑ i, |Real.tanh (netH2 Real.tanh θ.2.1 θ.1 x0 i)|) / n

/-- **At ε = 0 the readout moves by η sign(f_0 tanh h2_0,i)** (reading 0/0 as 0, i.e. except where the gradient
    vanishes). -/
lemma run_one_v_eps0 {η β₁ β₂ : ℝ} (hβ₁ : β₁ ≠ 1) (hβ₂ : β₂ ≠ 1) {n : ℕ}
    (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) (i : Fin n) :
    (run (eps0Cfg η β₁ β₂ 0) (networkState θ) 1).v i = θ.2.2 i - η * Real.sign
      (netOut Real.tanh θ.2.1 θ.1 θ.2.2 x0 * Real.tanh (netH2 Real.tanh θ.2.1 θ.1 x0 i)) := by
  have hn : 0 < n := Fin.pos i
  set f0 := netOut Real.tanh θ.2.1 θ.1 θ.2.2 x0
  set a := Real.tanh (netH2 Real.tanh θ.2.1 θ.1 x0 i)
  rw [run_one_v (c := eps0Cfg η β₁ β₂ 0) hβ₁ hβ₂ θ i]
  refine congrArg (θ.2.2 i - η * ·) ?_
  show f0 * (1 / (n : ℝ)) * a / (|f0 * (1 / (n : ℝ)) * a| + 0 / n) = _
  rw [zero_div, div_abs_eq_sign, show f0 * (1 / (n : ℝ)) * a = 1 / (n : ℝ) * (f0 * a) by ring]
  exact sign_pos_mul (one_div_pos.2 (Nat.cast_pos.2 hn)) _

/-- **At ε = 0 the test average is η sign(f_0) ⟨|tanh h2_0|⟩_n exactly**: the sign of the output at init
    times a positive average. -/
theorem eps0Avg_eq {η β₁ β₂ : ℝ} (hβ₁ : β₁ ≠ 1) (hβ₂ : β₂ ≠ 1) {n : ℕ}
    (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) :
    eps0Avg (eps0Cfg η β₁ β₂ 0) θ = η * Real.sign (netOut Real.tanh θ.2.1 θ.1 θ.2.2 x0) * absTanhAvg θ := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [eps0Avg, absTanhAvg]
  have hterm : ∀ i : Fin n, (eps0Test fun d => stateQ (eps0Cfg η β₁ β₂ 0)
      (run (eps0Cfg η β₁ β₂ 0) (networkState θ) (eps0Sel d).2) (eps0Sel d).1 i)
      = η * (Real.sign (netOut Real.tanh θ.2.1 θ.1 θ.2.2 x0) * |Real.tanh (netH2 Real.tanh θ.2.1 θ.1 x0 i)|) := by
    intro i
    set f0 := netOut Real.tanh θ.2.1 θ.1 θ.2.2 x0
    set a := Real.tanh (netH2 Real.tanh θ.2.1 θ.1 x0 i)
    have e : (eps0Test fun d => stateQ (eps0Cfg η β₁ β₂ 0)
        (run (eps0Cfg η β₁ β₂ 0) (networkState θ) (eps0Sel d).2) (eps0Sel d).1 i)
        = (θ.2.2 i - (run (eps0Cfg η β₁ β₂ 0) (networkState θ) 1).v i) * a := rfl
    rw [e, run_one_v_eps0 hβ₁ hβ₂ θ i, ← sign_mul_mul_self f0 a]
    ring
  simp only [eps0Avg, hterm, absTanhAvg, ← Finset.mul_sum, mul_div_assoc]
  ring

lemma tendsto_div_abs_add (g : ℝ) : Tendsto (fun e : ℝ => g / (|g| + e)) (𝓝 0) (𝓝 (g / (|g| + 0))) := by
  by_cases hg : g = 0
  · simp [hg]
  · exact (continuousAt_const.div (continuousAt_const.add continuousAt_id) (by simpa using abs_ne_zero.2 hg)).tendsto

/-- **At every finite width and every network the test average is continuous at ε = 0 from the right**: Adam's
    first update g/(|g| + ε/n) tends to sign g (also where g = 0). -/
theorem eps0Avg_tendsto {η β₁ β₂ : ℝ} (hβ₁ : β₁ ≠ 1) (hβ₂ : β₂ ≠ 1) {n : ℕ}
    (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) :
    Tendsto (fun ε => eps0Avg (eps0Cfg η β₁ β₂ ε) θ) (𝓝[>] 0) (𝓝 (eps0Avg (eps0Cfg η β₁ β₂ 0) θ)) := by
  set g : Fin n → ℝ := netGradV Real.tanh id θ.2.1 θ.1 θ.2.2 x0
  have hsum : ∀ ε, eps0Avg (eps0Cfg η β₁ β₂ ε) θ
      = (∑ i, η * (g i / (|g i| + ε / n)) * Real.tanh (netH2 Real.tanh θ.2.1 θ.1 x0 i)) / n := by
    intro ε
    refine congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun i _ => ?_)
    have e : (eps0Test fun d => stateQ (eps0Cfg η β₁ β₂ ε)
        (run (eps0Cfg η β₁ β₂ ε) (networkState θ) (eps0Sel d).2) (eps0Sel d).1 i)
        = (θ.2.2 i - (run (eps0Cfg η β₁ β₂ ε) (networkState θ) 1).v i)
          * Real.tanh (netH2 Real.tanh θ.2.1 θ.1 x0 i) := rfl
    rw [e, run_one_v (c := eps0Cfg η β₁ β₂ ε) hβ₁ hβ₂ θ i]
    change (θ.2.2 i - (θ.2.2 i - η * (g i / (|g i| + ε / n)))) * Real.tanh (netH2 Real.tanh θ.2.1 θ.1 x0 i) = _
    ring
  have h0 : Tendsto (fun ε : ℝ => ε / n) (𝓝[>] 0) (𝓝 0) :=
    ((continuous_id.div_const (n : ℝ)).tendsto' 0 0 (by simp)).mono_left nhdsWithin_le_nhds
  have hg : ∀ x : ℝ, Tendsto (fun ε : ℝ => x / (|x| + ε / n)) (𝓝[>] 0) (𝓝 (x / (|x| + 0 / n))) := fun x => by
    rw [zero_div]
    exact (tendsto_div_abs_add x).comp h0
  simp only [hsum]
  exact (tendsto_finsetSum _ fun i _ => ((hg (g i)).const_mul η).mul_const _).div_const _

end TensorEngine.Programs.AdamMlp
