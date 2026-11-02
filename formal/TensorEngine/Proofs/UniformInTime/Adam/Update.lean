/- The executed Adam run in normalized coordinates (p8 Lemma 2) and the orientation symmetry (p8 Lemma 3).

   `cfg`: tanh, its derivative, the squared-loss derivative f − y. `traj θ₀ t`: the coordinates (u, A = W/√n, a) after
   t steps of `AdamMlp.run` from iid weights θ₀ with zero moments; bias correction turns the EMA moments into the
   π-weighted averages of `upd`, and the μP epsilons ε/n, ε/(n√n) cancel the gradients' width factors. -/
import TensorEngine.Proofs.UniformInTime.Adam.Defs
import TensorEngine.Proofs.NetLaw.Adam

open Finset

noncomputable section

namespace TensorEngine.UniformInTime.Adam

open TensorEngine.UniformInTime.Tanh TensorEngine.Programs TensorEngine.Programs.GenX

variable {n : ℕ}

/-- tanh, its derivative 1 − tanh², the squared loss ℓ(f) = (f − y)²/2. -/
def cfg (η β₁ β₂ ε y : ℝ) : AdamMlp.Cfg := ⟨Real.tanh, fun x => 1 - Real.tanh x ^ 2, fun f => f - y, η, β₁, β₂, ε⟩

/-- The executed weights of a network state. -/
def weightsOf (S : AdamMlp.Net n) : Weights n := ⟨S.U, S.W, S.v⟩

/-- The coordinates after t executed Adam steps from the weights θ₀ and zero moments. -/
def traj (η β₁ β₂ ε y : ℝ) (θ₀ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) (t : ℕ) : State n :=
  coordinates (weightsOf (AdamMlp.run (cfg η β₁ β₂ ε y) (AdamMlp.networkState θ₀) t))

/-! ### Adam's bias-corrected ratio of an EMA history -/

/-- Zero-started EMA moments are the β-weighted sums of the history. -/
private lemma ema_eq {β : ℝ} {M g : ℕ → ℝ} (h0 : M 0 = 0) (hM : ∀ s, M (s + 1) = β * M s + (1 - β) * g s)
    (t : ℕ) : M t = ∑ s ∈ range t, (1 - β) * β ^ (t - 1 - s) * g s := by
  induction t with
  | zero => simp [h0]
  | succ t ih =>
    rw [hM, ih, sum_range_succ, mul_sum, Nat.add_sub_cancel, Nat.sub_self, pow_zero, mul_one]
    congr 1
    refine sum_congr rfl fun s hs => ?_
    have hs := mem_range.mp hs
    rw [show t - s = t - 1 - s + 1 by omega, pow_succ]
    ring

/-- Bias correction turns the EMA weights into π: (1 − β) β^(t−s) / (1 − β^(t+1)) = π_{t,s}(β). -/
private lemma bias_corr {β : ℝ} (hβ : 0 ≤ β) (hβ' : β < 1) (t : ℕ) (g : ℕ → ℝ) :
    (∑ s ∈ range (t + 1), (1 - β) * β ^ (t + 1 - 1 - s) * g s) / (1 - β ^ (t + 1)) =
      ∑ s ∈ range (t + 1), piW β t s * g s := by
  have hS : 0 < ∑ j ∈ range (t + 1), β ^ j :=
    sum_pos' (fun j _ => pow_nonneg hβ j) ⟨0, by simp, by simp⟩
  have hg : 1 - β ^ (t + 1) = (1 - β) * ∑ j ∈ range (t + 1), β ^ j := by
    linear_combination geom_sum_mul β (t + 1)
  have hb : (1 - β) ≠ 0 := by linarith
  rw [hg, sum_div, Nat.add_sub_cancel]
  refine sum_congr rfl fun s _ => ?_
  rw [piW]
  field_simp

/-- The executed Adam update of a history g = k G (k > 0, eps k ε) is `upd` of G. -/
private lemma adamUpd_eq {β₁ β₂ ε k : ℝ} (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1)
    (hk : 0 < k) {M V g G : ℕ → ℝ} (hg : ∀ s, g s = k * G s) (hM0 : M 0 = 0)
    (hM : ∀ s, M (s + 1) = β₁ * M s + (1 - β₁) * g s) (hV0 : V 0 = 0)
    (hV : ∀ s, V (s + 1) = β₂ * V s + (1 - β₂) * (g s * g s)) (t : ℕ) :
    Training.adamUpd β₁ β₂ (k * ε) (t + 1) (M (t + 1)) (V (t + 1)) = upd β₁ β₂ ε t G := by
  rw [Training.adamUpd, upd, ema_eq hM0 hM, ema_eq hV0 hV, bias_corr hβ₁ hβ₁', bias_corr hβ₂ hβ₂']
  have h1 : ∑ s ∈ range (t + 1), piW β₁ t s * g s = k * ∑ s ∈ range (t + 1), piW β₁ t s * G s := by
    rw [mul_sum]
    exact sum_congr rfl fun s _ => by rw [hg]; ring
  have h2 : ∑ s ∈ range (t + 1), piW β₂ t s * (g s * g s) = k ^ 2 * ∑ s ∈ range (t + 1), piW β₂ t s * G s ^ 2 := by
    rw [mul_sum]
    exact sum_congr rfl fun s _ => by rw [hg]; ring
  rw [h1, h2, Real.sqrt_mul (sq_nonneg k), Real.sqrt_sq hk.le,
    show k * Real.sqrt _ + k * ε = k * (ε + Real.sqrt (∑ s ∈ range (t + 1), piW β₂ t s * G s ^ 2)) by ring,
    mul_div_mul_left _ _ hk.ne']

/-! ### The executed gradients in coordinates -/

section Gradients

variable (hn : 0 < n) (y : ℝ) (w : Weights n)
include hn

private lemma delta2_eq (i : Fin n) :
    netDelta2 Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) w.W w.U w.v input i =
      (out (coordinates w) - y) * p (coordinates w) i := by
  have hf := forward_coordinates hn w
  simp only [netDelta2, p, D, hf.2.2.1, hf.2.2.2.1, hf.2.2.2.2]
  ring

private lemma gradV_eq (i : Fin n) :
    netGradV Real.tanh (fun f => f - y) w.W w.U w.v input i =
      1 / n * ((out (coordinates w) - y) * z (coordinates w) i) := by
  have hf := forward_coordinates hn w
  simp only [netGradV, z, hf.2.2.2.1, hf.2.2.2.2]
  ring

private lemma gradW_eq (i j : Fin n) :
    netGradW Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) w.W w.U w.v input i j =
      1 / (n * Real.sqrt n) * ((out (coordinates w) - y) * (p (coordinates w) i * x (coordinates w) j)) := by
  have hf := forward_coordinates hn w
  have h1 : netH1 w.U input j = w.U j 0 := by simp [netH1, Fin.sum_univ_two, input]
  simp only [netGradW, delta2_eq hn y w, x, hf.1, h1]
  field_simp

private lemma gradU_eq (i : Fin n) :
    netGradU Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) w.W w.U w.v input i 0 =
      1 / n * ((out (coordinates w) - y) * c (coordinates w) i) := by
  have hf := forward_coordinates hn w
  have h1 : netH1 w.U input i = w.U i 0 := by simp [netH1, Fin.sum_univ_two, input]
  have hb : netDx1 Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - y) w.W w.U w.v input i =
      (out (coordinates w) - y) * b (coordinates w) i := by
    simp only [netDx1, TensorEngine.Ops.linearT_apply, delta2_eq hn y w, b, hf.2.1, mul_sum, sum_mul]
    exact sum_congr rfl fun l _ => by ring
  simp only [netGradU, hb, h1, c, D, hf.1, show input 0 = 1 from rfl]
  ring

end Gradients

theorem traj_out (hn : 0 < n) (η β₁ β₂ ε y : ℝ) (θ₀ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ))
    (t : ℕ) :
    out (traj η β₁ β₂ ε y θ₀ t) =
      netOut Real.tanh (AdamMlp.run (cfg η β₁ β₂ ε y) (AdamMlp.networkState θ₀) t).W
        (AdamMlp.run (cfg η β₁ β₂ ε y) (AdamMlp.networkState θ₀) t).U
        (AdamMlp.run (cfg η β₁ β₂ ε y) (AdamMlp.networkState θ₀) t).v AdamMlp.x0 :=
  (forward_coordinates hn _).2.2.2.2

/-- p8 Lemma 2: the executed run is the normalized Adam recursion (3.6)–(3.7). -/
theorem traj_isTraj (hn : 0 < n) {η β₁ β₂ ε y : ℝ} (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 ≤ β₂) (hβ₂' : β₂ < 1)
    (θ₀ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) :
    IsTraj η β₁ β₂ ε y (traj η β₁ β₂ ε y θ₀) := by
  set R := AdamMlp.run (cfg η β₁ β₂ ε y) (AdamMlp.networkState θ₀)
  have hc (t : ℕ) := forward_coordinates hn (weightsOf (R t))
  have hpos : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.mpr hpos
  refine ⟨fun t i => ?_, fun t i => ?_, fun t i j => ?_⟩
  · have hu := adamUpd_eq (ε := ε) hβ₁ hβ₁' hβ₂ hβ₂' (one_div_pos.mpr hpos) (M := fun s => (R s).mv i)
      (V := fun s => (R s).wv i) (G := fun s => res y (traj η β₁ β₂ ε y θ₀) s * z (traj η β₁ β₂ ε y θ₀ s) i)
      (fun s => gradV_eq hn y (weightsOf (R s)) i) rfl (fun s => rfl) rfl (fun s => rfl) t
    rw [traj, traj, (hc _).2.2.1, (hc _).2.2.1, ← hu, one_div_mul_eq_div]
    rfl
  · have hu := adamUpd_eq (ε := ε) hβ₁ hβ₁' hβ₂ hβ₂' (one_div_pos.mpr hpos) (M := fun s => (R s).mU i 0)
      (V := fun s => (R s).wU i 0) (G := fun s => res y (traj η β₁ β₂ ε y θ₀) s * c (traj η β₁ β₂ ε y θ₀ s) i)
      (fun s => gradU_eq hn y (weightsOf (R s)) i) rfl (fun s => rfl) rfl (fun s => rfl) t
    rw [traj, traj, (hc _).1, (hc _).1, ← hu, one_div_mul_eq_div]
    rfl
  · have hu := adamUpd_eq (ε := ε) hβ₁ hβ₁' hβ₂ hβ₂' (one_div_pos.mpr (mul_pos hpos hs))
      (M := fun s => (R s).mW i j) (V := fun s => (R s).wW i j)
      (G := fun s => res y (traj η β₁ β₂ ε y θ₀) s * (p (traj η β₁ β₂ ε y θ₀ s) i * x (traj η β₁ β₂ ε y θ₀ s) j))
      (fun s => gradW_eq hn y (weightsOf (R s)) i j) rfl (fun s => rfl) rfl (fun s => rfl) t
    have hW : (R (t + 1)).W i j = (R t).W i j - η / Real.sqrt n *
        Training.adamUpd β₁ β₂ (ε / (n * Real.sqrt n)) (t + 1) ((R (t + 1)).mW i j) ((R (t + 1)).wW i j) := rfl
    rw [traj, traj, (hc _).2.1, (hc _).2.1]
    change (R (t + 1)).W i j / Real.sqrt n = (R t).W i j / Real.sqrt n - _
    rw [hW, ← hu, one_div_mul_eq_div, sub_div]
    congr 1
    rw [div_mul_eq_mul_div, div_div, Real.mul_self_sqrt hpos.le]
    ring

/-- Negate the readout block. -/
def flipA (θ : State n) : State n :=
  WithLp.toLp 2 (Sum.elim (fun i => θ (Sum.inl i))
    (Sum.elim (fun ij => θ (Sum.inr (Sum.inl ij))) (fun i => -θ (Sum.inr (Sum.inr i)))))

private lemma flipA_h (θ : State n) : u (flipA θ) = u θ ∧ A (flipA θ) = A θ ∧ h (flipA θ) = h θ := by
  have hu : u (flipA θ) = u θ := by funext i; simp [u, flipA]
  have hA : A (flipA θ) = A θ := by funext i j; simp [A, flipA]
  exact ⟨hu, hA, by funext i; simp only [h, x, hu, hA]⟩

lemma flipA_coords (θ : State n) :
    u (flipA θ) = u θ ∧ A (flipA θ) = A θ ∧ a (flipA θ) = -a θ ∧ z (flipA θ) = z θ ∧ out (flipA θ) = -out θ := by
  obtain ⟨hu, hA, hh⟩ := flipA_h θ
  have ha : a (flipA θ) = -a θ := by funext i; simp [a, flipA]
  have hz : z (flipA θ) = z θ := by funext i; simp only [z, hh]
  refine ⟨hu, hA, ha, hz, ?_⟩
  simp only [out, ha, hz, Pi.neg_apply, neg_mul, sum_neg_distrib, neg_div]

private lemma norm₂_neg (w : Fin n → ℝ) : norm₂ (-w) = norm₂ w := by
  simp [norm₂, normalized]

lemma initEvent_flipA {ε Y : ℝ} {θ : State n} (h : InitEvent ε Y θ) : InitEvent ε Y (flipA θ) := by
  obtain ⟨-, hA, ha, hz, ho⟩ := flipA_coords θ
  refine ⟨hA ▸ h.operator, ha ▸ (norm₂_neg (a θ)).symm ▸ h.readout, ?_, hz ▸ h.feature, ?_⟩
  · simpa [norm₄, ha] using h.fourth
  · simpa [ho] using h.output

/-- `upd` is odd in the gradient history. -/
private lemma upd_neg (β₁ β₂ ε : ℝ) (t : ℕ) (g : ℕ → ℝ) : upd β₁ β₂ ε t (fun s => -g s) = -upd β₁ β₂ ε t g := by
  simp only [upd, neg_sq, mul_neg, sum_neg_distrib, neg_div]

/-- p8 Lemma 3: (a, y, f) ↦ (−a, −y, −f) preserves the executed dynamics. -/
theorem isTraj_flipA {η β₁ β₂ ε y : ℝ} {θ : ℕ → State n} (h : IsTraj η β₁ β₂ ε y θ) :
    IsTraj η β₁ β₂ ε (-y) (fun t => flipA (θ t)) := by
  have hc (t : ℕ) := flipA_coords (θ t)
  have hr (s : ℕ) : res (-y) (fun t => flipA (θ t)) s = -res y θ s := by
    simp only [res, (hc s).2.2.2.2]
    ring
  have hp (t : ℕ) (i : Fin n) : p (flipA (θ t)) i = -p (θ t) i := by
    simp only [p, (hc t).2.2.1, (flipA_h (θ t)).2.2, Pi.neg_apply, neg_mul]
  have hx (t : ℕ) : x (flipA (θ t)) = x (θ t) := by funext i; simp only [x, (hc t).1]
  have hcc (t : ℕ) (i : Fin n) : c (flipA (θ t)) i = -c (θ t) i := by
    simp only [c, b, hp, (hc t).1, (hc t).2.1, mul_neg, sum_neg_distrib]
  refine ⟨fun t i => ?_, fun t i => ?_, fun t i j => ?_⟩
  · simp only [(hc _).2.2.1, (hc _).2.2.2.1, hr, Pi.neg_apply, neg_mul, upd_neg, h.a_step]
    ring
  · simp only [(hc _).1, hr, hcc, neg_mul_neg, h.u_step]
  · simp only [(hc _).2.1, hr, hp, hx, neg_mul, mul_neg, neg_neg, h.A_step]

end TensorEngine.UniformInTime.Adam
