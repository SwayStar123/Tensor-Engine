/- The executed Adam network at degree p, no uniform integrability hypothesis, for every quantity except h2_t (round 4).

   `adam_net_avg_degree` (Adam.lean) reduces degree p to the empirical uniform integrability of the executed rows.
   For h1_t = U_t x0, act(h1_t), v_t and δh2_t this holds with no hypothesis: Adam's update is bounded (`adS_bound`:
   |h1_t − h1_0| ≤ t η B, |v_t − v_0| ≤ t η B), act and act' are bounded, and δh2_t = ℓ'(f_t) v_t act'(h2_t) carries
   the loss scalar ℓ'(f_t), which exceeds a fixed threshold only with probability → 0 (`adam_dl_eventual_bound`).
   So every row is dominated by a loss scalar times (1 + ‖(h1_0, v_0)‖), the first two G-vars, which are exact
   Gaussian row sums of two independent matrices applied to the constant 1 (`tailUI_initCols`: rank stable), and
   every degree-p average of these quantities converges (`AdamAll.lean`, `adam_net_avg_all_degrees`, which also
   treats h2_t: its rows involve W_0 applied to vectors that depend on W_0). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Adam.Limit
import TensorEngine.Proofs.StableDegree.Domination
import TensorEngine.Proofs.StableDegree.Stable

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.StableDeg

open Limits (PseudoLipschitz)

/-- The first two G-vars (h1_0, v_0) of the executed Adam program, as a width-indexed array of rows. -/
def initCols (c : AdamMlp.Cfg) (T : ℕ) :
    (n : ℕ) → (Idx (AdamMlp.K T + 1) n → ℝ) → Fin n → Fin 2 → ℝ :=
  fun _ Ws i j => AdamMlp.aA c T Ws i j

/-- The first two executed G-vars are the G-vars of a two-instruction program with constant inputs. -/
lemma initCols_eq (c : AdamMlp.Cfg) (T : ℕ) (n : ℕ) (Ws : Idx (AdamMlp.K T + 1) n → ℝ) :
    initCols c T n Ws = GenX.gvarsT (AdamMlp.aMat T) AdamMlp.aTr
      (GenX.xM (fun _ => 1) (fun _ _ _ => 1) (fun _ _ _ => 0)) n 2 Ws := by
  have h2 : 2 ≤ AdamMlp.K T := by unfold AdamMlp.K; omega
  have hcongr := gvarsT_congr_X (AdamMlp.aMat T) AdamMlp.aTr (AdamMlp.Xexec c)
    (GenX.xM (fun _ => 1) (fun _ _ _ => 1) (fun _ _ _ => 0)) n Ws 2 (fun k hk G j => by
      interval_cases k <;> simp [AdamMlp.Xexec, GenX.eventInput, AdamMlp.phiRow, GenX.xM])
  rw [← hcongr, ← GenX.gvarsT_restrictD (AdamMlp.aMat T) AdamMlp.aTr (AdamMlp.Xexec c) h2 Ws]
  funext i j
  simp only [initCols, AdamMlp.aA, eg, AdamMlp.aG]
  rw [dite_eq_left (lt_of_lt_of_le j.isLt h2)]
  rfl

/-- **Uniform integrability of h1_0 and v_0**, every order. -/
theorem tailUI_initCols (c : AdamMlp.Cfg) (T : ℕ) (p : ℕ) : TailUI (p + 1) (initCols c T) := by
  have hφ : GenX.JointPL (fun (_ : ℕ) (_ _ : _ → ℝ) => (1 : ℝ)) := fun a => ⟨0, 0, fun u v => by simp⟩
  have hψ : GenX.JointPL (fun (_ : ℕ) (_ _ : _ → ℝ) => (0 : ℝ)) := fun a => ⟨0, 0, fun u v => by simp⟩
  have hRS := GenX.rankStableG_of_momentFree (AdamMlp.aMat T) AdamMlp.aTr (fun _ => 1) hφ hψ
    (fun a m m' u => rfl) 2
  have h := tailUI_of_rankStable (AdamMlp.aMat T) AdamMlp.aTr (fun _ => 1) (fun _ _ _ => 1) (fun _ _ _ => 0)
    hφ hψ 2 hRS p
  have he : initCols c T = fun n Ws => GenX.gvarsT (AdamMlp.aMat T) AdamMlp.aTr
      (GenX.xM (fun _ => 1) (fun _ _ _ => 1) (fun _ _ _ => 0)) n 2 Ws := by
    funext n Ws
    exact initCols_eq c T n Ws
  rw [he]
  exact h

/-! ### Bounded drift of h1_t and v_t -/

section Drift

variable {c : AdamMlp.Cfg}

/-- Adam's update is bounded by one constant on all histories of length ≤ N. -/
lemma adS_bound_le (hc : AdamMlp.Reg c) (N : ℕ) : ∃ B : ℝ, 0 ≤ B ∧ ∀ t ≤ N, ∀ g : Fin t → ℝ, |AdamMlp.adS c g| ≤ B := by
  choose B hB0 hB using fun t => AdamMlp.adS_bound (c := c) hc.β₂pos hc.β₂lt hc.εpos t
  refine ⟨∑ t ∈ range (N + 1), B t, sum_nonneg fun t _ => hB0 t, fun t ht g => ?_⟩
  exact (hB t g).trans (single_le_sum (f := B) (fun t _ => hB0 t) (mem_range.2 (Nat.lt_succ_of_le ht)))

variable {B : ℝ} {N : ℕ} (hB : ∀ t ≤ N, ∀ g : Fin t → ℝ, |AdamMlp.adS c g| ≤ B) (u z : ℕ → ℝ)

include hB

lemma h1_drift : ∀ t ≤ N, |AdamMlp.h1 c u z t - u 0| ≤ |c.η| * (t * B) := by
  intro t
  induction t with
  | zero =>
      intro _
      rw [AdamMlp.h1]
      simp
  | succ t ih =>
      intro ht
      have h1 := ih (Nat.le_of_succ_le ht)
      have hb := hB (t + 1) ht (fun r : Fin (t + 1) => AdamMlp.d1 c u z r * c.dact (AdamMlp.h1 c u z r))
      have hstep : AdamMlp.h1 c u z (t + 1) = AdamMlp.h1 c u z t - c.η * AdamMlp.adS c
          (fun r : Fin (t + 1) => AdamMlp.d1 c u z r * c.dact (AdamMlp.h1 c u z r)) := by
        simp only [AdamMlp.h1_succ, AdamMlp.uCarry_adam, AdamMlp.uDir_adam]
      rw [hstep]
      have : |AdamMlp.h1 c u z t - c.η * AdamMlp.adS c (fun r : Fin (t + 1) =>
          AdamMlp.d1 c u z r * c.dact (AdamMlp.h1 c u z r)) - u 0|
          ≤ |AdamMlp.h1 c u z t - u 0| + |c.η| * B := by
        have e : AdamMlp.h1 c u z t - c.η * AdamMlp.adS c (fun r : Fin (t + 1) =>
            AdamMlp.d1 c u z r * c.dact (AdamMlp.h1 c u z r)) - u 0
            = (AdamMlp.h1 c u z t - u 0) - c.η * AdamMlp.adS c (fun r : Fin (t + 1) =>
              AdamMlp.d1 c u z r * c.dact (AdamMlp.h1 c u z r)) := by ring
        rw [e]
        refine (abs_sub _ _).trans ?_
        rw [abs_mul]
        gcongr
      push_cast
      nlinarith [abs_nonneg c.η]

lemma vv_drift : ∀ t ≤ N, |AdamMlp.vv c u z t - u 1| ≤ |c.η| * (t * B) := by
  intro t ht
  simp only [AdamMlp.vv, AdamMlp.vCarry_adam, AdamMlp.vDir_adam]
  have e : u 1 - c.η * ∑ s : Fin t, AdamMlp.adS c (fun r : Fin (s + 1) => AdamMlp.gV c u z r) - u 1
      = -(c.η * ∑ s : Fin t, AdamMlp.adS c (fun r : Fin (s + 1) => AdamMlp.gV c u z r)) := by ring
  rw [e, abs_neg, abs_mul]
  refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
  refine (abs_sum_le_sum_abs _ _).trans ?_
  have : ∀ s : Fin t, |AdamMlp.adS c (fun r : Fin (s + 1) => AdamMlp.gV c u z r)| ≤ B := fun s =>
    hB (s + 1) (by have := s.isLt; omega) _
  calc ∑ s : Fin t, |AdamMlp.adS c (fun r : Fin (s + 1) => AdamMlp.gV c u z r)| ≤ ∑ _s : Fin t, B :=
        sum_le_sum fun s _ => this s
    _ = t * B := by simp

end Drift

/-! ### Row bounds of the executed network -/

section Rows

variable {c : AdamMlp.Cfg} (T : ℕ)

/-- h1_t, act(h1_t) and v_t are bounded by C (1 + ‖(h1_0, v_0)‖). -/
lemma netQ_row_bound (hc : AdamMlp.Reg c) {k : Fin 5} (hk2 : k ≠ 2) (hk4 : k ≠ 4) {t : ℕ} (ht : t ≤ T) :
    ∃ C : ℝ, 0 < C ∧ ∀ (n : ℕ) (Ws : Idx (AdamMlp.K T + 1) n → ℝ) (i : Fin n),
      |AdamMlp.netQ c T Ws k t i| ≤ C * (1 + ‖initCols c T n Ws i‖) := by
  obtain ⟨B, hB0, hB⟩ := adS_bound_le hc T
  obtain ⟨Bact, hBact⟩ := hc.actB
  have hD : 0 ≤ |c.η| * (t * B) := by positivity
  refine ⟨1 + |c.η| * (t * B) + |Bact|, by positivity, fun n Ws i => ?_⟩
  rw [AdamMlp.netQ_eq Ws ht k i]
  have hH0 : |AdamMlp.aA c T Ws i 0| ≤ ‖initCols c T n Ws i‖ := by
    have := norm_le_pi_norm (initCols c T n Ws i) 0
    rwa [Real.norm_eq_abs] at this
  have hH1 : |AdamMlp.aA c T Ws i 1| ≤ ‖initCols c T n Ws i‖ := by
    have := norm_le_pi_norm (initCols c T n Ws i) 1
    rwa [Real.norm_eq_abs] at this
  have hnorm := norm_nonneg (initCols c T n Ws i)
  fin_cases k
  · show |AdamMlp.h1 c (AdamMlp.aA c T Ws i) (AdamMlp.aZ c T Ws i) t| ≤ _
    have hd := h1_drift hB (AdamMlp.aA c T Ws i) (AdamMlp.aZ c T Ws i) t ht
    have := abs_sub_abs_le_abs_sub (AdamMlp.h1 c (AdamMlp.aA c T Ws i) (AdamMlp.aZ c T Ws i) t)
      (AdamMlp.aA c T Ws i 0)
    nlinarith [abs_nonneg Bact]
  · show |AdamMlp.x1 c (AdamMlp.aA c T Ws i) (AdamMlp.aZ c T Ws i) t| ≤ _
    have hx := hBact (AdamMlp.h1 c (AdamMlp.aA c T Ws i) (AdamMlp.aZ c T Ws i) t)
    have hx' : |AdamMlp.x1 c (AdamMlp.aA c T Ws i) (AdamMlp.aZ c T Ws i) t| ≤ |Bact| := hx.trans (le_abs_self _)
    nlinarith [abs_nonneg Bact]
  · exact absurd rfl hk2
  · show |AdamMlp.vv c (AdamMlp.aA c T Ws i) (AdamMlp.aZ c T Ws i) t| ≤ _
    have hd := vv_drift hB (AdamMlp.aA c T Ws i) (AdamMlp.aZ c T Ws i) t ht
    have := abs_sub_abs_le_abs_sub (AdamMlp.vv c (AdamMlp.aA c T Ws i) (AdamMlp.aZ c T Ws i) t)
      (AdamMlp.aA c T Ws i 1)
    nlinarith [abs_nonneg Bact]
  · exact absurd rfl hk4

end Rows

/-! ### The loss scalar has the fixed-threshold property -/

section LossScalar

variable {c : AdamMlp.Cfg} {T t : ℕ}

/-- Since the executed output converges to a deterministic limit, its Lipschitz loss derivative exceeds one fixed
    threshold only on an event whose probability tends to zero. -/
lemma adam_dl_eventual_bound (hc : AdamMlp.Reg c) (ht : t ≤ T) :
    ∃ C : ℝ, 0 < C ∧ Tendsto (fun n => Programs.matsLaw (AdamMlp.K T + 1) n
      {Ws | C < |c.dl (GenX.netOut c.act (AdamMlp.run c (AdamMlp.init c T Ws) t).W
        (AdamMlp.run c (AdamMlp.init c T Ws) t).U (AdamMlp.run c (AdamMlp.init c T Ws) t).v AdamMlp.x0)|})
      atTop (𝓝 0) :=
  eventual_bound_of_toConst_lip (hc.adam_out_limit ht) hc.dl

end LossScalar

/-! ### δh2_t is the loss scalar times a bounded multiple of the Gaussian column -/

section Delta

variable {c : AdamMlp.Cfg} {T : ℕ}

/-- One plus the executed loss derivatives |ℓ'(f_t)|, t ≤ T. -/
def lossBound (c : AdamMlp.Cfg) (T : ℕ) {n : ℕ} (Ws : Idx (AdamMlp.K T + 1) n → ℝ) : ℝ :=
  1 + ∑ t : Fin (T + 1), |c.dl (GenX.netOut c.act (AdamMlp.run c (AdamMlp.init c T Ws) t).W
    (AdamMlp.run c (AdamMlp.init c T Ws) t).U (AdamMlp.run c (AdamMlp.init c T Ws) t).v AdamMlp.x0)|

lemma one_le_lossBound {n : ℕ} (Ws : Idx (AdamMlp.K T + 1) n → ℝ) : 1 ≤ lossBound c T Ws :=
  le_add_of_nonneg_right (sum_nonneg fun _ _ => abs_nonneg _)

lemma abs_dl_le_lossBound {n : ℕ} (Ws : Idx (AdamMlp.K T + 1) n → ℝ) {t : ℕ} (ht : t ≤ T) :
    |c.dl (GenX.netOut c.act (AdamMlp.run c (AdamMlp.init c T Ws) t).W (AdamMlp.run c (AdamMlp.init c T Ws) t).U
      (AdamMlp.run c (AdamMlp.init c T Ws) t).v AdamMlp.x0)| ≤ lossBound c T Ws := by
  unfold lossBound
  have := single_le_sum (f := fun s : Fin (T + 1) => |c.dl (GenX.netOut c.act
    (AdamMlp.run c (AdamMlp.init c T Ws) s).W (AdamMlp.run c (AdamMlp.init c T Ws) s).U
    (AdamMlp.run c (AdamMlp.init c T Ws) s).v AdamMlp.x0)|) (fun s _ => abs_nonneg _)
    (mem_univ (⟨t, Nat.lt_succ_of_le ht⟩ : Fin (T + 1)))
  linarith

/-- The sum of loss derivatives is below one fixed threshold with probability tending to one. -/
lemma eventual_bound_lossBound (hc : AdamMlp.Reg c) : ∃ C : ℝ, 0 < C ∧ Tendsto (fun n =>
    Programs.matsLaw (AdamMlp.K T + 1) n {Ws | C < |lossBound c T Ws|}) atTop (𝓝 0) := by
  choose C hC0 hC using fun t : Fin (T + 1) => adam_dl_eventual_bound (T := T) hc (Nat.le_of_lt_succ t.2)
  refine ⟨1 + ∑ t, C t, add_pos_of_pos_of_nonneg one_pos (sum_nonneg fun t _ => (hC0 t).le), ?_⟩
  have hsum : Tendsto (fun n => ∑ t : Fin (T + 1), Programs.matsLaw (AdamMlp.K T + 1) n
      {Ws | C t < |c.dl (GenX.netOut c.act (AdamMlp.run c (AdamMlp.init c T Ws) t).W
        (AdamMlp.run c (AdamMlp.init c T Ws) t).U (AdamMlp.run c (AdamMlp.init c T Ws) t).v AdamMlp.x0)|})
      atTop (𝓝 0) := by
    simpa using tendsto_finsetSum _ fun t _ => hC t
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hsum (fun _ => zero_le) fun n => ?_
  refine (measure_mono (t := ⋃ t : Fin (T + 1), {Ws | C t < |c.dl (GenX.netOut c.act
    (AdamMlp.run c (AdamMlp.init c T Ws) t).W (AdamMlp.run c (AdamMlp.init c T Ws) t).U
    (AdamMlp.run c (AdamMlp.init c T Ws) t).v AdamMlp.x0)|}) fun Ws hW => ?_).trans (measure_iUnion_fintype_le _ _)
  by_contra hcon
  simp only [Set.mem_iUnion, Set.mem_ofPred_eq, not_exists, not_lt] at hcon
  have hW' : 1 + ∑ t, C t < |lossBound c T Ws| := hW
  rw [abs_of_nonneg (by linarith [one_le_lossBound (c := c) Ws])] at hW'
  unfold lossBound at hW'
  linarith [sum_le_sum fun (t : Fin (T + 1)) (_ : t ∈ univ) => hcon t]

/-- **Every selectable quantity except h2_t is dominated** by (the loss scalars) times (1 + ‖(h1_0, v_0)‖): h1_t,
    act(h1_t), v_t by `netQ_row_bound`, δh2_t = ℓ'(f_t) v_t act'(h2_t) by the loss scalar and |v_t| ≤ |v_0| + t η B. -/
lemma netQ_dom (hc : AdamMlp.Reg c) {k : Fin 5} (hk : k ≠ 2) {t : ℕ} (ht : t ≤ T) :
    ∃ C : ℝ, 0 < C ∧ ∀ (n : ℕ) (Ws : Idx (AdamMlp.K T + 1) n → ℝ) (i : Fin n),
      |AdamMlp.netQ c T Ws k t i| ≤ lossBound c T Ws * (C * (1 + ‖initCols c T n Ws i‖)) := by
  by_cases hk4 : k = 4
  · subst hk4
    obtain ⟨B, hB0, hB⟩ := adS_bound_le hc T
    obtain ⟨Bd, hBd⟩ := hc.dactB
    set D := |c.η| * (t * B) with hD
    have hD0 : 0 ≤ D := by positivity
    refine ⟨|Bd| * (1 + D) + 1, by positivity, fun n Ws i => ?_⟩
    rw [AdamMlp.netQ_eq Ws ht 4 i]
    show |c.dl (AdamMlp.aZ c T Ws i (3 * t + 1)) * AdamMlp.vv c (AdamMlp.aA c T Ws i) (AdamMlp.aZ c T Ws i) t
      * c.dact (AdamMlp.h2 c (AdamMlp.aA c T Ws i) (AdamMlp.aZ c T Ws i) t)| ≤ _
    have hf : AdamMlp.aZ c T Ws i (3 * t + 1) = GenX.netOut c.act (AdamMlp.run c (AdamMlp.init c T Ws) t).W
        (AdamMlp.run c (AdamMlp.init c T Ws) t).U (AdamMlp.run c (AdamMlp.init c T Ws) t).v AdamMlp.x0 := by
      rw [AdamMlp.aZ_out c T Ws i t, ← (AdamMlp.run_identity (c := c) (T := T) (Ws := Ws) ht).1]
    rw [abs_mul, abs_mul, hf]
    set x := ‖initCols c T n Ws i‖ with hx
    have hx0 : 0 ≤ x := norm_nonneg _
    have hv : |AdamMlp.vv c (AdamMlp.aA c T Ws i) (AdamMlp.aZ c T Ws i) t| ≤ x + D := by
      have hd := vv_drift hB (AdamMlp.aA c T Ws i) (AdamMlp.aZ c T Ws i) t ht
      have h1 := abs_sub_abs_le_abs_sub (AdamMlp.vv c (AdamMlp.aA c T Ws i) (AdamMlp.aZ c T Ws i) t)
        (AdamMlp.aA c T Ws i 1)
      have h2 : |AdamMlp.aA c T Ws i 1| ≤ x := by
        have := norm_le_pi_norm (initCols c T n Ws i) 1
        rwa [Real.norm_eq_abs] at this
      linarith
    have hd2 : |c.dact (AdamMlp.h2 c (AdamMlp.aA c T Ws i) (AdamMlp.aZ c T Ws i) t)| ≤ |Bd| :=
      (hBd _).trans (le_abs_self _)
    have h1 : (x + D) * |Bd| ≤ (|Bd| * (1 + D) + 1) * (1 + x) := by
      have e : (|Bd| * (1 + D) + 1) * (1 + x) - (x + D) * |Bd| = |Bd| * (1 + D * x) + 1 + x := by ring
      have : 0 ≤ |Bd| * (1 + D * x) + 1 + x := by positivity
      linarith
    have h2 := abs_dl_le_lossBound (c := c) Ws ht
    calc _ ≤ lossBound c T Ws * (x + D) * |Bd| :=
          mul_le_mul (mul_le_mul h2 hv (abs_nonneg _) (by linarith [one_le_lossBound (c := c) Ws])) hd2
            (abs_nonneg _) (mul_nonneg (by linarith [one_le_lossBound (c := c) Ws]) (by positivity))
      _ = lossBound c T Ws * ((x + D) * |Bd|) := mul_assoc _ _ _
      _ ≤ _ := mul_le_mul_of_nonneg_left h1 (by linarith [one_le_lossBound (c := c) Ws])
  · obtain ⟨C, hC0, hC⟩ := netQ_row_bound T hc hk hk4 ht
    exact ⟨C, hC0, fun n Ws i => (hC n Ws i).trans
      (le_mul_of_one_le_left (by positivity) (one_le_lossBound (c := c) Ws))⟩

/-- **Uniform integrability of every selected quantity except h2_t**, every order: all are dominated by a loss
    scalar (bounded with probability tending to one) times (1 + ‖(h1_0, v_0)‖), the Gaussian first two G-vars. -/
theorem tailUI_netQ_ne_h2 (hc : AdamMlp.Reg c) {D : ℕ} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    (hk : ∀ d, (sel d).1 ≠ 2) (p : ℕ) :
    TailUI (p + 1) (fun _ Ws i d => AdamMlp.netQ c T Ws (sel d).1 (sel d).2 i) := by
  choose C hC0 hCb using fun d => netQ_dom hc (hk d) (hsel d)
  obtain ⟨Cl, hCl0, hCl⟩ := eventual_bound_lossBound (c := c) (T := T) hc
  have hH : TailUI (p + 1) (fun n Ws i (_ : Fin 1) => 1 + ‖initCols c T n Ws i‖) :=
    tailUI_of_dom (C := 1) one_pos (fun _ Ws i => by
      rw [pi_norm_const, Real.norm_eq_abs, abs_of_nonneg (by positivity), one_mul]) (tailUI_initCols c T p)
  have hA := tailUI_mul_of_eventual_bound (fun n Ws => lossBound c T Ws) hCl0 hCl hH
  have hCs : 0 ≤ ∑ d, C d := sum_nonneg fun d _ => (hC0 d).le
  refine tailUI_of_dom (C := ∑ d, C d + 1) (by linarith) (fun n Ws i => ?_) hA
  have hy : 0 ≤ lossBound c T Ws * (1 + ‖initCols c T n Ws i‖) :=
    mul_nonneg (by linarith [one_le_lossBound (c := c) Ws]) (by positivity)
  refine (pi_norm_le_iff_of_nonneg (mul_nonneg (by linarith) (by positivity))).2 fun d => ?_
  rw [Real.norm_eq_abs]
  have hnorm : ‖fun _ : Fin 1 => lossBound c T Ws * (1 + ‖initCols c T n Ws i‖)‖
      = lossBound c T Ws * (1 + ‖initCols c T n Ws i‖) := by
    rw [pi_norm_const, Real.norm_eq_abs, abs_of_nonneg hy]
  rw [show (fun s : Fin 1 => lossBound c T Ws * (1 + ‖initCols c T n Ws i‖))
    = (fun s : Fin 1 => lossBound c T Ws * (fun _ : Fin 1 => 1 + ‖initCols c T n Ws i‖) s) from rfl, hnorm]
  refine ((hCb d n Ws i).trans ?_)
  rw [← mul_assoc, mul_comm (lossBound c T Ws) (C d), mul_assoc]
  gcongr
  · exact (single_le_sum (f := C) (fun d _ => (hC0 d).le) (mem_univ d)).trans (by linarith)
  · linarith

end Delta

end TensorEngine.Programs.StableDeg
