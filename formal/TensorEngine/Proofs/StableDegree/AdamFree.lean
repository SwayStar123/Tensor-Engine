/- The executed Adam network at degree p, first layer and readout: no uniform integrability hypothesis (round 4).

   `adam_net_avg_degree` (Adam.lean) reduces degree p to the empirical uniform integrability of the executed rows.
   For the quantities h1_t = U_t x0, act(h1_t) and v_t this holds with no hypothesis: they stay within a constant of the
   program's first two G-vars (h1_0, v_0), which are exact Gaussian row sums of two independent matrices applied to
   the constant 1 (`tailUI_initCols`: the G-vars of a two-instruction program with constant inputs, rank stable),
   because Adam's update is bounded (`adS_bound`: |update| ≤ B, so |h1_t − h1_0| ≤ t η B, |v_t − v_0| ≤ t η B) and
   act is bounded. So every degree-p average of these quantities, e.g. the first-layer feature change
   (1/n) Σ_i (h1_t − h1_0)_i^4, converges (`adam_net_avg_degree_free`). Not covered: h2_t and δh2_t, whose rows
   involve W_0 applied to vectors that depend on W_0 (`adam_net_avg_degree`). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.StableDegree.Adam
import TensorEngine.Proofs.StableDegree.Stable
import TensorEngine.Proofs.StableDegree.Domination
import TensorEngine.Proofs.Programs.Degenerate.Rank

open MeasureTheory ProbabilityTheory Filter Topology Finset

set_option linter.deprecated false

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
      interval_cases k <;> simp [AdamMlp.Xexec, AdamMlp.phiRow, GenX.xM])
  rw [← hcongr, ← GenX.gvarsT_restrictD (AdamMlp.aMat T) AdamMlp.aTr (AdamMlp.Xexec c) h2 Ws]
  funext i j
  simp only [initCols, AdamMlp.aA, eg, AdamMlp.aG]
  rw [dif_pos (lt_of_lt_of_le j.isLt h2)]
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
        rw [AdamMlp.h1]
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
  unfold AdamMlp.vv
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
lemma adam_dl_eventual_bound (hc : AdamMlp.Reg c)
    (hRS : GenX.RankStableG (AdamMlp.aMat T) AdamMlp.aTr (fun _ => 1)
      (AdamMlp.idealPhi c (AdamMlp.Fstar c T) (AdamMlp.Gstar c T))
      (AdamMlp.idealPsi c (AdamMlp.Fstar c T) (AdamMlp.Gstar c T)) (AdamMlp.K T))
    (ht : t ≤ T) :
    ∃ C : ℝ, 0 < C ∧ Tendsto (fun n => Programs.matsLaw (AdamMlp.K T + 1) n
      {Ws | C < |c.dl (GenX.netOut c.act (AdamMlp.run c (AdamMlp.init c T Ws) t).W
        (AdamMlp.run c (AdamMlp.init c T Ws) t).U (AdamMlp.run c (AdamMlp.init c T Ws) t).v AdamMlp.x0)|})
      atTop (𝓝 0) :=
  eventual_bound_of_toConst_lip (AdamMlp.adam_out_limit hc hRS ht) hc.dl

end LossScalar

section Main

variable {c : AdamMlp.Cfg} {T : ℕ} (hc : AdamMlp.Reg c)
  (hRS : GenX.RankStableG (AdamMlp.aMat T) AdamMlp.aTr (fun _ => 1)
    (AdamMlp.idealPhi c (AdamMlp.Fstar c T) (AdamMlp.Gstar c T))
    (AdamMlp.idealPsi c (AdamMlp.Fstar c T) (AdamMlp.Gstar c T)) (AdamMlp.K T))

include hc hRS

/-- **First layer and readout of the executed Adam network, every degree, no integrability hypothesis.** The
    selected quantities are among h1_t, act(h1_t), v_t (t ≤ T). -/
theorem adam_net_avg_degree_free {D : ℕ} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    (hk : ∀ d, (sel d).1 ≠ 2 ∧ (sel d).1 ≠ 4) (p : ℕ) :
    ConvDeg p (fun n Ws i d => AdamMlp.netQ c T Ws (sel d).1 (sel d).2 i)
      (fun ξ d => AdamMlp.trainQ c (sel d).1 (sel d).2
        (AdamMlp.uStar c T (AdamMlp.Fstar c T) (AdamMlp.Gstar c T) ξ)
        (AdamMlp.zStar c T (AdamMlp.Fstar c T) (AdamMlp.Gstar c T) ξ)) := by
  refine (adam_net_avg_degree hc hRS sel hsel p).2 ?_
  choose C hC0 hCb using fun d => netQ_row_bound T hc (hk d).1 (hk d).2 (hsel d)
  have hCs : 0 ≤ ∑ d, C d := sum_nonneg fun d _ => (hC0 d).le
  refine tailUI_of_dom (C := ∑ d, C d + 1) (H := initCols c T) (by linarith) (fun n Ws i => ?_)
    (tailUI_initCols c T p)
  refine (pi_norm_le_iff_of_nonneg (mul_nonneg (by linarith) (by positivity))).2 fun d => ?_
  rw [Real.norm_eq_abs]
  refine (hCb d n Ws i).trans ?_
  gcongr
  · exact (single_le_sum (f := C) (fun d _ => (hC0 d).le) (mem_univ d)).trans (by linarith)

end Main

end TensorEngine.Programs.StableDeg
