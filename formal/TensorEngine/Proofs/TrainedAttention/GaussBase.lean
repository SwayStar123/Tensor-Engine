/- The Gaussian attention witness, part 6: the event E, `Cond` on it, and the pointwise bounds on E that make the
   downstream mean squares integrable (the attention output, the changes of W_o, the residual sum and ln_f). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.MeasureTheory.Order.Group.Lattice
import TensorEngine.Proofs.TrainedAttention.GaussClt
import TensorEngine.Proofs.TrainedAttention.Final
import TensorEngine.Proofs.TrainedRules.Natural

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedAttn.Gw

open Exp Claims TensorEngine.Rules Ops Trained.Witness

variable [Cfg]

/-- The scores of the query row are at most 1 in modulus (every head, every key). -/
def ScEv (N : ℝ) : Set (Om N) := {ω | ∀ hd s, |(net N ω).S hd s| ≤ 1}

/-- The event: width at least T (so that d_model ≥ V = T), the operator-norm event of the six arrays, the lower-bound
    event of the two norms' inputs and the event that every score is at most 1 in modulus. -/
def Ev (N : ℝ) : Set (Om N) :=
  {ω | (Cfg.Tn : ℝ) ≤ N ∧ ω ∈ GaussAll Ze Zq Zk Zv Zo Zu N ∩ LowEv net p N ∧ ω ∈ ScEv N}

theorem Tn_ge_two : (2 : ℝ) ≤ Cfg.Tn := by have := Cfg.hT; exact_mod_cast this

theorem one_le_of_Tn_le {N : ℝ} (h : (Cfg.Tn : ℝ) ≤ N) : 1 ≤ N := by linarith [Tn_ge_two]

theorem measurableSet_scEv (N : ℝ) : MeasurableSet (ScEv N) := by
  unfold ScEv
  rw [Set.setOf_forall]
  refine MeasurableSet.iInter fun hd => ?_
  rw [Set.setOf_forall]
  refine MeasurableSet.iInter fun s => ?_
  exact measurableSet_le (measurable_abs.comp (meas_S N hd s)) measurable_const

theorem measurableSet_gaussAll (N : ℝ) : MeasurableSet (GaussAll Ze Zq Zk Zv Zo Zu N) := by
  unfold GaussAll
  have e := Trained.measurableSet_gaussEv Ze (fun N i j => meas_Ze N i j) N
  have q := Trained.measurableSet_gaussEv Zq (fun N i j => meas_Zq N i j) N
  have k := Trained.measurableSet_gaussEv Zk (fun N i j => meas_Zk N i j) N
  have v := Trained.measurableSet_gaussEv Zv (fun N i j => meas_Zv N i j) N
  have o := Trained.measurableSet_gaussEv Zo (fun N i j => meas_Zo N i j) N
  have u := Trained.measurableSet_gaussEv Zu (fun N i j => meas_Zu N i j) N
  exact (((((e.inter q).inter k).inter v).inter o).inter u)

theorem measurableSet_lowEv (N : ℝ) : MeasurableSet (LowEv net p N) := by
  unfold LowEv
  rw [Set.setOf_and, Set.setOf_forall]
  refine (MeasurableSet.iInter fun s => ?_).inter ?_
  · exact measurableSet_le measurable_const (meas_ms _ (fun i => meas_h N s i))
  · exact measurableSet_le measurable_const (meas_ms _ (fun i => meas_res N i))

theorem measurableSet_Ev (N : ℝ) : MeasurableSet (Ev N) := by
  by_cases h : (Cfg.Tn : ℝ) ≤ N
  · have : Ev N = (GaussAll Ze Zq Zk Zv Zo Zu N ∩ LowEv net p N) ∩ ScEv N := by
      ext ω; simp only [Ev, Set.mem_setOf_eq, Set.mem_inter_iff, h, true_and]
    rw [this]
    exact ((measurableSet_gaussAll N).inter (measurableSet_lowEv N)).inter (measurableSet_scEv N)
  · have : Ev N = ∅ := by ext ω; simp [Ev, h]
    rw [this]; exact MeasurableSet.empty

/-- **`Cond` on the event**. -/
theorem ev_cond : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ Ev N, Cond p N (net N ω) :=
  cond_of_natural net struct adamNet gaussInit (E := Ev) (fun N ω hω => hω.2.1)

theorem ev_gaussAll (N : ℝ) (ω : Om N) (hω : ω ∈ Ev N) : ω ∈ GaussAll Ze Zq Zk Zv Zo Zu N := hω.2.1.1

theorem ev_scEv (N : ℝ) (ω : Om N) (hω : ω ∈ Ev N) : ∀ hd s, |(net N ω).S hd s| ≤ 1 := hω.2.2

theorem ev_tn (N : ℝ) (ω : Om N) (hω : ω ∈ Ev N) : (Cfg.Tn : ℝ) ≤ N := hω.1

theorem hH_le : ∀ N : ℝ, 1 ≤ N → (H N : ℝ) ≤ Cfg.Hn := fun N _ => le_refl _

/-! ### pointwise bounds on E (for integrability) -/

/-- The uniform score bounds of the bounded-heads block (`score_consts` for the witness). -/
theorem score_bounds_ex : ∃ M0 M1 : ℝ, ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ Ev N,
    (∀ hd s, |(net N ω).S hd s| ≤ M0) ∧ ∀ c hd s, |(net N ω).dS c hd s| ≤ M1 := by
  obtain ⟨M0, M1, -, -, hsc⟩ := score_consts (p := p) (V := V) (H := H) (D := D) (T := T) r_nonneg scales (Cfg.Hn : ℝ)
    (by positivity)
  refine ⟨M0, M1, fun N hN ω hω => ?_⟩
  have hC := ev_cond N hN ω hω
  exact hsc N hN (net N ω) hC (headSup_of_heads_le A r p V H D T N (Cfg.Hn : ℝ) (NW_pos N hN) (net N ω) hC (hH_le N hN))

/-- The attention part and W_o on E: the attention output and the changes of W_o are bounded by constants (depending on
    N and the score bounds, not on the draw). -/
theorem attn_wo_bounds (M0 M1 : ℝ)
    (hM : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ Ev N,
      (∀ hd s, |(net N ω).S hd s| ≤ M0) ∧ ∀ c hd s, |(net N ω).dS c hd s| ≤ M1) (N : ℝ) (hN : 1 ≤ N) :
    ∃ CZ C0 C1 C2 : ℝ, ∀ ω ∈ Ev N, meanSquare (nn N) (net N ω).Z ≤ CZ ∧
      meanSquare (nn N) ((net N ω).dO 0) ≤ C0 ∧ meanSquare (nn N) ((net N ω).dO 1) ≤ C1 ∧
      meanSquare (nn N) ((net N ω).dO 2) ≤ C2 := by
  have hNW := NW_pos (A := A) (r := r) N hN
  set ρ := rho (PS H D) (NW A r) N with hρdef
  set P := PS H D N with hPdef
  set Kz := Real.exp (2 * M0) * (q5 A r p V H D).1 N with hKz
  set B : Fin 3 → ℝ := fun c => chq (q9 A r p V H D T net Ev (Cfg.Hn : ℝ) 1 M0 M1) c N with hB
  refine ⟨Kz,
    3 * ((nd H D N : ℝ) ^ 2 * (p.ko N ^ 2 * ρ * p.aO N ^ 2 * Kz)
      + (nd H D N : ℝ) ^ 2 * (p.ko N ^ 2 * ρ * (p.aO N ^ 2 + p.gO N ^ 2) * B 0)),
    3 * (p.ko N ^ 2 * ρ * p.sO N ^ 2 * P * B 1 + (nd H D N : ℝ) ^ 2 * (p.ko N ^ 2 * ρ * (p.aO N ^ 2 + p.gO N ^ 2) * B 1)
      + p.ko N ^ 2 * ρ * p.sO N ^ 2 * P * B 0),
    3 * (p.ko N ^ 2 * ρ * p.sO N ^ 2 * P * B 2
      + (nd H D N : ℝ) ^ 2 * (p.ko N ^ 2 * ρ * (p.aO N ^ 2 + p.gO N ^ 2) * B 2)), fun ω hω => ?_⟩
  have hC := ev_cond N hN ω hω
  obtain ⟨hS0, hS1⟩ := hM N hN ω hω
  have hhead := headSup_of_heads_le A r p V H D T N (Cfg.Hn : ℝ) hNW (net N ω) hC (hH_le N hN)
  obtain ⟨-, -, -, -, hZ, hdZ⟩ := attn_chain A r p V H D T N (Cfg.Hn : ℝ) 1 M0 M1 (Zf V H D T net Ev) hNW (net N ω) hC
    hhead (by positivity) hS0 hS1
  obtain ⟨hV, hH, hD⟩ := hC.pos
  have hn : 0 < H N * D N := Nat.mul_pos hH hD
  have hko : (net N ω).ko = p.ko N := hC.mult.2.2.2.2.1
  have hPS : PS H D N = 64 * (((H N * D N : ℕ) : ℝ) + ((H N * D N : ℕ) : ℝ) ^ 2 / ((H N * D N : ℕ) : ℝ)) := rfl
  obtain ⟨-, h2, h3, h4⟩ := linQ_dominates hn hn (net N ω).ko (p.sO N) (p.aO N) (p.gO N) (net N ω).Wo (net N ω).Go
    (net N ω).dWo hC.opO hC.eO.1 hC.eO.2 (net N ω).Z (net N ω).dZ (rho (PS H D) (NW A r) N) (PS H D N) (NW A r N)
    Kz B hZ hdZ hPS (one_le_rho _ _ _) (P_le_rho _ _ N hNW)
  rw [hko] at h2 h3 h4
  exact ⟨hZ, h2, h3, h4⟩

/-- The residual sum's and ln_f's changes on E are bounded by constants. -/
theorem res_y_bounds (M0 M1 : ℝ)
    (hM : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ Ev N,
      (∀ hd s, |(net N ω).S hd s| ≤ M0) ∧ ∀ c hd s, |(net N ω).dS c hd s| ≤ M1) (N : ℝ) (hN : 1 ≤ N) :
    ∃ Cr Cy : ℝ, ∀ ω ∈ Ev N, (∀ c, meanSquare (nn N) ((net N ω).dres c) ≤ Cr) ∧
      ∀ c, meanSquare (nn N) ((net N ω).dy c) ≤ Cy := by
  obtain ⟨CZ, C0, C1, C2, hW⟩ := attn_wo_bounds M0 M1 hM N hN
  have hNW := NW_pos (A := A) (r := r) N hN
  set Co := max C0 (max C1 C2) with hCo
  set Ch := max (chq (q1 p V H D) 0 N) (max (chq (q1 p V H D) 1 N) (chq (q1 p V H D) 2 N)) with hCh
  refine ⟨2 * (Ch + Co), 8 * p.γf N ^ 2 + 2 * p.aGf N ^ 2, fun ω hω => ?_⟩
  obtain ⟨-, h0, h1, h2⟩ := hW ω hω
  have hdO : ∀ c : Fin 3, meanSquare (nn N) ((net N ω).dO c) ≤ Co := by
    intro c; fin_cases c
    · exact h0.trans (le_max_left _ _)
    · exact h1.trans ((le_max_left _ _).trans (le_max_right _ _))
    · exact h2.trans ((le_max_right _ _).trans (le_max_right _ _))
  have hC := ev_cond N hN ω hω
  have hdres : ∀ c : Fin 3, meanSquare (nn N) ((net N ω).dres c) ≤ 2 * (Ch + Co) := by
    intro c
    have hdh := ((prefix_chain A r p V H D T N hNW (net N ω) hC).1 (net N ω).qr).2 c
    have hch : chq (q1 p V H D) c N ≤ Ch := by
      fin_cases c
      · exact le_max_left _ _
      · exact (le_max_left _ _).trans (le_max_right _ _)
      · exact (le_max_right _ _).trans (le_max_right _ _)
    have h2 := ms_add2 (H N * D N) ((net N ω).dh c (net N ω).qr) ((net N ω).dO c)
    show meanSquare (H N * D N) (fun i => (net N ω).dh c (net N ω).qr i + (net N ω).dO c i) ≤ _
    linarith [hdO c]
  refine ⟨hdres, fun c => ?_⟩
  obtain ⟨-, hnl⟩ := norm_local (net N ω).epsf (hC.eps.2) (net N ω).Γf (net N ω).dΓf (net N ω).res (net N ω).dres
    (p.γf N) (p.aGf N) (p.xlf N) hC.gain.2.2.1 hC.gain.2.2.2 hC.xpos.2 hC.low.2 (fun _ => 2 * (Ch + Co)) hdres
  refine (hnl c).trans ?_
  have hmin : min (4 * (2 * (Ch + Co)) / p.xlf N) 4 ≤ 4 := min_le_right _ _
  have hg2 := sq_nonneg (p.γf N)
  have ha2 := sq_nonneg (p.aGf N)
  have : (if c = 0 then 2 * p.aGf N ^ 2 else 0) ≤ 2 * p.aGf N ^ 2 := by split_ifs <;> linarith
  nlinarith [mul_le_mul_of_nonneg_left hmin hg2]

end TensorEngine.Rules.TrainedAttn.Gw
