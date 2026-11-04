/- T SGD steps of the executed single-matrix pre-norm network at α = 1 (c = c₀/L, hidden lr η₀ L, coupled decay ω).

   Invariant (`Inv`): nrm u ≤ U_t, nrm v ≤ V_t, ‖W_l^t/√n‖ ≤ R_l + g_t, with constants `cst` independent of n, L (a step adds
   a rank-one block update of norm ≤ c₀ η₀ A|γ| D; decay only shrinks). Conclusions via `OpBounds` (init-weight secant plus
   weight difference, per-block R_l, depth average) with the norm's gain K = |γ|/ρ read at streams of scale r ≥ ρ
   (backward and two-stream secant; the reset stream alone uses the one-point gain 2K): `sgd_core` (scale ρ along the run
   given), `sgd_t_steps_alpha_one` (ε > 0, ρ = √ε) and `sgd_t_steps_alpha_one_rho` (ε ≥ 0, scale kept ≥ ρ by `rr_run`
   under `thetaStar`). -/
import TensorEngine.Proofs.DepthRay.OpBounds
import TensorEngine.Proofs.PreNormLimit.StepIncoherent

open Finset

noncomputable section

namespace TensorEngine.DepthRay

open TensorEngine.Programs TensorEngine.Programs.PreNorm
open TensorEngine.Programs.ResNet (nrm Bounds nrm_nonneg nrm_smul nrm_add_le nrm_sub_le nrm_le_mul abs_avg_le)

abbrev State (n : ℕ) := (Fin n → ℝ) × (ℕ → Fin n → Fin n → ℝ) × (Fin n → ℝ)

variable (act dact dl : ℝ → ℝ) (ε γ c : ℝ) (L : ℕ) (ηu ηW ηv ω : ℝ) {n : ℕ}

/-- One SGD step with the engine's coupled decay: θ ← θ − ω θ − η n ∇θ (gradient at the old θ; `torch_optim`). -/
def stepWD (st : State n) : State n :=
  let s := netStep act dact dl ε γ c L ηu ηW ηv st
  (fun i => s.1 i - ω * st.1 i, fun l i j => s.2.1 l i j - ω * st.2.1 l i j, fun i => s.2.2 i - ω * st.2.2 i)

def run (st0 : State n) (t : ℕ) : State n := (stepWD act dact dl ε γ c L ηu ηW ηv ω)^[t] st0

def xRun (st0 : State n) (t l : ℕ) : Fin n → ℝ :=
  netX act ε γ c (run act dact dl ε γ c L ηu ηW ηv ω st0 t).2.1 (run act dact dl ε γ c L ηu ηW ηv ω st0 t).1 l

/-- Block l's own change at its current input: c (W_l^t − W_l^0) act(nz x_l^t)/√n. -/
def ownRun (st0 : State n) (t l : ℕ) : Fin n → ℝ := fun i =>
  c * Ops.linear (1 / Real.sqrt n) (fun a b => (run act dact dl ε γ c L ηu ηW ηv ω st0 t).2.1 l a b - st0.2.1 l a b)
    (fun j => act (nz ε γ (xRun act dact dl ε γ c L ηu ηW ηv ω st0 t l) j)) i

/-- x_L with block l reset to its init weights (the other blocks and u trained). -/
def xReset (st0 : State n) (t l : ℕ) : Fin n → ℝ :=
  netX act ε γ c (Function.update (run act dact dl ε γ c L ηu ηW ηv ω st0 t).2.1 l (st0.2.1 l))
    (run act dact dl ε γ c L ηu ηW ηv ω st0 t).1 L

lemma stepWD_u (st : State n) (i : Fin n) :
    (stepWD act dact dl ε γ c L ηu ηW ηv ω st).1 i
      = (1 - ω) * st.1 i - ηu * netDk act dact dl ε γ c L st.2.1 st.1 st.2.2 L i := by
  have h := step_u act dact dl ε γ c ηu ηW ηv L st.2.1 st.1 st.2.2 i
  have e : netStep act dact dl ε γ c L ηu ηW ηv st = netStep act dact dl ε γ c L ηu ηW ηv (st.1, st.2.1, st.2.2) := rfl
  simp only [stepWD, e, h]
  ring

lemma stepWD_v (st : State n) (i : Fin n) :
    (stepWD act dact dl ε γ c L ηu ηW ηv ω st).2.2 i
      = (1 - ω) * st.2.2 i - ηv * (dl (netOut act ε γ c L st.2.1 st.1 st.2.2) * netX act ε γ c st.2.1 st.1 L i) := by
  have h := step_v act dact dl ε γ c ηu ηW ηv L st.2.1 st.1 st.2.2 i
  have e : netStep act dact dl ε γ c L ηu ηW ηv st = netStep act dact dl ε γ c L ηu ηW ηv (st.1, st.2.1, st.2.2) := rfl
  simp only [stepWD, e, h]
  ring

lemma stepWD_W (hn : 0 < n) (st : State n) (l : ℕ) (i j : Fin n) :
    (stepWD act dact dl ε γ c L ηu ηW ηv ω st).2.1 l i j / Real.sqrt n
      = (1 - ω) * (st.2.1 l i j / Real.sqrt n) + (-(ηW * c)) *
        (netDk act dact dl ε γ c L st.2.1 st.1 st.2.2 (L - (l + 1)) i
          * act (nz ε γ (netX act ε γ c st.2.1 st.1 l) j) / n) := by
  have hn' : (n : ℝ) ≠ 0 := by positivity
  have hs : Real.sqrt n ≠ 0 := by positivity
  have h2 : Real.sqrt n * Real.sqrt n = n := Real.mul_self_sqrt (Nat.cast_nonneg n)
  simp only [stepWD, netStep, gradW]
  field_simp
  linear_combination (ηW * c * netDk act dact dl ε γ c L st.2.1 st.1 st.2.2 (L - (l + 1)) i
    * act (nz ε γ (netX act ε γ c st.2.1 st.1 l) j)) * h2

/-! ### The invariant of the trained state -/

/-- The constants the bounds depend on: c0, η0, the bounds A, B_d, B_ℓ, γ, the stream's scale ρ and the depth average R̄. -/
structure Par where
  c0 : ℝ
  η0 : ℝ
  A : ℝ
  Bd : ℝ
  Bl : ℝ
  γ : ℝ
  ρ : ℝ
  Rbar : ℝ

/-- The norm's gain at streams of scale ρ: |γ|/ρ (backward, `nrm_vjp_le_sharp`; secant, `nrm_nz_sub_le_pair`). -/
def Par.K (P : Par) : ℝ := |P.γ| / P.ρ

/-- Bound of the backward signals at a state with block norms R_l + g, nrm v ≤ V. -/
def Dc (P : Par) (g V : ℝ) : ℝ := Real.exp (P.c0 * P.Bd * P.K * (P.Rbar + g)) * (P.Bl * V)

/-- Bound of the stream at a state with block norms R_l + g, nrm u ≤ U. -/
def Xc (P : Par) (g U : ℝ) : ℝ := U + P.c0 * P.A * |P.γ| * (P.Rbar + g)

/-- One SGD step of the constants (g, U, V): the gradient part of a block has norm ≤ c0 η0 A|γ| D, u moves by η0 D,
    v by η0 B_ℓ X (decay only shrinks). -/
def cstStep (P : Par) (s : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  (s.1 + P.c0 * P.η0 * P.A * |P.γ| * Dc P s.1 s.2.2, s.2.1 + P.η0 * Dc P s.1 s.2.2,
    s.2.2 + P.η0 * P.Bl * Xc P s.1 s.2.1)

/-- The constants (g_t, U_t, V_t) after t steps from (0, U, V). -/
def cst (P : Par) (U V : ℝ) (t : ℕ) : ℝ × ℝ × ℝ := (cstStep P)^[t] (0, U, V)

lemma cst_succ (P : Par) (U V : ℝ) (t : ℕ) : cst P U V (t + 1) = cstStep P (cst P U V t) :=
  Function.iterate_succ_apply' _ _ _

/-- nrm u ≤ U, nrm v ≤ V, ‖W_l/√n‖ ≤ R_l + g for l < L. -/
def Inv (L : ℕ) (R : ℕ → ℝ) (U V g : ℝ) (st : State n) : Prop :=
  nrm st.1 ≤ U ∧ nrm st.2.2 ≤ V ∧ ∀ l < L, Stab.OpNormLe (fun i j => st.2.1 l i j / Real.sqrt n) (R l + g)

lemma opNormLe_step (hn : 0 < n) {M : Fin n → Fin n → ℝ} {r : ℝ} (hM : Stab.OpNormLe M r) (hr : 0 ≤ r)
    (ω s : ℝ) (a b : Fin n → ℝ) :
    Stab.OpNormLe (fun i j => (1 - ω) * M i j + (-s) * (a i * b j / n))
      (|1 - ω| * r + |-s| * (nrm a * nrm b)) :=
  opNormLe_add hn (opNormLe_smul hn (1 - ω) hM hr) (opNormLe_smul hn (-s)
    (opNormLe_rankOne hn a b) (mul_nonneg (nrm_nonneg a) (nrm_nonneg b)))
    (mul_nonneg (abs_nonneg _) hr) (mul_nonneg (abs_nonneg _) (mul_nonneg (nrm_nonneg a) (nrm_nonneg b)))

/-- All constants of `Par` are nonnegative and ρ > 0. -/
structure Par.Nn (P : Par) : Prop where
  c0 : 0 ≤ P.c0
  η0 : 0 ≤ P.η0
  A : 0 ≤ P.A
  Bd : 0 ≤ P.Bd
  Bl : 0 ≤ P.Bl
  ρ : 0 < P.ρ
  Rbar : 0 ≤ P.Rbar

lemma Par.Nn.K {P : Par} (hP : P.Nn) : 0 ≤ P.K := div_nonneg (abs_nonneg _) hP.ρ.le

/-- The stream of a state has scale ≥ ρ at every block input. -/
def Scale (act : ℝ → ℝ) (ε : ℝ) (P : Par) (L : ℕ) {n : ℕ} (st : State n) : Prop :=
  ∀ l < L, P.ρ ≤ rr ε (netX act ε P.γ (P.c0 / L) st.2.1 st.1 l)

lemma Scale.vjp {act : ℝ → ℝ} {ε : ℝ} {P : Par} {L n : ℕ} {st : State n} (hP : P.Nn) (hε : 0 ≤ ε)
    (h : Scale act ε P L st) : VjpGain act ε P.γ (P.c0 / L) P.K L st.2.1 st.1 :=
  fun l hl g => nrm_vjp_le_sharp hε hP.ρ P.γ g _ (h l hl)

lemma Dc_nonneg {P : Par} (hP : P.Nn) {g V : ℝ} (hV : 0 ≤ V) : 0 ≤ Dc P g V :=
  mul_nonneg (Real.exp_nonneg _) (mul_nonneg hP.Bl hV)

lemma Xc_nonneg {P : Par} (hP : P.Nn) {g U : ℝ} (hg : 0 ≤ g) (hU : 0 ≤ U) : 0 ≤ Xc P g U := by
  have := hP.c0
  have := hP.A
  have := hP.Rbar
  unfold Xc
  positivity

lemma cst_nonneg {P : Par} (hP : P.Nn) {U V : ℝ} (hU : 0 ≤ U) (hV : 0 ≤ V) (t : ℕ) :
    0 ≤ (cst P U V t).1 ∧ 0 ≤ (cst P U V t).2.1 ∧ 0 ≤ (cst P U V t).2.2 := by
  induction t with
  | zero => exact ⟨le_rfl, hU, hV⟩
  | succ t ih =>
      obtain ⟨h1, h2, h3⟩ := ih
      rw [cst_succ]
      have hD := Dc_nonneg hP (g := (cst P U V t).1) h3
      have hX := Xc_nonneg hP h1 h2
      have := hP.c0
      have := hP.η0
      have := hP.A
      have := hP.Bl
      refine ⟨?_, ?_, ?_⟩ <;> simp only [cstStep] <;> positivity

section Step

variable {act dact dl : ℝ → ℝ} {ε ω : ℝ} {L n : ℕ}

/-- The stream and backward bounds of a state in the invariant (depth average Σ R ≤ R̄ L, c = c0/L). -/
lemma inv_bounds (P : Par) (hP : P.Nn) (hb : Bounds act dact dl P.A P.Bd P.Bl) (hε : 0 ≤ ε) (hL : 0 < L)
    {R : ℕ → ℝ} (hR : ∀ l, 0 ≤ R l) (hS : ∑ l ∈ range L, R l ≤ P.Rbar * L) {U V g : ℝ} (hg0 : 0 ≤ g)
    (st : State n) (hI : Inv L R U V g st) (hsc : Scale act ε P L st) :
    (∀ l ≤ L, nrm (netX act ε P.γ (P.c0 / L) st.2.1 st.1 l) ≤ Xc P g U) ∧
      ∀ k ≤ L, nrm (netDk act dact dl ε P.γ (P.c0 / L) L st.2.1 st.1 st.2.2 k) ≤ Dc P g V := by
  obtain ⟨hu, hv, hW⟩ := hI
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  have hcL : |P.c0 / (L : ℝ)| * L ≤ P.c0 := by
    rw [abs_of_nonneg (div_nonneg hP.c0 hLr.le)]
    field_simp
    exact le_rfl
  have hr0 : ∀ l, 0 ≤ R l + g := fun l => add_nonneg (hR l) hg0
  have hrS : ∑ l ∈ range L, (R l + g) ≤ (P.Rbar + g) * L := by
    rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul]
    nlinarith
  have hRg : 0 ≤ P.Rbar + g := add_nonneg hP.Rbar hg0
  refine ⟨fun l hl => ?_, fun k hk => ?_⟩
  · have h := nrm_netX_le_avg (γ := P.γ) st.2.1 st.1 (fun l => R l + g) hε hb hr0 hW hRg hcL hrS l hl
    unfold Xc
    linarith
  · have h := nrm_netDk_le_avg st.2.1 st.1 st.2.2 (fun l => R l + g) hP.K (hsc.vjp hP hε) hb hr0 hW hRg hcL hrS k hk
    refine h.trans ?_
    unfold Dc
    exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hv hP.Bl) (Real.exp_nonneg _)

/-- One step of the SGD with decay keeps the invariant, with the constants `cstStep`. -/
theorem inv_step (P : Par) (hP : P.Nn) (hb : Bounds act dact dl P.A P.Bd P.Bl) (hε : 0 ≤ ε) (hn : 0 < n) (hL : 0 < L)
    (hω : 0 ≤ ω) (hω1 : ω ≤ 1) {R : ℕ → ℝ} (hR : ∀ l, 0 ≤ R l) (hS : ∑ l ∈ range L, R l ≤ P.Rbar * L)
    {U V g : ℝ} (hg0 : 0 ≤ g) (st : State n) (hI : Inv L R U V g st)
    (hsc : Scale act ε P L st) :
    Inv L R (cstStep P (g, U, V)).2.1 (cstStep P (g, U, V)).2.2 (cstStep P (g, U, V)).1
      (stepWD act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st) := by
  obtain ⟨hX, hD⟩ := inv_bounds P hP hb hε hL hR hS hg0 st hI hsc
  obtain ⟨hu, hv, hW⟩ := hI
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  have hU0 : 0 ≤ U := (nrm_nonneg _).trans hu
  have hV0 : 0 ≤ V := (nrm_nonneg _).trans hv
  have hD0 : 0 ≤ Dc P g V := Dc_nonneg hP hV0
  have hω' : |1 - ω| = 1 - ω := abs_of_nonneg (by linarith)
  have hηc : P.η0 * L * (P.c0 / L) = P.η0 * P.c0 := by field_simp
  refine ⟨?_, ?_, fun l hl => ?_⟩
  · -- u
    have e : (stepWD act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st).1
        = fun i => (1 - ω) * st.1 i + (-P.η0) * netDk act dact dl ε P.γ (P.c0 / L) L st.2.1 st.1 st.2.2 L i :=
      funext fun i => by rw [stepWD_u]; ring
    have h1 := nrm_add_le (fun i => (1 - ω) * st.1 i)
      (fun i => (-P.η0) * netDk act dact dl ε P.γ (P.c0 / L) L st.2.1 st.1 st.2.2 L i)
    rw [nrm_smul, nrm_smul] at h1
    rw [e]
    have h2 := hD L le_rfl
    simp only [cstStep]
    rw [hω', abs_neg, abs_of_nonneg hP.η0] at h1
    nlinarith [mul_le_mul_of_nonneg_left hu (by linarith : 0 ≤ 1 - ω), mul_le_mul_of_nonneg_left h2 hP.η0]
  · -- v
    have e : (stepWD act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st).2.2
        = fun i => (1 - ω) * st.2.2 i
          + (-(P.η0 * dl (netOut act ε P.γ (P.c0 / L) L st.2.1 st.1 st.2.2))) * netX act ε P.γ (P.c0 / L) st.2.1 st.1 L i :=
      funext fun i => by rw [stepWD_v]; ring
    have h1 := nrm_add_le (fun i => (1 - ω) * st.2.2 i)
      (fun i => (-(P.η0 * dl (netOut act ε P.γ (P.c0 / L) L st.2.1 st.1 st.2.2)))
        * netX act ε P.γ (P.c0 / L) st.2.1 st.1 L i)
    rw [nrm_smul, nrm_smul] at h1
    rw [e]
    have h2 := hX L le_rfl
    have h3 : |-(P.η0 * dl (netOut act ε P.γ (P.c0 / L) L st.2.1 st.1 st.2.2))| ≤ P.η0 * P.Bl := by
      rw [abs_neg, abs_mul, abs_of_nonneg hP.η0]
      exact mul_le_mul_of_nonneg_left (hb.bddl _) hP.η0
    have hXn := nrm_nonneg (netX act ε P.γ (P.c0 / L) st.2.1 st.1 L)
    simp only [cstStep]
    rw [hω'] at h1
    nlinarith [mul_le_mul_of_nonneg_left hv (by linarith : 0 ≤ 1 - ω), mul_le_mul h3 h2 hXn (mul_nonneg hP.η0 hP.Bl)]
  · -- blocks
    have e : (fun i j => (stepWD act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st).2.1 l i j / Real.sqrt n)
        = fun i j => (1 - ω) * (st.2.1 l i j / Real.sqrt n) + (-(P.η0 * L * (P.c0 / L))) *
          (netDk act dact dl ε P.γ (P.c0 / L) L st.2.1 st.1 st.2.2 (L - (l + 1)) i
            * act (nz ε P.γ (netX act ε P.γ (P.c0 / L) st.2.1 st.1 l) j) / n) :=
      funext fun i => funext fun j => stepWD_W act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω hn st l i j
    have hOp := opNormLe_step hn (hW l hl) (add_nonneg (hR l) hg0) ω (P.η0 * L * (P.c0 / L))
      (netDk act dact dl ε P.γ (P.c0 / L) L st.2.1 st.1 st.2.2 (L - (l + 1)))
      (fun j => act (nz ε P.γ (netX act ε P.γ (P.c0 / L) st.2.1 st.1 l) j))
    have hδ := hD (L - (l + 1)) (by omega)
    have hz := nrm_branch_le0 (γ := P.γ) (act := act) (dact := dact) (dl := dl) hε hb
      (netX act ε P.γ (P.c0 / L) st.2.1 st.1 l)
    have hprod : nrm (netDk act dact dl ε P.γ (P.c0 / L) L st.2.1 st.1 st.2.2 (L - (l + 1)))
        * nrm (fun j => act (nz ε P.γ (netX act ε P.γ (P.c0 / L) st.2.1 st.1 l) j)) ≤ Dc P g V * (P.A * |P.γ|) :=
      mul_le_mul hδ hz (nrm_nonneg _) hD0
    rw [e]
    have hRg := add_nonneg (hR l) hg0
    refine opNormLe_mono hOp (add_nonneg (mul_nonneg (abs_nonneg _) hRg)
      (mul_nonneg (abs_nonneg _) (mul_nonneg (nrm_nonneg _) (nrm_nonneg _)))) ?_
    rw [hω', hηc, abs_neg, abs_of_nonneg (mul_nonneg hP.η0 hP.c0)]
    simp only [cstStep]
    nlinarith [mul_le_mul_of_nonneg_left hprod (mul_nonneg hP.η0 hP.c0), mul_nonneg hω hRg]

/-- The invariant at every step t, if the trained streams before t have scale ≥ ρ. -/
theorem inv_run (P : Par) (hP : P.Nn) (hb : Bounds act dact dl P.A P.Bd P.Bl) (hε : 0 ≤ ε) (hn : 0 < n)
    (hL : 0 < L) (hω : 0 ≤ ω) (hω1 : ω ≤ 1) {R : ℕ → ℝ} (hR : ∀ l, 0 ≤ R l)
    (hS : ∑ l ∈ range L, R l ≤ P.Rbar * L) {U V : ℝ} (st0 : State n) (hI0 : Inv L R U V 0 st0) (t : ℕ)
    (hsc : ∀ s < t, Scale act ε P L (run act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st0 s)) :
    Inv L R (cst P U V t).2.1 (cst P U V t).2.2 (cst P U V t).1
      (run act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st0 t) := by
  have hU : 0 ≤ U := (nrm_nonneg _).trans hI0.1
  have hV : 0 ≤ V := (nrm_nonneg _).trans hI0.2.1
  induction t with
  | zero => exact hI0
  | succ t ih =>
      have h := ih fun s hs => hsc s (Nat.lt_succ_of_lt hs)
      have e : run act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st0 (t + 1)
          = stepWD act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω
              (run act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st0 t) :=
        Function.iterate_succ_apply' _ _ _
      rw [e, cst_succ]
      have hc : cst P U V t = ((cst P U V t).1, (cst P U V t).2.1, (cst P U V t).2.2) := rfl
      rw [hc] at h ⊢
      exact inv_step P hP hb hε hn hL hω hω1 hR hS (cst_nonneg hP hU hV t).1 _ h (hsc t (Nat.lt_succ_self t))

/-! ### The conclusions at a step t, from the invariant -/

lemma netOut_eq (W : ℕ → Fin n → Fin n → ℝ) (u v : Fin n → ℝ) :
    netOut act ε γ c L W u v = (∑ i, v i * netX act ε γ c W u L i) / n := by
  simp only [netOut, Ops.linear_apply]
  ring

lemma nrm_sub_comm (v w : Fin n → ℝ) : nrm (fun i => v i - w i) = nrm (fun i => w i - v i) := by
  unfold nrm Stab.ms
  congr 2
  exact sum_congr rfl fun i _ => by ring

lemma abs_c_mul_L (hc0 : 0 ≤ c0) (hL : 0 < L) : |c0 / (L : ℝ)| * L ≤ c0 := by
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  rw [abs_of_nonneg (div_nonneg hc0 hLr.le)]
  field_simp
  exact le_rfl

/-- The difference of trained and init block l has operator norm ≤ 2 R_l + g. -/
lemma opNormLe_diff (hn : 0 < n) {R : ℕ → ℝ} (hR : ∀ l, 0 ≤ R l) {g : ℝ} (hg0 : 0 ≤ g) (st st0 : State n)
    {U V : ℝ} (hI : Inv L R U V g st) (hW0 : ∀ l < L, Stab.OpNormLe (fun i j => st0.2.1 l i j / Real.sqrt n) (R l))
    (k : ℕ) (hk : k < L) :
    Stab.OpNormLe (fun i j => (st.2.1 k i j - st0.2.1 k i j) / Real.sqrt n) (2 * R k + g) := by
  have h := opNormLe_sub hn (hI.2.2 k hk) (hW0 k hk) (add_nonneg (hR k) hg0) (hR k)
  have e : (fun i j => (st.2.1 k i j - st0.2.1 k i j) / Real.sqrt n)
      = fun i j => st.2.1 k i j / Real.sqrt n - st0.2.1 k i j / Real.sqrt n :=
    funext fun i => funext fun j => sub_div _ _ _
  rw [e]
  have e2 : R k + g + R k = 2 * R k + g := by ring
  rwa [e2] at h

lemma nrm_own_le {W W' : ℕ → Fin n → Fin n → ℝ} (l : ℕ) {E : ℝ} (hE0 : 0 ≤ E)
    (hE : Stab.OpNormLe (fun i j => (W' l i j - W l i j) / Real.sqrt n) E) (z : Fin n → ℝ) :
    nrm (fun i => c * Ops.linear (1 / Real.sqrt n) (fun a b => W' l a b - W l a b) z i)
      ≤ |c| * (E * nrm z) := by
  rw [nrm_smul c (Ops.linear (1 / Real.sqrt n) (fun a b => W' l a b - W l a b) z)]
  have h := nrm_linear_le_R hE z
  rw [abs_of_nonneg hE0] at h
  exact mul_le_mul_of_nonneg_left h (abs_nonneg c)

/-- (2) The output is bounded by nrm v nrm x_L. -/
theorem conc_out (P : Par) (hP : P.Nn) (hb : Bounds act dact dl P.A P.Bd P.Bl) (hε : 0 ≤ ε) (hL : 0 < L)
    {R : ℕ → ℝ} (hR : ∀ l, 0 ≤ R l) (hS : ∑ l ∈ range L, R l ≤ P.Rbar * L) {U V g : ℝ} (hg0 : 0 ≤ g)
    (st : State n) (hI : Inv L R U V g st) (hsc : Scale act ε P L st) :
    |netOut act ε P.γ (P.c0 / L) L st.2.1 st.1 st.2.2| ≤ V * Xc P g U := by
  have hX := (inv_bounds P hP hb hε hL hR hS hg0 st hI hsc).1 L le_rfl
  rw [netOut_eq]
  exact (abs_avg_le _ _).trans (mul_le_mul hI.2.1 hX (nrm_nonneg _) ((nrm_nonneg _).trans hI.2.1))

/-- (1) The trained stream stays within B₁ of the init stream: init-weight secant plus the weight difference (both
    streams of scale ≥ ρ, so the secant has gain K). -/
theorem conc_stream (P : Par) (hP : P.Nn) (hb : Bounds act dact dl P.A P.Bd P.Bl) (hε : 0 ≤ ε) (hn : 0 < n)
    (hL : 0 < L) {R : ℕ → ℝ} (hR : ∀ l, 0 ≤ R l) (hS : ∑ l ∈ range L, R l ≤ P.Rbar * L) {U Ut Vt g : ℝ}
    (hg0 : 0 ≤ g) (st st0 : State n) (hu0 : nrm st0.1 ≤ U)
    (hW0 : ∀ l < L, Stab.OpNormLe (fun i j => st0.2.1 l i j / Real.sqrt n) (R l)) (hI : Inv L R Ut Vt g st)
    (hsc0 : Scale act ε P L st0) (hsc : Scale act ε P L st) :
    ∀ l ≤ L, nrm (fun i => netX act ε P.γ (P.c0 / L) st.2.1 st.1 l i - netX act ε P.γ (P.c0 / L) st0.2.1 st0.1 l i)
      ≤ Real.exp (P.c0 * P.A * P.K * P.Rbar) * ((Ut + U) + P.c0 * P.A * |P.γ| * (2 * P.Rbar + g)) := by
  intro l hl
  have hcL := abs_c_mul_L (L := L) hP.c0 hL
  have hE0 : ∀ k, 0 ≤ 2 * R k + g := fun k => by linarith [hR k]
  have hRb : 0 ≤ 2 * P.Rbar + g := by linarith [hP.Rbar]
  have hSE : ∑ k ∈ range L, (2 * R k + g) ≤ (2 * P.Rbar + g) * L := by
    rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul, ← mul_sum]
    nlinarith
  have h := nrm_netX_diff_le (c := P.c0 / L) st0.2.1 st0.1 st.2.1 st.1 hε hP.K hb R (fun k => 2 * R k + g)
    hR hE0 hW0 (fun k hk => opNormLe_diff hn hR hg0 st st0 hI hW0 k hk) l hl
    fun k hk => nrm_nz_sub_le_pair hε hP.ρ P.γ _ _ (hsc0 k (by omega)) (hsc k (by omega))
  refine h.trans ?_
  have h1 := abs_mul_sum_le R hR hl hP.Rbar hcL hS
  have h2 := abs_mul_sum_le (fun k => 2 * R k + g) hE0 hl hRb hcL hSE
  have hu : nrm (fun i => st.1 i - st0.1 i) ≤ Ut + U := (nrm_sub_le _ _).trans (add_le_add hI.1 hu0)
  have hA := hP.A
  have hK := hP.K
  have hγ := abs_nonneg P.γ
  refine mul_le_mul (Real.exp_le_exp.2 ?_) (add_le_add hu ?_) ?_ (Real.exp_nonneg _)
  · nlinarith [mul_le_mul_of_nonneg_right h1 (mul_nonneg hA hK)]
  · nlinarith [mul_le_mul_of_nonneg_right h2 (mul_nonneg hA hγ)]
  · exact add_nonneg (nrm_nonneg _) (mul_nonneg (mul_nonneg (abs_nonneg _) (sum_nonneg fun k _ => hE0 k))
      (mul_nonneg hA hγ))

/-- (3) The own change of block l at its current input is O((1 + R_l)/L). -/
theorem conc_own (P : Par) (hb : Bounds act dact dl P.A P.Bd P.Bl) (hε : 0 ≤ ε) (hn : 0 < n)
    {R : ℕ → ℝ} (hR : ∀ l, 0 ≤ R l) {U V g : ℝ} (hg0 : 0 ≤ g) (st st0 : State n)
    (hW0 : ∀ l < L, Stab.OpNormLe (fun i j => st0.2.1 l i j / Real.sqrt n) (R l)) (hI : Inv L R U V g st)
    (l : ℕ) (hl : l < L) :
    nrm (fun i => P.c0 / L * Ops.linear (1 / Real.sqrt n) (fun a b => st.2.1 l a b - st0.2.1 l a b)
      (fun j => act (nz ε P.γ (netX act ε P.γ (P.c0 / L) st.2.1 st.1 l) j)) i)
      ≤ |P.c0 / L| * ((2 * R l + g) * (P.A * |P.γ|)) := by
  have hE0 : 0 ≤ 2 * R l + g := by linarith [hR l]
  refine (nrm_own_le (c := P.c0 / L) l hE0 (opNormLe_diff hn hR hg0 st st0 hI hW0 l hl) _).trans ?_
  exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (nrm_branch_le0 hε hb _) hE0) (abs_nonneg _)

/-- (5) Resetting block l to its init weights moves x_L by O((1 + R_l)/L) (the reset stream's scale is not controlled:
    the one-point gain 2K at the trained stream). -/
theorem conc_reset (P : Par) (hP : P.Nn) (hb : Bounds act dact dl P.A P.Bd P.Bl) (hε : 0 ≤ ε) (hn : 0 < n)
    (hL : 0 < L) {R : ℕ → ℝ} (hR : ∀ l, 0 ≤ R l) (hS : ∑ l ∈ range L, R l ≤ P.Rbar * L) {U V g : ℝ}
    (hg0 : 0 ≤ g) (st st0 : State n) (hW0 : ∀ l < L, Stab.OpNormLe (fun i j => st0.2.1 l i j / Real.sqrt n) (R l))
    (hI : Inv L R U V g st) (hsc : Scale act ε P L st) (l : ℕ) (hl : l < L) :
    nrm (fun i => netX act ε P.γ (P.c0 / L) st.2.1 st.1 L i
        - netX act ε P.γ (P.c0 / L) (Function.update st.2.1 l (st0.2.1 l)) st.1 L i)
      ≤ Real.exp (P.c0 * P.A * (2 * P.K) * (P.Rbar + g)) * (|P.c0 / L| * ((2 * R l + g) * (P.A * |P.γ|))) := by
  classical
  have hcL := abs_c_mul_L (L := L) hP.c0 hL
  set E : ℕ → ℝ := fun k => if k = l then 2 * R l + g else 0 with hE
  have hE0 : ∀ k, 0 ≤ E k := fun k => by
    simp only [hE]
    split_ifs
    · linarith [hR l]
    · exact le_rfl
  have hr0 : ∀ k, 0 ≤ R k + g := fun k => add_nonneg (hR k) hg0
  have hRg : 0 ≤ P.Rbar + g := add_nonneg hP.Rbar hg0
  have hrS : ∑ k ∈ range L, (R k + g) ≤ (P.Rbar + g) * L := by
    rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul]
    nlinarith
  have hD : ∀ k < L, Stab.OpNormLe (fun i j => (Function.update st.2.1 l (st0.2.1 l) k i j - st.2.1 k i j)
      / Real.sqrt n) (E k) := fun k hk => by
    by_cases hkl : k = l
    · subst hkl
      have h := opNormLe_sub hn (hW0 k hk) (hI.2.2 k hk) (hR k) (add_nonneg (hR k) hg0)
      have e : (fun i j => (Function.update st.2.1 k (st0.2.1 k) k i j - st.2.1 k i j) / Real.sqrt n)
          = fun i j => st0.2.1 k i j / Real.sqrt n - st.2.1 k i j / Real.sqrt n :=
        funext fun i => funext fun j => by rw [Function.update_self, sub_div]
      rw [e]
      simp only [hE, ↓reduceIte]
      convert h using 1
      ring
    · have e : (fun i j => (Function.update st.2.1 l (st0.2.1 l) k i j - st.2.1 k i j) / Real.sqrt n)
          = fun _ _ => 0 :=
        funext fun i => funext fun j => by rw [Function.update_of_ne hkl]; simp
      rw [e]
      simp only [hE, hkl, ↓reduceIte]
      exact opNormLe_zero
  have hK : 0 ≤ 2 * P.K := mul_nonneg zero_le_two hP.K
  have h := nrm_netX_diff_le (c := P.c0 / L) st.2.1 st.1 (Function.update st.2.1 l (st0.2.1 l)) st.1 hε hK hb
    (fun k => R k + g) E hr0 hE0 hI.2.2 hD L le_rfl fun k hk =>
      (nrm_nz_sub_le_rho hε hP.ρ P.γ _ _ (hsc k hk)).trans_eq (by rw [Par.K, mul_div_assoc])
  have hsumE : ∑ k ∈ range L, E k = 2 * R l + g := by
    simp [hE, Finset.sum_ite_eq', hl]
  rw [nrm_sub_comm]
  refine h.trans ?_
  have h1 := abs_mul_sum_le (fun k => R k + g) hr0 le_rfl hRg hcL hrS
  have hA := hP.A
  have hz : nrm (fun i => st.1 i - st.1 i) = 0 := by simp [nrm, Stab.ms]
  rw [hz, zero_add, hsumE]
  have e : |P.c0 / (L : ℝ)| * (2 * R l + g) * (P.A * |P.γ|) = |P.c0 / (L : ℝ)| * ((2 * R l + g) * (P.A * |P.γ|)) := by
    ring
  rw [e]
  refine mul_le_mul_of_nonneg_right (Real.exp_le_exp.2 ?_)
    (mul_nonneg (abs_nonneg _) (mul_nonneg (by linarith [hR l]) (mul_nonneg hA (abs_nonneg _))))
  nlinarith [mul_le_mul_of_nonneg_right h1 (mul_nonneg hA hK)]

lemma own_le {P : Par} (hP : P.Nn) (hL : 0 < L) {r g : ℝ} (hr : 0 ≤ r) (hg : 0 ≤ g) :
    |P.c0 / (L : ℝ)| * ((2 * r + g) * (P.A * |P.γ|)) ≤ P.c0 * P.A * |P.γ| * (2 + g) * (1 + r) / L := by
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  have hA := hP.A
  have hc0 := hP.c0
  rw [abs_of_nonneg (div_nonneg hc0 hLr.le), div_mul_eq_mul_div, div_le_div_iff_of_pos_right hLr]
  have : 2 * r + g ≤ (2 + g) * (1 + r) := by nlinarith
  have h2 := mul_le_mul_of_nonneg_right this (mul_nonneg hA (abs_nonneg P.γ))
  nlinarith [mul_le_mul_of_nonneg_left h2 hc0]

end Step

/-! ### The bounds of the five conclusions and the theorem with a given norm gain K -/

/-- (1): the stream displacement bound at step t. -/
def B1 (P : Par) (U V : ℝ) (t : ℕ) : ℝ :=
  Real.exp (P.c0 * P.A * P.K * P.Rbar)
    * (((cst P U V t).2.1 + U) + P.c0 * P.A * |P.γ| * (2 * P.Rbar + (cst P U V t).1))

/-- (2): the output bound. -/
def B2 (P : Par) (U V : ℝ) (t : ℕ) : ℝ := (cst P U V t).2.2 * Xc P (cst P U V t).1 (cst P U V t).2.1

/-- (3) and (5) before the factor (1 + R_l)/L: own change. -/
def B3 (P : Par) (U V : ℝ) (t : ℕ) : ℝ := P.c0 * P.A * |P.γ| * (2 + (cst P U V t).1)

/-- (4): the depth sum of the own changes. -/
def B4 (P : Par) (U V : ℝ) (t : ℕ) : ℝ := P.c0 * P.A * |P.γ| * (2 * P.Rbar + (cst P U V t).1)

/-- (5): the effect of block l's update on x_L, before the factor (1 + R_l)/L. -/
def B5 (P : Par) (U V : ℝ) (t : ℕ) : ℝ :=
  Real.exp (P.c0 * P.A * (2 * P.K) * (P.Rbar + (cst P U V t).1)) * B3 P U V t

/-- The constant of the theorem: the sum over t ≤ T of the five bounds. -/
def Bsum (P : Par) (U V : ℝ) (t : ℕ) : ℝ := B1 P U V t + B2 P U V t + B3 P U V t + B4 P U V t + B5 P U V t

lemma B_nonneg {P : Par} (hP : P.Nn) {U V : ℝ} (hU : 0 ≤ U) (hV : 0 ≤ V) (t : ℕ) :
    0 ≤ B1 P U V t ∧ 0 ≤ B2 P U V t ∧ 0 ≤ B3 P U V t ∧ 0 ≤ B4 P U V t ∧ 0 ≤ B5 P U V t := by
  obtain ⟨hg, hu, hv⟩ := cst_nonneg hP hU hV t
  have := hP.c0
  have := hP.A
  have := hP.Rbar
  have hX := Xc_nonneg hP hg hu
  have h3 : 0 ≤ B3 P U V t := by
    unfold B3
    positivity
  refine ⟨?_, ?_, h3, ?_, ?_⟩
  · unfold B1
    positivity
  · exact mul_nonneg hv hX
  · unfold B4
    positivity
  · exact mul_nonneg (Real.exp_nonneg _) h3

lemma Bsum_nonneg {P : Par} (hP : P.Nn) {U V : ℝ} (hU : 0 ≤ U) (hV : 0 ≤ V) (t : ℕ) : 0 ≤ Bsum P U V t := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := B_nonneg hP hU hV t
  unfold Bsum
  positivity

/-- The constant of the theorems: the sum over t ≤ T of the five bounds, for U, V clipped at 0. -/
def Csum (P : Par) (T : ℕ) (U V : ℝ) : ℝ := ∑ t ∈ range (T + 1), Bsum P (max U 0) (max V 0) t

lemma Csum_nonneg {P : Par} (hP : P.Nn) (T : ℕ) (U V : ℝ) : 0 ≤ Csum P T U V :=
  sum_nonneg fun t _ => Bsum_nonneg hP (le_max_right _ _) (le_max_right _ _) t

/-- The five conclusions at step t with constant C. -/
def Concl (act dact dl : ℝ → ℝ) (ε ω : ℝ) (P : Par) (C : ℝ) {n : ℕ} (L : ℕ) (R : ℕ → ℝ) (st0 : State n)
    (t : ℕ) : Prop :=
  (∀ l ≤ L, nrm (fun i => xRun act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st0 t l i
      - netX act ε P.γ (P.c0 / L) st0.2.1 st0.1 l i) ≤ C) ∧
  |netOut act ε P.γ (P.c0 / L) L (run act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st0 t).2.1
      (run act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st0 t).1
      (run act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st0 t).2.2| ≤ C ∧
  (∀ l < L, nrm (ownRun act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st0 t l) ≤ C * (1 + R l) / L) ∧
  nrm (fun i => ∑ l ∈ range L, ownRun act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st0 t l i) ≤ C ∧
  (∀ l < L, nrm (fun i => xRun act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st0 t L i
      - xReset act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st0 t l i) ≤ C * (1 + R l) / L)

/-- **Core (scale ρ given).** If the init and trained streams have scale r ≥ ρ at every block input (`Scale`), the five
    conclusions hold at every step t ≤ T with the constant `Csum`, which depends only on
    (T, c₀, η₀, A, B_d, B_ℓ, γ, ρ, R̄, U, V). -/
theorem sgd_core {act dact dl : ℝ → ℝ} {ε ω : ℝ} (P : Par) (hP : P.Nn) (hb : Bounds act dact dl P.A P.Bd P.Bl)
    (hε : 0 ≤ ε) (hω : 0 ≤ ω) (hω1 : ω ≤ 1) (T : ℕ) (U V : ℝ) :
    ∀ (n L : ℕ), 0 < n → 0 < L → ∀ (u v : Fin n → ℝ) (W : ℕ → Fin n → Fin n → ℝ) (R : ℕ → ℝ),
      nrm u ≤ U → nrm v ≤ V → (∀ l, 0 ≤ R l) →
      (∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) (R l)) → ∑ l ∈ range L, R l ≤ P.Rbar * L →
      (∀ s ≤ T, Scale act ε P L (run act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω (u, W, v) s)) →
      ∀ t ≤ T, Concl act dact dl ε ω P (Csum P T U V) L R (u, W, v) t := by
  set U' := max U 0 with hU'
  set V' := max V 0 with hV'
  have hU0 : 0 ≤ U' := le_max_right _ _
  have hV0 : 0 ≤ V' := le_max_right _ _
  intro n L hn hL u v W R hu hv hR hW hS hsc t ht
  have hu' : nrm u ≤ U' := hu.trans (le_max_left _ _)
  have hv' : nrm v ≤ V' := hv.trans (le_max_left _ _)
  have hI0 : Inv L R U' V' 0 (u, W, v) := ⟨hu', hv', fun l hl => by simpa using hW l hl⟩
  have hIt := inv_run P hP hb hε hn hL hω hω1 hR hS (u, W, v) hI0 t (fun s hs => hsc s (by omega))
  have hg0 := (cst_nonneg hP hU0 hV0 t).1
  have hgt := hsc t ht
  have hC : ∀ B : ℝ, B ≤ Bsum P U' V' t → B ≤ Csum P T U V := fun B hB =>
    hB.trans (single_le_sum (f := fun t => Bsum P U' V' t) (fun t _ => Bsum_nonneg hP hU0 hV0 t)
      (mem_range.2 (Nat.lt_succ_of_le ht)))
  obtain ⟨hb1, hb2, hb3, hb4, hb5⟩ := B_nonneg hP hU0 hV0 t
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  have hcL := abs_c_mul_L (L := L) hP.c0 hL
  set C := Csum P T U V
  have hsum : B1 P U' V' t + B2 P U' V' t + B3 P U' V' t + B4 P U' V' t + B5 P U' V' t = Bsum P U' V' t := rfl
  have hC1 := hC (B1 P U' V' t) (by linarith)
  have hC2 := hC (B2 P U' V' t) (by linarith)
  have hC3 := hC (B3 P U' V' t) (by linarith)
  have hC4 := hC (B4 P U' V' t) (by linarith)
  have hC5 := hC (B5 P U' V' t) (by linarith)
  refine ⟨fun l hl => ?_, ?_, fun l hl => ?_, ?_, fun l hl => ?_⟩
  · exact (conc_stream P hP hb hε hn hL hR hS hg0 _ (u, W, v) hu' hW hIt (hsc 0 (Nat.zero_le _)) hgt l hl).trans hC1
  · exact (conc_out P hP hb hε hL hR hS hg0 _ hIt hgt).trans hC2
  · refine (conc_own P hb hε hn hR hg0 _ (u, W, v) hW hIt l hl).trans ?_
    refine (own_le hP hL (hR l) hg0).trans ?_
    exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right hC3 (by linarith [hR l])) hLr.le
  · refine (nrm_sum_le _ L).trans ?_
    have hE0 : ∀ k, 0 ≤ 2 * R k + (cst P U' V' t).1 := fun k => by linarith [hR k]
    have hRb : 0 ≤ 2 * P.Rbar + (cst P U' V' t).1 := by linarith [hP.Rbar]
    have hSE : ∑ k ∈ range L, (2 * R k + (cst P U' V' t).1) ≤ (2 * P.Rbar + (cst P U' V' t).1) * L := by
      rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul, ← mul_sum]
      nlinarith
    have h2 := abs_mul_sum_le (fun k => 2 * R k + (cst P U' V' t).1) hE0 le_rfl hRb hcL hSE
    refine le_trans ?_ hC4
    calc ∑ l ∈ range L, nrm (ownRun act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω (u, W, v) t l)
        ≤ ∑ l ∈ range L, |P.c0 / (L : ℝ)| * ((2 * R l + (cst P U' V' t).1) * (P.A * |P.γ|)) :=
          sum_le_sum fun l hl => conc_own P hb hε hn hR hg0 _ (u, W, v) hW hIt l (mem_range.1 hl)
      _ = (|P.c0 / (L : ℝ)| * ∑ l ∈ range L, (2 * R l + (cst P U' V' t).1)) * (P.A * |P.γ|) := by
          rw [mul_sum, sum_mul]
          exact sum_congr rfl fun l _ => by ring
      _ ≤ (P.c0 * (2 * P.Rbar + (cst P U' V' t).1)) * (P.A * |P.γ|) :=
          mul_le_mul_of_nonneg_right h2 (mul_nonneg hP.A (abs_nonneg _))
      _ = B4 P U' V' t := by unfold B4; ring
  · refine (conc_reset P hP hb hε hn hL hR hS hg0 _ (u, W, v) hW hIt hgt l hl).trans ?_
    have h1 := own_le hP hL (hR l) hg0
    have hex := Real.exp_nonneg (P.c0 * P.A * (2 * P.K) * (P.Rbar + (cst P U' V' t).1))
    calc _ ≤ Real.exp (P.c0 * P.A * (2 * P.K) * (P.Rbar + (cst P U' V' t).1))
          * (B3 P U' V' t * (1 + R l) / L) := mul_le_mul_of_nonneg_left h1 hex
      _ = B5 P U' V' t * (1 + R l) / L := by unfold B5; ring
      _ ≤ C * (1 + R l) / L :=
          div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right hC5 (by linarith [hR l])) hLr.le

/-! ### The ρ-form: the norm's divisor stays above ρ along the trained streams -/

/-- The per-step displacement coefficient: one step moves x_l by at most (η₀ + ω) Mc. -/
def Mc (P : Par) (g U V : ℝ) : ℝ :=
  Real.exp (P.c0 * P.A * P.K * (P.Rbar + g)) * (Xc P g U + Dc P g V * (1 + (P.c0 * P.A * |P.γ|) ^ 2))

section Disp

variable {act dact dl : ℝ → ℝ} {ε ω : ℝ} {L n : ℕ}

/-- One SGD step with decay moves stream point l by at most (η₀ + ω) Mc, if the streams before and after the step have
    scale ≥ ρ at the block inputs below l (the secant's gain K). -/
theorem disp_step (P : Par) (hP : P.Nn) (hb : Bounds act dact dl P.A P.Bd P.Bl) (hε : 0 ≤ ε) (hn : 0 < n)
    (hL : 0 < L) (hω : 0 ≤ ω) {R : ℕ → ℝ} (hR : ∀ l, 0 ≤ R l)
    (hS : ∑ l ∈ range L, R l ≤ P.Rbar * L) {U V g : ℝ} (hg0 : 0 ≤ g) (st : State n) (hI : Inv L R U V g st)
    (hsc : Scale act ε P L st) (l : ℕ) (hl : l ≤ L)
    (hy : ∀ k < l, P.ρ ≤ rr ε (netX act ε P.γ (P.c0 / L)
      (stepWD act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st).2.1
      (stepWD act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st).1 k)) :
    nrm (fun i => netX act ε P.γ (P.c0 / L)
        (stepWD act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st).2.1
        (stepWD act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st).1 l i
        - netX act ε P.γ (P.c0 / L) st.2.1 st.1 l i) ≤ (P.η0 + ω) * Mc P g U V := by
  obtain ⟨hX, hD⟩ := inv_bounds P hP hb hε hL hR hS hg0 st hI hsc
  obtain ⟨hu, hv, hW⟩ := hI
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  have hcL := abs_c_mul_L (L := L) hP.c0 hL
  have hU0 : 0 ≤ U := (nrm_nonneg _).trans hu
  have hV0 : 0 ≤ V := (nrm_nonneg _).trans hv
  have hD0 : 0 ≤ Dc P g V := Dc_nonneg hP hV0
  have hηc : P.η0 * L * (P.c0 / L) = P.η0 * P.c0 := by field_simp
  have hA := hP.A
  have hγ := abs_nonneg P.γ
  have hc0 := hP.c0
  have hη0 := hP.η0
  set e : ℕ → ℝ := fun k => ω * (R k + g) + P.c0 * P.η0 * (Dc P g V * (P.A * |P.γ|)) with he
  have hRg : ∀ k, 0 ≤ R k + g := fun k => add_nonneg (hR k) hg0
  have hE0 : ∀ k, 0 ≤ e k := fun k => by
    have := hRg k
    simp only [he]
    positivity
  have hDop : ∀ k < L, Stab.OpNormLe (fun i j => ((stepWD act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st).2.1 k i j
      - st.2.1 k i j) / Real.sqrt n) (e k) := fun k hk => by
    have eq : (fun i j => ((stepWD act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st).2.1 k i j
        - st.2.1 k i j) / Real.sqrt n)
        = fun i j => (-ω) * (st.2.1 k i j / Real.sqrt n) + (-(P.η0 * L * (P.c0 / L))) *
          (netDk act dact dl ε P.γ (P.c0 / L) L st.2.1 st.1 st.2.2 (L - (k + 1)) i
            * act (nz ε P.γ (netX act ε P.γ (P.c0 / L) st.2.1 st.1 k) j) / n) := by
      funext i j
      rw [sub_div, stepWD_W act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω hn st k i j]
      ring
    have hOp := opNormLe_add hn (opNormLe_smul hn (-ω) (hW k hk) (hRg k))
      (opNormLe_smul hn (-(P.η0 * L * (P.c0 / L))) (opNormLe_rankOne hn
        (netDk act dact dl ε P.γ (P.c0 / L) L st.2.1 st.1 st.2.2 (L - (k + 1)))
        (fun j => act (nz ε P.γ (netX act ε P.γ (P.c0 / L) st.2.1 st.1 k) j)))
        (mul_nonneg (nrm_nonneg _) (nrm_nonneg _)))
      (mul_nonneg (abs_nonneg _) (hRg k)) (mul_nonneg (abs_nonneg _) (mul_nonneg (nrm_nonneg _) (nrm_nonneg _)))
    have hδ := hD (L - (k + 1)) (by omega)
    have hz := nrm_branch_le0 (γ := P.γ) (act := act) (dact := dact) (dl := dl) hε hb
      (netX act ε P.γ (P.c0 / L) st.2.1 st.1 k)
    have hprod := mul_le_mul hδ hz (nrm_nonneg _) hD0
    rw [eq]
    refine opNormLe_mono hOp (add_nonneg (mul_nonneg (abs_nonneg _) (hRg k))
      (mul_nonneg (abs_nonneg _) (mul_nonneg (nrm_nonneg _) (nrm_nonneg _)))) ?_
    rw [abs_neg, abs_of_nonneg hω, hηc, abs_neg, abs_of_nonneg (mul_nonneg hη0 hc0)]
    simp only [he]
    nlinarith [mul_le_mul_of_nonneg_left hprod (mul_nonneg hη0 hc0)]
  have h := nrm_netX_diff_le (c := P.c0 / L) st.2.1 st.1
    (stepWD act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st).2.1
    (stepWD act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st).1 hε hP.K hb (fun k => R k + g) e
    hRg hE0 hW hDop l hl fun k hk => nrm_nz_sub_le_pair hε hP.ρ P.γ _ _ (hsc k (by omega)) (hy k hk)
  refine h.trans ?_
  have hRb : 0 ≤ ω * (P.Rbar + g) + P.c0 * P.η0 * (Dc P g V * (P.A * |P.γ|)) :=
    add_nonneg (mul_nonneg hω (add_nonneg hP.Rbar hg0)) (mul_nonneg (mul_nonneg hc0 hη0) (mul_nonneg hD0 (mul_nonneg hA hγ)))
  have hSE : ∑ k ∈ range L, e k ≤ (ω * (P.Rbar + g) + P.c0 * P.η0 * (Dc P g V * (P.A * |P.γ|))) * L := by
    simp only [he]
    rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul, ← mul_sum, sum_add_distrib, sum_const, card_range,
      nsmul_eq_mul]
    nlinarith [mul_le_mul_of_nonneg_left (show ∑ k ∈ range L, R k ≤ P.Rbar * L from hS) hω]
  have h1 := abs_mul_sum_le (fun k => R k + g) hRg hl (add_nonneg hP.Rbar hg0) hcL (by
    rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul]
    nlinarith)
  have h2 := abs_mul_sum_le e hE0 hl hRb hcL hSE
  have hu' : nrm (fun i => (stepWD act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st).1 i - st.1 i)
      ≤ ω * U + P.η0 * Dc P g V := by
    have eq : (fun i => (stepWD act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st).1 i - st.1 i)
        = fun i => (-ω) * st.1 i + (-P.η0) * netDk act dact dl ε P.γ (P.c0 / L) L st.2.1 st.1 st.2.2 L i :=
      funext fun i => by rw [stepWD_u]; ring
    have h3 := nrm_add_le (fun i => (-ω) * st.1 i)
      (fun i => (-P.η0) * netDk act dact dl ε P.γ (P.c0 / L) L st.2.1 st.1 st.2.2 L i)
    rw [nrm_smul, nrm_smul] at h3
    rw [eq]
    rw [abs_neg, abs_of_nonneg hω, abs_neg, abs_of_nonneg hη0] at h3
    nlinarith [mul_le_mul_of_nonneg_left hu hω, mul_le_mul_of_nonneg_left (hD L le_rfl) hη0]
  have hK := hP.K
  have hXc : 0 ≤ Xc P g U := Xc_nonneg hP hg0 hU0
  have hex : 0 ≤ Real.exp (P.c0 * P.A * P.K * (P.Rbar + g)) := Real.exp_nonneg _
  have hq : (1 : ℝ) ≤ 1 + (P.c0 * P.A * |P.γ|) ^ 2 := by nlinarith [sq_nonneg (P.c0 * P.A * |P.γ|)]
  have k1 : 0 ≤ P.Rbar + g := add_nonneg hP.Rbar hg0
  have hq2 : 0 ≤ (P.c0 * P.A * |P.γ|) ^ 2 := sq_nonneg _
  set a := P.A * |P.γ| with ha
  have ha0 : 0 ≤ a := mul_nonneg hA hγ
  set D := Dc P g V with hDdef
  set Ebar := ω * (P.Rbar + g) + P.c0 * P.η0 * (D * a) with hEbar
  have key : (ω * U + P.η0 * D) + (P.c0 * Ebar) * a
      ≤ (P.η0 + ω) * (Xc P g U + D * (1 + (P.c0 * P.A * |P.γ|) ^ 2)) := by
    have eq : (ω * U + P.η0 * D) + (P.c0 * Ebar) * a
        = ω * Xc P g U + P.η0 * (D * (1 + (P.c0 * P.A * |P.γ|) ^ 2)) := by
      simp only [hEbar, ha, Xc]
      ring
    rw [eq]
    have m1 := mul_nonneg hω hXc
    have m2 := mul_nonneg hη0 hXc
    have m3 := mul_nonneg hω (mul_nonneg hD0 (by linarith : 0 ≤ 1 + (P.c0 * P.A * |P.γ|) ^ 2))
    have m4 := mul_nonneg hη0 (mul_nonneg hD0 (by linarith : 0 ≤ 1 + (P.c0 * P.A * |P.γ|) ^ 2))
    linarith
  have hexp : |P.c0 / (L : ℝ)| * (∑ k ∈ range l, (R k + g)) * P.A * P.K ≤ P.c0 * P.A * P.K * (P.Rbar + g) := by
    calc |P.c0 / (L : ℝ)| * (∑ k ∈ range l, (R k + g)) * P.A * P.K
        = (|P.c0 / (L : ℝ)| * ∑ k ∈ range l, (R k + g)) * (P.A * P.K) := by ring
      _ ≤ (P.c0 * (P.Rbar + g)) * (P.A * P.K) := mul_le_mul_of_nonneg_right h1 (mul_nonneg hA hK)
      _ = P.c0 * P.A * P.K * (P.Rbar + g) := by ring
  have hE2 : |P.c0 / (L : ℝ)| * (∑ k ∈ range l, e k) * a ≤ (P.c0 * Ebar) * a :=
    mul_le_mul_of_nonneg_right h2 ha0
  have hfac : 0 ≤ (ω * U + P.η0 * D) + (P.c0 * Ebar) * a :=
    add_nonneg (add_nonneg (mul_nonneg hω hU0) (mul_nonneg hη0 hD0))
      (mul_nonneg (mul_nonneg hc0 hRb) ha0)
  calc _ ≤ Real.exp (P.c0 * P.A * P.K * (P.Rbar + g)) * ((ω * U + P.η0 * D) + (P.c0 * Ebar) * a) :=
        mul_le_mul (Real.exp_le_exp.2 hexp) (add_le_add hu' hE2) (add_nonneg (nrm_nonneg _)
          (mul_nonneg (mul_nonneg (abs_nonneg _) (sum_nonneg fun k _ => hE0 k)) ha0)) hex
    _ ≤ Real.exp (P.c0 * P.A * P.K * (P.Rbar + g)) * ((P.η0 + ω) * (Xc P g U + D * (1 + (P.c0 * P.A * |P.γ|) ^ 2))) :=
        mul_le_mul_of_nonneg_left key hex
    _ = (P.η0 + ω) * Mc P g U V := by unfold Mc; ring

lemma Dc_mono {P : Par} (hP : P.Nn) {g g' V V' : ℝ} (hg : g ≤ g') (hV0 : 0 ≤ V) (hV : V ≤ V') :
    Dc P g V ≤ Dc P g' V' := by
  have := hP.c0
  have := hP.Bd
  have := hP.K
  have := hP.Bl
  unfold Dc
  refine mul_le_mul (Real.exp_le_exp.2 ?_) (mul_le_mul_of_nonneg_left hV hP.Bl) ?_ (Real.exp_nonneg _)
  · have : P.c0 * P.Bd * P.K * (P.Rbar + g) ≤ P.c0 * P.Bd * P.K * (P.Rbar + g') := by gcongr
    exact this
  · exact mul_nonneg hP.Bl hV0

lemma Xc_mono {P : Par} (hP : P.Nn) {g g' U U' : ℝ} (hg : g ≤ g') (hU : U ≤ U') : Xc P g U ≤ Xc P g' U' := by
  have := hP.c0
  have := hP.A
  unfold Xc
  gcongr

lemma Mc_mono {P : Par} (hP : P.Nn) {g g' U U' V V' : ℝ} (hg0 : 0 ≤ g) (hU0 : 0 ≤ U) (hV0 : 0 ≤ V) (hg : g ≤ g')
    (hU : U ≤ U') (hV : V ≤ V') : Mc P g U V ≤ Mc P g' U' V' := by
  have := hP.c0
  have := hP.A
  have := hP.K
  have hX := Xc_mono hP hg hU
  have hD := Dc_mono hP hg hV0 hV
  have hq : 0 ≤ 1 + (P.c0 * P.A * |P.γ|) ^ 2 := by positivity
  unfold Mc
  refine mul_le_mul (Real.exp_le_exp.2 ?_) (add_le_add hX (mul_le_mul_of_nonneg_right hD hq))
    (add_nonneg (Xc_nonneg hP hg0 hU0) (mul_nonneg (Dc_nonneg hP hV0) hq)) (Real.exp_nonneg _)
  have : P.c0 * P.A * P.K * (P.Rbar + g) ≤ P.c0 * P.A * P.K * (P.Rbar + g') := by gcongr
  exact this

/-- The constants grow with the learning rate η₀ (so η₀ ≤ 1 is bounded by the constants at η₀ = 1). -/
lemma cst_mono {P : Par} (hP : P.Nn) {η η' : ℝ} (hη : 0 ≤ η) (hηη : η ≤ η') {U V : ℝ} (hU : 0 ≤ U) (hV : 0 ≤ V)
    (t : ℕ) :
    (cst { P with η0 := η } U V t).1 ≤ (cst { P with η0 := η' } U V t).1 ∧
    (cst { P with η0 := η } U V t).2.1 ≤ (cst { P with η0 := η' } U V t).2.1 ∧
    (cst { P with η0 := η } U V t).2.2 ≤ (cst { P with η0 := η' } U V t).2.2 := by
  have hPη : ({ P with η0 := η } : Par).Nn := ⟨hP.c0, hη, hP.A, hP.Bd, hP.Bl, hP.ρ, hP.Rbar⟩
  have hPη' : ({ P with η0 := η' } : Par).Nn := ⟨hP.c0, hη.trans hηη, hP.A, hP.Bd, hP.Bl, hP.ρ, hP.Rbar⟩
  induction t with
  | zero => exact ⟨le_rfl, le_rfl, le_rfl⟩
  | succ t ih =>
      obtain ⟨h1, h2, h3⟩ := ih
      obtain ⟨n1, n2, n3⟩ := cst_nonneg hPη hU hV t
      rw [cst_succ, cst_succ]
      have hD := Dc_mono (P := P) hP h1 n3 h3
      have hX := Xc_mono (P := P) hP h1 h2
      have hD0 := Dc_nonneg (P := P) hP (g := (cst { P with η0 := η } U V t).1) n3
      have hX0 := Xc_nonneg (P := P) hP n1 n2
      have := hP.c0
      have := hP.A
      have := hP.Bl
      have hγ := abs_nonneg P.γ
      refine ⟨?_, ?_, ?_⟩ <;> simp only [cstStep]
      · exact add_le_add h1 (mul_le_mul (by gcongr) hD hD0
        (mul_nonneg (mul_nonneg (mul_nonneg hP.c0 (hη.trans hηη)) hP.A) hγ))
      · exact add_le_add h2 (mul_le_mul hηη hD hD0 (hη.trans hηη))
      · exact add_le_add h3 (mul_le_mul (by gcongr) hX hX0 (mul_nonneg (hη.trans hηη) hP.Bl))

/-- Mc along the constants at the lr cap η̄: bounds Mc along the run for every η₀ ≤ η̄. -/
def Mbar (P : Par) (ηb U V : ℝ) (s : ℕ) : ℝ :=
  Mc P (cst { P with η0 := ηb } U V s).1 (cst { P with η0 := ηb } U V s).2.1 (cst { P with η0 := ηb } U V s).2.2

/-- The total displacement budget of T steps per unit of η₀ + ω. -/
def Msum (P : Par) (ηb : ℝ) (T : ℕ) (U V : ℝ) : ℝ := ∑ s ∈ range T, Mbar P ηb U V s

lemma Mbar_nonneg {P : Par} (hP : P.Nn) {ηb : ℝ} (hηb : 0 ≤ ηb) {U V : ℝ} (hU : 0 ≤ U) (hV : 0 ≤ V) (s : ℕ) :
    0 ≤ Mbar P ηb U V s := by
  have hP1 : ({ P with η0 := ηb } : Par).Nn := ⟨hP.c0, hηb, hP.A, hP.Bd, hP.Bl, hP.ρ, hP.Rbar⟩
  obtain ⟨hg, hu, hv⟩ := cst_nonneg hP1 hU hV s
  unfold Mbar Mc
  exact mul_nonneg (Real.exp_nonneg _) (add_nonneg (Xc_nonneg (P := P) hP hg hu)
    (mul_nonneg (Dc_nonneg (P := P) hP hv) (by positivity)))

lemma Msum_nonneg {P : Par} (hP : P.Nn) {ηb : ℝ} (hηb : 0 ≤ ηb) {U V : ℝ} (hU : 0 ≤ U) (hV : 0 ≤ V) (T : ℕ) :
    0 ≤ Msum P ηb T U V :=
  sum_nonneg fun s _ => Mbar_nonneg hP hηb hU hV s

/-- **The divisor of the norm stays above ρ.** If η₀ ≤ η̄ and (η₀ + ω) Σ_{s<T} M̄_s ≤ ρ, an init with r(x_l⁰) ≥ 2ρ keeps
    r(x_l^s) ≥ 2ρ − (η₀ + ω) Σ_{s'<s} M̄_s' ≥ ρ for every s ≤ T and l ≤ L (one step moves the stream by ≤ (η₀ + ω) M̄;
    within a step, by induction over the blocks, so that the secant's two points both have scale ≥ ρ). -/
theorem rr_run {act dact dl : ℝ → ℝ} {ε ω : ℝ} {L n : ℕ} (P : Par) (hP : P.Nn)
    (hb : Bounds act dact dl P.A P.Bd P.Bl) (hε : 0 ≤ ε) (hn : 0 < n) (hL : 0 < L) (hω : 0 ≤ ω) (hω1 : ω ≤ 1)
    {R : ℕ → ℝ} (hR : ∀ l, 0 ≤ R l) (hS : ∑ l ∈ range L, R l ≤ P.Rbar * L) {U V : ℝ} (hU : 0 ≤ U) (hV : 0 ≤ V)
    (st0 : State n) (hI0 : Inv L R U V 0 st0) {ηb : ℝ} (hηb : P.η0 ≤ ηb) (T : ℕ)
    (hτ : (P.η0 + ω) * Msum P ηb T U V ≤ P.ρ)
    (hrr0 : ∀ l ≤ L, 2 * P.ρ ≤ rr ε (netX act ε P.γ (P.c0 / L) st0.2.1 st0.1 l)) :
    ∀ s ≤ T, ∀ l ≤ L, 2 * P.ρ - (P.η0 + ω) * ∑ s' ∈ range s, Mbar P ηb U V s' ≤
      rr ε (netX act ε P.γ (P.c0 / L)
        (run act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st0 s).2.1
        (run act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st0 s).1 l) := by
  have hτ0 : 0 ≤ P.η0 + ω := add_nonneg hP.η0 hω
  have hηb0 : 0 ≤ ηb := hP.η0.trans hηb
  have hMn := Mbar_nonneg hP hηb0 hU hV
  have hpart : ∀ s ≤ T, (P.η0 + ω) * ∑ s' ∈ range s, Mbar P ηb U V s' ≤ P.ρ := fun s hs =>
    (mul_le_mul_of_nonneg_left (sum_le_sum_of_subset_of_nonneg (range_mono hs) fun i _ _ => hMn i) hτ0).trans hτ
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
    intro hs
    rcases s with _ | s'
    · intro l hl
      rw [show 2 * P.ρ - (P.η0 + ω) * ∑ s' ∈ range 0, Mbar P ηb U V s' = 2 * P.ρ by simp]
      exact hrr0 l hl
    · have hs' : s' ≤ T := by omega
      have hsc : ∀ s'' ≤ s', Scale act ε P L (run act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st0 s'') :=
        fun s'' h'' l hl' => by
          have := ih s'' (by omega) (by omega) l hl'.le
          linarith [hpart s'' (by omega)]
      have hIt := inv_run P hP hb hε hn hL hω hω1 hR hS st0 hI0 s' (fun s'' h'' => hsc s'' (by omega))
      have hg0 := (cst_nonneg hP hU hV s').1
      have hmono := cst_mono hP (η := P.η0) (η' := ηb) hP.η0 hηb hU hV s'
      obtain ⟨c1, c2, c3⟩ := cst_nonneg hP hU hV s'
      have hMc : Mc P (cst P U V s').1 (cst P U V s').2.1 (cst P U V s').2.2 ≤ Mbar P ηb U V s' :=
        Mc_mono hP c1 c2 c3 hmono.1 hmono.2.1 hmono.2.2
      have e : run act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st0 (s' + 1)
          = stepWD act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω
              (run act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st0 s') :=
        Function.iterate_succ_apply' _ _ _
      rw [e, sum_range_succ]
      set x := run act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω st0 s'
      set y := stepWD act dact dl ε P.γ (P.c0 / L) L P.η0 (P.η0 * L) P.η0 ω x
      have hp1 := hpart (s' + 1) hs
      rw [sum_range_succ] at hp1
      intro l
      induction l using Nat.strong_induction_on with
      | _ l ihl =>
        intro hl
        have hy : ∀ k < l, P.ρ ≤ rr ε (netX act ε P.γ (P.c0 / L) y.2.1 y.1 k) := fun k hk => by
          have := ihl k hk (by omega)
          linarith
        have hd := disp_step P hP hb hε hn hL hω hR hS hg0 _ hIt (hsc s' le_rfl) l hl hy
        have h1 := abs_rr_sub_le0 hε (netX act ε P.γ (P.c0 / L) y.2.1 y.1 l) (netX act ε P.γ (P.c0 / L) x.2.1 x.1 l)
        have h2 := ih s' (by omega) hs' l hl
        have h4 := (abs_le.1 (h1.trans hd)).1
        nlinarith [mul_le_mul_of_nonneg_left hMc hτ0]

end Disp

section Main

/-- **T SGD steps at α = 1 (ε > 0).** The executed single-matrix network with c = c₀/L, hidden lr η₀ L, u and v lr η₀,
    coupled decay ω ∈ [0, 1] on every group: on an init with operator norms ‖W_l/√n‖ ≤ R_l, Σ R_l ≤ R̄ L, the stream
    displacement, the output, each block's own change (O((1 + R_l)/L)), their depth sum and the effect of block l's
    update on x_L are bounded by one C(T, c₀, η₀, A, B_d, B_ℓ, γ, ε, R̄, U, V), uniformly in n, L, ω and the
    activation, its derivative and the loss derivative. -/
theorem sgd_t_steps_alpha_one (ε γ A Bd Bl : ℝ) (hε : 0 < ε) (hA : 0 ≤ A) (hBd : 0 ≤ Bd) (hBl : 0 ≤ Bl)
    (c0 η0 Rbar U V : ℝ) (T : ℕ) (hc0 : 0 ≤ c0) (hη0 : 0 ≤ η0) (hR : 0 ≤ Rbar) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ (act dact dl : ℝ → ℝ) (ω : ℝ), Bounds act dact dl A Bd Bl → 0 ≤ ω → ω ≤ 1 →
      ∀ (n L : ℕ), 0 < n → 0 < L → ∀ (u v : Fin n → ℝ) (W : ℕ → Fin n → Fin n → ℝ) (R : ℕ → ℝ),
      nrm u ≤ U → nrm v ≤ V → (∀ l, 0 ≤ R l) →
      (∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) (R l)) → ∑ l ∈ range L, R l ≤ Rbar * L →
      ∀ t ≤ T,
        (∀ l ≤ L, nrm (fun i => xRun act dact dl ε γ (c0 / L) L η0 (η0 * L) η0 ω (u, W, v) t l i
                                - netX act ε γ (c0 / L) W u l i) ≤ C) ∧
        |netOut act ε γ (c0 / L) L (run act dact dl ε γ (c0 / L) L η0 (η0 * L) η0 ω (u, W, v) t).2.1
            (run act dact dl ε γ (c0 / L) L η0 (η0 * L) η0 ω (u, W, v) t).1
            (run act dact dl ε γ (c0 / L) L η0 (η0 * L) η0 ω (u, W, v) t).2.2| ≤ C ∧
        (∀ l < L, nrm (ownRun act dact dl ε γ (c0 / L) L η0 (η0 * L) η0 ω (u, W, v) t l) ≤ C * (1 + R l) / L) ∧
        nrm (fun i => ∑ l ∈ range L, ownRun act dact dl ε γ (c0 / L) L η0 (η0 * L) η0 ω (u, W, v) t l i) ≤ C ∧
        (∀ l < L, nrm (fun i => xRun act dact dl ε γ (c0 / L) L η0 (η0 * L) η0 ω (u, W, v) t L i
            - xReset act dact dl ε γ (c0 / L) L η0 (η0 * L) η0 ω (u, W, v) t l i) ≤ C * (1 + R l) / L) := by
  let P : Par := ⟨c0, η0, A, Bd, Bl, γ, Real.sqrt ε, Rbar⟩
  have hP : P.Nn := ⟨hc0, hη0, hA, hBd, hBl, Real.sqrt_pos.2 hε, hR⟩
  exact ⟨Csum P T U V, Csum_nonneg hP T U V, fun act dact dl ω hb hω hω1 n L hn hL u v W R hu hv hR0 hW hS t ht =>
    sgd_core P hP hb hε.le hω hω1 T U V n L hn hL u v W R hu hv hR0 hW hS (fun _ _ _ _ => rr_ge hε _) t ht⟩

/-- The learning-rate (plus decay) threshold of the ρ-form for the lr cap η̄ ≥ η₀: ρ / (1 + Σ_{s<T} M̄_s), independent
    of η₀, ω, n and L. -/
def thetaStar (c0 ηb A Bd Bl γ ρ Rbar : ℝ) (T : ℕ) (U V : ℝ) : ℝ :=
  ρ / (1 + Msum ⟨c0, ηb, A, Bd, Bl, γ, ρ, Rbar⟩ ηb T U V)

/-- **T SGD steps at α = 1 (ε ≥ 0, scale form).** The same five conclusions, with the norm's gain K = |γ|/ρ read at the
    streams. The init has r(x_l⁰) ≥ 2ρ (ε = 0 allowed), η₀ ≤ η̄ and η₀ + ω ≤ `thetaStar`, under which the divisor stays
    ≥ ρ along all T steps (`rr_run`). The threshold and C depend only on (T, c₀, η̄, A, B_d, B_ℓ, γ, ρ, R̄, U, V)
    (C also on η₀). -/
theorem sgd_t_steps_alpha_one_rho (γ A Bd Bl ρ : ℝ) (hA : 0 ≤ A) (hBd : 0 ≤ Bd) (hBl : 0 ≤ Bl) (hρ : 0 < ρ)
    (c0 η0 ηb Rbar U V : ℝ) (T : ℕ) (hc0 : 0 ≤ c0) (hη0 : 0 ≤ η0) (hηb : η0 ≤ ηb) (hR : 0 ≤ Rbar)
    (hU : 0 ≤ U) (hV : 0 ≤ V) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ (act dact dl : ℝ → ℝ) (ε ω : ℝ), Bounds act dact dl A Bd Bl → 0 ≤ ε → 0 ≤ ω → ω ≤ 1 →
      η0 + ω ≤ thetaStar c0 ηb A Bd Bl γ ρ Rbar T U V →
      ∀ (n L : ℕ), 0 < n → 0 < L → ∀ (u v : Fin n → ℝ) (W : ℕ → Fin n → Fin n → ℝ) (R : ℕ → ℝ),
      nrm u ≤ U → nrm v ≤ V → (∀ l, 0 ≤ R l) →
      (∀ l < L, Stab.OpNormLe (fun i j => W l i j / Real.sqrt n) (R l)) → ∑ l ∈ range L, R l ≤ Rbar * L →
      (∀ l ≤ L, 2 * ρ ≤ rr ε (netX act ε γ (c0 / L) W u l)) →
      ∀ t ≤ T,
        (∀ l ≤ L, nrm (fun i => xRun act dact dl ε γ (c0 / L) L η0 (η0 * L) η0 ω (u, W, v) t l i
                                - netX act ε γ (c0 / L) W u l i) ≤ C) ∧
        |netOut act ε γ (c0 / L) L (run act dact dl ε γ (c0 / L) L η0 (η0 * L) η0 ω (u, W, v) t).2.1
            (run act dact dl ε γ (c0 / L) L η0 (η0 * L) η0 ω (u, W, v) t).1
            (run act dact dl ε γ (c0 / L) L η0 (η0 * L) η0 ω (u, W, v) t).2.2| ≤ C ∧
        (∀ l < L, nrm (ownRun act dact dl ε γ (c0 / L) L η0 (η0 * L) η0 ω (u, W, v) t l) ≤ C * (1 + R l) / L) ∧
        nrm (fun i => ∑ l ∈ range L, ownRun act dact dl ε γ (c0 / L) L η0 (η0 * L) η0 ω (u, W, v) t l i) ≤ C ∧
        (∀ l < L, nrm (fun i => xRun act dact dl ε γ (c0 / L) L η0 (η0 * L) η0 ω (u, W, v) t L i
            - xReset act dact dl ε γ (c0 / L) L η0 (η0 * L) η0 ω (u, W, v) t l i) ≤ C * (1 + R l) / L) := by
  let P : Par := ⟨c0, η0, A, Bd, Bl, γ, ρ, Rbar⟩
  have hP : P.Nn := ⟨hc0, hη0, hA, hBd, hBl, hρ, hR⟩
  have hηb0 : 0 ≤ ηb := hη0.trans hηb
  have hMs : 0 ≤ Msum P ηb T U V := Msum_nonneg hP hηb0 hU hV T
  refine ⟨Csum P T U V, Csum_nonneg hP T U V, fun act dact dl ε ω hb hε hω hω1 hθ n L hn hL u v W R hu hv hR0 hW hS hrr0 t ht => ?_⟩
  have hθ2 : η0 + ω ≤ ρ / (1 + Msum P ηb T U V) := hθ
  have hτ : (η0 + ω) * Msum P ηb T U V ≤ ρ := by
    have := (le_div_iff₀ (by linarith : 0 < 1 + Msum P ηb T U V)).1 hθ2
    nlinarith
  have hI0 : Inv L R U V 0 (u, W, v) := ⟨hu, hv, fun l hl => by simpa using hW l hl⟩
  have hrr := rr_run P hP hb hε hn hL hω hω1 hR0 hS hU hV (u, W, v) hI0 hηb T hτ hrr0
  refine sgd_core P hP hb hε hω hω1 T U V n L hn hL u v W R hu hv hR0 hW hS (fun s hs => ?_) t ht
  have hpart : (η0 + ω) * ∑ s' ∈ range s, Mbar P ηb U V s' ≤ ρ :=
    (mul_le_mul_of_nonneg_left (sum_le_sum_of_subset_of_nonneg (range_mono hs)
      fun i _ _ => Mbar_nonneg hP hηb0 hU hV i) (add_nonneg hη0 hω)).trans hτ
  exact fun l hl => by linarith [hrr s hs l hl.le]

end Main

end TensorEngine.DepthRay
