/- A compiled program (`Core/Netsor.lean`) as a NETSOR⊤+ program (`Programs/Resampling/Spec.lean`), and the master
   theorem for it: every row's mean square converges to its limit's.

   Stages: the initial vectors first (each a fresh matrix applied to the constant input 1: i.i.d. N(0, 1) entries),
   then the forward instructions, then one stage per readout coordinate holding its moment y_r = (1/n) Σ_i u_ri x̃_i
   (its G-var reads input 0), then the backward instructions, which read the moments through the seed
   Σ_r ℓ'_r(κ y) u_r. Base constants `κ`, the readout width and a continuous loss gradient ℓ' are free (`Model`). -/
import TensorEngine.Proofs.Core.NetsorReg
import TensorEngine.Proofs.Programs.Resampling.Master

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Rate TensorEngine.Programs.GenX.ParamControlled

/-- What the compiled program leaves free: base constants, the readout's width and the loss gradient at the readout. -/
structure Model where
  κ : ℕ → ℝ
  dOut : ℕ
  loss : (Fin dOut → ℝ) → Fin dOut → ℝ

variable (p : Prog) (μ : Model)

/-- Initial vectors: the program's, then the readout's rows. -/
def Prog.vectors : ℕ := p.vecs.length + μ.dOut

/-- The horizon: vectors, instructions and the readout's moment stages. -/
def Prog.horizon : ℕ := p.vectors μ + p.instrs.length + μ.dOut

/-- Matrices: the program's square ones, one per initial vector, and the moment stages' one. -/
def Prog.matrices : ℕ := p.mats.length + p.vectors μ + 1

/-- The stage of the program's G-var `j`. -/
def Prog.gStage (j : ℕ) : ℕ := if j < p.forward then p.vectors μ + j else p.vectors μ + μ.dOut + j

/-- The stage whose moment is readout coordinate `r`. -/
def Prog.yStage (r : ℕ) : ℕ := p.vectors μ + p.forward + r

/-- Coordinate `i` of `u`, `0` outside. -/
def coord {k : ℕ} (u : Fin k → ℝ) (i : ℕ) : ℝ := if h : i < k then u ⟨i, h⟩ else 0

/-- The seed Σ_r ℓ'_r(κ y) u_r at moments `m` and row `u`. -/
def Prog.seedAt {k a : ℕ} (m : Fin a → ℝ) (u : Fin k → ℝ) : ℝ :=
  ∑ r : Fin μ.dOut, μ.loss (fun r' => μ.κ p.scale * coord m (p.yStage μ r')) r * coord u (p.vecs.length + r)

/-- `e` read at moments `m` and row `u`. -/
def Prog.rowMap (e : Expr) {k a : ℕ} (m : Fin a → ℝ) (u : Fin k → ℝ) : ℝ :=
  e.eval (fun j => coord u (p.gStage μ j)) (coord u) μ.κ (p.seedAt μ m u)

/-- The instruction at stage `a`, if any. -/
def Prog.instrAt (a : ℕ) : Option Instr :=
  if a < p.vectors μ then none
  else if a < p.vectors μ + p.forward then p.instrs[a - p.vectors μ]?
  else if a < p.vectors μ + p.forward + μ.dOut then none
  else p.instrs[a - p.vectors μ - μ.dOut]?

/-- The program as a NETSOR⊤+ layout. -/
def Prog.denote : Spec (p.matrices μ) where
  mat a := match p.instrAt μ a with
    | some i => ⟨i.mat % p.matrices μ, Nat.mod_lt _ (by simp [Prog.matrices])⟩
    | none => ⟨if a < p.vectors μ then p.mats.length + a else p.mats.length + p.vectors μ, by
        unfold Prog.matrices
        split_ifs <;> omega⟩
  tr a := (p.instrAt μ a).any (·.tr)
  σ a := match p.instrAt μ a with
    | some i => μ.κ i.scale
    | none => 1
  φ a m u := match p.instrAt μ a with
    | some i => p.rowMap μ i.input m u
    | none => if a < p.vectors μ then 1 else 0
  ψ b m u :=
    if p.vectors μ + p.forward ≤ b ∧ b < p.vectors μ + p.forward + μ.dOut then
      coord u (p.vecs.length + (b - p.vectors μ - p.forward)) * p.rowMap μ p.readout m u
    else 0
  K := p.horizon μ

/-- No map the program reads hits a relu VJP's kink under the limit law: each stage's input and moment, and each
    row at the horizon. -/
def Prog.NoKink : Prop :=
  let S := p.denote μ
  let free := fun (e : Expr) {k a : ℕ} (m : Fin a → ℝ) (u : Fin k → ℝ) =>
    ¬ e.Kinked (fun j => coord u (p.gStage μ j)) (coord u) μ.κ (p.seedAt μ m u)
  (∀ a < S.K, ∀ i, p.instrAt μ a = some i → ∀ᵐ ξ ∂(stdPi a), free i.input (fun b : Fin a => S.mstar b) (S.row a ξ)) ∧
  (∀ b ≤ S.K, ∀ᵐ ξ ∂(stdPi b), free p.readout (fun c : Fin b => S.mstar c) (S.row b ξ)) ∧
  ∀ r ∈ p.rows, ∀ᵐ ξ ∂(stdPi S.K), free r.expr (fun c : Fin (S.K + 1) => S.mstar c) (S.row S.K ξ)

theorem continuous_coord {k : ℕ} (i : ℕ) : Continuous fun u : Fin k → ℝ => coord u i := by
  unfold coord
  split_ifs
  · exact continuous_apply _
  · exact continuous_const

theorem abs_coord_le {k : ℕ} (u : Fin k → ℝ) (i : ℕ) : |coord u i| ≤ ‖u‖ := by
  unfold coord
  split_ifs with h
  · simpa [Real.norm_eq_abs] using norm_le_pi_norm u ⟨i, h⟩
  · simp

theorem leaf_coord {a k : ℕ} (i : ℕ) (p₀ : Fin a → ℝ) :
    Leaf (fun (_ : Fin a → ℝ) (u : Fin k → ℝ) => coord u i) p₀ where
  measurable := ((continuous_coord i).comp continuous_snd).measurable
  continuous := (continuous_coord i).comp continuous_snd
  growth := ⟨1, one_pos, 1, 1, zero_le_one, fun _ u _ => by
    simpa using (abs_coord_le u i).trans (by linarith [norm_nonneg u])⟩

theorem localRegAt_const {a k : ℕ} (c : ℝ) (p₀ : Fin a → ℝ) (z : (Fin k → ℝ) → Fin k → ℝ) :
    LocalRegAt (fun (_ : Fin a → ℝ) (_ : Fin k → ℝ) => c) p₀ z :=
  ⟨measurable_const, ae_of_all _ fun _ => continuousAt_const, Growth.const c p₀⟩

theorem Expr.measurable_eval {X : Type*} [MeasurableSpace X] {g v : ℕ → X → ℝ} {s : X → ℝ} (c : ℕ → ℝ)
    (hg : ∀ j, Measurable (g j)) (hv : ∀ i, Measurable (v i)) (hs : Measurable s) (e : Expr) :
    Measurable fun x => e.eval (fun j => g j x) (fun i => v i x) c (s x) := by
  induction e with
  | g j => exact hg j
  | v i => exact hv i
  | c p => exact measurable_const
  | seed => exact hs
  | act k e ih => exact k.fn_continuous.measurable.comp ih
  | vjp k dy x ihd ihx => exact k.vjp_measurable.comp (ihd.prodMk ihx)
  | add a b iha ihb => exact iha.add ihb
  | mul a b iha ihb => exact iha.mul ihb

theorem measurable_stacked {a : ℕ} {f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ} (h : Measurable (Function.uncurry f)) :
    Measurable (GenX.NonSmooth.stacked f) := by
  have hs : Measurable fun v : Fin (a + a) → ℝ => ((fun b : Fin a => v (Fin.castAdd a b)), fun c : Fin a => v (Fin.natAdd a c)) :=
    (Measurable.of_eval fun _ => measurable_pi_apply _).prodMk (Measurable.of_eval fun _ => measurable_pi_apply _)
  exact h.comp hs

variable {p μ}

theorem Prog.continuous_seedAt (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) {a k : ℕ} :
    Continuous fun q : (Fin a → ℝ) × (Fin k → ℝ) => p.seedAt μ q.1 q.2 :=
  continuous_finsetSum _ fun r _ =>
    ((continuous_apply r).comp (hℓ.comp (continuous_pi fun _ =>
      continuous_const.mul ((continuous_coord _).comp continuous_fst)))).mul ((continuous_coord _).comp continuous_snd)

theorem Prog.leaf_seedAt (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) {a k : ℕ} (p₀ : Fin a → ℝ) :
    Leaf (fun (m : Fin a → ℝ) (u : Fin k → ℝ) => p.seedAt μ m u) p₀ := by
  have hc := Prog.continuous_seedAt (p := p) hℓ (a := a) (k := k)
  have hF : Continuous fun m : Fin a → ℝ =>
      ∑ r : Fin μ.dOut, |μ.loss (fun r' => μ.κ p.scale * coord m (p.yStage μ r')) r| :=
    continuous_finsetSum _ fun r _ => ((continuous_apply r).comp (hℓ.comp (continuous_pi fun _ =>
      continuous_const.mul (continuous_coord _)))).abs
  obtain ⟨C, hC⟩ := (isCompact_closedBall p₀ 1).exists_bound_of_continuousOn hF.continuousOn
  refine ⟨hc.measurable, hc, 1, one_pos, C, 1, (norm_nonneg _).trans (hC p₀ (Metric.mem_closedBall_self zero_le_one)),
    fun m u hm => ?_⟩
  have hB := (le_abs_self _).trans (hC m (by simpa [dist_eq_norm] using hm))
  calc |p.seedAt μ m u| ≤ ∑ r : Fin μ.dOut, |μ.loss (fun r' => μ.κ p.scale * coord m (p.yStage μ r')) r *
        coord u (p.vecs.length + r)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ r : Fin μ.dOut, |μ.loss (fun r' => μ.κ p.scale * coord m (p.yStage μ r')) r| * ‖u‖ :=
        Finset.sum_le_sum fun r _ => by
          rw [abs_mul]
          exact mul_le_mul_of_nonneg_left (abs_coord_le _ _) (abs_nonneg _)
    _ ≤ C * (1 + ‖u‖) ^ 1 := by
        rw [← Finset.sum_mul, pow_one]
        have hn := norm_nonneg u
        have hC0 : 0 ≤ C := (norm_nonneg _).trans (hC p₀ (Metric.mem_closedBall_self zero_le_one))
        nlinarith [mul_nonneg hC0 hn, Real.norm_eq_abs (∑ r : Fin μ.dOut, |μ.loss (fun r' => μ.κ p.scale * coord m (p.yStage μ r')) r|)]

theorem Prog.localRegAt_rowMap (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) (e : Expr) {a k : ℕ}
    (p₀ : Fin a → ℝ) (z : (Fin k → ℝ) → Fin k → ℝ)
    (hz : ∀ᵐ ξ ∂(stdPi k), ¬ e.Kinked (fun j => coord (z ξ) (p.gStage μ j)) (coord (z ξ)) μ.κ (p.seedAt μ p₀ (z ξ))) :
    LocalRegAt (fun m u => p.rowMap μ e m u) p₀ z :=
  Expr.localRegAt e μ.κ (g := fun j _ u => coord u (p.gStage μ j)) (v := fun i _ u => coord u i)
    (s := fun m u => p.seedAt μ m u) (fun _ => leaf_coord _ p₀) (fun _ => leaf_coord _ p₀)
    (Prog.leaf_seedAt hℓ p₀) hz

theorem Prog.measurable_rowMap (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) (e : Expr) {a k : ℕ} :
    Measurable (Function.uncurry fun (m : Fin a → ℝ) (u : Fin k → ℝ) => p.rowMap μ e m u) := by
  exact Expr.measurable_eval μ.κ (g := fun j (x : (Fin a → ℝ) × (Fin k → ℝ)) => coord x.2 (p.gStage μ j))
    (v := fun i x => coord x.2 i) (s := fun x => p.seedAt μ x.1 x.2)
    (fun _ => (continuous_coord _).measurable.comp measurable_snd)
    (fun _ => (continuous_coord _).measurable.comp measurable_snd) (Prog.continuous_seedAt hℓ).measurable e

variable (p μ)

/-- The denoted program is in the master theorem's class. -/
theorem Prog.classALoc (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) (hk : p.NoKink μ) :
    ClassALoc (p.denote μ) := by
  unfold Prog.NoKink at hk
  obtain ⟨hk1, hk2, -⟩ := hk
  have hφ : ∀ a, Measurable (Function.uncurry ((p.denote μ).φ a)) := by
    intro a
    rcases h : p.instrAt μ a with _ | i
    · simp only [Prog.denote, h]
      split_ifs <;> exact measurable_const
    · simp only [Prog.denote, h]
      exact Prog.measurable_rowMap hℓ i.input
  have hψ : ∀ b, Measurable (Function.uncurry ((p.denote μ).ψ b)) := by
    intro b
    simp only [Prog.denote]
    split_ifs
    · exact ((continuous_coord _).measurable.comp measurable_snd).mul (Prog.measurable_rowMap hℓ p.readout)
    · exact measurable_const
  refine ⟨fun a _ => measurable_stacked (hφ a), fun b _ => measurable_stacked (hψ b), fun a ha => ?_, fun b hb => ?_⟩
  · rcases h : p.instrAt μ a with _ | i
    · simp only [Prog.denote, h]
      split_ifs <;> exact localRegAt_const _ _ _
    · simp only [Prog.denote, h]
      exact Prog.localRegAt_rowMap hℓ i.input _ _ (hk1 a ha i h)
  · simp only [Prog.denote]
    split_ifs
    · refine Prog.localRegAt_rowMap hℓ (Expr.mul (.v (p.vecs.length + (b - p.vectors μ - p.forward))) p.readout) _ _ ?_
      filter_upwards [hk2 b hb] with ξ hξ h'
      exact h'.elim False.elim hξ
    · exact localRegAt_const _ _ _

/-- **The master theorem for a compiled program**: under the pivot premise, `NoKink` and continuity of ℓ' (`μ.loss`),
    every row's mean square at the horizon converges, at rate ideal `I`, to its limit's. -/
theorem Prog.rows_converge {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s)
    (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) (hk : p.NoKink μ)
    (hP : (p.denote μ).pivots I (p.denote μ).K) {r : Row} (hr : r ∈ p.rows) :
    CvI I (matsLaw (p.matrices μ))
      (fun n W => (∑ i, p.rowMap μ r.expr (fun b : Fin ((p.denote μ).K + 1) => (p.denote μ).moment (p.denote μ).K b n W)
        ((p.denote μ).rows (p.denote μ).K n W i) ^ 2) / n)
      (∫ ξ, p.rowMap μ r.expr (fun b : Fin ((p.denote μ).K + 1) => (p.denote μ).mstar b)
        ((p.denote μ).row (p.denote μ).K ξ) ^ 2 ∂(stdPi (p.denote μ).K)) := by
  obtain ⟨_, h⟩ := master hI (p.denote μ) (p.classALoc μ hℓ hk) le_rfl hP
  unfold Prog.NoKink at hk
  have hreg : LocalRegAt (fun (m : Fin ((p.denote μ).K + 1) → ℝ) (u : Fin (p.denote μ).K → ℝ) =>
      p.rowMap μ r.expr m u ^ 2) (fun b => (p.denote μ).mstar b) ((p.denote μ).row (p.denote μ).K) := by
    simp only [sq]
    refine Prog.localRegAt_rowMap hℓ (Expr.mul r.expr r.expr) _ _ ?_
    filter_upwards [hk.2.2 r hr] with ξ hξ h'
    exact h'.elim hξ hξ
  have key := h _ hreg
  beta_reduce at key
  exact key

end TensorEngine.Core.Netsor
