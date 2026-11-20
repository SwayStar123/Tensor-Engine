/- Non-vacuity of the node theorem `nodeHyp_linear_split` at a share BELOW 0: a concrete linear layer on a growing ray whose
   input change is independent of the init matrix (a stop-gradient input: nothing is built through W0^T), with the share
   n^-1/2 of the engine's `Propagation` for it.

   The layer maps width n = ⌈N⌉ + 1 to a fixed fan-out 1 (a contraction: fan_in > fan_out, where the coherent and CLT gains
   differ), its init is a row of independent standard Gaussians times the multiplier N^-1/2, its input x and its input change
   dx are further independent Gaussian vectors (dx nonzero: E ms(dx) = 1 before truncation), the layer's own update and
   grown part are zero. The change is truncated to the operator-norm event E of W0 as in the trained theorems:
   DX = 1_E dx, B = 0 (no built part), Ee = dx independent of W0. Every hypothesis of `nodeHyp_linear_split` is discharged,
   with the share the model reads for the use (`shareOf` = n^-1/2, by `Assumptions.propagation`): the share's role in the
   node theorem is exercised on a concrete layer, and the model's gain for it is `propagationGain` = n^1/2 (= fan_in/2: the
   CLT gain only, the coherent term fan_in - fan_out/2 + share = n^0 being the smaller).
   Not covered: a nonzero built part (B != 0, the share 0 case is `nodeHyp_linear_trained`'s) and a nontrivial training
   history for the layer's own update (the layer's G and ΔW are zero, as in the Mlp2 witnesses). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleCheck.ConcreteRule
import TensorEngine.Proofs.TrainedRules.Mlp2
import TensorEngine.Proofs.TrainedRules.SplitModelClaims
import TensorEngine.Proofs.TrainedRules.WitnessSpace

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained.SplitNode

open Exp Claims TensorEngine.Rules TensorEngine.Rules.Trained.Witness

def wd (q : Rat) : Exp := [("width", q)]
def A : Finset String := {"width"}
def r : String → ℝ := fun _ => 1

theorem val_wd (q : ℚ) : val A r (wd q) = q := by simp [val, A, r, wd, Exp.get]

noncomputable def nn : ℝ → ℕ := fun N => ⌈N⌉₊ + 1
abbrev mm : ℝ → ℕ := fun _ => 1

theorem theta_nn : ThetaSize A r nn (wd 1) := by
  refine ⟨1, 3, one_pos, by norm_num, fun N hN => ?_⟩
  rw [val_wd]
  simp only [Rat.cast_one, Real.rpow_one, nn, Nat.cast_add, Nat.cast_one, one_mul]
  refine ⟨?_, ?_⟩
  · linarith [Nat.le_ceil N]
  · linarith [Nat.ceil_lt_add_one (by linarith : (0 : ℝ) ≤ N)]

theorem theta_mm : ThetaSize A r mm Exp.one :=
  ⟨1, 1, one_pos, one_pos, fun N hN => by simp [mm, val]⟩

/-! ### the probability space: the row of W0, the input x, the change dx -/

abbrev Idx (N : ℝ) : Type := Fin (nn N) ⊕ Fin (nn N) ⊕ Fin (nn N)

abbrev Om (N : ℝ) : Type := Idx N → ℝ

noncomputable instance (N : ℝ) : MeasureSpace (Om N) := ⟨gaussPi (Idx N)⟩

instance (N : ℝ) : IsProbabilityMeasure (volume : Measure (Om N)) :=
  inferInstanceAs (IsProbabilityMeasure (gaussPi (Idx N)))

def Zc (N : ℝ) (_ : Fin 1) (j : Fin (nn N)) (ω : Om N) : ℝ := ω (Sum.inl j)
def Xc (N : ℝ) (ω : Om N) (j : Fin (nn N)) : ℝ := ω (Sum.inr (Sum.inl j))
def Ec (N : ℝ) (ω : Om N) (j : Fin (nn N)) : ℝ := ω (Sum.inr (Sum.inr j))

theorem measurable_Zc (N : ℝ) (i j) : Measurable (Zc N i j) := measurable_pi_apply _

theorem memLp_Zc (N : ℝ) (i j) : MemLp (Zc N i j) 2 := memLp_coord (ι := Idx N) (Sum.inl j)
theorem memLp_Xc (N : ℝ) (j) : MemLp (fun ω => Xc N ω j) 2 := memLp_coord (ι := Idx N) (Sum.inr (Sum.inl j))
theorem memLp_Ec (N : ℝ) (j) : MemLp (fun ω => Ec N ω j) 2 := memLp_coord (ι := Idx N) (Sum.inr (Sum.inr j))

theorem indep_Zc (N : ℝ) : iIndepFun (fun q : Fin 1 × Fin (nn N) => Zc N q.1 q.2) :=
  iIndepFun.precomp (g := fun q : Fin 1 × Fin (nn N) => (Sum.inl q.2 : Idx N))
    (fun a b h => Prod.ext (Subsingleton.elim _ _) (Sum.inl.inj h)) (iIndep_coord (ι := Idx N))

theorem hasLaw_Zc (N : ℝ) (i j) : HasLaw (Zc N i j) (gaussianReal 0 1) := hasLaw_coord (ι := Idx N) (Sum.inl j)

/-- The row of W0 is independent of any vector read off coordinates other than its own. -/
theorem indep_row_of (N : ℝ) (i : Fin 1) (f : Fin (nn N) → Idx N) (hf : ∀ j x, f j ≠ Sum.inl x) :
    IndepFun (fun ω j => Zc N i j ω) (fun ω j => ω (f j)) := by
  classical
  refine indep_of_depends_on (ι := Idx N) ((Finset.univ : Finset (Fin (nn N))).image Sum.inl)
    ((Finset.univ : Finset (Fin (nn N))).image f) ?_ _ _
    (measurable_pi_iff.2 fun j => measurable_pi_apply _) (measurable_pi_iff.2 fun j => measurable_pi_apply _) ?_ ?_
  · rw [Finset.disjoint_left]
    intro x hx hx'
    simp only [Finset.mem_image] at hx hx'
    obtain ⟨j, _, rfl⟩ := hx
    obtain ⟨j', _, h⟩ := hx'
    exact hf j' j h
  · intro a a' h; funext j; exact h (Sum.inl j) (by simp)
  · intro a a' h; funext j; exact h (f j) (by simp)

theorem indep_row_X (N : ℝ) (i : Fin 1) : IndepFun (fun ω j => Zc N i j ω) (fun ω j => Xc N ω j) :=
  indep_row_of N i (fun j => Sum.inr (Sum.inl j)) (fun _ _ h => by cases h)

theorem indep_row_E (N : ℝ) (i : Fin 1) : IndepFun (fun ω j => Zc N i j ω) (fun ω j => Ec N ω j) :=
  indep_row_of N i (fun j => Sum.inr (Sum.inr j)) (fun _ _ h => by cases h)

/-! ### the layer, the event, the change -/

noncomputable def kf : ℝ → ℝ := fun N => N ^ (-(1 / 2 : ℝ))

noncomputable def lay : LinLayer Om mm nn :=
  { kf := kf, sd := fun _ => 1, W0 := fun N i j ω => Zc N i j ω, G := fun _ _ _ _ => 0, ΔW := fun _ _ _ _ => 0 }

/-- The operator-norm event of W0's row. -/
def Ev (N : ℝ) : Set (Om N) := OpEv (Zc N)

theorem measurableSet_Ev (N : ℝ) : MeasurableSet (Ev N) := measurableSet_opEv (Zc N) (measurable_Zc N)

theorem hop_lay (N : ℝ) : ∀ ω ∈ Ev N, OpBound (mm N) (nn N) (64 * lay.sd N ^ 2) (fun i j => lay.W0 N i j ω) := by
  intro ω hω v
  have := hω v
  simpa [add_comm, lay, Fin.sum_univ_one] using this

def Bz : Fin 4 → ∀ N, Om N → Fin (nn N) → ℝ := fun _ _ _ _ => 0
def Ee : Fin 4 → ∀ N, Om N → Fin (nn N) → ℝ := fun _ N ω j => Ec N ω j

/-- The input change: the truncation to E of B + Ee = 0 + dx. -/
noncomputable def DX : Fin 4 → ∀ N, Om N → Fin (nn N) → ℝ :=
  fun c N ω j => (Ev N).indicator (fun ω => Bz c N ω j + Ee c N ω j) ω

theorem ms_DX (c : Fin 4) (N : ℝ) (ω : Om N) :
    Ops.meanSquare (nn N) (DX c N ω) = (Ev N).indicator (fun ω => Ops.meanSquare (nn N) (Ec N ω)) ω := by
  by_cases h : ω ∈ Ev N
  · have : DX c N ω = Ec N ω := by funext j; simp [DX, Bz, Ee, Set.indicator_of_mem h]
    rw [this, Set.indicator_of_mem h]
  · have : DX c N ω = fun _ => 0 := by funext j; simp [DX, Set.indicator_of_notMem h]
    rw [this, ms_zero, Set.indicator_of_notMem h]

theorem integrable_ms_Ec (N : ℝ) : Integrable (fun ω : Om N => Ops.meanSquare (nn N) (Ec N ω)) := by
  simp only [Ops.meanSquare_eq]
  exact (integrable_finset_sum _ fun j _ => (memLp_Ec N j).integrable_sq).div_const _

theorem integral_ms_Ec (N : ℝ) : ∫ ω : Om N, Ops.meanSquare (nn N) (Ec N ω) = 1 := by
  simp only [Ops.meanSquare_eq]
  rw [integral_div, integral_finset_sum _ fun j _ => (memLp_Ec N j).integrable_sq]
  have h : ∀ j : Fin (nn N), ∫ ω : Om N, (Ec N ω j) ^ 2 = 1 := fun j => integral_coord_sq (ι := Idx N) _
  simp only [h, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  have : (0 : ℝ) < nn N := by simp [nn]; positivity
  field_simp

/-- E and the energy of the change are independent, so the truncation costs the probability of E. -/
theorem EQ_DX (c : Fin 4) (N : ℝ) : EQ Om nn (DX c) N = (volume (Ev N)).toReal := by
  classical
  have h1 : EQ Om nn (DX c) N = ∫ ω, (Ev N).indicator (fun _ => (1 : ℝ)) ω * Ops.meanSquare (nn N) (Ec N ω) := by
    unfold EQ
    refine integral_congr_ae (ae_of_all _ fun ω => ?_)
    show Ops.meanSquare (nn N) (DX c N ω) = _
    rw [ms_DX]
    by_cases h : ω ∈ Ev N <;> simp [h]
  have hind : IndepFun (fun ω : Om N => (Ev N).indicator (fun _ => (1 : ℝ)) ω)
      (fun ω : Om N => Ops.meanSquare (nn N) (Ec N ω)) (volume : Measure (Om N)) := by
    refine indep_of_depends_on (ι := Idx N) ((Finset.univ : Finset (Fin (nn N))).image Sum.inl)
      ((Finset.univ : Finset (Fin (nn N))).image (fun j => Sum.inr (Sum.inr j))) ?_ _ _
      (measurable_const.indicator (measurableSet_Ev N)) ?_ ?_ ?_
    · rw [Finset.disjoint_left]
      intro x hx hx'
      simp only [Finset.mem_image] at hx hx'
      obtain ⟨j, _, rfl⟩ := hx
      obtain ⟨j', _, h⟩ := hx'
      cases h
    · simp only [Ops.meanSquare_eq, Ec]
      fun_prop
    · intro a a' h
      have h' : ∀ j, a (Sum.inl j) = a' (Sum.inl j) := fun j => h _ (by simp)
      have hiff : a ∈ Ev N ↔ a' ∈ Ev N := by
        constructor
        · intro hm u
          have := hm u
          simpa [Zc, h'] using this
        · intro hm u
          have := hm u
          simpa [Zc, h'] using this
      by_cases hm : a ∈ Ev N
      · rw [Set.indicator_of_mem hm, Set.indicator_of_mem (hiff.1 hm)]
      · rw [Set.indicator_of_notMem hm, Set.indicator_of_notMem (fun h2 => hm (hiff.2 h2))]
    · intro a a' h
      have h' : ∀ j, a (Sum.inr (Sum.inr j)) = a' (Sum.inr (Sum.inr j)) := fun j => h _ (by simp)
      show Ops.meanSquare (nn N) (Ec N a) = Ops.meanSquare (nn N) (Ec N a')
      congr 1
      funext j
      exact h' j
  have hX : Integrable (fun ω : Om N => (Ev N).indicator (fun _ => (1 : ℝ)) ω) :=
    (integrable_const (1 : ℝ)).indicator (measurableSet_Ev N)
  rw [h1]
  have := hind.integral_mul_eq_mul_integral hX.aestronglyMeasurable (integrable_ms_Ec N).aestronglyMeasurable
  simp only [Pi.mul_def] at this
  rw [this, integral_ms_Ec, mul_one, integral_indicator (measurableSet_Ev N)]
  simp [Measure.real]

/-- E has probability at least 1/2 (the Gaussian tail of the operator norm). -/
theorem prob_Ev (N : ℝ) : (1 : ℝ) / 2 ≤ (volume (Ev N)).toReal := by
  have hcompl : volume (Ev N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (nn N + 1)) :=
    TensorEngine.Comp3.gaussian_rect_opNorm (Zc N) (indep_Zc N) (hasLaw_Zc N)
  have hc0 : 0 ≤ 9 * Real.exp (-8) := by positivity
  have hc1 : 9 * Real.exp (-8) < 1 := TensorEngine.Comp3.nine_exp_lt_one
  have h8 : 9 * Real.exp (-8) ≤ 1 / 2 := by
    have : (25 : ℝ) ≤ Real.exp 8 := by
      have h4 := Real.add_one_le_exp (4 : ℝ)
      have : Real.exp 8 = Real.exp 4 * Real.exp 4 := by rw [← Real.exp_add]; norm_num
      rw [this]; nlinarith
    have hpos : 0 < Real.exp 8 := Real.exp_pos 8
    rw [Real.exp_neg, ← div_eq_mul_inv, div_le_iff₀ hpos]
    linarith
  have hpow : (9 * Real.exp (-8)) ^ (nn N + 1) ≤ 9 * Real.exp (-8) := pow_le_of_le_one hc0 hc1.le (by omega)
  have hle : (volume (Ev N)ᶜ).toReal ≤ 1 / 2 := by
    have := ENNReal.toReal_mono ENNReal.ofReal_ne_top hcompl
    rw [ENNReal.toReal_ofReal (by positivity)] at this
    linarith
  have hsum : (volume (Ev N)).toReal + (volume (Ev N)ᶜ).toReal = 1 := by
    have := probReal_add_probReal_compl (μ := (volume : Measure (Om N))) (measurableSet_Ev N)
    simpa [Measure.real] using this
  linarith

/-! ### the node hypotheses -/

theorem integrable_ms_lin_Ec (N : ℝ) :
    Integrable (fun ω : Om N => Ops.meanSquare (mm N) (Ops.linear (kf N) (fun i j => Zc N i j ω) (Ec N ω))) := by
  have hY2 : ∀ i : Fin (mm N), MemLp (fun ω : Om N => Ops.linear (kf N) (fun i j => Zc N i j ω) (Ec N ω) i) 2 := by
    intro i
    have hprod : ∀ j, MemLp (fun ω : Om N => Zc N i j ω * Ec N ω j) 2 := fun j =>
      memLp_two_mul_of_indep (memLp_Zc N i j) (memLp_Ec N j) ((indep_row_E N i).comp
        (φ := fun y : Fin (nn N) → ℝ => y j) (ψ := fun y : Fin (nn N) → ℝ => y j) (by fun_prop) (by fun_prop))
    have hs := (memLp_finset_sum Finset.univ fun j _ => hprod j).mul_const (kf N)
    have he : (fun ω : Om N => Ops.linear (kf N) (fun i j => Zc N i j ω) (Ec N ω) i)
        = fun ω => (∑ j, Zc N i j ω * Ec N ω j) * kf N := by
      funext ω; simp [Ops.linear_apply]
    rw [he]; exact hs
  simp only [Ops.meanSquare_eq]
  exact (integrable_finset_sum _ fun i _ => (hY2 i).integrable_sq).div_const _

theorem msInt_init_DX (c : Fin 4) :
    MsInt Om mm (linRV mm nn lay.kf lay.W0' (DX c)) := by
  intro N
  refine (integrable_ms_lin_Ec N).mono' ?_ (ae_of_all _ fun ω => ?_)
  · -- measurability of the truncated action's mean square
    have hm : Measurable fun ω : Om N => Ops.meanSquare (mm N)
        (Ops.linear (kf N) (fun i j => Zc N i j ω) (DX c N ω)) := by
      simp only [Ops.meanSquare_eq, Ops.linear_apply, DX, Bz, Ee, Ec, Zc]
      refine Measurable.div_const (Finset.measurable_sum _ fun i _ => ?_) _
      refine Measurable.pow_const (Measurable.mul_const (Finset.measurable_sum _ fun j _ => ?_) _) _
      exact (measurable_pi_apply _).mul (Measurable.indicator (by simpa using measurable_pi_apply _)
        (measurableSet_Ev N))
    exact hm.aestronglyMeasurable
  · rw [Real.norm_of_nonneg (Ops.meanSquare_nonneg _ _)]
    by_cases h : ω ∈ Ev N
    · have : DX c N ω = Ec N ω := by funext j; simp [DX, Bz, Ee, Set.indicator_of_mem h]
      simp only [linRV, this]
      exact le_of_eq rfl
    · have : DX c N ω = fun _ => 0 := by funext j; simp [DX, Set.indicator_of_notMem h]
      simp only [linRV, LinLayer.W0', lay, this, linear_zero_vector, ms_zero]
      exact Ops.meanSquare_nonneg _ _

theorem msInt_DX (c : Fin 4) : MsInt Om nn (DX c) := by
  intro N
  have : (fun ω : Om N => Ops.meanSquare (nn N) (DX c N ω))
      = (Ev N).indicator (fun ω => Ops.meanSquare (nn N) (Ec N ω)) := funext (ms_DX c N)
  rw [this]
  exact (integrable_ms_Ec N).indicator (measurableSet_Ev N)

theorem linRV_lay_zero (V : ∀ N, Om N → Fin (nn N) → ℝ) (N : ℝ) (ω : Om N) :
    linRV mm nn lay.kf lay.ΔW V N ω = fun _ => 0 := by
  funext i; simp [linRV, lay, Ops.linear_apply]

theorem linRV_lay_G_zero (V : ∀ N, Om N → Fin (nn N) → ℝ) (N : ℝ) (ω : Om N) :
    linRV mm nn lay.kf lay.G V N ω = fun _ => 0 := by
  funext i; simp [linRV, lay, Ops.linear_apply]

theorem msInt_lay_zero (V : ∀ N, Om N → Fin (nn N) → ℝ) :
    MsInt Om mm (linRV mm nn lay.kf lay.ΔW V) ∧ MsInt Om mm (linRV mm nn lay.kf lay.G V) := by
  have h : ∀ N, (fun ω : Om N => Ops.meanSquare (mm N) (linRV mm nn lay.kf lay.ΔW V N ω)) = fun _ => 0 :=
    fun N => funext fun ω => by rw [linRV_lay_zero, ms_zero]
  have h' : ∀ N, (fun ω : Om N => Ops.meanSquare (mm N) (linRV mm nn lay.kf lay.G V N ω)) = fun _ => 0 :=
    fun N => funext fun ω => by rw [linRV_lay_G_zero, ms_zero]
  exact ⟨fun N => by rw [h N]; exact integrable_zero _ _ _, fun N => by rw [h' N]; exact integrable_zero _ _ _⟩

theorem EQ_lay_zero (V : ∀ N, Om N → Fin (nn N) → ℝ) (N : ℝ) :
    EQ Om mm (linRV mm nn lay.kf lay.ΔW V) N = 0 ∧ EQ Om mm (linRV mm nn lay.kf lay.G V) N = 0 := by
  constructor
  · unfold EQ; simp [linRV_lay_zero, ms_zero]
  · unfold EQ; simp [linRV_lay_G_zero, ms_zero]

theorem actions_lay (μ gr : Exp) (gs : List Exp) : ActionsHyp lay A r Xc DX μ gr gs := by
  refine ⟨fun _ => 0, fun _ => 0, fun _ => 0, 1, ⟨0, fun N _ => by simp⟩, ⟨0, fun N _ => by simp⟩,
    ⟨0, fun N _ => by simp⟩, le_rfl, ⟨fun _ _ => le_rfl, fun _ _ => le_rfl, fun _ _ => le_rfl⟩,
    (msInt_lay_zero Xc).1, (msInt_lay_zero (DX 0)).1, fun c => (msInt_lay_zero (DX c)).2,
    fun c => msInt_init_DX c, fun N _ => ?_, fun N _ => ?_, fun c N _ => ?_⟩
  · rw [(EQ_lay_zero Xc N).1]; simp
  · rw [(EQ_lay_zero (DX 0) N).1]; simp
  · rw [(EQ_lay_zero (DX c) N).2]; simp

/-- The use: a linear op of fan-in width^1 and fan-out 1, whose input is a stop-gradient copy (nothing is built through its
    transpose): the share the engine's `Propagation` gives it is width^(-1/2). -/
def op : OpInfo :=
  { kind := "linear", fn := "-", paramName := some "W_side", paramFanIn := wd 1, paramFanOut := Exp.one,
    positions := some Exp.one, normKind := "-", inputSizes := [wd 1], outputSize := Exp.one, outputName := "W_side" }

def asm : Assumptions :=
  { updateAlignment := "sign", structures := [("W_side", "sign")],
    propagation := { sizes := [("W_side", some (wd (-1 / 2)))], derivedAt := [("W_side", Exp.one)] },
    initCoherent := some [] }

def ctx : Ctx := { assumptions := asm, factor := some (wd (-1 / 2)), exact := some Exp.one }

theorem share_lt_zero (c : Exp) : shareOf op ctx.assumptions c = some (wd (-1 / 2)) := by
  rw [show shareOf op ctx.assumptions c = shareOf op ctx.assumptions Exp.one by
    simp [shareOf, ctx, asm, show op.outputName = "W_side" from rfl]]
  decide +kernel

theorem share_nonpos : ∀ x, get (wd (-1 / 2)) x ≤ 0 := by
  intro x
  by_cases hx : x = "width"
  · subst hx; simp [wd, Exp.get]; norm_num
  · simp [wd, Exp.get, hx, Ne.symm hx]

theorem r_nonneg : ∀ a, 0 ≤ r a := fun a => by simp [r]

theorem hshare_lay (c : Fin 4) : ∃ qs : ℝ → ℝ, Upper A r qs (wd (-1 / 2)) ∧ Nonneg qs ∧ ∀ N : ℝ, 1 ≤ N →
    EQ Om nn (fun N ω j => (Ev N).indicator (fun ω => Bz c N ω j) ω) N ≤ qs N * EQ Om nn (DX c) N := by
  refine ⟨fun _ => 0, ⟨0, fun N _ => by simp⟩, fun _ _ => le_rfl, fun N _ => ?_⟩
  have : (fun (N : ℝ) (ω : Om N) (j : Fin (nn N)) => (Ev N).indicator (fun ω => Bz c N ω j) ω)
      = fun _ _ _ => 0 := by
    funext N ω j; simp [Bz]
  rw [this]
  unfold EQ
  simp [ms_zero]

theorem hrest_lay (c : Fin 4) : ∃ Ke : ℝ, 0 ≤ Ke ∧ ∀ N : ℝ, 1 ≤ N → EQ Om nn (Ee c) N ≤ Ke * EQ Om nn (DX c) N := by
  refine ⟨2, by norm_num, fun N _ => ?_⟩
  have h1 : EQ Om nn (Ee c) N = 1 := integral_ms_Ec N
  rw [h1, EQ_DX]
  linarith [prob_Ev N]

theorem tclaims_lay : TClaims lay A r Ev Xc DX Exp.one (wd (-1)) (wd (-1)) (wd (-1 / 2)) (fans op).1 (fans op).2
    [wd 1] := by
  have hfans : fans op = (wd 1, Exp.one) := rfl
  rw [hfans]
  refine ⟨fun N => one_pos, fun N => by simp [nn], theta_nn, theta_mm, fun N i j => memLp_Zc N i j,
    fun N j => memLp_Xc N j, fun N i j j' hne => ?_, fun N i j => ?_, fun N i => indep_row_X N i, ?_, ?_,
    fun c => msInt_DX c, actions_lay _ _ _⟩
  · exact integral_coord_mul (ι := Idx N) (by simpa using hne)
  · show ∫ ω : Om N, (ω (Sum.inl j)) ^ 2 = (1 : ℝ) ^ 2
    rw [one_pow]
    exact integral_coord_sq (ι := Idx N) (Sum.inl j)
  · exact ⟨1, fun N _ => by simp [lay, val]⟩
  · refine ⟨1, fun N hN => ?_⟩
    have h0 : (0 : ℝ) < N := by linarith
    simp only [lay, kf, val_wd]
    rw [← Real.rpow_natCast, ← Real.rpow_mul h0.le]
    norm_num

/-- **`nodeHyp_linear_split` has instances at a share below 0**: for the concrete layer above (fan-in ⌈N⌉ + 1, fan-out 1,
    Gaussian init, a nonzero input change independent of it, truncated to the operator-norm event), the node's
    hypotheses at the model's share width^(-1/2) hold and the theorem's conclusion is the layer's `NodeHyp`. -/
theorem node_split_has_instances :
    NodeHyp A r ⟨op, [0], some ⟨some Exp.one, some (wd (-1)), some (wd (-1))⟩, ctx, none⟩ [CQ Om nn Xc DX]
      (CQ Om mm (lay.out Xc) (lay.chg Xc DX)) :=
  nodeHyp_linear_split (A := A) (r := r) (op := op) (i := 0) (σ := Exp.one) (μ := wd (-1)) (gr := wd (-1))
    (k := wd (-1 / 2)) (pg := wd (1 / 2)) (s := wd (-1 / 2)) (ctx := ctx) (st := "sign") (rk := none)
    (gs := [wd 1]) (E := Ev) rfl rfl rfl rfl rfl
    (by
      rewrite [linearUpdateGains_of_ne_flat (by decide : "sign" ≠ "flat")]
      exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel))
    (fun d => by
      rw [share_lt_zero d]
      exact eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))
    share_lt_zero share_nonpos r_nonneg lay Xc DX
    Bz Ee hop_lay measurableSet_Ev (fun c N ω j => rfl) (fun c N j => (MemLp.zero : MemLp (fun _ : Om N => (0 : ℝ)) 2 (volume : Measure (Om N)))) (fun c N j => memLp_Ec N j)
    (fun c N i => indep_row_E N i) hshare_lay hrest_lay tclaims_lay rfl

end TensorEngine.Rules.Trained.SplitNode
