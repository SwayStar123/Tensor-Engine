import TensorEngine.Proofs.TP4bLimits.NT.Kets
import TensorEngine.Proofs.Limits.PLn
import TensorEngine.Proofs.Programs.OuterAS.Master
import TensorEngine.OpsReal
import Mathlib.MeasureTheory.Function.ConvergenceInDistribution
import Mathlib.MeasureTheory.Integral.Prod

open MeasureTheory ProbabilityTheory Filter Topology
open scoped BigOperators

noncomputable section
namespace TensorEngine.TP4bLimits

open Programs.OuterAS

variable {H d B : ℕ}

/-- A finite scalar observable and its ket are two readings of one primitive program. -/
structure Readout (H d : ℕ) where
  program : PrimitiveProgram H (d+1) 0
  K : ℕ
  test : Rows (K+K) → ℝ
  regular : Blocks.PLx test

def Readout.eval (A : Readout H d) {n : ℕ} (z : Draw H d n) : ℝ := A.program.avg A.test 0 z

def Readout.ket (A : Readout H d) : ℝ := A.program.encoded.ketAvg A.test 0

/-- Given-space readout of the MLP program [thm:MasterTheorem], P73 E1. -/
theorem Readout.ae (A : Readout H d) {S : Type*} [MeasurableSpace S] {μ : Measure S}
    (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => A.eval (Z n ω)) atTop (𝓝 A.ket) := by
  obtain ⟨C,p,h⟩ := A.regular
  have ha := nexort_ae A.program A.K hZ (θ := fun _ _ => 0) (c₀ := 0)
    (ae_of_all μ fun _ => tendsto_const_nhds)
  exact ha.mono fun _ hw => hw A.test C p h

namespace NT

def countExponent (l : Layer H) : ℝ :=
  if l.val = 0 ∨ l = Fin.last (H+1) then 1/2 else 1

/-- Physical Jacobian in the gradient units seen by Q [eqn:faithful_init]. -/
def baseTangent {n T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (z : Draw H d n) (e : Edge H d n) (i : Site T B) : ℝ :=
  let p := AbcdParam.ntp (H+1)
  let W := fun b => ρ ^ i.1.val * initial p z b
  (n : ℝ) ^ (p.d e.layer - p.a e.layer) * jacobian φ ξ W i.2 e

/-- The two-index empirical contraction retains every diagonal collision [eqn:KQ, eqn:outernonlin]. -/
def contraction {n T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B) (ρ : ℝ)
    (s : ℕ) (χ : Fin (s+1) → Rows B) (i : Site T B) (l : Layer H) (z : Draw H d n) : ℝ :=
  layerSum (fun e => baseTangent φ ξ ρ z e i *
    response R.Q l s χ (baseTangent (T := T) φ ξ ρ z e)) l / (n : ℝ) ^ (2 * countExponent l)

def SitePL {T B : ℕ} (F : SiteValues T B → ℝ) : Prop :=
  ∃ C p, Limits.PLn F C p

/-- A PL test of the normalized initial Jacobian is one finite outer readout [eqn:outernonlin]. -/
theorem jacobian_readout {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (l : Layer H) (F : SiteValues T B → ℝ) (hF : SitePL F) :
    ∃ A : Readout H d, ∀ n, 0 < n → ∀ z : Draw H d n, A.eval z =
      layerSum (fun e => F (baseTangent φ ξ ρ z e)) l / (n : ℝ) ^ (2 * countExponent l) := by
  sorry

/-- Identify the ket of the same readout by the forward and backward Gaussian recursions [TP4b:755–797]. -/
theorem jacobian_ket {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (l : Layer H) (F : SiteValues T B → ℝ) (hF : SitePL F)
    (A : Readout H d) (hA : ∀ n, 0 < n → ∀ z : Draw H d n, A.eval z =
      layerSum (fun e => F (baseTangent φ ξ ρ z e)) l / (n : ℝ) ^ (2 * countExponent l)) :
    A.ket = ∫ v, F v ∂tangent H T φ ξ ρ l := by
  sorry

/-- The readout and squared norm use PL tests of the same Jacobian history [eqn:KQ, TP4b:2513–2520]. -/
theorem response_tests {T : ℕ} (R : Routine H B) (l : Layer H) (s : ℕ)
    (hq : Blocks.PLx (R.Q l s)) (χ : Fin (s+1) → Rows B) :
    (∀ i : Site T B, SitePL (fun v => v i * response R.Q l s χ v)) ∧
      SitePL (fun v : SiteValues T B => response R.Q l s χ v ^ 2) := by
  sorry

/-- Compile the frozen forward/backward contraction on the supplied Gaussian draws [lemma:dh|delh]. -/
theorem contraction_readout {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (s : ℕ) (χ : Fin (s+1) → Rows B) (i : Site T B) (l : Layer H) :
    ∃ A : Readout H d,
      (∀ n, 0 < n → ∀ z : Draw H d n, A.eval z = contraction φ ξ R ρ s χ i l z) ∧
      A.ket = operator (tangent H T φ ξ ρ) R.Q s χ i l := by
  have hf := (response_tests R l s (hs.optimizer l s) χ).1 i
  obtain ⟨A,hA⟩ := jacobian_readout φ ξ R hs ρ l _ hf
  exact ⟨A,hA,jacobian_ket φ ξ R hs ρ l _ hf A hA⟩

/-- Read the frozen tangent contraction on the original network draws [thm:MasterTheorem, eqn:KQ]. -/
theorem contraction_ae {T : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) (s : ℕ) (χ : Fin (s+1) → Rows B) (i : Site T B) (l : Layer H)
    {S : Type*} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n)) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => contraction φ ξ R ρ s χ i l (Z n ω)) atTop
      (𝓝 (operator (tangent H T φ ξ ρ) R.Q s χ i l)) := by
  obtain ⟨A,hA,hket⟩ := contraction_readout φ ξ R hs ρ s χ i l
  rw [← hket]
  filter_upwards [A.ae Z hZ] with ω hw
  apply hw.congr'
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  exact hA n hn (Z n ω)

def output (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (t : ℕ) {n : ℕ} (z : Draw H d n) : Rows B :=
  logits φ ξ (trained (AbcdParam.ntp (H+1)) φ ξ R 0 (plain H d) t z)

abbrev Coupled (H d B T : ℕ) := ((n : ℕ) → Draw H d n) × EuclideanSpace ℝ (Site T B)

/-- Couple the last Gaussian weight by the square root of the empirical Gram, allowing singular Grams. -/
theorem baseline_coupling (H T : ℕ) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) :
    ∃ μ : Measure (Coupled H d B T),
      (∀ n, MeasurePreserving (fun z : Coupled H d B T => z.1 n) μ (primitiveLaw H (d+1) n)) ∧
      MeasurePreserving Prod.snd μ (multivariateGaussian 0 (baseCov H T φ ξ ρ)) ∧
      ∀ᵐ z ∂μ, Tendsto (fun n (i : Site T B) =>
        logits φ ξ (fun e => ρ ^ i.1.val * initial (AbcdParam.ntp (H+1)) (z.1 n) e) i.2)
        atTop (𝓝 z.2.ofLp) := by
  sorry

/-- Transport a pathwise limit through its two marginals [TP4b:843–856]. -/
theorem law_of_coupled_paths {I E : Type} [Fintype I] [DecidableEq I]
    [MetricSpace E] [SecondCountableTopology E] [MeasurableSpace E] [BorelSpace E]
    (K : Matrix I I ℝ) {S : Type} [MeasurableSpace S] (μ : Measure S)
    (Z : (n : ℕ) → S → Draw H d n) (g : S → EuclideanSpace ℝ I)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (hg : MeasurePreserving g μ (multivariateGaussian 0 K))
    (Y : (n : ℕ) → Draw H d n → E) (F : EuclideanSpace ℝ I → E)
    (hY : ∀ n, Measurable (Y n)) (hF : Measurable F)
    (ha : ∀ᵐ ω ∂μ, Tendsto (fun n => Y n (Z n ω)) atTop (𝓝 (F (g ω)))) :
    TendstoInDistribution Y atTop F (primitiveLaw H (d+1)) (multivariateGaussian 0 K) := by
  sorry

/-- Joint GP of the untrained, decayed copies, with their shared readout [TP4b:843–856,2369–2399]. -/
theorem baseline_gp (H T : ℕ) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (ρ : ℝ) :
    TendstoInDistribution (fun n (z : Draw H d n) (i : Site T B) =>
      logits φ ξ (fun e => ρ ^ i.1.val * initial (AbcdParam.ntp (H+1)) z e) i.2)
      atTop WithLp.ofLp (primitiveLaw H (d+1)) (multivariateGaussian 0 (baseCov H T φ ξ ρ)) := by
  sorry

/-- Taylor transport of the frozen contractions through the finite error history [eq:Zzt, lemma:dh|delh]. -/
theorem transport_of_contractions (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B) (hs : Smooth φ R)
    {S : Type*} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (f₀ : S → Rows B) (hf : ∀ᵐ ω ∂μ,
      Tendsto (fun n => output φ ξ R 0 (Z n ω)) atTop (𝓝 (f₀ ω))) (T : ℕ) :
    (∀ s < T, ∀ (χ : Fin (s+1) → Rows B) (a : Fin B) (l : Layer H), ∀ᵐ ω ∂μ,
      Tendsto (fun n => contraction φ ξ R 1 s χ ((0 : Fin 1),a) l (Z n ω)) atTop
        (𝓝 (operator (tangent H 0 φ ξ 1) R.Q s χ (0,a) l))) →
    ∀ᵐ ω ∂μ, Tendsto (fun n (s : Fin (T+1)) => output φ ξ R s.val (Z n ω))
      atTop (𝓝 (trajectory (tangent H 0 φ ξ 1) R (f₀ ω) T)) := by
  sorry

/-- Given-space NT trajectories after coupling the initial Gaussian logits [thm:memorylessNTK, TP4b:867–891]. -/
theorem nt_transport (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B) (hs : Smooth φ R)
    {S : Type*} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (f₀ : S → Rows B) (hf : ∀ᵐ ω ∂μ,
      Tendsto (fun n => output φ ξ R 0 (Z n ω)) atTop (𝓝 (f₀ ω))) (T : ℕ) :
    ∀ᵐ ω ∂μ, Tendsto (fun n (s : Fin (T+1)) => output φ ξ R s.val (Z n ω))
      atTop (𝓝 (trajectory (tangent H 0 φ ξ 1) R (f₀ ω) T)) :=
  transport_of_contractions φ ξ R hs Z hZ f₀ hf T
    (fun s _ χ a l => contraction_ae φ ξ R hs 1 s χ ((0 : Fin 1),a) l Z hZ)

/-- A pseudo-Lipschitz coordinate map is continuous. -/
private theorem continuous_plx {k : ℕ} {f : Rows k → ℝ} (hf : Blocks.PLx f) : Continuous f := by
  obtain ⟨L, p, hf⟩ := hf
  exact hf.continuous

/-- The forward and reverse passes preserve continuity along plain training. -/
private theorem continuous_nt_output {n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) (t : ℕ) :
    Continuous (fun z : Draw H d n => output φ ξ R t z) := by
  have hφ := hs.diff.continuous
  have hderiv : Continuous (deriv φ) := by
    have hconst : Continuous (fun x : ℝ => fun _ : Fin 1 => x) :=
      continuous_pi_iff.2 fun _ => continuous_id
    exact (continuous_plx hs.derivative).comp hconst
  have hpre : ∀ k a i, Continuous (fun W : Weights H d n => preact φ ξ W k a i) := by
    intro k
    induction k with
    | zero =>
        intro a i
        simp only [preact, Ops.linear_apply, mul_one]
        exact continuous_finsetSum _ fun j _ =>
          (continuous_apply (Edge.input i j)).mul continuous_const
    | succ k ih =>
        intro a i
        by_cases hk : k < H
        · simp only [preact, dif_pos hk, Ops.linear_apply, mul_one]
          exact continuous_finsetSum _ fun j _ =>
            (continuous_apply (Edge.middle ⟨k, hk⟩ i j)).mul (hφ.comp (ih a j))
        · simpa only [preact, dif_neg hk, Pi.zero_apply] using
            (continuous_const : Continuous (fun _ : Weights H d n => (0 : ℝ)))
  have hlogits : Continuous (logits φ ξ : Weights H d n → Rows B) := by
    refine continuous_pi_iff.2 fun a => ?_
    simp only [logits, Ops.linear_apply, mul_one]
    exact continuous_finsetSum _ fun j _ =>
      (continuous_apply (Edge.output j)).mul (hφ.comp (hpre H a j))
  have hup : ∀ k a i, Continuous (fun W : Weights H d n => upstream φ ξ W k a i) := by
    intro k
    induction k with
    | zero =>
        intro a i
        exact continuous_apply (Edge.output i)
    | succ k ih =>
        intro a i
        by_cases hk : k < H
        · simp only [upstream, dif_pos hk, Ops.linearT, Ops.dot, Ops.sumFin_eq_sum, mul_one]
          exact continuous_finsetSum _ fun j _ =>
            ((ih a j).mul (hderiv.comp (hpre (H-k) a j))).mul
              (continuous_apply (Edge.middle ⟨H-1-k, by omega⟩ j i))
        · simpa only [upstream, dif_neg hk, Pi.zero_apply] using
            (continuous_const : Continuous (fun _ : Weights H d n => (0 : ℝ)))
  have hjac (a : Fin B) (e : Edge H d n) :
      Continuous (fun W : Weights H d n => jacobian φ ξ W a e) := by
    have hsens (k : ℕ) (i : Fin n) :
        Continuous (fun W : Weights H d n => sensitivity φ ξ W k a i) :=
      (hup (H-k) a i).mul (hderiv.comp (hpre k a i))
    cases e with
    | input i j => exact (hsens 0 i).mul continuous_const
    | middle k i j => exact (hsens (k.val+1) i).mul (hφ.comp (hpre k.val a j))
    | output j => exact hφ.comp (hpre H a j)
  let p := AbcdParam.ntp (H+1)
  have hinput (s : ℕ) (e : Edge H d n) :
      Continuous (fun W : Weights H d n => optimizerInput p φ ξ R s W e) := by
    unfold optimizerInput
    exact continuous_const.mul (continuous_finsetSum _ fun a _ =>
      ((continuous_plx (hs.signals s a)).comp hlogits).mul (hjac a e))
  have hinit : Continuous (initial p : Draw H d n → Weights H d n) := by
    refine continuous_pi_iff.2 fun e => ?_
    unfold initial
    apply continuous_const.mul
    cases e with
    | input i j =>
        exact (continuous_apply j.castSucc).comp ((continuous_apply i).comp continuous_fst)
    | middle k i j => exact (continuous_apply (k, i, j)).comp continuous_snd
    | output j =>
        exact (continuous_apply (Fin.last d)).comp ((continuous_apply j).comp continuous_fst)
  have hhist : ∀ s (u : Fin (s+1)),
      Continuous (fun z : Draw H d n => history p φ ξ R 0 (plain H d) z s u) := by
    intro s
    induction s with
    | zero =>
        intro u
        exact hinit
    | succ s ih =>
        intro u
        refine Fin.lastCases ?_ (fun v => ?_) u
        · refine continuous_pi_iff.2 fun e => ?_
          have hupdate : Continuous (fun z : Draw H d n =>
              rawUpdate p φ ξ R s (history p φ ξ R 0 (plain H d) z s) e) :=
            (continuous_plx (hs.optimizer e.layer s)).comp
              (continuous_pi_iff.2 fun v => (hinput v.val e).comp (ih v))
          simpa only [history, Fin.snoc_last, sub_zero, one_mul, plain, div_one] using
            ((continuous_apply e).comp (ih (Fin.last s))).sub
              (continuous_const.mul hupdate :
                Continuous (fun z : Draw H d n =>
                  (R.η * (n : ℝ) ^ (-(p.a e.layer + p.c e.layer))) *
                    rawUpdate p φ ξ R s (history p φ ξ R 0 (plain H d) z s) e))
        · simpa only [history, Fin.snoc_castSucc] using ih v
  exact hlogits.comp (hhist t (Fin.last t))

/-- The tangent law has finite mass, including the fixed input counting factor. -/
private theorem tangent_isFiniteMeasure (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (l : Layer H) :
    IsFiniteMeasure (tangent H 0 φ ξ 1 l) := by
  letI hnormal : ∀ K : Matrix (Site 0 B) (Site 0 B) ℝ, IsFiniteMeasure (normal K) :=
    fun K => (multivariateGaussian 0 K).isFiniteMeasure_map WithLp.ofLp
  letI hpre : ∀ k : ℕ, IsFiniteMeasure (preLaw 0 φ ξ 1 k) := by
    intro k
    cases k <;> simp only [preLaw] <;> infer_instance
  letI hback : ∀ k : ℕ, IsFiniteMeasure (backLaw H 0 φ ξ 1 k) := by
    intro k
    cases k <;> simp only [backLaw] <;> exact Measure.isFiniteMeasure_map _ _
  letI hpush : ∀ k : ℕ, IsFiniteMeasure (pushActivation φ (preLaw 0 φ ξ 1 k)) :=
    fun k => Measure.isFiniteMeasure_map (preLaw 0 φ ξ 1 k) _
  by_cases h₀ : l.val = 0
  · rw [tangent, if_pos h₀]
    letI hinput : ∀ j : Fin d, IsFiniteMeasure
        ((backLaw H 0 φ ξ 1 H).map (fun g a => g a * ξ a.2 j)) :=
      fun _ => Measure.isFiniteMeasure_map _ _
    infer_instance
  · by_cases hout : l = Fin.last (H+1)
    · rw [tangent, if_neg h₀, if_pos hout]
      infer_instance
    · rw [tangent, if_neg h₀, if_neg hout]
      exact Measure.isFiniteMeasure_map _ _

/-- Finite compositions and integrals in the NT trajectory are Borel [assm:MLPsmooth]. -/
theorem nt_measurable (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (T : ℕ) :
    (∀ n, Measurable (fun (z : Draw H d n) (s : Fin (T+1)) => output φ ξ R s.val z)) ∧
    Measurable (fun g : EuclideanSpace ℝ (Site 0 B) =>
      trajectory (tangent H 0 φ ξ 1) R (fun a => g (0,a)) T) := by
  refine ⟨fun n => measurable_pi_iff.2 fun s =>
    (continuous_nt_output (n := n) φ ξ R hs s.val).measurable, ?_⟩
  let m := tangent H 0 φ ξ 1
  have hop (s : ℕ) (a : Fin B) (l : Layer H) :
      Measurable (fun χ : Fin (s+1) → Rows B => operator m R.Q s χ (0,a) l) := by
    letI : IsFiniteMeasure (m l) := tangent_isFiniteMeasure φ ξ l
    have harg : Continuous (fun z : (Fin (s+1) → Rows B) × SiteValues 0 B =>
        fun u : Fin (s+1) => ∑ b, z.1 u b * z.2 (timeIndex 0 u.val, b)) := by
      refine continuous_pi_iff.2 fun u => continuous_finsetSum _ fun b _ => ?_
      exact ((continuous_apply b).comp ((continuous_apply u).comp continuous_fst)).mul
        ((continuous_apply (timeIndex 0 u.val, b)).comp continuous_snd)
    have hproduct : Continuous (fun z : (Fin (s+1) → Rows B) × SiteValues 0 B =>
        z.2 (0,a) * response R.Q l s z.1 z.2) :=
      ((continuous_apply (0,a)).comp continuous_snd).mul ((continuous_plx (hs.optimizer l s)).comp harg)
    exact (hproduct.measurable.stronglyMeasurable.integral_prod_right' (ν := m l)).measurable
  let f₀ (g : EuclideanSpace ℝ (Site 0 B)) : Rows B := fun a => g (0,a)
  have h₀ : Measurable f₀ := by
    have hg (a : Fin B) : Continuous (fun g : EuclideanSpace ℝ (Site 0 B) => g (0,a)) :=
      PiLp.continuous_apply (0,a)
    exact (continuous_pi_iff.2 hg).measurable
  have htraj : ∀ t (u : Fin (t+1)),
      Measurable (fun g => trajectory m R (f₀ g) t u) := by
    intro t
    induction t with
    | zero =>
        intro u
        exact h₀
    | succ s ih =>
        intro u
        refine Fin.lastCases ?_ (fun v => ?_) u
        · refine measurable_pi_iff.2 fun a => ?_
          let χ (g : EuclideanSpace ℝ (Site 0 B)) (v : Fin (s+1)) : Rows B :=
            R.error v.val (trajectory m R (f₀ g) s v)
          have hχ : Measurable χ := measurable_pi_iff.2 fun v => measurable_pi_iff.2 fun b =>
            (continuous_plx (hs.signals v.val b)).measurable.comp (ih v)
          have hsum : Measurable (fun g => ∑ l, operator m R.Q s (χ g) (0,a) l) :=
            Finset.measurable_sum _ fun l _ => (hop s a l).comp hχ
          simpa only [trajectory, Fin.snoc_last, χ] using
            ((measurable_pi_apply a).comp (ih (Fin.last s))).sub (measurable_const.mul hsum :
              Measurable (fun g => R.η * ∑ l, operator m R.Q s (χ g) (0,a) l))
        · simpa only [trajectory, Fin.snoc_castSucc] using ih v
  exact measurable_pi_iff.2 (htraj T)

/-- The joint NT trajectory is driven by one Gaussian logit and the history-valued operator [TP4b:867–891]. -/
theorem nt_memoryful (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (R : Routine H B)
    (hs : Smooth φ R) (T : ℕ) :
    TendstoInDistribution (fun n (z : Draw H d n) (s : Fin (T+1)) => output φ ξ R s.val z)
      atTop (fun g : EuclideanSpace ℝ (Site 0 B) =>
        trajectory (tangent H 0 φ ξ 1) R (fun a => g (0,a)) T)
      (primitiveLaw H (d+1)) (multivariateGaussian 0 (baseCov H 0 φ ξ 1)) := by
  obtain ⟨μ,hZ,hg,hbase⟩ := baseline_coupling H 0 φ ξ R hs 1
  obtain ⟨hm,hF⟩ := nt_measurable φ ξ R hs T
  apply law_of_coupled_paths _ μ _ _ hZ hg _ _ hm hF
  apply nt_transport φ ξ R hs _ hZ
  filter_upwards [hbase] with z hz
  apply tendsto_pi_nhds.2
  intro a
  simpa [output, trained, history] using (tendsto_pi_nhds.1 hz (0,a))

/-- A single stationary update function acts on the current error signal [thm:memorylessNTK]. -/
theorem nt_memoryless (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (η : ℝ) (Q : ℝ → ℝ)
    (ε : ℕ → Rows B → Rows B)
    (hs : Smooth φ (⟨η, fun _ t g => Q (g (Fin.last t)), ε⟩ : Routine H B)) (T : ℕ) :
    let R : Routine H B := ⟨η, fun _ t g => Q (g (Fin.last t)), ε⟩
    TendstoInDistribution (fun n (z : Draw H d n) (s : Fin (T+1)) => output φ ξ R s.val z)
      atTop (fun g : EuclideanSpace ℝ (Site 0 B) =>
        trajectory (tangent H 0 φ ξ 1) R (fun a => g (0,a)) T)
      (primitiveLaw H (d+1)) (multivariateGaussian 0 (baseCov H 0 φ ξ 1)) :=
  nt_memoryful φ ξ _ hs T

end NT
end TensorEngine.TP4bLimits
