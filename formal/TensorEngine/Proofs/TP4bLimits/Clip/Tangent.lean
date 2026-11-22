import TensorEngine.Proofs.TP4bLimits.Clip.Rules
import TensorEngine.OpsReal
import Mathlib.MeasureTheory.Integral.Prod

open MeasureTheory ProbabilityTheory Filter Topology
open scoped BigOperators

noncomputable section
namespace TensorEngine.TP4bLimits.Clip

open Programs.OuterAS NT
variable {H d B T : ℕ}

def ntDivisor (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (R : Routine H B) (s : ℕ) (χ : Fin (s+1) → Rows B) (l : Layer H) (T : ℕ) : ℝ :=
  mode.divisor l (Real.sqrt (∫ v, response R.Q l s χ v ^ 2 ∂tangent H T φ ξ ρ l))
    (|ρ| ^ s * (if l.val = 0 then Real.sqrt d else 1))

/-- Duhamel sum around the jointly Gaussian decay-only trajectory [thm:NTlimitWD, TP4b:2538–2542]. -/
def ntHistory (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (R : Routine H B) (base : SiteValues T B) : (t : ℕ) → t ≤ T → Fin (t+1) → Rows B
  | 0, _ => fun _ a => base (0,a)
  | t+1, ht =>
    let past := ntHistory mode φ ξ ρ R base t (Nat.le_trans (Nat.le_succ t) ht)
    let target : Fin (T+1) := ⟨t+1, Nat.lt_succ_of_le ht⟩
    Fin.snoc past (fun a => base (target,a) - R.η *
      ∑ s : Fin (t+1), ρ ^ (t-s.val) *
        ∑ l : Layer H,
          let χ := fun u : Fin (s.val+1) => R.error u.val (past ⟨u.val, by omega⟩)
          operator (tangent H T φ ξ ρ) R.Q s.val χ (target,a) l /
            ntDivisor mode φ ξ ρ R s.val χ l T)

def regularPath (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (R : Routine H B) (base : SiteValues T B) : Prop :=
  ∀ s : Fin T, ∀ l, 0 < ntDivisor mode φ ξ ρ R s.val
    (fun u => R.error u.val (ntHistory mode φ ξ ρ R base s.val s.isLt.le u)) l T

def finiteNT (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (R : Routine H B) (t : ℕ) {n : ℕ} (z : Draw H d n) : Rows B :=
  let p := AbcdParam.ntp (H+1)
  logits φ ξ (trained (mode.param p) φ ξ R (1-ρ) (mode.finite p) t z)

/-- Squared updates have an independent-copy outer representation [TP4b:2513–2536]. -/
theorem tangent_norm_readout (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ) (R : Routine H B)
    (hs : Smooth φ R) (s : ℕ) (χ : Fin (s+1) → Rows B) (l : Layer H) (T : ℕ) :
    ∃ A : Readout H d, (∀ n, 0 < n → ∀ z : Draw H d n, A.eval z =
      layerSum (fun e => (response R.Q l s χ (baseTangent (T := T) φ ξ ρ z e)) ^ 2) l /
        (n : ℝ) ^ (2 * countExponent l)) ∧
      A.ket = ∫ v, response R.Q l s χ v ^ 2 ∂tangent H T φ ξ ρ l := by
  have hf := (response_tests (T := T) R l s (hs.optimizer l s) χ).2
  obtain ⟨A,hA⟩ := jacobian_readout φ ξ R hs ρ l _ hf
  exact ⟨A,hA,jacobian_ket φ ξ R hs ρ l _ hf A hA⟩

/-- A convergent decay-only path determines the trained path wherever its divisors are positive [TP4b:2389–2403,2538–2542]. -/
theorem clipped_nt_transport (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (ρ : ℝ) (R : Routine H B) (hs : Smooth φ R) (T : ℕ)
    {S : Type*} [MeasurableSpace S] {μ : Measure S} (Z : (n : ℕ) → S → Draw H d n)
    (hZ : ∀ n, MeasurePreserving (Z n) μ (primitiveLaw H (d+1) n))
    (g : S → SiteValues T B) (hg : ∀ᵐ ω ∂μ, Tendsto (fun n (i : Site T B) =>
      logits φ ξ (fun e => ρ ^ i.1.val * initial (AbcdParam.ntp (H+1)) (Z n ω) e) i.2)
      atTop (𝓝 (g ω))) :
    ∀ᵐ ω ∂μ, regularPath mode φ ξ ρ R (g ω) →
      Tendsto (fun n (s : Fin (T+1)) => finiteNT mode φ ξ ρ R s.val (Z n ω))
        atTop (𝓝 (ntHistory mode φ ξ ρ R (g ω) T le_rfl)) := by
  sorry

/-- Pseudo-Lipschitz coordinate operations are Borel. -/
private lemma measurable_plx {m : ℕ} {f : Rows m → ℝ} (hf : Blocks.PLx f) :
    Measurable f := by
  obtain ⟨C, p, hp⟩ := hf
  exact hp.continuous.measurable

/-- Appending one measurable value preserves measurability of a history. -/
private lemma measurable_snoc {X Y : Type*} [MeasurableSpace X] [MeasurableSpace Y]
    {t : ℕ} {f : X → Fin t → Y} {y : X → Y}
    (hf : Measurable f) (hy : Measurable y) :
    Measurable (fun x => Fin.snoc (α := fun _ => Y) (f x) (y x)) := by
  refine measurable_pi_iff.2 fun i => Fin.lastCases ?_ (fun j => ?_) i
  · simpa only [Fin.snoc_last] using hy
  · simp only [Fin.snoc_castSucc]
    exact (measurable_pi_apply j).comp hf

/-- Capping a norm preserves measurability. -/
private lemma measurable_divisor {X : Type*} [MeasurableSpace X]
    (mode : Rule H) (l : Layer H) {u w : X → ℝ}
    (hu : Measurable u) (hw : Measurable w) :
    Measurable (fun x => mode.divisor l (u x) (w x)) := by
  cases mode with
  | unscaled => exact measurable_const
  | update θ =>
    cases θ with
    | none => exact hu
    | some v => exact hu.min measurable_const
  | current θ =>
    cases θ with
    | none => exact hw
    | some v => exact hw.min measurable_const

/-- The forward and reverse passes use only Borel coordinate operations. -/
private lemma measurable_passes {n : ℕ} (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (R : Routine H B) (hs : Smooth φ R) :
    Measurable (logits (H := H) (n := n) φ ξ) ∧
      ∀ a e, Measurable (fun W : Weights H d n => jacobian φ ξ W a e) := by
  have hφ : Measurable φ := hs.diff.continuous.measurable
  have hdφ : Measurable (deriv φ) := by
    have hrow : Measurable (fun x : ℝ => fun _ : Fin 1 => x) :=
      measurable_pi_iff.2 fun _ => measurable_id
    exact (measurable_plx hs.derivative).comp hrow
  have hpre (k : ℕ) (a : Fin B) (i : Fin n) :
      Measurable (fun W : Weights H d n => preact φ ξ W k a i) := by
    induction k generalizing i with
    | zero =>
      simp only [preact, Ops.linear, Ops.dot, Ops.sumFin_eq_sum, mul_one]
      exact Finset.measurable_sum _ fun j _ =>
        (measurable_pi_apply (Edge.input i j)).mul measurable_const
    | succ k ih =>
      by_cases hk : k < H
      · simp only [preact, dif_pos hk, Ops.linear, Ops.dot, Ops.sumFin_eq_sum, mul_one]
        exact Finset.measurable_sum _ fun j _ =>
          (measurable_pi_apply (Edge.middle ⟨k, hk⟩ i j)).mul (hφ.comp (ih j))
      · simp only [preact, dif_neg hk, Pi.zero_apply]
        exact measurable_const
  have hup (k : ℕ) (a : Fin B) (i : Fin n) :
      Measurable (fun W : Weights H d n => upstream φ ξ W k a i) := by
    induction k generalizing i with
    | zero => exact measurable_pi_apply (Edge.output i)
    | succ k ih =>
      by_cases hk : k < H
      · simp only [upstream, dif_pos hk, Ops.linearT, Ops.dot, Ops.sumFin_eq_sum, mul_one]
        refine Finset.measurable_sum _ fun j _ => ?_
        exact ((ih j).mul (hdφ.comp (hpre (H-k) a j))).mul (measurable_pi_apply _)
      · simp only [upstream, dif_neg hk, Pi.zero_apply]
        exact measurable_const
  have hsens (k : ℕ) (a : Fin B) (i : Fin n) :
      Measurable (fun W : Weights H d n => sensitivity φ ξ W k a i) :=
    (hup (H-k) a i).mul (hdφ.comp (hpre k a i))
  refine ⟨measurable_pi_iff.2 fun a => ?_, fun a e => ?_⟩
  · simp only [logits, Ops.linear, Ops.dot, Ops.sumFin_eq_sum, mul_one]
    exact Finset.measurable_sum _ fun j _ =>
      (measurable_pi_apply (Edge.output j)).mul (hφ.comp (hpre H a j))
  · cases e with
    | input i j => exact (hsens 0 a i).mul measurable_const
    | middle k i j => exact (hsens (k.val+1) a i).mul (hφ.comp (hpre k.val a j))
    | output j => exact hφ.comp (hpre H a j)

/-- Tangent entry laws have finite mass, including the fixed input-coordinate sum. -/
private lemma tangent_finite (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ) (l : Layer H) :
    IsFiniteMeasure (tangent H T φ ξ ρ l) := by
  have hnormal (K : Matrix (Site T B) (Site T B) ℝ) : IsFiniteMeasure (normal K) :=
    Measure.isFiniteMeasure_map (multivariateGaussian 0 K) WithLp.ofLp
  have hpre (k : ℕ) : IsFiniteMeasure (preLaw T φ ξ ρ k) := by
    cases k with
    | zero => exact hnormal _
    | succ k => exact hnormal _
  have hpush (k : ℕ) : IsFiniteMeasure (pushActivation φ (preLaw T φ ξ ρ k)) := by
    letI := hpre k
    exact Measure.isFiniteMeasure_map _ _
  have hmap (m v : Measure (SiteValues T B)) (hm : IsFiniteMeasure m)
      (hv : IsFiniteMeasure v) (f : SiteValues T B × SiteValues T B → SiteValues T B) :
      IsFiniteMeasure ((m.prod v).map f) := by
    letI := hm
    letI := hv
    exact Measure.isFiniteMeasure_map _ _
  have hback (k : ℕ) : IsFiniteMeasure (backLaw H T φ ξ ρ k) := by
    cases k with
    | zero => exact hmap _ _ (hpre H) (hnormal _) _
    | succ k => exact hmap _ _ (hpre _) (hnormal _) _
  by_cases h₀ : l.val = 0
  · rw [tangent, if_pos h₀]
    letI := hback H
    letI : ∀ j : Fin d, IsFiniteMeasure
        ((backLaw H T φ ξ ρ H).map (fun g a => g a * ξ a.2 j)) :=
      fun _ => Measure.isFiniteMeasure_map _ _
    infer_instance
  · by_cases hlast : l = Fin.last (H+1)
    · simpa only [tangent, if_neg h₀, if_pos hlast] using hpush H
    · rw [tangent, if_neg h₀, if_neg hlast]
      exact hmap _ _ (hback _) (hpush _) _

/-- Finite Frobenius divisors and their population counterparts are Borel [TP4b:2410–2417,2513–2542]. -/
theorem clipped_measurable (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (R : Routine H B) (hs : Smooth φ R) (T : ℕ) :
    (∀ n, Measurable (fun (z : Draw H d n) (s : Fin (T+1)) => finiteNT mode φ ξ ρ R s.val z)) ∧
    Measurable (fun g : EuclideanSpace ℝ (Site T B) => ntHistory mode φ ξ ρ R g.ofLp T le_rfl) := by
  have herror (s : ℕ) (a : Fin B) : Measurable (fun x => R.error s x a) :=
    measurable_plx (hs.signals s a)
  have hQ (l : Layer H) (s : ℕ) : Measurable (R.Q l s) := measurable_plx (hs.optimizer l s)
  constructor
  · intro n
    obtain ⟨hlog, hjac⟩ := measurable_passes (n := n) φ ξ R hs
    let p := AbcdParam.ntp (H+1)
    let P := mode.param p
    let past (t : ℕ) (z : Draw H d n) := history P φ ξ R (1-ρ) (mode.finite p) z t
    have hnorm (f : Draw H d n → Weights H d n) (hf : ∀ e, Measurable (fun z => f z e))
        (l : Layer H) : Measurable (fun z => Real.sqrt (layerSum (fun e => f z e ^ 2) l)) := by
      apply Real.continuous_sqrt.measurable.comp
      by_cases h₀ : l.val = 0
      · simp only [layerSum, dif_pos h₀]
        exact Finset.measurable_sum _ fun i _ =>
          Finset.measurable_sum _ fun j _ => (hf (Edge.input i j)).pow_const (2 : ℕ)
      · by_cases hm : l.val ≤ H
        · simp only [layerSum, dif_neg h₀, dif_pos hm]
          exact Finset.measurable_sum _ fun _ _ =>
            Finset.measurable_sum _ fun _ _ => (hf _).pow_const (2 : ℕ)
        · simp only [layerSum, dif_neg h₀, dif_neg hm]
          exact Finset.measurable_sum _ fun j _ => (hf (Edge.output j)).pow_const (2 : ℕ)
    have hpast (t : ℕ) : Measurable (past t) := by
      induction t with
      | zero =>
        refine measurable_pi_iff.2 fun _ => measurable_pi_iff.2 fun e => ?_
        change Measurable (fun z : Draw H d n => (n : ℝ) ^ (-(P.a e.layer + P.b e.layer)) * e.noise z)
        refine measurable_const.mul ?_
        cases e with
        | input i j =>
          change Measurable (fun z : Draw H d n => z.1 i j.castSucc)
          fun_prop
        | middle k i j =>
          change Measurable (fun z : Draw H d n => z.2 (k, i, j))
          fun_prop
        | output j =>
          change Measurable (fun z : Draw H d n => z.1 j (Fin.last d))
          fun_prop
      | succ t ih =>
        have hW (s : Fin (t+1)) : Measurable (fun z => past t z s) :=
          (measurable_pi_apply s).comp ih
        let u (z : Draw H d n) := rawUpdate P φ ξ R t (past t z)
        have hu (e : Edge H d n) : Measurable (fun z => u z e) := by
          change Measurable (fun z => R.Q e.layer t
            (fun s => optimizerInput P φ ξ R s.val (past t z s) e))
          refine (hQ e.layer t).comp (measurable_pi_iff.2 fun s => ?_)
          unfold optimizerInput
          refine measurable_const.mul (Finset.measurable_sum _ fun a _ => ?_)
          exact ((herror s.val a).comp (hlog.comp (hW s))).mul ((hjac a e).comp (hW s))
        let w (z : Draw H d n) (e : Edge H d n) :=
          (n : ℝ) ^ P.a e.layer * past t z (Fin.last t) e
        have hw (e : Edge H d n) : Measurable (fun z => w z e) :=
          measurable_const.mul ((measurable_pi_apply e).comp (hW (Fin.last t)))
        have hν (l : Layer H) :
            Measurable (fun z : Draw H d n => mode.finite p n t (w z) (u z) l) := by
          unfold Rule.finite
          exact measurable_const.mul (measurable_divisor mode l
            ((hnorm u hu l).div_const _) ((hnorm w hw l).div_const _))
        change Measurable (fun z => Fin.snoc (α := fun _ => Weights H d n) (past t z) (fun e =>
          (1-(1-ρ)) * past t z (Fin.last t) e -
            R.η * (n : ℝ) ^ (-(P.a e.layer + P.c e.layer)) * u z e /
              mode.finite p n t (w z) (u z) e.layer))
        refine measurable_snoc ih (measurable_pi_iff.2 fun e => ?_)
        exact (measurable_const.mul ((measurable_pi_apply e).comp (hW (Fin.last t)))).sub
          ((measurable_const.mul (hu e)).div (hν e.layer))
    refine measurable_pi_iff.2 fun s => ?_
    change Measurable (fun z => logits φ ξ (past s.val z (Fin.last s.val)))
    exact hlog.comp ((measurable_pi_apply (Fin.last s.val)).comp (hpast s.val))
  · have hresponse (s : ℕ) (l : Layer H) :
        Measurable (fun cv : (Fin (s+1) → Rows B) × SiteValues T B =>
          response R.Q l s cv.1 cv.2) := by
      unfold response
      refine (hQ l s).comp (measurable_pi_iff.2 fun u =>
        Finset.measurable_sum _ fun a _ => ?_)
      have h₁ : Measurable (fun cv : (Fin (s+1) → Rows B) × SiteValues T B => cv.1 u a) :=
        (measurable_pi_apply a).comp ((measurable_pi_apply u).comp measurable_fst)
      have h₂ : Measurable (fun cv : (Fin (s+1) → Rows B) × SiteValues T B =>
          cv.2 (timeIndex T u.val, a)) :=
        (measurable_pi_apply _).comp measurable_snd
      exact h₁.mul h₂
    have hoperator (s : ℕ) (i : Site T B) (l : Layer H) :
        Measurable (fun χ => operator (tangent H T φ ξ ρ) R.Q s χ i l) := by
      letI := tangent_finite (T := T) φ ξ ρ l
      have hf : Measurable (fun cv : (Fin (s+1) → Rows B) × SiteValues T B =>
          cv.2 i * response R.Q l s cv.1 cv.2) :=
        ((measurable_pi_apply i).comp measurable_snd).mul (hresponse s l)
      exact (hf.stronglyMeasurable.integral_prod_right'
        (ν := tangent H T φ ξ ρ l)).measurable
    have hntDivisor (s : ℕ) (l : Layer H) :
        Measurable (fun χ => ntDivisor mode φ ξ ρ R s χ l T) := by
      letI := tangent_finite (T := T) φ ξ ρ l
      have he := ((hresponse s l).pow_const (2 : ℕ)).stronglyMeasurable.integral_prod_right'
        (ν := tangent H T φ ξ ρ l)
      exact measurable_divisor mode l (Real.continuous_sqrt.measurable.comp he.measurable)
        measurable_const
    have hhistory (t : ℕ) (ht : t ≤ T) :
        Measurable (fun g => ntHistory mode φ ξ ρ R g t ht) := by
      induction t with
      | zero =>
        exact measurable_pi_iff.2 fun _ => measurable_pi_iff.2 fun a =>
          measurable_pi_apply (0, a)
      | succ t ih =>
        let hle := Nat.le_trans (Nat.le_succ t) ht
        let target : Fin (T+1) := ⟨t+1, Nat.lt_succ_of_le ht⟩
        let past (g : SiteValues T B) := ntHistory mode φ ξ ρ R g t hle
        let χ (s : Fin (t+1)) (g : SiteValues T B) (u : Fin (s.val+1)) :=
          R.error u.val (past g ⟨u.val, by omega⟩)
        have hχ (s : Fin (t+1)) : Measurable (χ s) :=
          measurable_pi_iff.2 fun u => measurable_pi_iff.2 fun a =>
            (herror u.val a).comp ((measurable_pi_apply _).comp (ih hle))
        change Measurable (fun g => Fin.snoc (α := fun _ => Rows B) (past g) (fun a => g (target,a) - R.η *
          ∑ s : Fin (t+1), ρ ^ (t-s.val) * ∑ l : Layer H,
            operator (tangent H T φ ξ ρ) R.Q s.val (χ s g) (target,a) l /
              ntDivisor mode φ ξ ρ R s.val (χ s g) l T))
        refine measurable_snoc (ih hle) (measurable_pi_iff.2 fun a => ?_)
        refine (measurable_pi_apply (target,a)).sub
          (measurable_const.mul (Finset.measurable_sum _ fun s _ => measurable_const.mul
            (Finset.measurable_sum _ fun l _ => ?_)))
        exact ((hoperator s.val (target,a) l).comp (hχ s)).div
          ((hntDivisor s.val l).comp (hχ s))
    exact (hhistory T le_rfl).comp (PiLp.continuous_ofLp 2 _).measurable

/-- The clipped or normalized NT limit, including decoupled decay [defn:NTPgradclip, thm:NTlimitWD]. -/
theorem clipped_nt_limit (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ)
    (ρ : ℝ) (R : Routine H B) (hs : Smooth φ R) (T : ℕ)
    (hpos : ∀ᵐ g ∂multivariateGaussian 0 (baseCov H T φ ξ ρ),
      regularPath mode φ ξ ρ R g.ofLp) :
    TendstoInDistribution (fun n (z : Draw H d n) (s : Fin (T+1)) => finiteNT mode φ ξ ρ R s.val z)
      atTop (fun g : EuclideanSpace ℝ (Site T B) => ntHistory mode φ ξ ρ R g.ofLp T le_rfl)
      (primitiveLaw H (d+1)) (multivariateGaussian 0 (baseCov H T φ ξ ρ)) := by
  obtain ⟨μ,hZ,hg,hbase⟩ := baseline_coupling H T φ ξ R hs ρ
  obtain ⟨hm,hF⟩ := clipped_measurable mode φ ξ ρ R hs T
  apply law_of_coupled_paths _ μ _ _ hZ hg _ _ hm hF
  have ht := clipped_nt_transport mode φ ξ ρ R hs T _ hZ _ hbase
  filter_upwards [ht, hg.quasiMeasurePreserving.ae hpos] with z hz hp
  exact hz hp

end TensorEngine.TP4bLimits.Clip
