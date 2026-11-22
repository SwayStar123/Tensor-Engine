import TensorEngine.Proofs.TP4bLimits.Clip.Rules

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

/-- Finite Frobenius divisors and their population counterparts are Borel [TP4b:2410–2417,2513–2542]. -/
theorem clipped_measurable (mode : Rule H) (φ : ℝ → ℝ) (ξ : Fin B → Fin d → ℝ) (ρ : ℝ)
    (R : Routine H B) (hs : Smooth φ R) (T : ℕ) :
    (∀ n, Measurable (fun (z : Draw H d n) (s : Fin (T+1)) => finiteNT mode φ ξ ρ R s.val z)) ∧
    Measurable (fun g : EuclideanSpace ℝ (Site T B) => ntHistory mode φ ξ ρ R g.ofLp T le_rfl) := by
  sorry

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
