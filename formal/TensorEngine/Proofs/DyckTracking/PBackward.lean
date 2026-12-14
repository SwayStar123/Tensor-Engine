/- P484 Lemma 4.2: iterating the parametrised kernel step along the prefix costs exactly the read-path weights. -/
import TensorEngine.Proofs.DyckTracking.PTransition
import TensorEngine.Proofs.DyckTracking.Paths

open MeasureTheory ProbabilityTheory Real Finset

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {ι C : Type} {M k m : ℕ} {p : ℕ} {U : Usage C M} {ρ : ι → ℝ} {bw : ι → ℕ → ℕ → ℝ}
  {Λ : ∀ k : ℕ, ι → Param p → Measure (Row k)} {Mn : ∀ k : ℕ, ι → Row k → Jet p} {Sd : ℕ → ι → Jet p}

lemma norm_restrRow_le {n : ℕ} (h : n ≤ k) (u : Row k) : ‖GenX.restrRow h u‖ ≤ ‖u‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr fun j => norm_le_pi_norm u (Fin.castLE h j)

lemma pull_prefix {d : ℕ} {V l S : ι → ℝ} {b : ι → ℕ → ℝ} {mu : ι → Row k → ℝ} {s : ι → ℝ}
    {μ : ι → Measure (Row k)} {ν : ι → Measure (Row (k+1))}
    (H : Transition μ ν d V l S b mu s) [∀ i, IsProbabilityMeasure (μ i)] (i : ι) (hm : m ≤ k)
    {f : Row (k+1) → ℝ} (hf : Measurable f) (hg : PolyBounded f)
    {ψ : Row m → ℝ} (hψ : Measurable ψ) (hb : PolyBounded ψ) :
    ∫ u, ψ (GenX.restrRow (Nat.le_succ_of_le hm) u) * f u ∂ν i =
      ∫ u, ψ (GenX.restrRow hm u) * kernel (mu i) (s i) f u ∂μ i := by
  let G := fun u => ψ (GenX.restrRow (Nat.le_succ_of_le hm) u)
  have hG : PolyBounded G := hb.comp _ (norm_restrRow_le _)
  have he (u : Row k) (y) : G (append u y) = ψ (GenX.restrRow hm u) := by
    refine congrArg ψ (funext fun j => ?_)
    exact Fin.snoc_castSucc (α := fun _ => ℝ) y u (Fin.castLE hm j)
  rw [H.integral i (f := fun u => G u * f u) ((hψ.comp (GenX.measurable_restrRow _)).mul hf) (hG.mul hg)]
  simp only [kernel, he, integral_const_mul]

variable (U ρ bw) in
/-- The Gaussian step from prefix `k` to `k+1`: constants controlled by the size, mean zero at a first use. -/
def PStep (Λ : ∀ k : ℕ, ι → Param p → Measure (Row k)) (Mn : ∀ k : ℕ, ι → Row k → Jet p)
    (Sd : ℕ → ι → Jet p) (k : ℕ) : Prop :=
  ∃ (d : ℕ) (V l S : ι → ℝ), Ctl ρ V ∧ Ctl ρ S ∧ (Ctl ρ fun i => (l i)⁻¹) ∧
    (U.partners k = ∅ → ∀ i u a x, Mn k i u a x = 0) ∧
    PTransition (Λ k) (Λ (k+1)) d V l S (fun i => bw i k) (Mn k) (Sd k)

lemma PStep.nonneg (H : PStep U ρ bw Λ Mn Sd k) (i : ι) (j : ℕ) : 0 ≤ bw i k j := by
  obtain ⟨_, _, _, _, _, _, _, _, H⟩ := H
  exact (H.mean i).weights (base p) j

lemma steps_nonneg (hs : ∀ j < k, PStep U ρ bw Λ Mn Sd j) (i : ι) : ∀ k' < k, ∀ j, 0 ≤ bw i k' j :=
  fun k' hk' => (hs k' hk').nonneg i

variable (ρ bw) in
/-- Eliminating the last `k - m` coordinates of a parametrised test costs the path weights of `bw`. -/
def PBackward (Λ : ∀ k : ℕ, ι → Param p → Measure (Row k)) (k m : ℕ) (hm : m ≤ k) : Prop :=
  ∀ q : ℕ, ∃ (B : ℝ) (c r : ℕ), 0 ≤ B ∧ ∀ (i : ι) (A : ℝ) (w : Mask p → ℕ → ℝ) (F : Row k → Jet p),
    POsc A q w F → ∃ (G : Row m → Jet p) (v : Mask p → ℕ → ℝ), POsc (A * B * ρ i ^ c) r v G ∧
      (∀ a, ∀ t < m, v a t ≤ wbudget (bw i) k t (w a)) ∧
      ∀ x, inside x → ∀ ψ : Row m → ℝ, Measurable ψ → PolyBounded ψ →
        ∫ u, ψ (GenX.restrRow hm u) * F u (base p) x ∂Λ k i x = ∫ u, ψ u * G u (base p) x ∂Λ m i x

theorem pbackward (h1 : ∀ i, 1 ≤ ρ i) (hm : m ≤ k) (hs : ∀ j < k, PStep U ρ bw Λ Mn Sd j)
    (hp : ∀ j ≤ k, ∀ i x, inside x → IsProbabilityMeasure (Λ j i x)) : PBackward ρ bw Λ k m hm := by
  induction k, hm using Nat.le_induction with
  | base =>
    refine fun q => ⟨1, 0, q, zero_le_one, fun i A w F hF => ⟨F, w, by simpa using hF,
      fun a t ht => le_wbudget (steps_nonneg hs i) ht (hF.weights a), fun x _ ψ _ _ => rfl⟩⟩
  | succ k hmk ih =>
    intro q
    obtain ⟨d, V, l, S, hV, hS, hl, _, H⟩ := hs k (Nat.lt_succ_self k)
    obtain ⟨q', c, hc, hstep⟩ := H.step h1 hV hS hl q
    obtain ⟨B, e, r, hB, hq⟩ := ih (fun j hj => hs j (hj.trans (Nat.lt_succ_self k)))
      (fun j hj => hp j (hj.trans (Nat.le_succ k))) q'
    obtain ⟨C₀, e₀, hC₀, hcc⟩ := hc
    refine ⟨C₀ * B, e₀ + e, r, by positivity, fun i A w F hF => ?_⟩
    obtain ⟨w', F', hF', hw', hval⟩ := hstep i A w F hF
    obtain ⟨G, v, hG, hv, hpair⟩ := hq i _ _ _ hF'
    have hρ : 0 < ρ i := zero_lt_one.trans_le (h1 i)
    refine ⟨G, v, hG.relax ?_, fun a t ht => ?_, fun x hx ψ hψ hb => ?_⟩
    · have := hF.nonneg
      calc A * c i * B * ρ i ^ e ≤ A * (C₀ * ρ i ^ e₀) * B * ρ i ^ e := by
            gcongr
            exact (le_abs_self _).trans (hcc i)
        _ = A * (C₀ * B) * ρ i ^ (e₀ + e) := by ring
    · refine (hv a t ht).trans ?_
      rw [← wbudget_step (ht.trans_le hmk) (w a)]
      exact wbudget_mono (steps_nonneg (fun j hj => hs j (hj.trans (Nat.lt_succ_self k))) i) fun j => hw' a j
    · have : ∀ i, IsProbabilityMeasure (Λ k i x) := fun i => hp k (Nat.le_succ k) i x hx
      have hf : Measurable fun z => F z (base p) x := (hF.meas _).comp (measurable_id.prodMk measurable_const)
      rw [pull_prefix (H.at hx) i hmk hf ⟨_, _, fun u => hF.growth u _ x hx⟩ hψ hb]
      simp only [← hval x hx]
      exact hpair x hx ψ hψ hb
