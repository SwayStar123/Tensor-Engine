/- P484 Lemma 4.2: iterating the parametrised kernel step along the prefix costs exactly the read-path weights. -/
import TensorEngine.Proofs.DyckTracking.BackwardChain
import TensorEngine.Proofs.DyckTracking.PTransition

open MeasureTheory ProbabilityTheory Real Finset

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

variable {ι C : Type} {M k m L : ℕ} {p : ℕ} {U : Usage C M L} {ρ : ι → ℝ} {bw : ι → ℕ → ℕ → ℝ}
  {Λ : ∀ k : ℕ, ι → Param p → Measure (Row k)} {Mn : ∀ k : ℕ, ι → Row k → Jet p} {Sd : ℕ → ι → Jet p}

lemma norm_restrRow_le {n : ℕ} (h : n ≤ k) (u : Row k) : ‖GenX.restrRow h u‖ ≤ ‖u‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr fun j => norm_le_pi_norm u (Fin.castLE h j)

lemma pull_prefix {d : ℕ} {V l S : ι → ℝ} {b : ι → ℕ → ℝ} {Mj : ι → Row k → Jet p} {Sj : ι → Jet p}
    {μ : ι → Param p → Measure (Row k)} {ν : ι → Param p → Measure (Row (k+1))}
    (H : PTransition μ ν d V l S b Mj Sj) {x : Param p} (hx : inside x) [∀ i, IsProbabilityMeasure (μ i x)]
    (i : ι) (hm : m ≤ k)
    {f : Row (k+1) → ℝ} (hf : Measurable f) (hg : PolyBounded f)
    {ψ : Row m → ℝ} (hψ : Measurable ψ) (hb : PolyBounded ψ) :
    ∫ u, ψ (GenX.restrRow (Nat.le_succ_of_le hm) u) * f u ∂ν i x =
      ∫ u, ψ (GenX.restrRow hm u) * kernel (meanAtP Mj x i) (scaleAtP Sj x i) f u ∂μ i x := by
  let G := fun u => ψ (GenX.restrRow (Nat.le_succ_of_le hm) u)
  have hG : PolyBounded G := hb.comp _ (norm_restrRow_le _)
  have he (u : Row k) (y) : G (append u y) = ψ (GenX.restrRow hm u) := by
    refine congrArg ψ (funext fun j => ?_)
    exact Fin.snoc_castSucc (α := fun _ => ℝ) y u (Fin.castLE hm j)
  rw [H.integral hx i (f := fun u => G u * f u) ((hψ.comp (GenX.measurable_restrRow _)).mul hf) (hG.mul hg)]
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

variable (Mn Sd) in
/-- The kernel step relates the test `G'` at the level `j + 1` to the test `G` at the level `j`, at every parameter. -/
abbrev PRel (i : ι) (j : ℕ) (G : Row j → Jet p) (G' : Row (j + 1) → Jet p) : Prop :=
  ∀ x, inside x → ∀ u, G u (base p) x =
    kernel (fun y => Mn j i y (base p) x) (Sd j i (base p) x) (fun z => G' z (base p) x) u

variable (ρ bw Mn Sd) in
/-- Lemma 4.2 at every level: the chain of kernel steps from a parametrised test, all levels parametrised
oscillations. -/
abbrev PChain (k : ℕ) : Prop :=
  LevelChain (T := fun j => Row j → Jet p) (fun _ A q w F => POsc A q w F) (PRel Mn Sd) ρ bw k

lemma PStep.chainStep (h1 : ∀ i, 1 ≤ ρ i) (H : PStep U ρ bw Λ Mn Sd k) :
    ChainStep (T := fun j => Row j → Jet p) (fun _ A q w F => POsc A q w F) (PRel Mn Sd) ρ bw k := fun q => by
  obtain ⟨d, V, l, S, hV, hS, hl, -, H⟩ := H
  exact H.step h1 hV hS hl q

theorem pchain (h1 : ∀ i, 1 ≤ ρ i) (hs : ∀ j < k, PStep U ρ bw Λ Mn Sd j) : PChain ρ bw Mn Sd k :=
  levelChain (fun _ _ _ _ _ _ h hA => h.relax hA) (fun _ _ _ _ _ h => ⟨h.nonneg, h.weights⟩) h1 (steps_nonneg hs)
    fun j hj => (hs j hj).chainStep h1

/-- Integrating the top coordinates of a chain level against a test of a prefix is the integral against that prefix's
level. -/
theorem chain_pair {A : ℝ} {r : ℕ → ℕ} {v : ℕ → Mask p → ℕ → ℝ} {G : ∀ j, Row j → Jet p} {i : ι} {x : Param p}
    (hx : inside x) (hs : ∀ j < k, PStep U ρ bw Λ Mn Sd j)
    (hp : ∀ j ≤ k, ∀ i, IsProbabilityMeasure (Λ j i x)) (hG : ∀ j ≤ k, POsc A (r j) (v j) (G j))
    (hrel : ∀ j < k, ∀ u, G j u (base p) x =
      kernel (fun y => Mn j i y (base p) x) (Sd j i (base p) x) (fun z => G (j+1) z (base p) x) u)
    {ψ : Row m → ℝ} (hψ : Measurable ψ) (hb : PolyBounded ψ) :
    ∀ j (hmj : m ≤ j), j ≤ k → ∫ u, ψ (GenX.restrRow hmj u) * G j u (base p) x ∂Λ j i x =
      ∫ u, ψ u * G m u (base p) x ∂Λ m i x := by
  intro j hmj
  induction j, hmj using Nat.le_induction with
  | base => exact fun _ => rfl
  | succ j hmj ih =>
    intro hjk
    obtain ⟨d, V, l, S, hV, hS, hl, _, H⟩ := hs j hjk
    have : ∀ i, IsProbabilityMeasure (Λ j i x) := hp j (Nat.le_of_succ_le hjk)
    have hf : Measurable fun z => G (j+1) z (base p) x :=
      ((hG (j+1) hjk).meas _).comp (measurable_id.prodMk measurable_const)
    rw [pull_prefix H hx i hmj hf ⟨_, _, fun u => (hG (j+1) hjk).growth u _ x hx⟩ hψ hb]
    simp only [← hrel j hjk]
    exact ih (Nat.le_of_succ_le hjk)

theorem pbackward (h1 : ∀ i, 1 ≤ ρ i) (hm : m ≤ k) (hs : ∀ j < k, PStep U ρ bw Λ Mn Sd j)
    (hp : ∀ j ≤ k, ∀ i x, inside x → IsProbabilityMeasure (Λ j i x)) : PBackward ρ bw Λ k m hm := by
  intro q
  obtain ⟨B, c, r, hB, hq⟩ := pchain h1 hs q
  refine ⟨B, c, r m, hB, fun i A w F hF => ?_⟩
  obtain ⟨G, v, hGk, hG, hv, hrel⟩ := hq i A w F hF
  refine ⟨G m, v m, hG m hm, fun a t ht => hv m hm a t ht, fun x hx ψ hψ hb => ?_⟩
  rw [← hGk]
  exact chain_pair hx hs (fun j hj i' => hp j hj i' x hx) hG (fun j hj => hrel j hj x hx) hψ hb k hm le_rfl

end TensorEngine.DyckTracking
