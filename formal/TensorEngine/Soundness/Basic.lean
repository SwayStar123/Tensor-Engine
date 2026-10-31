/- Shared definitions of the Stage 1 proof: the executed MLP's intermediate quantities (init and stepped
   pre-activations, backprop, readout coherence), the facts about the executed network that the proof isolates
   (`DeepInit`, `BackpropInit`, `BackpropDeloc`, `NonDeg`, `Coherence`, `ChangeLower`, `OutChange`: statements, not
   conclusions of `Stage1`), and the layer-index and x* value lemmas. -/
import TensorEngine.OpsReal
import TensorEngine.Soundness.Statement

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (Tight)


/-- Normalised fourth moment (1/w) Σ v⁴ / rms(v)⁴ (0 for v = 0): bounded means delocalised. -/
def kurt {w : ℕ} (v : Fin w → ℝ) : ℝ := ((∑ i, v i ^ 4) / w) / rms v ^ 4

/-- Adam's per-entry gain on a normalised input y: (1/w) Σ y² / (|y| + ε). -/
def adamL (ε : ℝ) {w : ℕ} (y : Fin w → ℝ) : ℝ := (∑ j, y j ^ 2 / (|y j| + ε)) / w

/-- The position of a coordinate in `order k`. -/
def rank {k : ℕ} (i : Coord k) : ℕ := 2 * i.1.val + if i.2 = .sigma then 0 else 1

/-- Hidden weight m (Fin (k-1)) as a layer (Fin (k+1)): m + 1. -/
def hidL {k : ℕ} (m : Fin (k - 1)) : Fin (k + 1) := ⟨m.val + 1, by omega⟩

lemma lt_hidL {k : ℕ} {m : Fin (k - 1)} {l : Fin (k + 1)} (h : l.val ≤ m.val) : l.val < (hidL m).val :=
  Nat.lt_succ_of_le h

lemma eq_hidL {k : ℕ} {m : Fin (k - 1)} {l : Fin (k + 1)} (h : l.val = m.val + 1) : l = hidL m :=
  Fin.ext h

/-- A layer at most `m < k` is not the readout. -/
lemma ne_last_of_le {k m : ℕ} {l : Fin (k + 1)} (hm : m < k) (h : l.val ≤ m) : l ≠ Fin.last k := by
  intro hl
  have := congrArg Fin.val hl
  simp only [Fin.val_last] at this
  omega

/-- The hidden layer index is not the input layer. -/
lemma hidL_ne_zero {k : ℕ} (m : Fin (k - 1)) : hidL m ≠ 0 := by
  simp [hidL, Fin.ext_iff]

/-- The hidden layer index is not the readout layer. -/
lemma hidL_ne_last {k : ℕ} (m : Fin (k - 1)) : hidL m ≠ Fin.last k := by
  have := m.isLt
  simp [hidL, Fin.ext_iff]
  omega

lemma xstar_zero_sigma (k : ℕ) : xstar k (0, .sigma) = 0 := by simp [xstar, xstarQ]

lemma xstar_zero_mu (k : ℕ) : xstar k (0, .mu) = 0 := by simp [xstar, xstarQ]

lemma xstar_hid_sigma {k : ℕ} (m : Fin (k - 1)) : xstar k (hidL m, .sigma) = -1 / 2 := by
  simp [xstar, xstarQ, hidL_ne_zero, hidL_ne_last]

lemma xstar_hid_mu {k : ℕ} (m : Fin (k - 1)) : xstar k (hidL m, .mu) = -1 := by
  simp [xstar, xstarQ, hidL_ne_zero]

lemma xstar_last_mu {k : ℕ} (hk : 1 ≤ k) : xstar k (Fin.last k, .mu) = -1 := by
  have : Fin.last k ≠ 0 := by
    simp [Fin.ext_iff]
    omega
  simp [xstar, xstarQ, this]

lemma xstar_last_sigma {k : ℕ} (hk : 1 ≤ k) : xstar k (Fin.last k, .sigma) = -1 := by
  have : Fin.last k ≠ 0 := by
    simp [Fin.ext_iff]
    omega
  simp [xstar, xstarQ, this]

namespace Setup

variable {k d : ℕ} (S : Setup k d)

/-- Hidden pre-activation m at init. -/
def hInit {n : ℕ} (p : Coord k → ℝ) (z : Par k d n → ℝ) (m : ℕ) : Fin n → ℝ :=
  S.pre (S.init p z) (S.init p z) m

/-- The pre-activation h_j reads only W_in and the hidden weights below j. -/
lemma pre_congr {n : ℕ} {θ θ' : Par k d n → ℝ} (h1 : ∀ a, θ (.inl a) = θ' (.inl a)) {j : ℕ}
    (h2 : ∀ (m : Fin (k - 1)) i l, m.val < j → θ (.inr (.inl (m, i, l))) = θ' (.inr (.inl (m, i, l)))) :
    S.pre θ θ j = S.pre θ' θ' j := by
  induction j with
  | zero =>
    funext i
    simp only [pre, Ops.linear_apply, h1]
  | succ j ih =>
    funext i
    by_cases h : j < k - 1
    · have := ih fun m i l hm => h2 m i l (by omega)
      simp only [pre, h, ↓reduceDIte, Ops.linear_apply, this, h2 ⟨j, h⟩ _ _ (Nat.lt_succ_self j)]
    · simp [pre, h]

/-- The parameters after the step. -/
def θ1 {n : ℕ} (p : Coord k → ℝ) (z : Par k d n → ℝ) : Par k d n → ℝ := S.init p z + S.step p (S.init p z)

/-- Hidden pre-activation m after the step. -/
def hStep {n : ℕ} (p : Coord k → ℝ) (z : Par k d n → ℝ) (m : ℕ) : Fin n → ℝ := S.pre (S.θ1 p z) (S.θ1 p z) m

/-- The output at init. -/
def f0 {n : ℕ} (p : Coord k → ℝ) (z : Par k d n → ℝ) : ℝ := S.out (S.init p z) (S.init p z) 0

/-- The output after the step. -/
def f1 {n : ℕ} (p : Coord k → ℝ) (z : Par k d n → ℝ) : ℝ := S.out (S.θ1 p z) (S.θ1 p z) 0

/-- Readout coherence (1/n) Σ_j Z_out,j Δφ(h_{k-1})_j: W_out Δφ = c n^(σ_out + 1) coh. -/
def coh {n : ℕ} (p : Coord k → ℝ) (z : Par k d n → ℝ) : ℝ :=
  (∑ j, z (.inr (.inr j)) * (S.φ (S.hStep p z (k - 1) j) - S.φ (S.hInit p z (k - 1) j))) / n

/-- ∂f/∂h_m at θ, indexed by the distance r = k - 1 - m from the readout. -/
def bpR {n : ℕ} (θ : Par k d n → ℝ) : ℕ → Fin n → ℝ
  | 0 => fun i => θ (.inr (.inr i)) * deriv S.φ (S.pre θ θ (k - 1) i)
  | r + 1 => fun i =>
    if h : r + 1 < k then
      deriv S.φ (S.pre θ θ (k - 2 - r) i) *
        ∑ j, θ (.inr (.inl (⟨k - 2 - r, by omega⟩, j, i))) * bpR θ r j
    else 0

/-- ∂f/∂h_m at θ (backprop vector). -/
def bp {n : ℕ} (θ : Par k d n → ℝ) (m : ℕ) : Fin n → ℝ := S.bpR θ (k - 1 - m)

/-- ∂f/∂θ_e: (∂f/∂h) times the weight's input. -/
def gradDir {n : ℕ} (θ : Par k d n → ℝ) : Par k d n → ℝ
  | .inl (i, a) => S.bp θ 0 i * S.x a
  | .inr (.inl (m, i, j)) => S.bp θ (m.val + 1) i * S.φ (S.pre θ θ m.val j)
  | .inr (.inr j) => S.φ (S.pre θ θ (k - 1) j)

/-- The same run with the linear loss y ↦ s y (only sign ℓ'(f₀) reaches the non-readout steps). -/
def withLinLoss (s : ℝ) : Setup k d := { S with ℓ := fun y => s * y }

end Setup

/-! ## The isolated facts and the targets -/

/-- Forward init at x*: every activation has RMS ≳ 1 and bounded normalised 4th moment. -/
def DeepInit (k : ℕ) : Prop := ∀ (d : ℕ) (S : Setup k d), Hyp S → ∀ m : Fin k,
  AboveP (law k d) (fun _ z => rms (S.φ ∘ S.hInit (xstar k) z m)) (fun _ _ => 1) ∧
    Tight (law k d) (fun _ z => kurt (S.φ ∘ S.hInit (xstar k) z m))

/-- Backprop at init at x*: n · rms(∂f/∂h_m) ≳ 1 (the upper bound is `bigOP_bp`). -/
def BackpropInit (k : ℕ) : Prop := ∀ (d : ℕ) (S : Setup k d), Hyp S → ∀ m : Fin k,
  AboveP (law k d) (fun n z => n * rms (S.bp (S.init (xstar k) z) m)) (fun _ _ => 1)

/-- Delocalised backprop at init, at every p with x*'s init exponents on layers ≤ m (later ones arbitrary). -/
def BackpropDeloc (k : ℕ) : Prop := ∀ (d : ℕ) (S : Setup k d), Hyp S → ∀ (m : Fin k) (p : Coord k → ℝ),
  (∀ l : Fin (k + 1), l.val ≤ m.val → p (l, .sigma) = xstar k (l, .sigma)) →
    Tight (law k d) (fun _ z => kurt (S.bp (S.init p z) m))

/-- Nondegeneracy at init, exactly: at every width n ≥ 1 and every p, no weight's gradient vanishes and ℓ'(f₀) ≠ 0,
    almost surely. -/
def NonDeg (k : ℕ) : Prop := ∀ (d : ℕ) (S : Setup k d), Hyp S → ∀ n : ℕ, 0 < n → ∀ p : Coord k → ℝ,
  (∀ l : Fin (k + 1), law k d n {z | layerRms (S.grad (S.init p z)) l = 0} = 0) ∧
    law k d n {z | deriv S.ℓ (S.f0 p z) = 0} = 0

/-- The readout's coherent coefficient at x* is bounded away from 0. -/
def Coherence (k : ℕ) : Prop := ∀ (d : ℕ) (S : Setup k d), Hyp S →
  AboveP (law k d) (fun _ z => |S.coh (xstar k) z|) (fun _ _ => 1)

/-- Every hidden activation strictly between the first and the last changes by Θ(1) at x* (the last one follows
    from `Coherence`: `changeLast_of_coherence`). -/
def ChangeLower (k : ℕ) : Prop := ∀ (d : ℕ) (S : Setup k d), Hyp S → ∀ m : Fin k, 0 < m.val ∧ m.val + 1 < k →
  AboveP (law k d) (fun _ z => rms fun i => S.φ (S.hStep (xstar k) z m i) - S.φ (S.hInit (xstar k) z m i))
    (fun _ _ => 1)

/-- The output changes by Θ(1) at x*. -/
def OutChange (k : ℕ) : Prop := ∀ (d : ℕ) (S : Setup k d), Hyp S →
  AboveP (law k d) (fun _ z => |S.f1 (xstar k) z - S.f0 (xstar k) z|) (fun _ _ => 1)

/-- Stage 1 at one depth. -/
def Stage1At (k : ℕ) : Prop :=
  ∀ (d : ℕ) (S : Setup k d), Hyp S →
    EndGoal (mlp S) ∧ LexMax {p | S.Stable p} (order k) (xstar k) ∧
      ∀ l, ThetaP (law k d) (S.gradRms (xstar k) l) (gradExp k l)

/-- Stage 1 at depth one. -/
def Stage1One : Prop := Stage1At 1

/-- A statement that holds with probability one at every width from some point on has probability → 0. -/
lemma tendsto_of_null {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} {E : ∀ n, Set (Ω n)}
    (h : ∀ᶠ n in atTop, μ n (E n) = 0) : Tendsto (fun n => μ n (E n)) atTop (𝓝 0) :=
  tendsto_const_nhds.congr' (h.mono fun _ hn => hn.symm)

namespace NonDeg

variable {k d : ℕ} {S : Setup k d}

/-- Weight l's gradient vanishes with probability → 0. -/
lemma layer_tendsto (hND : NonDeg k) (hS : Hyp S) (p : Coord k → ℝ) (l : Fin (k + 1)) :
    Tendsto (fun n => law k d n {z | layerRms (S.grad (S.init p z)) l = 0}) atTop (𝓝 0) :=
  tendsto_of_null (by filter_upwards [eventually_gt_atTop 0] with n hn using (hND d S hS n hn p).1 l)

/-- ℓ'(f₀) vanishes with probability → 0. -/
lemma loss_tendsto (hND : NonDeg k) (hS : Hyp S) (p : Coord k → ℝ) :
    Tendsto (fun n => law k d n {z | deriv S.ℓ (S.f0 p z) = 0}) atTop (𝓝 0) :=
  tendsto_of_null (by filter_upwards [eventually_gt_atTop 0] with n hn using (hND d S hS n hn p).2)

end NonDeg

end TensorEngine.Soundness
