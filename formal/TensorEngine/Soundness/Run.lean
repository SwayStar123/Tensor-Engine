/- The executed network as a run of its hidden weights' three uses (`Uses`: forward on the init input, transposed on
   the backprop, forward on the moved input): `runTr_freeze` (a use may be frozen at its value in the run), the rank-two
   conditional law's uses and their measurability (`measurable_runTr`). -/
import Mathlib.Basic.Real.Sign
import TensorEngine.Soundness.GaussLayer2
import TensorEngine.Soundness.Resp
import TensorEngine.Proofs.UpdatesBasic

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

section Run

/-- The three uses of a hidden weight: forward on its init input, transposed on the backprop above it, forward on its
    moved input (each may read the earlier inputs). -/
structure Uses (n : ℕ) where
  fw : (Fin n → ℝ) → Fin n → ℝ
  bw : (Fin n → ℝ) → (Fin n → ℝ) → Fin n → ℝ
  fw' : (Fin n → ℝ) → (Fin n → ℝ) → (Fin n → ℝ) → Fin n → ℝ

variable {n : ℕ}

/-- A matrix's uses. -/
def matUses (W : Fin n × Fin n → ℝ) : Uses n where
  fw u i := ∑ j, W (i, j) * u j
  bw _ y j := ∑ i, W (i, j) * y i
  fw' _ _ u' i := ∑ j, W (i, j) * u' j

/-- The rank-two conditional law of a matrix's uses (`gaussLayerT2`), g = (G, η, ζ). -/
def gaussUses (g : Fin 3 → Fin n → ℝ) : Uses n where
  fw u i := Real.sqrt (∑ j, u j ^ 2) * g 0 i
  bw u y := lawVec (unitDir u) (g 0) y (g 1)
  fw' u y u' i := (∑ l, unitDir u l * u' l) * g 0 i + lawVec (unitDir y) (g 1) (perp (unitDir u) u') (g 2) i

/-- Uses frozen at given outputs. -/
def fixUses (a b c : Fin n → ℝ) : Uses n := ⟨fun _ => a, fun _ _ => b, fun _ _ _ => c⟩

variable {k d : ℕ} (S : Setup k d) (Win : Fin n → Fin d → ℝ) (Zo : Fin n → ℝ) (L : Fin (k - 1) → Uses n)

/-- Pre-activations at init (x*: W_in = c Z, hidden c n^-1/2 Z). -/
def runH : ℕ → Fin n → ℝ
  | 0 => fun i => S.c (0, .sigma) * ∑ a, Win i a * S.x a
  | m + 1 => if h : m < k - 1 then fun i =>
      S.c (hidL ⟨m, h⟩, .sigma) * (n : ℝ) ^ xstar k (hidL ⟨m, h⟩, .sigma) * (L ⟨m, h⟩).fw (S.φ ∘ runH m) i
    else 0

/-- The output at init. -/
def runF0 : ℝ :=
  S.c (Fin.last k, .sigma) * (n : ℝ) ^ xstar k (Fin.last k, .sigma) * ∑ j, Zo j * S.φ (runH S Win L (k - 1) j)

/-- ∂f/∂h at init, by distance r from the readout (as `bpR`). -/
def runYR : ℕ → Fin n → ℝ
  | 0 => fun i => S.c (Fin.last k, .sigma) * (n : ℝ) ^ xstar k (Fin.last k, .sigma) * Zo i *
      deriv S.φ (runH S Win L (k - 1) i)
  | r + 1 => if h : r + 1 < k then fun j =>
      S.c (hidL ⟨k - 2 - r, by omega⟩, .sigma) * (n : ℝ) ^ xstar k (hidL ⟨k - 2 - r, by omega⟩, .sigma) *
        deriv S.φ (runH S Win L (k - 2 - r) j) *
          (L ⟨k - 2 - r, by omega⟩).bw (S.φ ∘ runH S Win L (k - 2 - r)) (runYR r) j
    else 0

/-- ∂f/∂h_m at init. -/
def runY (m : ℕ) : Fin n → ℝ := runYR S Win Zo L (k - 1 - m)

/-- Pre-activations after the step, at the loss sign σ. -/
def runH' (σ : ℝ) : ℕ → Fin n → ℝ
  | 0 => fun i => runH S Win L 0 i - σ * S.lamK (runY S Win Zo L 0 i / rms (runY S Win Zo L 0))
  | m + 1 => if h : m < k - 1 then fun i =>
      S.c (hidL ⟨m, h⟩, .sigma) * (n : ℝ) ^ xstar k (hidL ⟨m, h⟩, .sigma) *
          (L ⟨m, h⟩).fw' (S.φ ∘ runH S Win L m) (runY S Win Zo L (m + 1)) (S.φ ∘ runH' σ m) i -
        S.c (hidL ⟨m, h⟩, .mu) * ((∑ j, S.dnK (σ * (runY S Win Zo L (m + 1) i / rms (runY S Win Zo L (m + 1))) *
          (S.φ (runH S Win L m j) / rms (S.φ ∘ runH S Win L m))) * S.φ (runH' σ m j)) / n)
    else 0

/-- What the targets read: ((h, y, h'), (Z_out, ℓ'(f₀))). -/
abbrev Tr (k n : ℕ) := ((Fin k → Fin n → ℝ) × (Fin k → Fin n → ℝ) × (Fin k → Fin n → ℝ)) × ((Fin n → ℝ) × ℝ)

def runTr : Tr k n :=
  ((fun m => runH S Win L m, fun m => runY S Win Zo L m,
      fun m => runH' S Win Zo L (Real.sign (deriv S.ℓ (runF0 S Win Zo L))) m),
    (Zo, deriv S.ℓ (runF0 S Win Zo L)))

/-- The backprop above weight j with its `fw` output frozen at `a`. -/
def frzY (j : Fin (k - 1)) (a : Fin n → ℝ) : Fin n → ℝ :=
  runY S Win Zo (Function.update L j (fixUses a 0 0)) (j.val + 1)

/-- The moved input of weight j with its `fw`, `bw` outputs frozen at `a`, `b`. -/
def frzU (j : Fin (k - 1)) (a b : Fin n → ℝ) : Fin n → ℝ :=
  S.φ ∘ runH' S Win Zo (Function.update L j (fixUses a b 0))
    (Real.sign (deriv S.ℓ (runF0 S Win Zo (Function.update L j (fixUses a b 0))))) j.val

/-- The pre-activation recursion above hidden weight `w`. -/
lemma runH_succ (w : Fin (k - 1)) : runH S Win L (w.val + 1) = fun i =>
    S.c (hidL w, .sigma) * (n : ℝ) ^ xstar k (hidL w, .sigma) * (L w).fw (S.φ ∘ runH S Win L w.val) i := by
  simp only [runH, w.isLt, ↓reduceDIte, Fin.eta]

/-- The backprop recursion through hidden weight `w`, by distance from the readout. -/
lemma runYR_succ (w : Fin (k - 1)) {r : ℕ} (h : w.val + r + 2 = k) :
    runYR S Win Zo L (r + 1) = fun j => S.c (hidL w, .sigma) * (n : ℝ) ^ xstar k (hidL w, .sigma) *
      deriv S.φ (runH S Win L w.val j) * (L w).bw (S.φ ∘ runH S Win L w.val) (runYR S Win Zo L r) j := by
  have h3 : r + 1 < k := by omega
  have h2 : k - 2 - r = w.val := by omega
  simp only [runYR, h3, ↓reduceDIte, h2, Fin.eta]

/-- The stepped pre-activation recursion above hidden weight `w`. -/
lemma runH'_succ (σ : ℝ) (w : Fin (k - 1)) : runH' S Win Zo L σ (w.val + 1) = fun i =>
    S.c (hidL w, .sigma) * (n : ℝ) ^ xstar k (hidL w, .sigma) *
        (L w).fw' (S.φ ∘ runH S Win L w.val) (runY S Win Zo L (w.val + 1)) (S.φ ∘ runH' S Win Zo L σ w.val) i -
      S.c (hidL w, .mu) * ((∑ j, S.dnK (σ * (runY S Win Zo L (w.val + 1) i / rms (runY S Win Zo L (w.val + 1))) *
        (S.φ (runH S Win L w.val j) / rms (S.φ ∘ runH S Win L w.val))) * S.φ (runH' S Win Zo L σ w.val j)) / n) := by
  simp only [runH', w.isLt, ↓reduceDIte, Fin.eta]

/-- The backprop at the last hidden layer. -/
lemma runY_top (_hk : 1 ≤ k) : runY S Win Zo L (k - 1) = fun i => S.c (Fin.last k, .sigma) *
    (n : ℝ) ^ xstar k (Fin.last k, .sigma) * Zo i * deriv S.φ (runH S Win L (k - 1) i) := by
  simp [runY, runYR]

/-- The backprop recursion in layer order. -/
lemma runY_hid (m : Fin (k - 1)) : runY S Win Zo L m.val = fun j =>
    S.c (hidL m, .sigma) * (n : ℝ) ^ xstar k (hidL m, .sigma) * deriv S.φ (runH S Win L m.val j) *
      (L m).bw (S.φ ∘ runH S Win L m.val) (runY S Win Zo L (m.val + 1)) j := by
  have hm := m.isLt
  have h1 : k - 1 - m.val = (k - 2 - m.val) + 1 := by omega
  have h2 : k - 1 - (m.val + 1) = k - 2 - m.val := by omega
  rw [runY, h1, runYR_succ S Win Zo L m (r := k - 2 - m.val) (by omega), runY, h2]

/-- Runs whose weights below `M` agree on the run's inputs agree up to `M`. -/
private lemma runH_congr {L1 L2 : Fin (k - 1) → Uses n} (M : ℕ)
    (h : ∀ w : Fin (k - 1), w.val < M →
      (L1 w).fw (S.φ ∘ runH S Win L2 w.val) = (L2 w).fw (S.φ ∘ runH S Win L2 w.val)) :
    ∀ m ≤ M, runH S Win L1 m = runH S Win L2 m := by
  intro m
  induction m with
  | zero =>
    intro _
    simp [runH]
  | succ m ih =>
    intro hm
    by_cases hk : m < k - 1
    · have e1 := runH_succ S Win L1 ⟨m, hk⟩
      have e2 := runH_succ S Win L2 ⟨m, hk⟩
      have hw := h ⟨m, hk⟩ (by simpa using hm)
      simp only at e1 e2 hw
      rw [e1, e2, ih (by omega), hw]
    · simp [runH, hk]

/-- Weight j's input does not read weight j or above. -/
lemma runH_update (j : Fin (k - 1)) (U : Uses n) {m : ℕ} (hm : m ≤ j.val) :
    runH S Win (Function.update L j U) m = runH S Win L m :=
  runH_congr S Win j.val (fun w hw => by
    rw [Function.update_of_ne (fun h => by simp [h] at hw)]) m hm

/-- Backprops agree if the weights they use agree on the run's inputs. -/
private lemma runYR_congr {L1 L2 : Fin (k - 1) → Uses n} (hH : ∀ m, runH S Win L1 m = runH S Win L2 m) (r : ℕ)
    (h : ∀ w : Fin (k - 1), k - 1 ≤ w.val + r →
      (L1 w).bw (S.φ ∘ runH S Win L2 w.val) (runYR S Win Zo L2 (k - 2 - w.val)) =
        (L2 w).bw (S.φ ∘ runH S Win L2 w.val) (runYR S Win Zo L2 (k - 2 - w.val))) :
    runYR S Win Zo L1 r = runYR S Win Zo L2 r := by
  induction r with
  | zero => simp [runYR, hH]
  | succ r ih =>
    by_cases hr : r + 1 < k
    · obtain ⟨w, hw⟩ : ∃ w : Fin (k - 1), w.val = k - 2 - r := ⟨⟨k - 2 - r, by omega⟩, rfl⟩
      have hw' : w.val + r + 2 = k := by omega
      have e : k - 2 - w.val = r := by omega
      have hwr := h w (by omega)
      rw [e] at hwr
      have ih' := ih fun w' hw' => h w' (by omega)
      rw [runYR_succ S Win Zo L1 w hw', runYR_succ S Win Zo L2 w hw']
      simp only [hH, ih']
      rw [hwr]
    · simp [runYR, hr]

/-- Stepped pre-activations agree if the weights below `M` agree on the run's inputs. -/
private lemma runH'_congr {L1 L2 : Fin (k - 1) → Uses n} (hH : ∀ m, runH S Win L1 m = runH S Win L2 m)
    (hY : ∀ m, runY S Win Zo L1 m = runY S Win Zo L2 m) (σ : ℝ) (M : ℕ)
    (h : ∀ w : Fin (k - 1), w.val < M →
      (L1 w).fw' (S.φ ∘ runH S Win L2 w.val) (runY S Win Zo L2 (w.val + 1)) (S.φ ∘ runH' S Win Zo L2 σ w.val) =
        (L2 w).fw' (S.φ ∘ runH S Win L2 w.val) (runY S Win Zo L2 (w.val + 1))
          (S.φ ∘ runH' S Win Zo L2 σ w.val)) :
    ∀ m ≤ M, runH' S Win Zo L1 σ m = runH' S Win Zo L2 σ m := by
  intro m
  induction m with
  | zero =>
    intro _
    simp [runH', hH, hY]
  | succ m ih =>
    intro hm
    by_cases hk : m < k - 1
    · have e1 := runH'_succ S Win Zo L1 σ ⟨m, hk⟩
      have e2 := runH'_succ S Win Zo L2 σ ⟨m, hk⟩
      have hw := h ⟨m, hk⟩ (by simpa using hm)
      simp only at e1 e2 hw
      have ih' := ih (by omega)
      rw [e1, e2]
      funext i
      simp only [hH, hY, ih']
      rw [hw]
    · simp [runH', hk]

/-- Traces agree if their runs agree. -/
private lemma runTr_congr {L1 L2 : Fin (k - 1) → Uses n} (hH : ∀ m, runH S Win L1 m = runH S Win L2 m)
    (hY : ∀ m, runY S Win Zo L1 m = runY S Win Zo L2 m)
    (hH' : ∀ m, runH' S Win Zo L1 (Real.sign (deriv S.ℓ (runF0 S Win Zo L2))) m =
      runH' S Win Zo L2 (Real.sign (deriv S.ℓ (runF0 S Win Zo L2))) m) : runTr S Win Zo L1 = runTr S Win Zo L2 := by
  have hF : runF0 S Win Zo L1 = runF0 S Win Zo L2 := by simp [runF0, hH]
  simp only [runTr, hF, hH, hY, hH']

section Freeze

variable (j : Fin (k - 1)) (U : Uses n)

/-- Only the `fw` output of weight `j` on its input enters the init pre-activations. -/
private lemma runH_fw (V : Uses n) (h : V.fw (S.φ ∘ runH S Win L j.val) = U.fw (S.φ ∘ runH S Win L j.val))
    (m : ℕ) :
    runH S Win (Function.update L j V) m = runH S Win (Function.update L j U) m := by
  refine runH_congr S Win m (fun w _ => ?_) m le_rfl
  by_cases hw : w = j
  · subst hw
    simp only [Function.update_self, runH_update S Win L w U le_rfl]
    exact h
  · simp only [Function.update_of_ne hw]

/-- Only the `bw` output of weight `j` at the run's backprop enters the backprop. -/
private lemma runY_congr {V₁ V₂ : Uses n} (hH : ∀ m, runH S Win (Function.update L j V₁) m =
      runH S Win (Function.update L j V₂) m) (m : ℕ)
    (h : ∀ w : Fin (k - 1), k - 1 ≤ w.val + (k - 1 - m) → w = j →
      (V₁.bw (S.φ ∘ runH S Win (Function.update L j V₂) w.val)
          (runYR S Win Zo (Function.update L j V₂) (k - 2 - w.val)) =
        V₂.bw (S.φ ∘ runH S Win (Function.update L j V₂) w.val)
          (runYR S Win Zo (Function.update L j V₂) (k - 2 - w.val)))) :
    runY S Win Zo (Function.update L j V₁) m = runY S Win Zo (Function.update L j V₂) m := by
  refine runYR_congr S Win Zo hH _ fun w hw => ?_
  by_cases hwj : w = j
  · subst hwj
    simpa only [Function.update_self] using h w hw rfl
  · simp only [Function.update_of_ne hwj]

end Freeze

lemma runTr_freeze (j : Fin (k - 1)) (U : Uses n) :
    runTr S Win Zo (Function.update L j U) = runTr S Win Zo (Function.update L j
      (fixUses (U.fw (S.φ ∘ runH S Win L j.val))
        (U.bw (S.φ ∘ runH S Win L j.val) (frzY S Win Zo L j (U.fw (S.φ ∘ runH S Win L j.val))))
        (U.fw' (S.φ ∘ runH S Win L j.val) (frzY S Win Zo L j (U.fw (S.φ ∘ runH S Win L j.val)))
          (frzU S Win Zo L j (U.fw (S.φ ∘ runH S Win L j.val))
            (U.bw (S.φ ∘ runH S Win L j.val) (frzY S Win Zo L j (U.fw (S.φ ∘ runH S Win L j.val)))))))) := by
  symm
  have hj := j.isLt
  obtain ⟨a, ha⟩ : ∃ a, a = U.fw (S.φ ∘ runH S Win L j.val) := ⟨_, rfl⟩
  rw [← ha]
  obtain ⟨b, hb⟩ : ∃ b, b = U.bw (S.φ ∘ runH S Win L j.val) (frzY S Win Zo L j a) := ⟨_, rfl⟩
  rw [← hb]
  obtain ⟨c, hc⟩ : ∃ c, c = U.fw' (S.φ ∘ runH S Win L j.val) (frzY S Win Zo L j a) (frzU S Win Zo L j a b) :=
    ⟨_, rfl⟩
  rw [← hc]
  have hH : ∀ b c m, runH S Win (Function.update L j (fixUses a b c)) m = runH S Win (Function.update L j U) m :=
    fun b c m => runH_fw S Win L j U _ ha m
  have hY1 : frzY S Win Zo L j a = runY S Win Zo (Function.update L j U) (j.val + 1) :=
    runY_congr S Win Zo L j (hH 0 0) _ fun w hw hwj => by
      exfalso
      rw [hwj] at hw
      omega
  have hY3 : ∀ c m, runY S Win Zo (Function.update L j (fixUses a b c)) m =
      runY S Win Zo (Function.update L j U) m := by
    intro c m
    refine runY_congr S Win Zo L j (hH b c) m fun w _ hwj => ?_
    rw [hwj]
    show b = _
    have e : k - 1 - (j.val + 1) = k - 2 - j.val := by omega
    rw [hb, hY1, runH_update S Win L j U le_rfl, runY, e]
  have hF0 : ∀ c, runF0 S Win Zo (Function.update L j (fixUses a b c)) = runF0 S Win Zo (Function.update L j U) :=
    fun c => by simp only [runF0, hH b c]
  have hU5 : frzU S Win Zo L j a b = S.φ ∘ runH' S Win Zo (Function.update L j U)
      (Real.sign (deriv S.ℓ (runF0 S Win Zo (Function.update L j U)))) j.val := by
    unfold frzU
    rw [hF0 0]
    refine congrArg (S.φ ∘ ·) (runH'_congr S Win Zo (hH b 0) (hY3 0) _ j.val (fun w hw => ?_) j.val le_rfl)
    have hne : w ≠ j := fun h => by simp [h] at hw
    simp only [Function.update_of_ne hne]
  refine runTr_congr S Win Zo (hH b c) (hY3 c) fun m => ?_
  refine runH'_congr S Win Zo (hH b c) (hY3 c) _ m (fun w _ => ?_) m le_rfl
  by_cases hw : w = j
  · rw [hw]
    simp only [Function.update_self]
    show c = _
    rw [hc, hY1, hU5, runH_update S Win L j U le_rfl]
  · simp only [Function.update_of_ne hw]

/-- A family of uses jointly measurable in the point and the inputs. -/
def MeasUses {Ω' : Type*} [MeasurableSpace Ω'] (U : Ω' → Uses n) : Prop :=
  Measurable (fun p : Ω' × (Fin n → ℝ) => (U p.1).fw p.2) ∧
    Measurable (fun p : Ω' × (Fin n → ℝ) × (Fin n → ℝ) => (U p.1).bw p.2.1 p.2.2) ∧
      Measurable (fun p : Ω' × (Fin n → ℝ) × (Fin n → ℝ) × (Fin n → ℝ) => (U p.1).fw' p.2.1 p.2.2.1 p.2.2.2)

/-- A unit direction of a measurable vector is measurable. -/
private lemma measurable_unitDir' {α : Type*} [MeasurableSpace α] {a : α → Fin n → ℝ} (ha : Measurable a) :
    Measurable fun x => unitDir (a x) :=
  measurable_pi_iff.2 (measurable_unitDir fun i => (measurable_pi_apply i).comp ha)

/-- A matrix's uses are measurable in the matrix. -/
lemma measUses_mat {Ω' : Type*} [MeasurableSpace Ω'] {W : Ω' → Fin n × Fin n → ℝ} (hW : Measurable W) :
    MeasUses fun ω => matUses (W ω) := by
  have hw : ∀ i j, Measurable fun ω => W ω (i, j) := fun i j => (measurable_pi_apply (i, j)).comp hW
  refine ⟨measurable_pi_iff.2 fun i => ?_, measurable_pi_iff.2 fun j => ?_, measurable_pi_iff.2 fun i => ?_⟩
  · show Measurable fun p : Ω' × (Fin n → ℝ) => ∑ j, W p.1 (i, j) * p.2 j
    exact Finset.measurable_sum _ fun j _ =>
      ((hw i j).comp measurable_fst).mul ((measurable_pi_apply j).comp measurable_snd)
  · show Measurable fun p : Ω' × (Fin n → ℝ) × (Fin n → ℝ) => ∑ i, W p.1 (i, j) * p.2.2 i
    exact Finset.measurable_sum _ fun i _ =>
      ((hw i j).comp measurable_fst).mul ((measurable_pi_apply i).comp (measurable_snd.comp measurable_snd))
  · show Measurable fun p : Ω' × (Fin n → ℝ) × (Fin n → ℝ) × (Fin n → ℝ) => ∑ j, W p.1 (i, j) * p.2.2.2 j
    exact Finset.measurable_sum _ fun j _ => ((hw i j).comp measurable_fst).mul
      ((measurable_pi_apply j).comp (measurable_snd.comp (measurable_snd.comp measurable_snd)))

/-- The rank-two uses are measurable in `g`. -/
lemma measUses_gauss {Ω' : Type*} [MeasurableSpace Ω'] {g : Ω' → Fin 3 → Fin n → ℝ} (hg : Measurable g) :
    MeasUses fun ω => gaussUses (g ω) := by
  have hgi : ∀ (c : Fin 3) (i : Fin n), Measurable fun ω => g ω c i := fun c i =>
    (measurable_pi_apply i).comp ((measurable_pi_apply c).comp hg)
  have hgv : ∀ c, Measurable fun ω => g ω c := fun c => measurable_pi_iff.2 (hgi c)
  have h1 : Measurable fun p : Ω' × (Fin n → ℝ) × (Fin n → ℝ) × (Fin n → ℝ) => p.2.1 :=
    measurable_fst.comp measurable_snd
  have h2 : Measurable fun p : Ω' × (Fin n → ℝ) × (Fin n → ℝ) × (Fin n → ℝ) => p.2.2.1 :=
    measurable_fst.comp (measurable_snd.comp measurable_snd)
  have h3 : Measurable fun p : Ω' × (Fin n → ℝ) × (Fin n → ℝ) × (Fin n → ℝ) => p.2.2.2 :=
    measurable_snd.comp (measurable_snd.comp measurable_snd)
  refine ⟨?_, ?_, ?_⟩
  · refine measurable_pi_iff.2 fun i => ?_
    show Measurable fun p : Ω' × (Fin n → ℝ) => Real.sqrt (∑ j, p.2 j ^ 2) * g p.1 0 i
    have : ∀ j, Measurable fun p : Ω' × (Fin n → ℝ) => p.2 j := fun j =>
      (measurable_pi_apply j).comp measurable_snd
    exact (Finset.measurable_sum _ fun j _ => (this j).pow_const 2).sqrt.mul ((hgi 0 i).comp measurable_fst)
  · show Measurable fun p : Ω' × (Fin n → ℝ) × (Fin n → ℝ) =>
      lawVec (unitDir p.2.1) (g p.1 0) p.2.2 (g p.1 1)
    exact measurable_lawVec (measurable_unitDir' (a := fun p : Ω' × (Fin n → ℝ) × (Fin n → ℝ) => p.2.1)
      (measurable_fst.comp measurable_snd)) ((hgv 0).comp measurable_fst) (measurable_snd.comp measurable_snd)
      ((hgv 1).comp measurable_fst)
  · refine measurable_pi_iff.2 fun i => ?_
    show Measurable fun p : Ω' × (Fin n → ℝ) × (Fin n → ℝ) × (Fin n → ℝ) =>
      (∑ l, unitDir p.2.1 l * p.2.2.2 l) * g p.1 0 i +
        lawVec (unitDir p.2.2.1) (g p.1 1) (perp (unitDir p.2.1) p.2.2.2) (g p.1 2) i
    have hu := measurable_unitDir' h1
    refine (Finset.measurable_sum _ fun l _ => ((measurable_pi_apply l).comp hu).mul
      ((measurable_pi_apply l).comp h3)).mul ((hgi 0 i).comp measurable_fst) |>.add ?_
    exact (measurable_pi_apply i).comp (measurable_lawVec (measurable_unitDir' h2)
      ((hgv 1).comp measurable_fst) (measurable_perp hu h3) ((hgv 2).comp measurable_fst))

/-- Frozen uses are measurable in their outputs. -/
lemma measUses_fix {Ω' : Type*} [MeasurableSpace Ω'] {a b c : Ω' → Fin n → ℝ} (ha : Measurable a)
    (hb : Measurable b) (hc : Measurable c) : MeasUses fun ω => fixUses (a ω) (b ω) (c ω) :=
  ⟨ha.comp measurable_fst, hb.comp measurable_fst, hc.comp measurable_fst⟩

variable {S} in
/-- The trace is measurable in the first-layer weights, the readout and the uses. -/
lemma measurable_runTr (hS : Hyp S) {Ω' : Type*} [MeasurableSpace Ω'] {Wi : Ω' → Fin n → Fin d → ℝ}
    {Z : Ω' → Fin n → ℝ} {U : Ω' → Fin (k - 1) → Uses n} (hWi : Measurable Wi) (hZ : Measurable Z)
    (hU : ∀ m, MeasUses fun ω => U ω m) : Measurable fun ω => runTr S (Wi ω) (Z ω) (U ω) := by
  have hφ : Measurable S.φ := hS.smooth.continuous.measurable
  have hφ' : Measurable (deriv S.φ) := (hS.smooth.continuous_deriv le_rfl).measurable
  have hℓ' : Measurable (deriv S.ℓ) := (hS.loss.continuous_deriv le_rfl).measurable
  have hlam : Measurable S.lamK := (lamK_lip S hS).choose_spec.continuous.measurable
  have hdn : Measurable S.dnK := (dnK_lip S hS).choose_spec.continuous.measurable
  have hap : ∀ {f : Ω' → Fin n → ℝ} (i : Fin n), Measurable f → Measurable fun ω => f ω i := fun i hf =>
    (measurable_pi_apply i).comp hf
  have hcomp : ∀ {f : Ω' → Fin n → ℝ}, Measurable f → Measurable fun ω => S.φ ∘ f ω := fun hf =>
    measurable_pi_iff.2 fun i => hφ.comp (hap i hf)
  have hH : ∀ m, Measurable fun ω => runH S (Wi ω) (U ω) m := by
    intro m
    induction m with
    | zero =>
      refine measurable_pi_iff.2 fun i => ?_
      simp only [runH]
      exact (Finset.measurable_sum _ fun a _ =>
        ((measurable_pi_apply a).comp ((measurable_pi_apply i).comp hWi)).mul_const _).const_mul _
    | succ m ih =>
      by_cases h : m < k - 1
      · have hf := (hU ⟨m, h⟩).1.comp (measurable_id.prodMk (hcomp ih))
        simp only [runH, h, ↓reduceDIte]
        exact measurable_pi_iff.2 fun i => (hap i hf).const_mul _
      · simp [runH, h]
  have hF0 : Measurable fun ω => runF0 S (Wi ω) (Z ω) (U ω) :=
    (Finset.measurable_sum _ fun j _ => (hap j hZ).mul (hφ.comp (hap j (hH (k - 1))))).const_mul _
  have hYR : ∀ r, Measurable fun ω => runYR S (Wi ω) (Z ω) (U ω) r := by
    intro r
    induction r with
    | zero =>
      refine measurable_pi_iff.2 fun i => ?_
      simp only [runYR]
      exact ((hap i hZ).const_mul _).mul (hφ'.comp (hap i (hH (k - 1))))
    | succ r ih =>
      by_cases h : r + 1 < k
      · have hb := (hU ⟨k - 2 - r, by omega⟩).2.1.comp
          (measurable_id.prodMk ((hcomp (hH (k - 2 - r))).prodMk ih))
        simp only [runYR, h, ↓reduceDIte]
        exact measurable_pi_iff.2 fun j => ((hφ'.comp (hap j (hH (k - 2 - r)))).const_mul _).mul (hap j hb)
      · simp [runYR, h]
  have hY : ∀ m, Measurable fun ω => runY S (Wi ω) (Z ω) (U ω) m := fun m => hYR (k - 1 - m)
  have hσ : Measurable fun ω => Real.sign (deriv S.ℓ (runF0 S (Wi ω) (Z ω) (U ω))) :=
    Updates.measurable_real_sign.comp (hℓ'.comp hF0)
  have hH' : ∀ (σ : Ω' → ℝ), Measurable σ →
      ∀ m, Measurable fun ω => runH' S (Wi ω) (Z ω) (U ω) (σ ω) m := by
    intro σ hσ m
    induction m with
    | zero =>
      refine measurable_pi_iff.2 fun i => ?_
      simp only [runH']
      exact (hap i (hH 0)).sub (hσ.mul (hlam.comp ((hap i (hY 0)).div (measurable_rms fun i => hap i (hY 0)))))
    | succ m ih =>
      by_cases h : m < k - 1
      · have hf := (hU ⟨m, h⟩).2.2.comp
          (measurable_id.prodMk ((hcomp (hH m)).prodMk ((hY (m + 1)).prodMk (hcomp ih))))
        simp only [runH', h, ↓reduceDIte]
        refine measurable_pi_iff.2 fun i => ((hap i hf).const_mul _).sub
          (((Finset.measurable_sum _ fun j _ => ?_).div_const _).const_mul _)
        exact (hdn.comp ((hσ.mul ((hap i (hY (m + 1))).div (measurable_rms fun i => hap i (hY (m + 1))))).mul
          ((hφ.comp (hap j (hH m))).div (measurable_rms fun i => hφ.comp (hap i (hH m)))))).mul
          (hφ.comp (hap j ih))
      · simp [runH', h]
  refine Measurable.prodMk (Measurable.prodMk (measurable_pi_iff.2 fun m : Fin k => hH m)
    (Measurable.prodMk (measurable_pi_iff.2 fun m : Fin k => hY m)
      (measurable_pi_iff.2 fun m : Fin k => hH' _ hσ m))) (hZ.prodMk (hℓ'.comp hF0))

end Run

end TensorEngine.Soundness
