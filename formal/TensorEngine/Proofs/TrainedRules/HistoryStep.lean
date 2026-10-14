/- GENERIC lemmas for training-history witnesses, part 2: steps built from the executed optimizers' directions
   (formalization round 5; independent of the MLP, reusable by other areas' witnesses).

   `adamStep L ... g t η` is the layer L with its step and grown part REPLACED by Adam's: ΔW = -η_t adamDir(g) and
   G = -Σ_{1 ≤ s < t} η_s adamDir_s(g), g an arbitrary family of measurable gradient sequences (e.g. the backprop
   gradient at init, as in `WitnessHist`); `muonStep` likewise with `Ops.orthogonalise` of arbitrary measurable
   matrices. The lemmas show: the layer is Adam's / Muon's in the sense of `AdamLayer` / `MuonLayer` (the form the
   natural theorems take), its step and grown part are measurable (`measurable_adamDir`, `measurable_orthogonalise`) and
   bounded entrywise for EVERY draw (`abs_adamDir_le`; Muon: every entry of a matrix of operator norm at most 1.21 is
   at most 1.21), hence satisfy `HistLayer` (History.lean), and truncation to a measurable event keeps `HistLayer`
   (`HistLayer.trunc`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedRules.History
import TensorEngine.Proofs.TrainedRules.Natural
import TensorEngine.Proofs.UpdateActions.AdamClaims
import TensorEngine.Proofs.UpdateActions.NewtonSchulz

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained.History

open Exp TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

/-! ### Adam -/

section AdamGen

variable {Ω : Type*} [MeasurableSpace Ω]

/-- Adam's executed direction is a measurable function of the draw when each gradient of the sequence is. -/
theorem measurable_adamDir (b1 b2 ε : ℝ) (g : Ω → ℕ → ℝ) (hg : ∀ s, Measurable fun ω => g ω s) (t : ℕ) :
    Measurable fun ω => Actions.adamDir b1 b2 ε (g ω) t := by
  have h1 : ∀ t, Measurable fun ω => Actions.mom1 b1 (g ω) t := by
    intro t
    induction t with
    | zero => exact measurable_const
    | succ t ih =>
      show Measurable fun ω => b1 * Actions.mom1 b1 (g ω) t + (1 - b1) * g ω t
      exact (ih.const_mul b1).add ((hg t).const_mul _)
  have h2 : ∀ t, Measurable fun ω => Actions.mom2 b2 (g ω) t := by
    intro t
    induction t with
    | zero => exact measurable_const
    | succ t ih =>
      show Measurable fun ω => b2 * Actions.mom2 b2 (g ω) t + (1 - b2) * g ω t ^ 2
      exact (ih.const_mul b2).add (((hg t).pow_const 2).const_mul _)
  unfold Actions.adamDir
  exact ((h1 t).div_const _).div ((((h2 t).div_const _).sqrt).add_const ε)

end AdamGen

section AdamLay

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {m nn : ℝ → ℕ}

/-- The layer with its step and grown part replaced by Adam's executed ones. -/
noncomputable def adamStep (L : LinLayer Ω m nn) (b1 b2 ε : ℝ)
    (g : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℕ → ℝ) (t : ℕ) (η : ℕ → ℝ → ℝ) : LinLayer Ω m nn :=
  { L with
    G := fun N ω i j => -∑ s ∈ Finset.Ico 1 t, η s N * Actions.adamDir b1 b2 ε (g N ω i j) s
    ΔW := fun N ω i j => -(η t N) * Actions.adamDir b1 b2 ε (g N ω i j) t }

theorem adamStep_adamLayer (L : LinLayer Ω m nn) {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1)
    (hε : 0 ≤ ε) (g : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℕ → ℝ)
    (hg : ∀ N i j s, Measurable fun ω => g N ω i j s) (t : ℕ) (ht : 1 ≤ t) (η : ℕ → ℝ → ℝ) (ηm : ℝ → ℝ)
    (hη : ∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N) {μ gr : Exp}
    (hmu : Upper A r (fun N => ηm N ^ 2) μ) (hgr : Upper A r (fun N => ηm N ^ 2) gr) :
    AdamLayer (adamStep L b1 b2 ε g t η) A r μ gr := by
  refine ⟨b1, b2, ε, g, t, η, ηm, hb1, hb, hb2, hε, ht, hη, fun _ _ _ _ => rfl, fun _ _ _ _ => rfl,
    fun N i j => ?_, fun N i j => ?_, hmu, hgr⟩
  · exact (measurable_const.mul (measurable_adamDir b1 b2 ε (fun ω => g N ω i j) (hg N i j) t)).aestronglyMeasurable
  · exact (Finset.measurable_sum _ fun s _ =>
      measurable_const.mul (measurable_adamDir b1 b2 ε (fun ω => g N ω i j) (hg N i j) s)).neg.aestronglyMeasurable

/-- The Adam step and grown part are bounded entrywise for every draw (by `adamBound`, whatever the gradients). -/
theorem adamStep_bounds (L : LinLayer Ω m nn) {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2) (hb2 : b2 < 1)
    (hε : 0 ≤ ε) (g : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℕ → ℝ) (t : ℕ) (η : ℕ → ℝ → ℝ) (ηm : ℝ → ℝ)
    (hη : ∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N) (N : ℝ) (ω : Ω N) (i : Fin (m N)) (j : Fin (nn N))
    (ht : 1 ≤ t) :
    |(adamStep L b1 b2 ε g t η).ΔW N ω i j| ≤ ηm N * Actions.adamBound b1 b2 ∧
    |(adamStep L b1 b2 ε g t η).G N ω i j| ≤ ((Finset.Ico 1 t).card : ℝ) * (ηm N * Actions.adamBound b1 b2) := by
  have hd : ∀ s, |Actions.adamDir b1 b2 ε (g N ω i j) s| ≤ Actions.adamBound b1 b2 := fun s =>
    Actions.abs_adamDir_le hb1 hb hb2 hε _ s
  have hB0 : 0 ≤ Actions.adamBound b1 b2 := Actions.adamBound_nonneg hb1 hb hb2
  refine ⟨?_, ?_⟩
  · show |-(η t N) * Actions.adamDir b1 b2 ε (g N ω i j) t| ≤ _
    rw [abs_mul, abs_neg]
    exact mul_le_mul (hη t ht le_rfl N) (hd t) (abs_nonneg _) ((abs_nonneg _).trans (hη t ht le_rfl N))
  · show |-∑ s ∈ Finset.Ico 1 t, η s N * Actions.adamDir b1 b2 ε (g N ω i j) s| ≤ _
    rw [abs_neg]
    calc |∑ s ∈ Finset.Ico 1 t, η s N * Actions.adamDir b1 b2 ε (g N ω i j) s|
        ≤ ∑ s ∈ Finset.Ico 1 t, |η s N * Actions.adamDir b1 b2 ε (g N ω i j) s| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _s ∈ Finset.Ico 1 t, ηm N * Actions.adamBound b1 b2 := Finset.sum_le_sum fun s hs => by
          obtain ⟨h1, h2⟩ := Finset.mem_Ico.1 hs
          rw [abs_mul]
          exact mul_le_mul (hη s h1 h2.le N) (hd s) (abs_nonneg _) ((abs_nonneg _).trans (hη s h1 h2.le N))
      _ = _ := by rw [Finset.sum_const, nsmul_eq_mul]

/-- **An Adam-stepped layer satisfies the history hypotheses** (measurable, bounded step and grown part), given the
    init matrix's measurability and its bound on E. -/
theorem adamStep_hist {E : ∀ N, Set (Ω N)} (L : LinLayer Ω m nn) {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb : b1 ^ 2 < b2)
    (hb2 : b2 < 1) (hε : 0 ≤ ε) (g : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℕ → ℝ)
    (hg : ∀ N i j s, Measurable fun ω => g N ω i j s) (t : ℕ) (ht : 1 ≤ t) (η : ℕ → ℝ → ℝ) (ηm : ℝ → ℝ)
    (hη : ∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N)
    (hW0m : ∀ N i j, AEStronglyMeasurable (fun ω => L.W0 N i j ω) volume)
    (hW0b : ∀ N, ∃ B, ∀ ω ∈ E N, ∀ i j, |L.W0 N i j ω| ≤ B) :
    HistLayer (adamStep L b1 b2 ε g t η) E := by
  refine ⟨hW0m, hW0b, fun N i j => ?_, fun N => ?_, fun N i j => ?_, fun N => ?_⟩
  · exact (Finset.measurable_sum _ fun s _ =>
      measurable_const.mul (measurable_adamDir b1 b2 ε (fun ω => g N ω i j) (hg N i j) s)).neg.aestronglyMeasurable
  · exact ⟨_, fun ω i j => (adamStep_bounds L hb1 hb hb2 hε g t η ηm hη N ω i j ht).2⟩
  · exact (measurable_const.mul (measurable_adamDir b1 b2 ε (fun ω => g N ω i j) (hg N i j) t)).aestronglyMeasurable
  · exact ⟨_, fun ω i j => (adamStep_bounds L hb1 hb hb2 hε g t η ηm hη N ω i j ht).1⟩

end AdamLay

/-! ### Muon -/

section MuonGen

variable {Ω : Type*} [MeasurableSpace Ω]

/-- Entrywise measurability of a matrix-valued function. -/
def EntryMeas {p q : ℕ} (M : Ω → Matrix (Fin p) (Fin q) ℝ) : Prop := ∀ i j, Measurable fun ω => M ω i j

theorem EntryMeas.add {p q : ℕ} {M N : Ω → Matrix (Fin p) (Fin q) ℝ} (hM : EntryMeas M) (hN : EntryMeas N) :
    EntryMeas fun ω => M ω + N ω := fun i j => (hM i j).add (hN i j)

theorem EntryMeas.smul {p q : ℕ} {M : Ω → Matrix (Fin p) (Fin q) ℝ} (c : Ω → ℝ) (hc : Measurable c)
    (hM : EntryMeas M) : EntryMeas fun ω => c ω • M ω := fun i j => by
  simp only [Matrix.smul_apply, smul_eq_mul]
  exact hc.mul (hM i j)

theorem EntryMeas.mul {p q s : ℕ} {M : Ω → Matrix (Fin p) (Fin q) ℝ} {N : Ω → Matrix (Fin q) (Fin s) ℝ}
    (hM : EntryMeas M) (hN : EntryMeas N) : EntryMeas fun ω => M ω * N ω := fun i j => by
  simp only [Matrix.mul_apply]
  exact Finset.measurable_sum _ fun k _ => (hM i k).mul (hN k j)

theorem EntryMeas.transpose {p q : ℕ} {M : Ω → Matrix (Fin p) (Fin q) ℝ} (hM : EntryMeas M) :
    EntryMeas fun ω => (M ω).transpose := fun i j => by
  simpa using hM j i

theorem entryMeas_nsStep {p q : ℕ} (a b c : ℝ) {M : Ω → Matrix (Fin p) (Fin q) ℝ} (hM : EntryMeas M) :
    EntryMeas fun ω => Ops.nsStepMatrix a b c (M ω) := by
  unfold Ops.nsStepMatrix
  have hMM : EntryMeas fun ω => M ω * (M ω).transpose := hM.mul hM.transpose
  exact (hM.smul (fun _ => a) measurable_const).add
    (((hMM.smul (fun _ => b) measurable_const).add
      ((hMM.smul (fun _ => c) measurable_const).mul hMM)).mul hM)

theorem entryMeas_iter {p q : ℕ} (a b c : ℝ) {M : Ω → Matrix (Fin p) (Fin q) ℝ} (hM : EntryMeas M) (k : ℕ) :
    EntryMeas fun ω => (Ops.nsStepMatrix a b c)^[k] (M ω) := by
  induction k with
  | zero => exact hM
  | succ k ih =>
    simp only [Function.iterate_succ_apply']
    exact entryMeas_nsStep a b c ih

/-- Muon's executed direction `Ops.orthogonalise` is a measurable function of the draw when the matrix is. -/
theorem measurable_orthogonalise {m n : ℕ} (ks : ℕ) (eps : ℝ) (d : Ω → Fin m → Fin n → ℝ)
    (hd : ∀ i j, Measurable fun ω => d ω i j) (i : Fin m) (j : Fin n) :
    Measurable fun ω => Ops.orthogonalise ks eps (d ω) i j := by
  have hF : Measurable fun ω => (Real.sqrt (∑ i, ∑ j, d ω i j ^ 2) + eps)⁻¹ :=
    (((Finset.measurable_sum _ fun i _ => Finset.measurable_sum _ fun j _ => (hd i j).pow_const 2).sqrt).add_const
      eps).inv
  have hX : EntryMeas fun ω => (Real.sqrt (∑ i, ∑ j, d ω i j ^ 2) + eps)⁻¹ • Matrix.of (d ω) :=
    EntryMeas.smul _ hF fun i j => by simpa using hd i j
  have e : ∀ ω, Ops.orthogonalise ks eps (d ω) i j = (Matrix.of (Ops.orthogonalise ks eps (d ω))) i j :=
    fun ω => rfl
  simp_rw [e, Ops.orthogonalise_eq]
  by_cases hnm : n < m
  · simp only [hnm, if_true]
    exact (entryMeas_iter _ _ _ hX.transpose ks).transpose i j
  · simp only [hnm, if_false]
    exact entryMeas_iter _ _ _ hX ks i j

/-- Every entry of a Newton-Schulz direction is at most 1.21 in absolute value. -/
theorem abs_orthogonalise_le {m n : ℕ} (ks : ℕ) (eps : ℝ) (heps : 0 ≤ eps) (d : Fin m → Fin n → ℝ) (i : Fin m)
    (j : Fin n) : |Ops.orthogonalise ks eps d i j| ≤ 121 / 100 := by
  have h := Actions.orthogonalise_opBound ks eps heps d (Pi.single j 1)
  have e : ∀ i', ∑ j', Ops.orthogonalise ks eps d i' j' * (Pi.single j (1 : ℝ) : Fin n → ℝ) j'
      = Ops.orthogonalise ks eps d i' j := fun i' => by simp [Pi.single_apply]
  have e2 : ∑ j', (Pi.single j (1 : ℝ) : Fin n → ℝ) j' ^ 2 = 1 := by simp [Pi.single_apply]
  simp only [e, e2, mul_one] at h
  have h3 : Ops.orthogonalise ks eps d i j ^ 2 ≤ ∑ i', Ops.orthogonalise ks eps d i' j ^ 2 :=
    Finset.single_le_sum (f := fun i' => Ops.orthogonalise ks eps d i' j ^ 2) (fun _ _ => sq_nonneg _)
      (Finset.mem_univ i)
  exact abs_le_of_sq_le_sq (h3.trans h) (by norm_num)

end MuonGen

section MuonLay

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {m nn : ℝ → ℕ}

/-- The layer with its step and grown part replaced by Muon's executed ones. -/
noncomputable def muonStep (L : LinLayer Ω m nn) (ks : ℕ) (eps : ℝ → ℝ)
    (d : ∀ N, Ω N → ℕ → Fin (m N) → Fin (nn N) → ℝ) (t : ℕ) (η : ℕ → ℝ → ℝ) : LinLayer Ω m nn :=
  { L with
    G := fun N ω i j => -∑ s ∈ Finset.Ico 1 t, η s N * Ops.orthogonalise ks (eps N) (d N ω s) i j
    ΔW := fun N ω i j => -(η t N) * Ops.orthogonalise ks (eps N) (d N ω t) i j }

theorem muonStep_muonLayer (L : LinLayer Ω m nn) (ks : ℕ) (eps : ℝ → ℝ) (heps : ∀ N, 0 ≤ eps N)
    (d : ∀ N, Ω N → ℕ → Fin (m N) → Fin (nn N) → ℝ)
    (hd : ∀ N s i j, Measurable fun ω => d N ω s i j) (t : ℕ) (ht : 1 ≤ t) (η : ℕ → ℝ → ℝ) (ηm : ℝ → ℝ)
    (hη : ∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N) {μ gr : Exp}
    (hmu : Upper A r (fun N => (121 / 100 * ηm N) ^ 2 * min (nn N : ℝ) (m N) / (m N * nn N)) μ)
    (hgr : Upper A r (fun N => (121 / 100 * ηm N) ^ 2 * min (nn N : ℝ) (m N) / (m N * nn N)) gr) :
    MuonLayer (muonStep L ks eps d t η) A r μ gr := by
  refine ⟨ks, eps, d, t, η, ηm, heps, ht, hη, fun _ _ _ _ => rfl, fun _ _ _ _ => rfl, fun N i j => ?_,
    fun N i j => ?_, hmu, hgr⟩
  · exact (measurable_const.mul (measurable_orthogonalise ks (eps N) (fun ω => d N ω t) (hd N t) i j)).aestronglyMeasurable
  · exact (Finset.measurable_sum _ fun s _ =>
      measurable_const.mul (measurable_orthogonalise ks (eps N) (fun ω => d N ω s) (hd N s) i j)).neg.aestronglyMeasurable

theorem muonStep_bounds (L : LinLayer Ω m nn) (ks : ℕ) (eps : ℝ → ℝ) (heps : ∀ N, 0 ≤ eps N)
    (d : ∀ N, Ω N → ℕ → Fin (m N) → Fin (nn N) → ℝ) (t : ℕ) (η : ℕ → ℝ → ℝ) (ηm : ℝ → ℝ)
    (hη : ∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N) (N : ℝ) (ω : Ω N) (i : Fin (m N)) (j : Fin (nn N))
    (ht : 1 ≤ t) :
    |(muonStep L ks eps d t η).ΔW N ω i j| ≤ ηm N * (121 / 100) ∧
    |(muonStep L ks eps d t η).G N ω i j| ≤ ((Finset.Ico 1 t).card : ℝ) * (ηm N * (121 / 100)) := by
  have hd : ∀ s, |Ops.orthogonalise ks (eps N) (d N ω s) i j| ≤ 121 / 100 := fun s =>
    abs_orthogonalise_le ks (eps N) (heps N) _ i j
  refine ⟨?_, ?_⟩
  · show |-(η t N) * Ops.orthogonalise ks (eps N) (d N ω t) i j| ≤ _
    rw [abs_mul, abs_neg]
    exact mul_le_mul (hη t ht le_rfl N) (hd t) (abs_nonneg _) ((abs_nonneg _).trans (hη t ht le_rfl N))
  · show |-∑ s ∈ Finset.Ico 1 t, η s N * Ops.orthogonalise ks (eps N) (d N ω s) i j| ≤ _
    rw [abs_neg]
    calc |∑ s ∈ Finset.Ico 1 t, η s N * Ops.orthogonalise ks (eps N) (d N ω s) i j|
        ≤ ∑ s ∈ Finset.Ico 1 t, |η s N * Ops.orthogonalise ks (eps N) (d N ω s) i j| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _s ∈ Finset.Ico 1 t, ηm N * (121 / 100) := Finset.sum_le_sum fun s hs => by
          obtain ⟨h1, h2⟩ := Finset.mem_Ico.1 hs
          rw [abs_mul]
          exact mul_le_mul (hη s h1 h2.le N) (hd s) (abs_nonneg _) ((abs_nonneg _).trans (hη s h1 h2.le N))
      _ = _ := by rw [Finset.sum_const, nsmul_eq_mul]

theorem muonStep_hist {E : ∀ N, Set (Ω N)} (L : LinLayer Ω m nn) (ks : ℕ) (eps : ℝ → ℝ) (heps : ∀ N, 0 ≤ eps N)
    (d : ∀ N, Ω N → ℕ → Fin (m N) → Fin (nn N) → ℝ)
    (hd : ∀ N s i j, Measurable fun ω => d N ω s i j) (t : ℕ) (ht : 1 ≤ t) (η : ℕ → ℝ → ℝ) (ηm : ℝ → ℝ)
    (hη : ∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N)
    (hW0m : ∀ N i j, AEStronglyMeasurable (fun ω => L.W0 N i j ω) volume)
    (hW0b : ∀ N, ∃ B, ∀ ω ∈ E N, ∀ i j, |L.W0 N i j ω| ≤ B) :
    HistLayer (muonStep L ks eps d t η) E := by
  refine ⟨hW0m, hW0b, fun N i j => ?_, fun N => ?_, fun N i j => ?_, fun N => ?_⟩
  · exact (Finset.measurable_sum _ fun s _ =>
      measurable_const.mul (measurable_orthogonalise ks (eps N) (fun ω => d N ω s) (hd N s) i j)).neg.aestronglyMeasurable
  · exact ⟨_, fun ω i j => (muonStep_bounds L ks eps heps d t η ηm hη N ω i j ht).2⟩
  · exact (measurable_const.mul (measurable_orthogonalise ks (eps N) (fun ω => d N ω t) (hd N t) i j)).aestronglyMeasurable
  · exact ⟨_, fun ω i j => (muonStep_bounds L ks eps heps d t η ηm hη N ω i j ht).1⟩

end MuonLay

/-! ### truncation keeps the history hypotheses -/

section Trunc

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {m nn : ℝ → ℕ}

open Classical in
/-- Truncating a layer's step and grown part to a measurable event keeps the history hypotheses. -/
theorem HistLayer.trunc {E : ∀ N, Set (Ω N)} (hE : ∀ N, MeasurableSet (E N)) {L : LinLayer Ω m nn}
    (h : HistLayer L E) : HistLayer (trLayer E L) E := by
  refine ⟨h.W0m, h.W0b, fun N i j => aesm_trunc E N (hE N) (h.Gm N i j), fun N => ?_,
    fun N i j => aesm_trunc E N (hE N) (h.Δm N i j), fun N => ?_⟩
  · obtain ⟨B, hB⟩ := h.Gb N
    refine ⟨max B 0, fun ω i j => ?_⟩
    by_cases hω : ω ∈ E N
    · have e : (trLayer E L).G N ω i j = L.G N ω i j := by simp [trLayer, hω]
      rw [e]; exact (hB ω i j).trans (le_max_left _ _)
    · have e : (trLayer E L).G N ω i j = 0 := by simp [trLayer, hω]
      rw [e]; simp
  · obtain ⟨B, hB⟩ := h.Δb N
    refine ⟨max B 0, fun ω i j => ?_⟩
    by_cases hω : ω ∈ E N
    · have e : (trLayer E L).ΔW N ω i j = L.ΔW N ω i j := by simp [trLayer, hω]
      rw [e]; exact (hB ω i j).trans (le_max_left _ _)
    · have e : (trLayer E L).ΔW N ω i j = 0 := by simp [trLayer, hω]
      rw [e]; simp

end Trunc

end TensorEngine.Rules.Trained.History
