/- GENERIC lemmas for training-history witnesses (formalization round 5; independent of the MLP, reusable by other
   areas' witnesses): the integrability hypotheses that a nonzero training history has to supply.

   Setting: a linear layer `LinLayer` whose init matrix W0 is bounded on an event E (the operator-norm event, for each
   width: entries are bounded because the operator norm bounds them), whose step ΔW and grown part G are measurable
   and bounded for every draw (bounded-entry steps: Adam's `adamDir`, Muon's `orthogonalise`) and, after truncation to
   E (`trLayer`), vanish off E. Then, for ANY input X with L² entries and any channel changes DX c with L² entries
   that vanish off E, every entry of the layer's change `LinLayer.chg X DX c` is in L² (`memLp_chg`): the terms are
   products (bounded entry) × (L² entry), or W0 (bounded on E) × (a change that vanishes off E). The bias change and
   the ReLU change keep L² (`memLp_biasChg`, `memLp_reluChg`: 1-Lipschitz). This is exactly what `Mlp2TBase` asks of a
   nonzero history (L² entries and integrable mean squares of every change); nothing here uses independence or the
   Gaussian law. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.RuleCheck.LinkMlp2Basic
import TensorEngine.Proofs.TrainedRules.OpNorm

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained.History

open TensorEngine.Rules

section Generic

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

/-- A product of a function bounded by B wherever the other factor is nonzero, with an L² function, is in L². -/
theorem memLp_mul_of_bdd_or_zero {f g : Ω → ℝ} (B : ℝ) (hf : AEStronglyMeasurable f μ) (hg : MemLp g 2 μ)
    (h : ∀ ω, |f ω| ≤ B ∨ g ω = 0) : MemLp (fun ω => f ω * g ω) 2 μ := by
  refine hg.of_le_mul (c := |B|) (hf.mul hg.aestronglyMeasurable) (Filter.Eventually.of_forall fun ω => ?_)
  rcases h ω with h | h
  · simp only [norm_mul, Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_right (h.trans (le_abs_self B)) (abs_nonneg _)
  · simp [h]

/-- A finite sum of such products. -/
theorem memLp_sum_mul {n : ℕ} (f g : Fin n → Ω → ℝ) (B : ℝ) (hf : ∀ j, AEStronglyMeasurable (f j) μ)
    (hg : ∀ j, MemLp (g j) 2 μ) (h : ∀ ω j, |f j ω| ≤ B ∨ g j ω = 0) :
    MemLp (fun ω => ∑ j, f j ω * g j ω) 2 μ :=
  memLp_finset_sum Finset.univ fun j _ => memLp_mul_of_bdd_or_zero B (hf j) (hg j) fun ω => h ω j

/-- A measurable bounded function on a finite measure space is in L². -/
theorem memLp_of_bdd [IsFiniteMeasure μ] {f : Ω → ℝ} (hf : AEStronglyMeasurable f μ) (B : ℝ)
    (h : ∀ ω, |f ω| ≤ B) : MemLp f 2 μ :=
  MemLp.of_bound hf B (Filter.Eventually.of_forall fun ω => by simpa using h ω)

/-- The ReLU change of an L² change of a measurable input is in L² (|max(x + d, 0) - max(x, 0)| ≤ |d|). -/
theorem memLp_relu_change {x dx : Ω → ℝ} (hx : AEStronglyMeasurable x μ) (hdx : MemLp dx 2 μ) :
    MemLp (fun ω => max (x ω + dx ω) 0 - max (x ω) 0) 2 μ := by
  refine hdx.of_le ((hx.add hdx.aestronglyMeasurable).sup aestronglyMeasurable_const |>.sub
    (hx.sup aestronglyMeasurable_const)) (Filter.Eventually.of_forall fun ω => ?_)
  simp only [Real.norm_eq_abs]
  have := abs_max_sub_max_le_abs (x ω + dx ω) (x ω) 0
  simpa using this

open Classical in
/-- A measurable function cut to zero off a measurable set stays measurable. -/
theorem aesm_ite {S : Set Ω} (hS : MeasurableSet S) {F : Ω → ℝ} (hF : AEStronglyMeasurable F μ) :
    AEStronglyMeasurable (fun ω => if ω ∈ S then F ω else 0) μ := by
  refine (hF.indicator hS).congr (Filter.Eventually.of_forall fun ω => ?_)
  simp [Set.indicator_apply]

end Generic

/-- An operator-norm bound bounds every entry: W i j ^ 2 ≤ C (m + n). -/
theorem entry_sq_le_of_opBound {m nn : ℕ} {C : ℝ} {W : Fin m → Fin nn → ℝ} (h : OpBound m nn C W) (i : Fin m)
    (j : Fin nn) : W i j ^ 2 ≤ C * ((m : ℝ) + nn) := by
  have h1 := h (Pi.single j 1)
  have e : ∀ i', ∑ j', W i' j' * (Pi.single j (1 : ℝ) : Fin nn → ℝ) j' = W i' j := fun i' => by
    simp [Pi.single_apply]
  have e2 : ∑ j', (Pi.single j (1 : ℝ) : Fin nn → ℝ) j' ^ 2 = 1 := by
    simp [Pi.single_apply]
  simp only [e, e2, mul_one] at h1
  have h3 : W i j ^ 2 ≤ ∑ i', W i' j ^ 2 :=
    Finset.single_le_sum (f := fun i' => W i' j ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ i)
  exact h3.trans h1

section Layer

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {m nn : ℝ → ℕ}

/-- One entry of the executed linear map is in L² when each weight entry is bounded by B (or the corresponding
    input entry is zero) and the input entries are in L². -/
theorem memLp_linRV_entry (kf : ℝ → ℝ) (W : ∀ N, Ω N → Fin (m N) → Fin (nn N) → ℝ)
    (V : ∀ N, Ω N → Fin (nn N) → ℝ) (N : ℝ) (i : Fin (m N)) (B : ℝ)
    (hW : ∀ j, AEStronglyMeasurable (fun ω => W N ω i j) volume) (hV : ∀ j, MemLp (fun ω => V N ω j) 2)
    (h : ∀ ω j, |W N ω i j| ≤ B ∨ V N ω j = 0) : MemLp (fun ω => linRV m nn kf W V N ω i) 2 := by
  have := memLp_sum_mul (fun j ω => W N ω i j) (fun j ω => V N ω j) B hW hV h
  have h2 := this.const_mul (kf N)
  convert h2 using 1
  funext ω
  simp [linRV, mul_comm]

/-- The init matrix is bounded entrywise on E when it has an operator-norm bound there (Mlp2Hop's form). -/
theorem W0b_of_opBound {E : ∀ N, Set (Ω N)} (L : LinLayer Ω m nn) (C : ℝ → ℝ)
    (hop : ∀ N, ∀ ω ∈ E N, OpBound (m N) (nn N) (C N) (fun i j => L.W0 N i j ω)) :
    ∀ N, ∃ B, ∀ ω ∈ E N, ∀ i j, |L.W0 N i j ω| ≤ B := fun N =>
  ⟨Real.sqrt (C N * ((m N : ℝ) + nn N)), fun ω hω i j =>
    Real.abs_le_sqrt (entry_sq_le_of_opBound (hop N ω hω) i j)⟩

/-- The history hypotheses of a layer with respect to the event E: the init matrix is measurable and, for each N,
    bounded on E; the step and the grown part are measurable and, for each N, bounded for every draw. -/
structure HistLayer (L : LinLayer Ω m nn) (E : ∀ N, Set (Ω N)) : Prop where
  W0m : ∀ N i j, AEStronglyMeasurable (fun ω => L.W0 N i j ω) volume
  W0b : ∀ N, ∃ B, ∀ ω ∈ E N, ∀ i j, |L.W0 N i j ω| ≤ B
  Gm : ∀ N i j, AEStronglyMeasurable (fun ω => L.G N ω i j) volume
  Gb : ∀ N, ∃ B, ∀ ω i j, |L.G N ω i j| ≤ B
  Δm : ∀ N i j, AEStronglyMeasurable (fun ω => L.ΔW N ω i j) volume
  Δb : ∀ N, ∃ B, ∀ ω i j, |L.ΔW N ω i j| ≤ B

/-- **A layer's change keeps L² entries under a bounded-entry history**: for an input X with L² entries and channel
    changes with L² entries that vanish off E, every entry of every channel of `L.chg X DX` is in L² (bounded step
    and grown part times L² entries; the init matrix, bounded on E, times a change that vanishes off E). -/
theorem memLp_chg {E : ∀ N, Set (Ω N)} {L : LinLayer Ω m nn} (hL : HistLayer L E)
    (X : ∀ N, Ω N → Fin (nn N) → ℝ) (DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ)
    (hX : ∀ N j, MemLp (fun ω => X N ω j) 2) (hD : ∀ c N j, MemLp (fun ω => DX c N ω j) 2)
    (hDz : ∀ c N ω, ω ∉ E N → DX c N ω = 0) (c : Fin 3) (N : ℝ) (i : Fin (m N)) :
    MemLp (fun ω => L.chg X DX c N ω i) 2 := by
  obtain ⟨BG, hBG⟩ := hL.Gb N
  obtain ⟨BΔ, hBΔ⟩ := hL.Δb N
  obtain ⟨B0, hB0⟩ := hL.W0b N
  have tΔ : ∀ V : ∀ N, Ω N → Fin (nn N) → ℝ, (∀ j, MemLp (fun ω => V N ω j) 2) →
      MemLp (fun ω => linRV m nn L.kf L.ΔW V N ω i) 2 := fun V hV =>
    memLp_linRV_entry L.kf L.ΔW V N i BΔ (fun j => hL.Δm N i j) hV (fun ω j => Or.inl (hBΔ ω i j))
  have tG : ∀ V : ∀ N, Ω N → Fin (nn N) → ℝ, (∀ j, MemLp (fun ω => V N ω j) 2) →
      MemLp (fun ω => linRV m nn L.kf L.G V N ω i) 2 := fun V hV =>
    memLp_linRV_entry L.kf L.G V N i BG (fun j => hL.Gm N i j) hV (fun ω j => Or.inl (hBG ω i j))
  have tW : ∀ c, MemLp (fun ω => linRV m nn L.kf L.W0' (DX c) N ω i) 2 := fun c =>
    memLp_linRV_entry L.kf L.W0' (DX c) N i B0 (fun j => hL.W0m N i j) (hD c N) (fun ω j => by
      by_cases hω : ω ∈ E N
      · exact Or.inl (hB0 ω hω i j)
      · exact Or.inr (by have := hDz c N ω hω; simp [this]))
  unfold LinLayer.chg linearChange
  match c with
  | 0 => exact ((tΔ X (hX N)).add (tΔ (DX 0) (hD 0 N))).add (tG (DX 0) (hD 0 N))
  | 1 => exact ((tW 1).add (tG (DX 1) (hD 1 N))).add (tW 0)
  | 2 => exact ((tW 2).add (tG (DX 2) (hD 2 N))).add MemLp.zero

/-- A bias's change keeps L² entries when the step has L² entries. -/
theorem memLp_biasChg {n : ℝ → ℕ} (X B ΔB : ∀ N, Ω N → Fin (n N) → ℝ)
    (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ) (hD : ∀ c N i, MemLp (fun ω => DX c N ω i) 2)
    (hΔ : ∀ N i, MemLp (fun ω => ΔB N ω i) 2) (c : Fin 3) (N : ℝ) (i : Fin (n N)) :
    MemLp (fun ω => Mlp2Net.biasChg X B ΔB DX c N ω i) 2 := by
  have e : ∀ ω, Mlp2Net.biasChg X B ΔB DX c N ω i = DX c N ω i + stepIn ΔB c N ω i := fun ω => by
    simp only [Mlp2Net.biasChg, Ops.biasAdd]; ring
  have : MemLp (fun ω => stepIn ΔB c N ω i) 2 := by
    match c with
    | 0 => exact hΔ N i
    | 1 => exact MemLp.zero
    | 2 => exact MemLp.zero
  simp_rw [e]
  exact (hD c N i).add this

/-- A ReLU's change keeps L² entries (1-Lipschitz). -/
theorem memLp_reluChg {n : ℝ → ℕ} (X : ∀ N, Ω N → Fin (n N) → ℝ) (DX : Fin 3 → ∀ N, Ω N → Fin (n N) → ℝ)
    (hx : ∀ N i, AEStronglyMeasurable (fun ω => X N ω i) volume) (hD : ∀ c N i, MemLp (fun ω => DX c N ω i) 2)
    (c : Fin 3) (N : ℝ) (i : Fin (n N)) : MemLp (fun ω => Mlp2Net.reluChg X DX c N ω i) 2 := by
  have := memLp_relu_change (hx N i) (hD c N i)
  convert this using 1
  funext ω
  simp [Mlp2Net.reluChg, actFn, Ops.relu]

end Layer

end TensorEngine.Rules.Trained.History
