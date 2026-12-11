import TensorEngine.Proofs.VardimRate.BorelTails.Rate

open Filter MeasureTheory TensorEngine.Programs.Measurable
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Forward VardimRate

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- Safe read masks and heterogeneous polynomial growth labels. -/
structure GraphLabels (P : Observable C) where
  reads : ℕ → Finset ℕ
  degree : ℕ → ℝ
  readout : ℝ

/-- Masked row maps need only obey their declared reads; extra unused reads are allowed. -/
def GraphLabels.Valid (P : Observable C) (L : GraphLabels P) : Prop :=
  Forward.MeasProgram P.spec P.D ∧ Measurable P.test ∧ 0 ≤ L.readout ∧ Growth L.readout P.test ∧
    ∀ k < P.D, 0 ≤ L.degree k ∧ Growth (L.degree k) (fun u : Fin k → ℝ => P.spec.rowInput u k) ∧
      ∀ u v : Fin k → ℝ, (∀ j : Fin k, j.val ∈ L.reads k →
        P.spec.outputClass j = P.spec.inputClass k → u j = v j) →
        P.spec.rowInput u k = P.spec.rowInput v k

/-- Fold causal MatMul order, transferring output powers on same uses and input powers on opposite uses. -/
def GraphLabels.rowDegree (P : Observable C) (L : GraphLabels P) (k : ℕ) : ℝ :=
  let rows := (List.range (k+1)).foldl (fun ds t =>
    let candidates := (List.range t).map fun j =>
      if P.spec.mat j = P.spec.mat t then
        if P.spec.tr j = P.spec.tr t then ds.getD j 1
        else L.degree j * ((List.range j).map fun i =>
          if i ∈ L.reads j ∧ P.spec.outputClass i = P.spec.inputClass j then ds.getD i 1 else 0).foldl max 0
      else 0
    ds ++ [candidates.foldl max 1]) ([] : List ℝ)
  rows.getD k 1

/-- Input envelope degree is zero for the empty read mask. -/
def GraphLabels.inputDegree (P : Observable C) (L : GraphLabels P) (k : ℕ) : ℝ :=
  L.degree k * (List.ofFn fun i : Fin k =>
    if i.val ∈ L.reads k ∧ P.spec.outputClass i = P.spec.inputClass k then L.rowDegree P i else 0).foldl max 0

/-- Conservative budget over Gram squares, opposite cross seeds and the terminal test. -/
def GraphLabels.budget (P : Observable C) (L : GraphLabels P) : ℝ :=
  let gram := (List.ofFn fun j : Fin P.D => 2 * L.inputDegree P j).foldl max 2
  let cross := (List.ofFn fun k : Fin P.D => (List.ofFn fun t : Fin k.val =>
    if P.spec.mat t = P.spec.mat k ∧ P.spec.tr t ≠ P.spec.tr k then
      (List.ofFn fun a : Fin (k.val + 1) =>
        if P.spec.mat a = P.spec.mat k ∧ P.spec.tr a = P.spec.tr k then
          L.rowDegree P t + L.inputDegree P a else 0).foldl max 0
    else 0).foldl max 0).foldl max gram
  max cross (L.readout *
    (List.ofFn fun i : Fin P.D => if P.spec.outputClass i = P.cls then L.rowDegree P i else 0).foldl max 0)

/-- Graph labels instantiate the same fixed-reference prefix induction. -/
lemma graph_local_budget (P : Observable C) (L : GraphLabels P) (hL : GraphLabels.Valid P L)
    (r : C → ℝ) (hr : ∀ c, 0 < r c) :
    let A := localDesign P hL.1 r hr
    let H := TailScale.power (2 / GraphLabels.budget P L)
    let G := WeightedTest (GraphLabels.rowDegree P L) (GraphLabels.budget P L)
    H.Valid ∧ ∃ R X : ℕ → ℝ → ℝ,
      SeedEnvelope A X ∧ (∀ k < P.D, StageBudget A H G R X k) ∧ G P.D (classTest P.spec P.cls P.test) := by
  sorry

/-- Transfer the graph-budget prefix result to local tails at the reference centre. -/
lemma graph_local_transfer (P : Observable C) (L : GraphLabels P) (hL : GraphLabels.Valid P L)
    (r : C → ℝ) (hr : ∀ c, 0 < r c) (ε : ℝ) (hε : 0 < ε)
    (G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop) (R X : ℕ → ℝ → ℝ)
    (I : BorelTailInvariant (localDesign P hL.1 r hr) (.power (2 / GraphLabels.budget P L)) G R X P.D)
    (hG : G P.D (classTest P.spec P.cls P.test)) :
    Cheap (localDesign P hL.1 r hr) (.power (2 / GraphLabels.budget P L))
      (fun z : PosProfile C => tail P z.1 (center P r) ε) := by
  sorry

/-- Continuity of the moving centre also holds with heterogeneous polynomial gate labels. -/
lemma graph_center_continuous (P : Observable C) (L : GraphLabels P) (hL : GraphLabels.Valid P L) :
    ContinuousOn (center P) {r | ∀ c, 0 < r c} := by
  sorry

/-- P453 safe graph certificate, not an optimality assertion for each particular graph. -/
theorem vardim_borel_graph_rate (P : Observable C) (L : GraphLabels P) (hL : GraphLabels.Valid P L)
    (R ε : ℝ) (hR : 1 ≤ R) (hε : 0 < ε) :
    Upper P (box R) (fun n => center P (minimumRatios n)) (fun x => x ^ (2 / GraphLabels.budget P L)) ε := by
  refine local_tails_to_box P hL.1 (.power _) (fun x hx => Real.rpow_nonneg (by linarith) _)
    (graph_center_continuous P L hL) hR (fun r hr ε he => ?_) ε hε
  obtain ⟨hH, R', X, hbase, hB, hT⟩ := graph_local_budget P L hL r hr
  exact graph_local_transfer P L hL r hr ε he _ R' X
    (borel_tail_prefix_all _ _ _ R' X hH (measurable_rowGate P.spec hL.1) P.D hbase hB) hT

/-- Rectangular transpose step has a nontrivial heterogeneous read mask. -/
lemma transpose_graph_instance :
    let P : Observable Bool := ⟨transposeSpec, 2, false, fun u => u 1⟩
    let L : GraphLabels P := ⟨fun k => if k = 1 then {0} else ∅, fun _ => 0, 1⟩
    GraphLabels.Valid P L := by
  sorry

#print axioms vardim_borel_graph_rate

end TensorEngine.VardimReal.BorelTails
