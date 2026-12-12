import TensorEngine.Proofs.VardimRate.BorelTails.Rate

open Filter MeasureTheory TensorEngine.Programs.Measurable
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs Forward VardimRate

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

omit [Fintype C] [Nonempty C] in
lemma GraphLabels.gate_poly (P : Observable C) (L : GraphLabels P) (hL : GraphLabels.Valid P L)
    (k : ℕ) : PolyBounded (rowGate P.spec P.D k) := by
  by_cases hk : k < P.D
  · rw [show rowGate P.spec P.D k = fun u => P.spec.rowInput u k from
      funext fun u => ite_eq_left hk]
    exact (hL.2.2.2.2 k hk).2.1.polyBounded (hL.2.2.2.2 k hk).1
  · have he : rowGate P.spec P.D k = fun _ => 0 := by
      funext u
      simp [rowGate, hk]
    rw [he]
    exact PolyBounded.const 0

/-- Transfer the graph-budget prefix result to local tails at the reference centre. -/
lemma graph_local_transfer (P : Observable C) (L : GraphLabels P) (hL : GraphLabels.Valid P L)
    (r : C → ℝ) (hr : ∀ c, 0 < r c) (ε : ℝ) (hε : 0 < ε)
    (G : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop) (R X : ℕ → ℝ → ℝ)
    (I : BorelTailInvariant (localDesign P hL.1 r hr) (.power (2 / GraphLabels.budget P L)) G R X P.D)
    (hG : G P.D (classTest P.spec P.cls P.test)) :
    Cheap (localDesign P hL.1 r hr) (.power (2 / GraphLabels.budget P L))
      (fun z : PosProfile C => tail P z.1 (center P r) ε) := by
  have ha := adm_classTest (S := P.spec) (tr := P.spec.tr) (fun _ _ => rfl) hL.1
    (fun c => (localScale_pos (S := P.spec) hr c).ne') (localLimits (S := P.spec) hr) P.cls P.test
  obtain ⟨K, hK, a, ha', hev⟩ := I.growth _ (measurable_classTest _ _ hL.2.1) hG _ ha ε hε
  refine ⟨K, hK, a, ha', hev.mono fun z hz => ?_⟩
  exact (masked_dev_transfer P hL.1 (L.gate_poly P hL) hL.2.1 r hr ε z).le.trans hz

/-- Continuity of the moving centre also holds with heterogeneous polynomial gate labels. -/
lemma graph_center_continuous (P : Observable C) (L : GraphLabels P) (hL : GraphLabels.Valid P L) :
    ContinuousOn (center P) {r | ∀ c, 0 < r c} := by
  -- Put the read mask inside the gate so the raw gate, too, has the certified bound.
  let S : Spec C := { P.spec with σ := fun _ => 1, φ := fun k _ u => P.spec.rowInput u k }
  have hm : MeasProgram S P.D := by
    refine ⟨fun _ _ _ _ _ => rfl, fun k hk => ?_⟩
    exact measurable_const.mul (measurable_rowInput P.spec hL.1 hk)
  have hg (k : ℕ) (hk : k < P.D) : PolyBounded (fun u : Fin k → ℝ => S.σ k * S.φ k 0 u) := by
    simp only [S, one_mul]
    exact (hL.2.2.2.2 k hk).2.1.polyBounded (hL.2.2.2.2 k hk).1
  have he : rowGate S P.D = rowGate P.spec P.D := by
    funext k u
    simp only [rowGate, S, Spec.rowInput, one_mul, Fin.isLt, ↓reduceDIte, Fin.eta]
    split_ifs
    · refine congrArg (fun x => P.spec.σ k * P.spec.φ k 0 x) ?_
      funext j
      change (if P.spec.outputClass j = P.spec.inputClass k then
        (if P.spec.outputClass j = P.spec.inputClass k then u j else 0) else 0) = _
      split_ifs <;> rfl
    · rfl
  refine (continuousOn_realLimit S hm hg P.cls hL.2.1
    (hL.2.2.2.1.polyBounded hL.2.2.1)).congr ?_
  intro r hr
  have hT := polyClass (mat := P.spec.mat) (tr := P.spec.tr)
    (σ := fun a => localScale P.spec r (cls P.spec.mat P.spec.tr a)) (θ := localTheta P.spec P.spec.tr r)
    (measurable_rowGate P.spec hL.1) (L.gate_poly P hL)
  have hT' := polyClass (mat := S.mat) (tr := S.tr)
    (σ := fun a => localScale S r (cls S.mat S.tr a)) (θ := localTheta S S.tr r)
    (measurable_rowGate S hm) (rowGate_mem S (fun _ => PolyBounded.const 0)
      (fun hf g ha => hf.comp g ha) hg)
  change P.spec.realLimit r P.cls P.test = S.realLimit r P.cls P.test
  rw [← integral_limLaw_eq_realLimit P.spec (fun _ _ => rfl) hL.1 hr hT P.cls hL.2.1,
    ← integral_limLaw_eq_realLimit S (fun _ _ => rfl) hm hr hT' P.cls hL.2.1, he]
  rfl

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
  refine ⟨transpose_hyps.1, measurable_pi_apply 1, zero_le_one, transpose_tail_instance.2.2.2,
    fun k hk => ⟨le_rfl, ?_, ?_⟩⟩
  · exact ⟨1, one_pos, fun u => by
      change |transposeSpec.rowInput u k| ≤ 1 * (1 + ‖u‖) ^ (0 : ℝ)
      interval_cases k
      · norm_num [Spec.rowInput, transposeSpec, stepGate]
      · have he : transposeSpec.rowInput u 1 = 1 * (if 0 < u 0 then 1 else 0) := rfl
        rw [he, one_mul, Real.rpow_zero]
        split_ifs <;> norm_num⟩
  · intro u v huv
    interval_cases k
    · rw [Subsingleton.elim u v]
    · have h : u = v := funext fun j => huv j (by simp) (by fin_cases j <;> rfl)
      rw [h]

#print axioms vardim_borel_graph_rate

end TensorEngine.VardimReal.BorelTails
