import TensorEngine.Proofs.VardimRate.BorelTails.GraphPlan
import TensorEngine.Proofs.VardimRate.BorelTails.Rate

open Filter MeasureTheory TensorEngine.Programs.Measurable
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs Forward VardimRate

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

omit [Fintype C] [Nonempty C] in
lemma GraphLabels.gate_poly (P : Observable C) (L : GraphLabels) (hL : GraphLabels.Valid P L)
    (k : ℕ) : PolyBounded (rowGate P.spec P.D k) := by
  by_cases hk : k < P.D
  · rw [show rowGate P.spec P.D k = fun u => P.spec.rowInput u k from
      funext fun u => ite_eq_left hk]
    exact (hL.2.2.2.2.2 k hk).2.1.polyBounded (hL.2.2.2.2.2 k hk).1
  · have he : rowGate P.spec P.D k = fun _ => 0 := by
      funext u
      simp [rowGate, hk]
    rw [he]
    exact PolyBounded.const 0

/-- Graph labels instantiate the same fixed-reference prefix induction. -/
lemma graph_local_budget (P : Observable C) (L : GraphLabels) (hL : GraphLabels.Valid P L)
    (r : C → ℝ) (hr : ∀ c, 0 < r c) :
    let A := localDesign P hL.1 r hr
    let H := TailScale.power (2 / GraphLabels.budget P L)
    let G := WeightedTest (GraphLabels.rowDegree P L) (GraphLabels.budget P L)
    H.Valid ∧ ∃ R X : ℕ → ℝ → ℝ,
      SeedEnvelope A X ∧ (∀ k < P.D, StageBudget A H G R X k) ∧ G P.D (classTest P.spec P.cls P.test) := by
  have hb := L.budget_two P
  have hp := zero_lt_two.trans_le hb
  have hv : (TailScale.power (2 / L.budget P)).Valid :=
    ⟨div_pos zero_lt_two hp, div_le_one_of_le₀ hb hp.le⟩
  have hs := (L.plan P hL).budget (localDesign P hL.1 r hr)
    (measurable_rowGate P.spec hL.1) (L.gate_poly P hL) hv (mul_div_cancel₀ _ hp.ne').le
  exact ⟨hv,_,_,hs.1,hs.2,L.readout_test P hL⟩

/-- The neighbourhood is at r/min r, not at an arbitrary point off the normalised slice. -/
lemma graph_local_tail (P : Observable C) (L : GraphLabels) (hL : GraphLabels.Valid P L)
    (r : C → ℝ) (hr : ∀ c, 0 < r c) (ε : ℝ) (hε : 0 < ε) :
    Cheap (localDesign P hL.1 (normalise r) (fun c => div_pos (hr c) (inf'_pos hr)))
      (.power (2 / GraphLabels.budget P L)) (fun z : PosProfile C => tail P z.1 (center P r) ε) := by
  have hn : ∀ c, 0 < normalise r c := fun c => div_pos (hr c) (inf'_pos hr)
  obtain ⟨hH, R, X, hbase, hB, hT⟩ := graph_local_budget P L hL (normalise r) hn
  have I := borel_tail_prefix_all _ _ _ R X hH (measurable_rowGate P.spec hL.1) P.D hbase hB
  have ha := adm_classTest (S := P.spec) (tr := P.spec.tr) (fun _ _ => rfl) hL.1
    (fun c => (localScale_pos (S := P.spec) hn c).ne') (localLimits (S := P.spec) hn) P.cls P.test
  obtain ⟨K, hK, a, ha', hev⟩ := I.growth _ (measurable_classTest _ _ hL.2.1) hT _ ha ε hε
  refine ⟨K, hK, a, ha', hev.mono fun z hz => ?_⟩
  rw [center, ← realLimit_normalise P.spec hr]
  exact (masked_dev_transfer P hL.1 (L.gate_poly P hL) hL.2.1 _ hn ε z).le.trans hz

/-- Continuity of the moving centre also holds with heterogeneous polynomial gate labels. -/
lemma graph_center_continuous (P : Observable C) (L : GraphLabels) (hL : GraphLabels.Valid P L) :
    ContinuousOn (center P) {r | ∀ c, 0 < r c} := by
  -- Put the read mask inside the gate so the raw gate, too, has the certified bound.
  let S : Spec C := { P.spec with σ := fun _ => 1, φ := fun k _ u => P.spec.rowInput u k }
  have hm : MeasProgram S P.D := by
    refine ⟨fun _ _ _ _ _ => rfl, fun k hk => ?_⟩
    exact measurable_const.mul (measurable_rowInput P.spec hL.1 hk)
  have hg (k : ℕ) (hk : k < P.D) : PolyBounded (fun u : Fin k → ℝ => S.σ k * S.φ k 0 u) := by
    simp only [S, one_mul]
    exact (hL.2.2.2.2.2 k hk).2.1.polyBounded (hL.2.2.2.2.2 k hk).1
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

/-- A sufficient graph certificate, not an optimality assertion for each particular graph. -/
theorem vardim_borel_graph_rate (P : Observable C) (L : GraphLabels) (hL : GraphLabels.Valid P L)
    (R ε : ℝ) (hR : 1 ≤ R) (hε : 0 < ε) :
    Upper P (box R) (fun n => center P (minimumRatios n)) (fun x => x ^ (2 / GraphLabels.budget P L)) ε := by
  refine local_tails_to_box P hL.1 (.power _) (fun x hx => Real.rpow_nonneg (by linarith) _)
    (graph_center_continuous P L hL) hR (fun r hr ε he => ?_) ε hε
  have ht : Tendsto (fun z : PosProfile C => minimumRatios z.1) (ratioFilter C r) (𝓝 r) :=
    tendsto_comap
  have hle : ratioFilter C r ≤ ratioFilter C (normalise r) := by
    refine map_le_iff_le_comap.mp (((continuousAt_normalise hr).tendsto.comp ht).congr fun z => ?_)
    exact (normalise_eq (minimumRatios_normal z.2).1 (minimumRatios_normal z.2).2)
  obtain ⟨K,hK,a,ha,hu⟩ := graph_local_tail P L hL r hr ε he
  exact ⟨K,hK,a,ha,hu.filter_mono hle⟩

/-- The first gate reads nothing: its degree-two label costs no Gram growth. -/
lemma transpose_graph_instance :
    let P : Observable Bool := ⟨transposeSpec, 2, false, fun u => u 1⟩
    let L : GraphLabels := ⟨fun k => if k = 1 then {0} else if k = 2 then {1} else ∅, fun k => if k = 0 then 2 else 1, 1⟩
    GraphLabels.Valid P L ∧ L.degree 0 ≠ L.degree 1 ∧
      Polynomial P 2 1 ∧ exponent P.D 2 1 < 2 / L.budget P := by
  refine ⟨⟨transpose_hyps.1, measurable_pi_apply 1, zero_le_one, transpose_tail_instance.2.2.2,
    ?_, fun k hk => ⟨?_, ?_, ?_⟩⟩, by norm_num,
    ⟨transpose_hyps.1, fun k _ => stepGate_growth k 2 (by norm_num), transpose_tail_instance.2.2⟩, ?_⟩
  · intro u v huv
    exact huv 1 (by simp) rfl
  · dsimp only
    split <;> norm_num
  · interval_cases k
    · exact stepGate_growth 0 2 (by norm_num)
    · exact stepGate_growth 1 1 zero_le_one
  · intro u v huv
    interval_cases k
    · rw [Subsingleton.elim u v]
    · have h : u = v := funext fun j => huv j (by simp) (by
        fin_cases j
        rfl)
      rw [h]
  · let P : Observable Bool := ⟨transposeSpec, 2, false, fun u => u 1⟩
    let L : GraphLabels := ⟨fun k => if k = 1 then {0} else if k = 2 then {1} else ∅, fun k => if k = 0 then 2 else 1, 1⟩
    have hr : L.rowDegree P 0 = 1 := rfl
    have hs : L.rowDegree P 1 = 1 := by
      change max (1 : ℝ) (2 * 0) = 1
      norm_num
    have hi : L.inputDegree P 1 = 1 := by
      change (1 : ℝ) * max 0 (L.rowDegree P 0) = 1
      rw [hr]
      norm_num
    have hz : L.inputDegree P 0 = 0 := by
      change (2 : ℝ) * 0 = 0
      norm_num
    change exponent 2 2 1 < 2 / L.budget P
    norm_num [GraphLabels.budget, List.ofFn_succ, exponent, hr, hs, hi, hz,
      show P.D = 2 from rfl, show P.spec = transposeSpec from rfl,
      show P.cls = false from rfl, show L.readout = 1 from rfl,
      show L.reads 2 = {1} from rfl, Spec.outputClass, transposeSpec, max_def, min_def]
    split_ifs <;> norm_num at *

#print axioms vardim_borel_graph_rate

end TensorEngine.VardimReal.BorelTails
