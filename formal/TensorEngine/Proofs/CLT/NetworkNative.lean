/- The initialized MLP CLT under its native independent Gaussian U, W, v law. -/
import TensorEngine.Proofs.CLT.NetworkInitLaw
import TensorEngine.Proofs.CLT.Transfer
import TensorEngine.Proofs.NetLaw.Transport

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Programs Programs.GenX Limits

lemma measurable_initU (n : ℕ) : Measurable (initU (n := n)) := by
  refine measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_
  fin_cases j <;> simp [initU, Ops.linear_apply, blk] <;> fun_prop

lemma stdG_map_initShape (n : ℕ) :
    (stdG ((Fin n × Fin 2) ⊕ (Fin n × Fin n))).map
        (fun y => ((fun i j => y (.inl (i, j))), fun i j => y (.inr (i, j)))) =
      (weightLaw n 2).prod (weightLaw n n) := by
  have hU : MeasurePreserving (fun (x : Fin n × Fin 2 → ℝ) (i : Fin n) (j : Fin 2) => x (i, j))
      (stdG (Fin n × Fin 2)) (weightLaw n 2) := ⟨by fun_prop, Blocks.stdG_nested n 2⟩
  have hW : MeasurePreserving (fun (x : Fin n × Fin n → ℝ) (i : Fin n) (j : Fin n) => x (i, j))
      (stdG (Fin n × Fin n)) (weightLaw n n) := ⟨by fun_prop, Blocks.stdG_nested n n⟩
  have hs := measurePreserving_sumPiEquivProdPi
    (X := fun _ : (Fin n × Fin 2) ⊕ (Fin n × Fin n) => ℝ) (fun _ => gaussianReal 0 1)
  exact ((hU.prod hW).comp hs).map_eq

/-- The program initializer gives the usual independent Gaussian input and hidden matrices. -/
theorem init_input_hidden_law (n : ℕ) :
    (matsLaw 3 n).map (fun Ws => (initU Ws, blk Ws 2)) =
      (weightLaw n 2).prod (weightLaw n n) := by
  have hflat := init_weights_gaussian n
  have hm : Measurable (fun Ws : Idx 3 n → ℝ =>
      Sum.elim (fun p : Fin n × Fin 2 => initU Ws p.1 p.2)
        (fun p : Fin n × Fin n => blk Ws 2 p.1 p.2)) := by
    apply measurable_pi_iff.2
    intro k
    cases k with
    | inl p =>
      change Measurable (fun Ws : Idx 3 n → ℝ => initU Ws p.1 p.2)
      exact (measurable_pi_apply p.2).comp
        ((measurable_pi_apply p.1).comp (measurable_initU n))
    | inr p =>
      exact measurable_pi_apply _
  have hs : Measurable (fun y : ((Fin n × Fin 2) ⊕ (Fin n × Fin n) → ℝ) =>
      ((fun i j => y (.inl (i, j))), fun i j => y (.inr (i, j)))) := by fun_prop
  have h := Measure.map_map hs hm (μ := matsLaw 3 n)
  rw [hflat, stdG_map_initShape] at h
  exact h.symm

/-- Read the program's initializer and its independent readout as native network weights. -/
def nativeInitMap (n : ℕ) (p : (Idx 3 n → ℝ) × (Fin n → ℝ)) :
    (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) :=
  (initU p.1, blk p.1 2, p.2)

lemma measurable_nativeInitMap (n : ℕ) : Measurable (nativeInitMap n) :=
  ((measurable_initU n).comp measurable_fst).prodMk
    (((measurable_blk 2).comp measurable_fst).prodMk measurable_snd)

/-- Exact joint native initialization law, including independence of the readout. -/
theorem native_init_law (n : ℕ) :
    ((matsLaw 3 n).prod (stdPi n)).map (nativeInitMap n) = netLawD 2 n := by
  have hp : MeasurePreserving (fun Ws : Idx 3 n → ℝ => (initU Ws, blk Ws 2))
      (matsLaw 3 n) ((weightLaw n 2).prod (weightLaw n n)) :=
    ⟨(measurable_initU n).prodMk (measurable_blk 2), init_input_hidden_law n⟩
  exact ((measurePreserving_prodAssoc (weightLaw n 2) (weightLaw n n) (stdPi n)).comp
    (hp.prod (MeasurePreserving.id (stdPi n)))).map_eq

/-- The executed MLP CLT under iid Gaussian U, W, and v, without a convergence hypothesis. -/
theorem native_mlp_readout_clt {act : ℝ → ℝ} (ha : Lip act) :
    TendstoInDistribution
      (fun n (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) =>
        Real.sqrt n * netOut act θ.2.1 θ.1 θ.2.2 ![1, 0]) atTop
      (fun z : ℝ => z) (netLawD 2) (gaussianReal 0 (initVariance act).toNNReal) := by
  have hm : ∀ n, Measurable (fun θ :
      (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) =>
        Real.sqrt n * netOut act θ.2.1 θ.1 θ.2.2 ![1, 0]) := by
    intro n
    have hact := ha.continuous.measurable
    simp only [netOut, netH2, netH1, Ops.linear_apply]
    fun_prop
  refine tendstoInDistribution_of_map_eq (init_mlp_readout_clt ha)
    (fun n => (hm n).aemeasurable) ?_
  intro n
  rw [← native_init_law n, Measure.map_map (hm n) (measurable_nativeInitMap n)]
  rfl

/-- Native Gaussian initialization has a smooth nonlinear witness with strictly positive variance. -/
theorem native_shiftedTanh_readout_clt :
    0 < initVariance shiftedTanh ∧
      TendstoInDistribution
        (fun n (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) =>
          Real.sqrt n * netOut shiftedTanh θ.2.1 θ.1 θ.2.2 ![1, 0]) atTop
        (fun z : ℝ => z) (netLawD 2) (gaussianReal 0 (initVariance shiftedTanh).toNNReal) :=
  ⟨shiftedTanh_variance_pos, native_mlp_readout_clt shiftedTanh_lip⟩

#print axioms init_input_hidden_law
#print axioms native_init_law
#print axioms native_mlp_readout_clt
#print axioms native_shiftedTanh_readout_clt

end TensorEngine.CLT
