/- The executed T-step SGD MLP under a non-Gaussian hidden matrix (task 41). With block w₀ of the program's array iid μ
   and the other blocks Gaussian (`mixLaw μ {w₀}`), the read-off of the network (W = block w₀; U, v the normalised row
   sums of Gaussian blocks) has law `netLawMu μ d n` (`mixLaw_map_blockNetworkD`): split block w₀ off
   (`measurePreserving_split_mix`) and identify the marginal of (U, v) from the Gaussian identity
   `matsLaw_map_blockNetworkD`. With the universality of the frozen program (`tExec_out_limit_univ`) the executed
   network converges to the Gaussian limit when W is iid standardised sub-Gaussian
   (`mlpT_network_law_univ`; non-vacuous: tanh with the logistic loss and uniform W, `mlpT_tanh_logistic_univ`). -/
import TensorEngine.Proofs.NetLaw.Sgd
import TensorEngine.Proofs.Programs.Univ.Layered.Split
import TensorEngine.Proofs.Programs.Univ.MlpT
import TensorEngine.Proofs.Programs.Univ.PolyComp
import TensorEngine.Proofs.Programs.Univ.Tanh
import TensorEngine.Proofs.Programs.Univ.Witnesses

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Univ

open GenX

variable {M n d : ℕ}

/-- The entries of U's and v's columns, read from the entries outside block m. -/
def restRead (m wv : Fin M) (wU : Fin d → Fin M) (b : Rest M n m → ℝ) :
    (Fin n → Fin d → ℝ) × (Fin n → ℝ) :=
  (fun i j => gaussianColumn (join m 0 b) (wU j) i, gaussianColumn (join m 0 b) wv)

/-- (W, (U, v)) ↦ (U, (W, v)). -/
def netEquiv : (Fin n → Fin n → ℝ) × (Fin n → Fin d → ℝ) × (Fin n → ℝ) ≃ᵐ
    (Fin n → Fin d → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) :=
  (MeasurableEquiv.prodAssoc.symm.trans
    (MeasurableEquiv.prodCongr MeasurableEquiv.prodComm (MeasurableEquiv.refl _))).trans MeasurableEquiv.prodAssoc

lemma netEquiv_apply (a : Fin n → Fin n → ℝ) (u : Fin n → Fin d → ℝ) (v : Fin n → ℝ) :
    netEquiv (a, u, v) = (u, a, v) := rfl

lemma measurable_join_right (m : Fin M) (a : Fin n → Fin n → ℝ) : Measurable (join m a : (Rest M n m → ℝ) → _) := by
  refine measurable_pi_iff.2 fun e => ?_
  by_cases h : e.1 = m
  · simp [join, h]
  · simp only [join, h, dite_false]
    fun_prop

lemma measurable_restRead (m wv : Fin M) (wU : Fin d → Fin M) : Measurable (restRead (n := n) m wv wU) :=
  (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => (measurable_pi_apply i).comp
    ((measurable_gaussianColumn (wU j)).comp (measurable_join_right m 0))).prodMk
    ((measurable_gaussianColumn wv).comp (measurable_join_right m 0))

lemma eq_join_split (m : Fin M) (Ws : Idx M n → ℝ) : Ws = join m (splitEquiv m Ws).1 (splitEquiv m Ws).2 := by
  rw [← splitEquiv_symm_apply, Prod.mk.eta, MeasurableEquiv.symm_apply_apply]

/-- The network read from blocks other than w₀ depends on the array only through the entries outside block w₀. -/
lemma blockNetworkD_eq_split {w₀ wv : Fin M} {wU : Fin d → Fin M} (h0 : ∀ j, wU j ≠ w₀) (hv : wv ≠ w₀)
    (Ws : Idx M n → ℝ) : blockNetworkD Ws w₀ wv wU =
      netEquiv ((splitEquiv w₀ Ws).1, restRead w₀ wv wU (splitEquiv w₀ Ws).2) := by
  have hcol : ∀ w, w ≠ w₀ → gaussianColumn Ws w = gaussianColumn (join w₀ 0 (splitEquiv w₀ Ws).2) w := by
    intro w hw
    conv_lhs => rw [eq_join_split w₀ Ws]
    have : blk (join w₀ (splitEquiv w₀ Ws).1 (splitEquiv w₀ Ws).2) w = blk (join w₀ 0 (splitEquiv w₀ Ws).2) w := by
      funext i j
      simp [blk, join, hw]
    simp only [gaussianColumn, this]
  have hblk : blk Ws w₀ = (splitEquiv w₀ Ws).1 := by
    conv_lhs => rw [eq_join_split w₀ Ws]
    funext i j
    simp [blk, join]
  simp only [blockNetworkD, restRead, netEquiv_apply, hblk]
  refine Prod.ext (funext fun i => funext fun j => ?_) (Prod.ext rfl ?_)
  · exact congrFun (hcol _ (h0 j)) i
  · exact hcol _ hv

section Law

variable (μ : Measure ℝ) [IsProbabilityMeasure μ]

lemma netLawMu_eq_map :
    netLawMu μ d n = ((blockLaw μ n).prod ((Limits.weightLaw n d).prod (stdPi n))).map netEquiv := by
  have h1 := (measurePreserving_prodAssoc (blockLaw μ n) (Limits.weightLaw n d) (stdPi n)).symm
    MeasurableEquiv.prodAssoc
  have h2 := (Measure.measurePreserving_swap (μ := blockLaw μ n) (ν := Limits.weightLaw n d)).prod
    (MeasurePreserving.id (stdPi n))
  have h3 := measurePreserving_prodAssoc (Limits.weightLaw n d) (blockLaw μ n) (stdPi n)
  exact (h3.comp (h2.comp h1)).map_eq.symm

variable {μ} {w₀ wv : Fin M} {wU : Fin d → Fin M}

/-- The network law under a Gaussian array with block w₀ replaced by an iid μ array: W independent of (U, v). -/
lemma map_blockNetworkD_split (h0 : ∀ j, wU j ≠ w₀) (hv : wv ≠ w₀) :
    (prodLaw fun e : Idx M n => if e.1 = w₀ then μ else gaussianReal 0 1).map
        (fun Ws => blockNetworkD Ws w₀ wv wU) =
      ((blockLaw μ n).prod ((restLaw (gaussianReal 0 1) M n w₀).map (restRead w₀ wv wU))).map netEquiv := by
  have hf : (fun Ws : Idx M n → ℝ => blockNetworkD Ws w₀ wv wU) =
      netEquiv ∘ Prod.map (id : (Fin n → Fin n → ℝ) → _) (restRead w₀ wv wU) ∘ splitEquiv w₀ := funext (blockNetworkD_eq_split h0 hv)
  have hr : Measurable (Prod.map (id : (Fin n → Fin n → ℝ) → _) (restRead (n := n) w₀ wv wU)) :=
    measurable_id.prodMap (measurable_restRead _ _ _)
  rw [hf, ← Measure.map_map netEquiv.measurable (hr.comp (splitEquiv w₀).measurable),
    ← Measure.map_map hr (splitEquiv w₀).measurable, (measurePreserving_split_mix μ (gaussianReal 0 1) w₀).map_eq,
    ← Measure.map_prod_map _ _ measurable_id (measurable_restRead _ _ _), Measure.map_id]

/-- The marginal of (U, v) under the Gaussian blocks outside w₀ is the iid Gaussian law: the Gaussian identity
    `matsLaw_map_blockNetworkD` with W integrated out. -/
lemma map_restRead (hU : Function.Injective wU) (h0 : ∀ j, wU j ≠ w₀) (hv : ∀ j, wU j ≠ wv) (h0v : w₀ ≠ wv) :
    (restLaw (gaussianReal 0 1) M n w₀).map (restRead w₀ wv wU) = (Limits.weightLaw n d).prod (stdPi n) := by
  have hG := matsLaw_map_blockNetworkD (n := n) hU h0 hv h0v
  have e : matsLaw M n = prodLaw fun e : Idx M n => if e.1 = w₀ then gaussianReal 0 1 else gaussianReal 0 1 := by
    simp [matsLaw, prodLaw]
  rw [e, map_blockNetworkD_split h0 h0v.symm, ← netLawMu_gaussian, netLawMu_eq_map] at hG
  have hc := MeasurableEquiv.map_measurableEquiv_injective netEquiv hG
  refine Measure.ext fun s _ => ?_
  simpa [Measure.prod_prod] using congrArg (fun m => m (Set.univ ×ˢ s)) hc

/-- **Block w₀ iid μ and the other blocks Gaussian give the network law with hidden matrix iid μ.** -/
theorem mixLaw_map_blockNetworkD (hU : Function.Injective wU) (h0 : ∀ j, wU j ≠ w₀) (hv : ∀ j, wU j ≠ wv)
    (h0v : w₀ ≠ wv) : (mixLaw μ {w₀} n).map (fun Ws => blockNetworkD Ws w₀ wv wU) = netLawMu μ d n := by
  have e : mixLaw μ {w₀} n = prodLaw fun e : Idx M n => if e.1 = w₀ then μ else gaussianReal 0 1 := by
    simp [mixLaw]
  rw [e, map_blockNetworkD_split h0 h0v.symm, map_restRead hU h0 hv h0v, netLawMu_eq_map]

variable (μ)

/-- The standard four-block read-off of `mixLaw μ {block 0}` has the network law with hidden matrix iid μ. -/
theorem mixLaw_readsNet (hM : 3 < M) : ReadsNet hM (fun n => mixLaw μ {blkI hM 0} n) μ := fun _ =>
  mixLaw_map_blockNetworkD (blkI_distinct hM).1 (blkI_distinct hM).2.1 (blkI_distinct hM).2.2.1
    (blkI_distinct hM).2.2.2

end Law

/-- **The executed T-step SGD network with hidden matrix iid μ converges to the Gaussian limit** (U, v iid N(0, 1)). -/
theorem mlpT_network_law_univ (μ : Measure ℝ) (hμ : Std μ) (hs : SubG μ) (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ)
    (haP : PolySmooth fun u : Fin 1 → ℝ => act (u 0)) (hdP : PolySmooth fun u : Fin 1 → ℝ => dact (u 0))
    (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (hB : ∃ B, ∀ x, |dact x| ≤ B) :
    ∀ t ≤ T, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawMu μ 2 n {θ | ε ≤ |netOut act (sgdRun act dact dl η θ t).2.1
        (sgdRun act dact dl η θ t).1 (sgdRun act dact dl η θ t).2.2 ![1, 0]
      - ∫ ξ, tPsi act dact dl η T (outIdx T t)
          (fun c : Fin (outIdx T t) => GenX.pg (GenX.thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T)
            (tPsi act dact dl η T) (tK T) (outIdx T t)) 4 c c)
          (GenX.zG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (outIdx T t)
            (GenX.thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T)
              (outIdx T t)) ξ)
        ∂(stdPi (outIdx T t))|}) atTop (𝓝 0) := by
  intro t ht
  have := hμ.prob
  obtain ⟨B, hB⟩ := hB
  exact sgd_out_limit_netLaw act dact dl ha.continuous.measurable hd.continuous.measurable
    hl.continuous.measurable η T t (mixLaw_readsNet μ (three_lt_tK T))
    (tExec_out_limit_univ hμ hs ha hd hB hl haP hdP {blkI (three_lt_tK T) 0} ht)

theorem polySmooth_tanh : PolySmooth fun u : Fin 1 → ℝ => Real.tanh (u 0) :=
  polySmooth_comp_coord contDiff_tanh iteratedDeriv_tanh_bound 0

theorem polySmooth_one_sub_tanh_sq : PolySmooth fun u : Fin 1 → ℝ => 1 - Real.tanh (u 0) ^ 2 := by
  simpa only [pow_two] using (polySmooth_const 1).sub (polySmooth_tanh.mul polySmooth_tanh)

/-- **Non-vacuity**: tanh (act' = 1 − tanh²) with the logistic loss and a uniform [-√3, √3] hidden matrix (PyTorch's
    default init) meet every hypothesis, so the executed network converges to the Gaussian limit. -/
theorem mlpT_tanh_logistic_univ :
    (PolySmooth (fun u : Fin 1 → ℝ => Real.tanh (u 0)) ∧
      PolySmooth (fun u : Fin 1 → ℝ => 1 - Real.tanh (u 0) ^ 2)) ∧
    (Std (uniformLaw (√3)) ∧ SubG (uniformLaw (√3))) ∧
    ∀ μ : Measure ℝ, Std μ → SubG μ → ∀ (η : ℝ) (T t : ℕ), t ≤ T → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => netLawMu μ 2 n {θ | ε ≤ |netOut Real.tanh
          (sgdRun Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic η θ t).2.1
          (sgdRun Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic η θ t).1
          (sgdRun Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic η θ t).2.2 ![1, 0]
        - ∫ ξ, tPsi Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic η T (outIdx T t)
            (fun c : Fin (outIdx T t) => GenX.pg (GenX.thetaStarG (tMat T) (tTr T) (fun _ => 1)
              (tPhi Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic η T)
              (tPsi Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic η T) (tK T) (outIdx T t)) 4 c c)
            (GenX.zG (tMat T) (tTr T) (fun _ => 1) (tPhi Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic η T)
              (outIdx T t) (GenX.thetaStarG (tMat T) (tTr T) (fun _ => 1)
                (tPhi Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic η T)
                (tPsi Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic η T) (tK T) (outIdx T t)) ξ)
          ∂(stdPi (outIdx T t))|}) atTop (𝓝 0) := by
  refine ⟨⟨polySmooth_tanh, polySmooth_one_sub_tanh_sq⟩, std_subG_uniform, fun μ hμ hs η T t ht => ?_⟩
  refine mlpT_network_law_univ μ hμ hs Real.tanh _ dlogistic η T polySmooth_tanh polySmooth_one_sub_tanh_sq lip_tanh
    lip_dtanh lip_dlogistic ⟨1, fun x => ?_⟩ t ht
  have := tanh_sq_le_one x
  rw [abs_le]
  constructor <;> nlinarith [sq_nonneg (Real.tanh x)]

end TensorEngine.Programs.Univ
