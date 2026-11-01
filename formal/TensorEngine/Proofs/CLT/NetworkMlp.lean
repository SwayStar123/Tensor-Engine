import TensorEngine.Proofs.CLT.Network
import TensorEngine.Proofs.Programs.General.X.MlpTanh

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Programs Programs.GenX Limits

/-- The two matrix uses of the initialized MLP. -/
def initMat (k : ℕ) : Fin 3 := if k = 0 then 0 else 2

/-- First generate the input pre-activation, then apply the hidden matrix. -/
def initPhi (act : ℝ → ℝ) : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ :=
  fun k _ u => if k = 0 then 1 else act (eg u 0)

def initPsi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun _ _ _ => 0

lemma initPhi_jointPL {act : ℝ → ℝ} (ha : Lip act) : JointPL (initPhi act) := by
  intro k
  apply Plx.pl
  by_cases hk : k = 0
  · simp only [initPhi, hk, ite_true]
    exact plx_const 1
  · simp only [initPhi, hk, ite_false]
    exact (plx_eg_right 0).comp ha

lemma initPsi_jointPL : JointPL initPsi := fun _ => (plx_const 0).pl

/-- Rank stability follows from using each matrix once. -/
lemma init_rankStable (act : ℝ → ℝ) :
    RankStableG initMat (fun _ => false) (fun _ => 1) (initPhi act) initPsi 2 := by
  intro u j hu hj hm
  have hu0 : u = 0 := by omega
  have hj1 : j = 1 := by omega
  simp [initMat, hu0, hj1] at hm

def initRows (act : ℝ → ℝ) {n : ℕ} (W : Idx 3 n → ℝ) : Fin n → Fin 2 → ℝ :=
  GenX.gvarsT initMat (fun _ => false) (xM (fun _ => 1) (initPhi act) initPsi) n 2 W

/-- Input weights are initialized by independent normalized Gaussian row sums. -/
def initU {n : ℕ} (W : Idx 3 n → ℝ) : Fin n → Fin 2 → ℝ :=
  fun i => ![(Ops.linear (1 / Real.sqrt n) (blk W 0) (fun _ => 1)) i,
    (Ops.linear (1 / Real.sqrt n) (blk W 1) (fun _ => 1)) i]

lemma initRows_zero (act : ℝ → ℝ) {n : ℕ} (W : Idx 3 n → ℝ) (i : Fin n) :
    initRows act W i 0 = netH1 (initU W) ![1, 0] i := by
  simp [initRows, GenX.gvarsT, initMat, GenX.xin, xM, initPhi, initU, netH1,
    Ops.linear_apply, Fin.sum_univ_two]
  change Fin.snoc _ _ (Fin.last 0) = _
  rw [Fin.snoc_last]

lemma initRows_one (act : ℝ → ℝ) {n : ℕ} (W : Idx 3 n → ℝ) (i : Fin n) :
    initRows act W i 1 = netH2 act (blk W 2) (initU W) ![1, 0] i := by
  have h := gvarsT_col initMat (fun _ => false)
    (xM (fun _ => 1) (initPhi act) initPsi) W (show 1 < 2 by decide) i
  change initRows act W i 1 = _ at h
  rw [h]
  simp only [initMat, Nat.one_ne_zero, ite_false, Bool.false_eq_true]
  unfold netH2
  congr 2
  funext j
  rw [xin_xM_gvarsT initMat (fun _ => false) W _ _ _ (show 1 ≤ 2 by decide)]
  simp only [initPhi, Nat.one_ne_zero, ite_false, one_mul, eg, dite_eq_left (show 0 < 1 by decide)]
  exact congrArg act (initRows_zero act W j)

/-- The Gaussian readout is exactly the CLT rescaling of the executed μP output. -/
lemma init_readout_eq {n : ℕ} (act : ℝ → ℝ) (W : Idx 3 n → ℝ) (v : Fin n → ℝ) :
    Ops.linear (1 / Real.sqrt n) (fun _ : Fin 1 => v)
        (fun i => act (initRows act W i 1)) 0 =
      Real.sqrt n * netOut act (blk W 2) (initU W) v ![1, 0] := by
  by_cases hn : n = 0
  · subst hn
    simp [Ops.linear_apply, netOut_apply]
  have hnpos : 0 < n := Nat.pos_of_ne_zero hn
  simp only [Ops.linear_apply, initRows_one, netOut_apply]
  have hns : (Real.sqrt n) ^ 2 = (n : ℝ) := Real.sq_sqrt (Nat.cast_nonneg n)
  have hn0 : (n : ℝ) ≠ 0 := by positivity
  have hsn : Real.sqrt n ≠ 0 := by positivity
  field_simp
  rw [hns]

def initLimitRow (act : ℝ → ℝ) : (Fin 2 → ℝ) → Fin 2 → ℝ :=
  GenX.zG initMat (fun _ => false) (fun _ => 1) (initPhi act) 2
    (GenX.thetaStarG initMat (fun _ => false) (fun _ => 1) (initPhi act) initPsi 2 2)

/-- Variance of the limiting readout, computed by the executed program's row recursion. -/
def initVariance (act : ℝ → ℝ) : ℝ :=
  ∫ z, act (initLimitRow act z 1) * act (initLimitRow act z 1) ∂stdPi 2

lemma init_limit_zero (act : ℝ → ℝ) {m : ℕ} (hm : 0 < m) (z : Fin m → ℝ) :
    GenX.zG initMat (fun _ => false) (fun _ => 1) (initPhi act) m
      (GenX.thetaStarG initMat (fun _ => false) (fun _ => 1) (initPhi act) initPsi 2 m) z ⟨0, hm⟩ =
      z ⟨0, hm⟩ := by
  rw [zG_first_use _ _ _ _ (k := 0) (fun s hs => by omega) m hm,
    pivotStar_first _ _ _ _ _ hm (fun s hs => by omega)]
  simp [GenX.gramG, inpM, initPhi]

/-- The first nonlinear layer's covariance recursion. -/
def initFirstVariance (act : ℝ → ℝ) : ℝ :=
  ∫ z : Fin 1 → ℝ, act (z 0) * act (z 0) ∂stdPi 1

lemma init_limit_one (act : ℝ → ℝ) (z : Fin 2 → ℝ) :
    initLimitRow act z 1 = Real.sqrt (initFirstVariance act) * z 1 := by
  have hfirst : ∀ s < 1, initMat s ≠ initMat 1 := by
    intro s hs
    have : s = 0 := by omega
    simp [this, initMat]
  have hclass : ∀ s < 1, cls initMat (fun _ => false) s ≠ cls initMat (fun _ => false) 1 := by
    intro s hs he
    exact hfirst s hs ((cls_eq_iff initMat (fun _ => false)).1 he).1
  unfold initLimitRow
  have hz := zG_first_use initMat (fun _ => false) (fun _ => 1) (initPhi act)
    hfirst 2 (show 1 + 1 ≤ 2 by decide)
    (GenX.thetaStarG initMat (fun _ => false) (fun _ => 1) (initPhi act) initPsi 2 2) z
  have hindex : ∀ h : 1 < 2, (⟨1, h⟩ : Fin 2) = 1 := fun _ => Fin.ext rfl
  simp only [hindex] at hz
  have hz' : GenX.zG initMat (fun _ => false) (fun _ => 1) (initPhi act) 2
      (GenX.thetaStarG initMat (fun _ => false) (fun _ => 1) (initPhi act) initPsi 2 2) z 1 =
      GenX.pg (GenX.thetaStarG initMat (fun _ => false) (fun _ => 1) (initPhi act) initPsi 2 2) 0 1 1 * z 1 := by
    convert hz using 1
  rw [hz', pivotStar_first _ _ _ _ _ (show 1 < 2 by decide) hclass]
  congr 2
  unfold GenX.gramG initFirstVariance
  apply integral_congr_ae
  filter_upwards [] with ξ
  have hz0 := init_limit_zero act (m := 1) (show 0 < 1 by decide) ξ
  have hindex0 : ∀ h : 0 < 1, (⟨0, h⟩ : Fin 1) = 0 := fun _ => Fin.ext rfl
  simp only [hindex0] at hz0
  simp [inpM, initPhi, eg, hz0]

/-- The second nonlinear layer's covariance is obtained by one more Gaussian expectation. -/
theorem initVariance_recursion (act : ℝ → ℝ) :
    initVariance act = ∫ z : Fin 2 → ℝ,
      act (Real.sqrt (initFirstVariance act) * z 1) *
        act (Real.sqrt (initFirstVariance act) * z 1) ∂stdPi 2 := by
  simp only [initVariance, init_limit_one]

lemma integral_stdPi_coordinate {k : ℕ} (i : Fin k) {f : ℝ → ℝ} (hf : Measurable f) :
    (∫ z, f (z i) ∂stdPi k) = ∫ x, f x ∂gaussianReal 0 1 := by
  have h := integral_map (μ := stdPi k) (φ := fun z : Fin k → ℝ => z i)
    (f := f) (measurable_pi_apply i).aemeasurable hf.aestronglyMeasurable
  rw [← stdG_fin, map_coord] at h
  exact h.symm

lemma initFirstVariance_gaussian {act : ℝ → ℝ} (ha : Lip act) :
    initFirstVariance act = ∫ z, act z * act z ∂gaussianReal 0 1 :=
  integral_stdPi_coordinate 0 (ha.continuous.measurable.mul ha.continuous.measurable)

/-- Two Gaussian moment updates give the covariance of the non-iid hidden-layer readout. -/
theorem initVariance_gaussian_recursion {act : ℝ → ℝ} (ha : Lip act) :
    initVariance act = ∫ z,
      act (Real.sqrt (∫ x, act x * act x ∂gaussianReal 0 1) * z) *
        act (Real.sqrt (∫ x, act x * act x ∂gaussianReal 0 1) * z) ∂gaussianReal 0 1 := by
  rw [initVariance_recursion, initFirstVariance_gaussian ha]
  apply integral_stdPi_coordinate (1 : Fin 2) (f := fun z =>
    act (Real.sqrt (∫ x, act x * act x ∂gaussianReal 0 1) * z) *
      act (Real.sqrt (∫ x, act x * act x ∂gaussianReal 0 1) * z))
  exact (ha.continuous.measurable.comp (measurable_const.mul measurable_id)).mul
    (ha.continuous.measurable.comp (measurable_const.mul measurable_id))

lemma init_feature_pl {act : ℝ → ℝ} (ha : Lip act) :
    ∃ L p, PseudoLipschitz (fun u : Fin 2 → ℝ => act (u 1)) L p :=
  ((plx_coord 1).comp ha).pl

lemma init_limit_feature_pl {act : ℝ → ℝ} (ha : Lip act) :
    ∃ L p, PseudoLipschitz (fun z : Fin 2 → ℝ => act (initLimitRow act z 1)) L p := by
  obtain ⟨L, p, hp⟩ := init_feature_pl ha
  exact (locPL_comp_zGM initMat (fun _ => false) (fun _ => 1) (initPhi act)
    (initPhi_jointPL ha) _ hp).pl_at

/-- A positive activation lower bound makes the readout limit nondegenerate. -/
lemma initVariance_lower {act : ℝ → ℝ} (ha : Lip act) {c : ℝ} (hc : 0 ≤ c)
    (hact : ∀ x, c ≤ act x) : c ^ 2 ≤ initVariance act := by
  obtain ⟨L, p, hp⟩ := init_limit_feature_pl ha
  have hI := integrable_sq_of_pl hp
  have := integral_mono (integrable_const (c ^ 2)) hI (fun z => by
    dsimp
    nlinarith [hact (initLimitRow act z 1)])
  simpa [initVariance] using this

/-- A smooth, nonconstant activation with a uniform positive feature energy. -/
def shiftedTanh (x : ℝ) : ℝ := 2 + Real.tanh x

lemma shiftedTanh_lip : Lip shiftedTanh := by
  obtain ⟨L, hL, h⟩ := lip_tanh
  refine ⟨L, hL, fun x y => ?_⟩
  simpa [shiftedTanh] using h x y

lemma shiftedTanh_hasDerivAt (x : ℝ) :
    HasDerivAt shiftedTanh (1 - Real.tanh x ^ 2) x :=
  (hasDerivAt_tanh x).const_add 2

lemma shiftedTanh_nonconstant : shiftedTanh 1 ≠ shiftedTanh 0 := by
  intro h
  have ht : Real.tanh 1 = Real.tanh 0 := add_left_cancel h
  have := Real.tanh_injective ht
  norm_num at this

lemma shiftedTanh_lower (x : ℝ) : 1 ≤ shiftedTanh x := by
  have := (abs_lt.mp (Real.abs_tanh_lt_one x)).1
  unfold shiftedTanh
  linarith

theorem shiftedTanh_variance_pos : 0 < initVariance shiftedTanh := by
  have := initVariance_lower shiftedTanh_lip (c := 1) zero_le_one shiftedTanh_lower
  norm_num at this
  linarith

/-- The executed MLP has a CLT with covariance from the two-layer Gaussian recursion. -/
theorem init_mlp_readout_clt {act : ℝ → ℝ} (ha : Lip act) :
    TendstoInDistribution
      (fun n (p : (Idx 3 n → ℝ) × (Fin n → ℝ)) =>
        Real.sqrt n * netOut act (blk p.1 2) (initU p.1) p.2 ![1, 0]) atTop
      (fun z : ℝ => z) (fun n => (matsLaw 3 n).prod (stdPi n))
      (gaussianReal 0 (initVariance act).toNNReal) := by
  have h := network_readout_clt initMat (fun _ => false) (fun _ => 1)
    (initPhi_jointPL ha) initPsi_jointPL
    (F := fun _ : Fin 1 => fun u : Fin 2 → ℝ => act (u 1))
    (fun _ => init_feature_pl ha) (init_rankStable act) 0
  convert h using 1
  · funext n p
    exact (init_readout_eq act p.1 p.2).symm
  · rfl

/-- A smooth nonlinear witness has strictly positive limiting output variance. -/
theorem shiftedTanh_mlp_readout_clt :
    0 < initVariance shiftedTanh ∧
      TendstoInDistribution
        (fun n (p : (Idx 3 n → ℝ) × (Fin n → ℝ)) =>
          Real.sqrt n * netOut shiftedTanh (blk p.1 2) (initU p.1) p.2 ![1, 0]) atTop
        (fun z : ℝ => z) (fun n => (matsLaw 3 n).prod (stdPi n))
        (gaussianReal 0 (initVariance shiftedTanh).toNNReal) :=
  ⟨shiftedTanh_variance_pos, init_mlp_readout_clt shiftedTanh_lip⟩

#print axioms init_mlp_readout_clt
#print axioms initVariance_gaussian_recursion
#print axioms shiftedTanh_mlp_readout_clt

end TensorEngine.CLT
