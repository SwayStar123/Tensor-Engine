/- Compact learning-rate transfer for one executed nonlinear GenX SGD step. -/
import TensorEngine.Proofs.LearningRateTransfer.Uniform
import TensorEngine.Proofs.LearningRateTransfer.Init
import TensorEngine.Proofs.LearningRateTransfer.InitColumns
import TensorEngine.Proofs.LearningRateTransferOneStep
import TensorEngine.Proofs.Programs.General.X.MlpTanh

open MeasureTheory Set Filter Topology

noncomputable section

namespace TensorEngine.LearningRateTransfer

open Programs.GenX

/-- The one-step program's executed network, evaluated on its training input. -/
def oneStepOutput (act dact dl : ℝ → ℝ) (n : ℕ) (Ws : Programs.Idx 5 n → ℝ) (η : ℝ) : ℝ :=
  LearningRateTransferOneStep.stepOutput act dact dl (Programs.blk Ws 3)
    (mlpNetU (mlpG act dact dl 1 0 η Ws)) (mlpNetV (mlpG act dact dl 1 0 η Ws)) η

/-- Its deterministic Tensor Programs limit. -/
def oneStepLimit (act dact dl : ℝ → ℝ) (η : ℝ) : ℝ :=
  ∫ ξ, mlpPsi act dact dl 1 0 η 7
      (fun c : Fin 7 => pg (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl 1 0 η)
        (mlpPsi act dact dl 1 0 η) 7 7) 4 c c)
      (zG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl 1 0 η) 7
        (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl 1 0 η)
          (mlpPsi act dact dl 1 0 η) 7 7) ξ) ∂(Programs.stdPi 7)

lemma oneStep_pointwise {act dact dl : ℝ → ℝ}
    (ha : Lip act) (hd : Lip dact) (hl : Lip dl)
    (hact : ∃ x, act x ≠ 0) (hdact : ∃ x, dact x ≠ 0) (hdl : dl 0 ≠ 0) (η : ℝ) :
    ∀ ε > 0, Tendsto (fun n => Programs.matsLaw 5 n
      {Ws | ε ≤ |oneStepOutput act dact dl n Ws η - oneStepLimit act dact dl η|}) atTop (𝓝 0) :=
  out_after_limit 1 0 η ha hd hl hact hdact hdl

/-- An explicit common modulus on a compact learning-rate interval. -/
def oneStepModulus (κ a b : ℝ) : ℝ :=
  Real.sqrt (LearningRateTransferOneStep.modulusSq κ (κ * (1 + κ * Real.sqrt 2)) 8 2 (max |a| |b|))

lemma oneStep_common_lipschitz {act dact dl : ℝ → ℝ} {κ a b : ℝ}
    (hκ : 0 ≤ κ) (ha : ∀ x y, |act x - act y| ≤ κ * |x - y|)
    (hab : ∀ x, |act x| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ)
    (hl : ∀ x y, |dl x - dl y| ≤ κ * |x - y|) (hl0 : |dl 0| ≤ κ)
    {n : ℕ} (hn : 0 < n) (Ws : Programs.Idx 5 n → ℝ) (hg : oneStepGood Ws)
    (η ζ : ℝ) (_hη : η ∈ Icc a b) (hζ : ζ ∈ Icc a b) :
    |oneStepOutput act dact dl n Ws η - oneStepOutput act dact dl n Ws ζ| ≤
      oneStepModulus κ a b * |η - ζ| := by
  have hz : |ζ| ≤ max |a| |b| := by
    apply abs_le.mpr
    constructor
    · have hleft : -|a| ≤ a := neg_abs_le a
      have hmax := le_max_left |a| |b|
      linarith [hζ.1]
    · exact hζ.2.trans ((le_abs_self b).trans (le_max_right _ _))
  simp only [oneStepOutput, mlpNetU_eq_gaussianColumns, mlpNetV_eq_gaussianColumn]
  apply LearningRateTransferOneStep.step_output_lipschitz hκ (by positivity) (by norm_num)
    ha hab hdb hn (Programs.blk Ws 3)
    (fun i => ![Programs.GenX.gaussianColumn Ws 0 i, Programs.GenX.gaussianColumn Ws 1 i])
    (Programs.GenX.gaussianColumn Ws 2) hg.1 hg.2
  · exact LearningRateTransferOneStep.initial_derivative_bound hκ (by norm_num) hab hl hl0 hn _ _ _ hg.2
  · exact hz

private def positiveWidthGood (n : ℕ) : Set (Programs.Idx 5 n → ℝ) :=
  {Ws | 0 < n ∧ oneStepGood Ws}

private lemma positiveWidthGood_bad_limit :
    Tendsto (fun n => Programs.matsLaw 5 n (positiveWidthGood n)ᶜ) atTop (𝓝 0) := by
  refine oneStepGood_bad_limit.congr' (eventually_atTop.mpr ⟨1, fun n hn => ?_⟩)
  congr 1
  ext Ws
  simp [positiveWidthGood, show 0 < n by omega]

/-- Uniform convergence for one executed GenX update. All random regularity
    assumptions are discharged at Gaussian initialization. -/
theorem oneStep_uniform_output {act dact dl : ℝ → ℝ} {κ : ℝ}
    (hκ : 0 ≤ κ) (ha : ∀ x y, |act x - act y| ≤ κ * |x - y|)
    (hab : ∀ x, |act x| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ) (hd : Lip dact)
    (hl : ∀ x y, |dl x - dl y| ≤ κ * |x - y|) (hl0 : |dl 0| ≤ κ)
    (hact : ∃ x, act x ≠ 0) (hdact : ∃ x, dact x ≠ 0) (hdl : dl 0 ≠ 0) (a b : ℝ) :
    ∀ ε > 0, Tendsto (fun n => Programs.matsLaw 5 n
      {Ws | ∃ η ∈ Icc a b, ε ≤ |oneStepOutput act dact dl n Ws η - oneStepLimit act dact dl η|})
      atTop (𝓝 0) := by
  apply uniform_of_high_probability_lipschitz (Programs.matsLaw 5)
    (oneStepOutput act dact dl) (oneStepLimit act dact dl) (Icc a b)
    positiveWidthGood (oneStepModulus κ a b)
  · intro n Ws hg η hη ζ hζ
    exact oneStep_common_lipschitz hκ ha hab hdb hl hl0 hg.1 Ws hg.2 η ζ hη hζ
  · exact positiveWidthGood_bad_limit
  · intro η _
    exact oneStep_pointwise ⟨κ, hκ, ha⟩ hd ⟨κ, hκ, hl⟩ hact hdact hdl η
  · exact isCompact_Icc
  · exact Real.sqrt_nonneg _

theorem oneStep_limit_lipschitz {act dact dl : ℝ → ℝ} {κ : ℝ}
    (hκ : 0 ≤ κ) (ha : ∀ x y, |act x - act y| ≤ κ * |x - y|)
    (hab : ∀ x, |act x| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ) (hd : Lip dact)
    (hl : ∀ x y, |dl x - dl y| ≤ κ * |x - y|) (hl0 : |dl 0| ≤ κ)
    (hact : ∃ x, act x ≠ 0) (hdact : ∃ x, dact x ≠ 0) (hdl : dl 0 ≠ 0) (a b : ℝ) :
    ∀ η ∈ Icc a b, ∀ ζ ∈ Icc a b,
      |oneStepLimit act dact dl η - oneStepLimit act dact dl ζ| ≤ oneStepModulus κ a b * |η - ζ| := by
  apply limit_lipschitz_of_high_probability (Programs.matsLaw 5)
    (oneStepOutput act dact dl) (oneStepLimit act dact dl) (Icc a b)
    positiveWidthGood (oneStepModulus κ a b)
  · intro n Ws hg η hη ζ hζ
    exact oneStep_common_lipschitz hκ ha hab hdb hl hl0 hg.1 Ws hg.2 η ζ hη hζ
  · exact positiveWidthGood_bad_limit
  · intro η _
    exact oneStep_pointwise ⟨κ, hκ, ha⟩ hd ⟨κ, hκ, hl⟩ hact hdact hdl η

/-- Squared loss after the GenX update using the squared-loss output derivative. -/
def oneStepSquaredLoss (act dact : ℝ → ℝ) (y : ℝ) (n : ℕ)
    (Ws : Programs.Idx 5 n → ℝ) (η : ℝ) : ℝ :=
  (oneStepOutput act dact (fun f => f - y) n Ws η - y) ^ 2 / 2

def oneStepSquaredLimit (act dact : ℝ → ℝ) (y η : ℝ) : ℝ :=
  (oneStepLimit act dact (fun f => f - y) η - y) ^ 2 / 2

section Squared

variable {act dact : ℝ → ℝ} {κ y : ℝ}
    (hκ : 1 ≤ κ) (ha : ∀ x z, |act x - act z| ≤ κ * |x - z|)
    (hab : ∀ x, |act x| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ) (hd : Lip dact)
    (hact : ∃ x, act x ≠ 0) (hdact : ∃ x, dact x ≠ 0) (hy : y ≠ 0) (hyκ : |y| ≤ κ)

include hκ ha hab hdb hd hact hdact hy hyκ

private lemma squared_output_regular (a b : ℝ) :
    ContinuousOn (oneStepLimit act dact (fun f => f - y)) (Icc a b) ∧
    (∀ ε > 0, Tendsto (fun n => Programs.matsLaw 5 n {Ws | ∃ η ∈ Icc a b,
      ε ≤ |oneStepOutput act dact (fun f => f - y) n Ws η -
        oneStepLimit act dact (fun f => f - y) η|}) atTop (𝓝 0)) := by
  have hκ0 : 0 ≤ κ := zero_le_one.trans hκ
  have hl : ∀ x z : ℝ, |(x - y) - (z - y)| ≤ κ * |x - z| := by
    intro x z
    simp only [sub_sub_sub_cancel_right]
    simpa using mul_le_mul_of_nonneg_right hκ (abs_nonneg (x - z))
  have hl0 : |(0 : ℝ) - y| ≤ κ := by simpa using hyκ
  have hdl : (0 : ℝ) - y ≠ 0 := sub_ne_zero.mpr hy.symm
  have hLip := oneStep_limit_lipschitz hκ0 ha hab hdb hd hl hl0 hact hdact hdl a b
  have hf : LipschitzOnWith ⟨oneStepModulus κ a b, Real.sqrt_nonneg _⟩
      (oneStepLimit act dact (fun f => f - y)) (Icc a b) := by
    apply LipschitzOnWith.of_dist_le_mul
    intro x hx z hz
    change dist _ _ ≤ oneStepModulus κ a b * dist x z
    simpa only [Real.dist_eq] using hLip x hx z hz
  exact ⟨hf.continuousOn,
    oneStep_uniform_output hκ0 ha hab hdb hd hl hl0 hact hdact hdl a b⟩

/-- Uniform convergence of the actual squared training loss, with no uniform-error
    or random regularity hypothesis. -/
theorem oneStep_uniform_squared_loss (a b : ℝ) :
    ∀ ε > 0, Tendsto (fun n => Programs.matsLaw 5 n
      {Ws | ∃ η ∈ Icc a b, ε ≤ |oneStepSquaredLoss act dact y n Ws η -
        oneStepSquaredLimit act dact y η|}) atTop (𝓝 0) := by
  obtain ⟨hc, hu⟩ := squared_output_regular hκ ha hab hdb hd hact hdact hy hyκ a b
  have hca : ContinuousOn (fun η => |oneStepLimit act dact (fun f => f - y) η - y|) (Icc a b) :=
    (hc.sub continuousOn_const).abs
  have hbdd := (isCompact_Icc.image_of_continuousOn hca).bddAbove
  obtain ⟨B, hB⟩ := hbdd
  have hbound : ∀ η ∈ Icc a b, |oneStepLimit act dact (fun f => f - y) η - y| ≤ max 0 B := by
    intro η hη
    exact (hB (mem_image_of_mem _ hη)).trans (le_max_right _ _)
  have hs := uniform_square_loss_of_uniform (Programs.matsLaw 5)
    (oneStepOutput act dact (fun f => f - y)) (oneStepLimit act dact (fun f => f - y))
    (Icc a b) y (max 0 B) (le_max_left _ _) hbound hu
  intro ε hε
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (hs (2 * ε) (by positivity))
    (fun _ => zero_le) (fun n => measure_mono ?_)
  rintro Ws ⟨η, hη, hbad⟩
  refine ⟨η, hη, ?_⟩
  simp only [oneStepSquaredLoss, oneStepSquaredLimit, ← sub_div, abs_div, abs_two] at hbad
  linarith

/-- Every selected minimizer of the executed one-step loss converges to the unique
    minimizer of its limit on the same compact interval. -/
theorem oneStep_squared_argmin_transfer (a b ηStar : ℝ)
    (eta : ∀ n, (Programs.Idx 5 n → ℝ) → ℝ)
    (hmin : IsArgminOn (oneStepSquaredLimit act dact y) a b ηStar)
    (huniq : ∀ η ∈ Icc a b, oneStepSquaredLimit act dact y η =
      oneStepSquaredLimit act dact y ηStar → η = ηStar)
    (harg : ∀ n Ws, IsArgminOn (oneStepSquaredLoss act dact y n Ws) a b (eta n Ws)) :
    ∀ δ > 0, Tendsto (fun n => Programs.matsLaw 5 n {Ws | δ ≤ |eta n Ws - ηStar|}) atTop (𝓝 0) := by
  have hc := (squared_output_regular hκ ha hab hdb hd hact hdact hy hyκ a b).1
  have hcl : ContinuousOn (oneStepSquaredLimit act dact y) (Icc a b) :=
    ((hc.sub continuousOn_const).pow 2).div_const 2
  exact argmin_converges_of_uniform (Programs.matsLaw 5) (oneStepSquaredLoss act dact y)
    (oneStepSquaredLimit act dact y) a b ηStar eta hcl hmin huniq harg
    (oneStep_uniform_squared_loss hκ ha hab hdb hd hact hdact hy hyκ a b)

end Squared

private lemma tanh_squared_regular (y : ℝ) : ∃ κ : ℝ, 1 ≤ κ ∧
    (∀ x z, |Real.tanh x - Real.tanh z| ≤ κ * |x - z|) ∧
    (∀ x, |Real.tanh x| ≤ κ) ∧ (∀ x, |1 - Real.tanh x ^ 2| ≤ κ) ∧ |y| ≤ κ := by
  obtain ⟨K, hK, hLip⟩ := lip_tanh
  let κ := max K (max 1 |y|)
  have h1 : 1 ≤ κ := (le_max_left 1 |y|).trans (le_max_right _ _)
  refine ⟨κ, h1, fun x z => (hLip x z).trans
    (mul_le_mul_of_nonneg_right (le_max_left _ _) (abs_nonneg _)),
    fun x => (Real.abs_tanh_lt_one x).le.trans h1, fun x => ?_,
    (le_max_right 1 |y|).trans (le_max_right _ _)⟩
  have hb : |1 - Real.tanh x ^ 2| ≤ 1 := by
    rw [abs_of_nonneg (sub_nonneg.mpr (tanh_sq_le_one x))]
    linarith [sq_nonneg (Real.tanh x)]
  exact hb.trans h1

/-- A fully instantiated nonlinear Gaussian network: tanh, its actual derivative,
    and squared-loss SGD. No regularity or uniform-error assumption remains. -/
theorem tanh_oneStep_uniform_squared_loss (y : ℝ) (hy : y ≠ 0) (a b : ℝ) :
    ∀ ε > 0, Tendsto (fun n => Programs.matsLaw 5 n
      {Ws | ∃ η ∈ Icc a b, ε ≤ |oneStepSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) y n Ws η -
        oneStepSquaredLimit Real.tanh (fun x => 1 - Real.tanh x ^ 2) y η|}) atTop (𝓝 0) := by
  obtain ⟨κ, hκ, ha, hab, hdb, hyκ⟩ := tanh_squared_regular y
  exact oneStep_uniform_squared_loss hκ ha hab hdb lip_dtanh tanh_ne_zero_somewhere
    dtanh_ne_zero_somewhere hy hyκ a b

/-- Learning-rate transfer for the executed tanh network whenever its limiting
    squared loss has a unique minimizer on the tuning interval. -/
theorem tanh_oneStep_argmin_transfer (y : ℝ) (hy : y ≠ 0) (a b ηStar : ℝ)
    (eta : ∀ n, (Programs.Idx 5 n → ℝ) → ℝ)
    (hmin : IsArgminOn (oneStepSquaredLimit Real.tanh (fun x => 1 - Real.tanh x ^ 2) y) a b ηStar)
    (huniq : ∀ η ∈ Icc a b, oneStepSquaredLimit Real.tanh (fun x => 1 - Real.tanh x ^ 2) y η =
      oneStepSquaredLimit Real.tanh (fun x => 1 - Real.tanh x ^ 2) y ηStar → η = ηStar)
    (harg : ∀ n Ws, IsArgminOn (oneStepSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2) y n Ws)
      a b (eta n Ws)) :
    ∀ δ > 0, Tendsto (fun n => Programs.matsLaw 5 n {Ws | δ ≤ |eta n Ws - ηStar|}) atTop (𝓝 0) := by
  obtain ⟨κ, hκ, ha, hab, hdb, hyκ⟩ := tanh_squared_regular y
  exact oneStep_squared_argmin_transfer hκ ha hab hdb lip_dtanh tanh_ne_zero_somewhere
    dtanh_ne_zero_somewhere hy hyκ a b ηStar eta hmin huniq harg

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.oneStep_uniform_output
#print axioms TensorEngine.LearningRateTransfer.oneStep_uniform_squared_loss
#print axioms TensorEngine.LearningRateTransfer.oneStep_squared_argmin_transfer
#print axioms TensorEngine.LearningRateTransfer.tanh_oneStep_uniform_squared_loss
#print axioms TensorEngine.LearningRateTransfer.tanh_oneStep_argmin_transfer
