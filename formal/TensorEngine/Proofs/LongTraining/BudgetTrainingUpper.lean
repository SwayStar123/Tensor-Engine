/- Closed upper bounds on the actual constant-rate training certificate. -/
import TensorEngine.Proofs.LongTraining.BudgetEnvelope
import TensorEngine.Proofs.LongTraining.BudgetRegularityUpper
import TensorEngine.Proofs.LongTraining.BudgetRateUpper
import TensorEngine.Proofs.LongTraining.BudgetSharpEnvelope

noncomputable section

namespace TensorEngine.RatesGen

/-- An elementary power upper bound for the Gaussian moment constant `gm`. -/
def gaussianMomentUpper (m q : ℕ) : ℝ :=
  4 * ((m : ℝ) + 1) ^ (q + 1) * ((q : ℝ) + 1) ^ q

lemma gm_le_gaussianMomentUpper (m q : ℕ) : gm m q ≤ gaussianMomentUpper m q := by
  have hfac : (q.factorial : ℝ) ≤ ((q : ℝ) + 1) ^ q := by
    exact_mod_cast (q.factorial_le_pow.trans (Nat.pow_le_pow_left (Nat.le_succ q) q))
  exact mul_le_mul_of_nonneg_left hfac (by positivity)

lemma gaussianMomentUpper_nonneg (m q : ℕ) : 0 ≤ gaussianMomentUpper m q := by
  unfold gaussianMomentUpper
  positivity

def trainingEnvelopeDegree (T : ℕ) : ℕ := 3 * 4 ^ (T + 2)

lemma trainingEnvelopeDegree_ge (T : ℕ) : T + 2 ≤ trainingEnvelopeDegree T := by
  have h : T + 2 < 4 ^ (T + 2) := Nat.lt_pow_self (by decide : 1 < 4)
  unfold trainingEnvelopeDegree
  omega

lemma trainingRegularityBase_le_cube {b η Θ : ℝ} {T : ℕ}
    (hb : 1 ≤ b) (ha : trainingRegularityBase η 0 T ≤ b) (hΘ : 0 ≤ Θ) :
    trainingRegularityBase η Θ T ≤ (b * (Θ + 1)) ^ 3 := by
  have hab : trainingRegularityBase η 0 T ≤ b ^ 3 := ha.trans (le_self_pow₀ hb (by decide))
  calc
    _ = trainingRegularityBase η 0 T * (Θ + 1) ^ 3 := by simp [trainingRegularityBase]
    _ ≤ b ^ 3 * (Θ + 1) ^ 3 := mul_le_mul_of_nonneg_right hab (by positivity)
    _ = (b * (Θ + 1)) ^ 3 := (mul_pow _ _ _).symm

lemma training_QEnvelope {b η Θ : ℝ} {T : ℕ}
    (hb : 1 ≤ b) (ha : trainingRegularityBase η 0 T ≤ b) (hΘ : 0 ≤ Θ) :
    QEnvelope (b * (Θ + 1)) (trainingEnvelopeDegree T) (tPhiC 2 η Θ T) ∧
    QEnvelope (b * (Θ + 1)) (trainingEnvelopeDegree T) (tPsiC 2 η Θ T) := by
  have hbase := trainingRegularityBase_le_cube hb ha hΘ
  have hLp : (tPhiC 2 η Θ T).L ≤ (b * (Θ + 1)) ^ trainingEnvelopeDegree T := by
    calc
      _ ≤ trainingRegularityBase η Θ T ^ (4 ^ (T + 2)) := tPhiC_L_upper η hΘ T
      _ ≤ ((b * (Θ + 1)) ^ 3) ^ (4 ^ (T + 2)) := pow_le_pow_left₀
        (zero_le_one.trans (trainingRegularityBase_one_le η hΘ T)) hbase _
      _ = _ := by rw [← pow_mul]; rfl
  have hLs : (tPsiC 2 η Θ T).L ≤ (b * (Θ + 1)) ^ trainingEnvelopeDegree T := by
    calc
      _ ≤ trainingRegularityBase η Θ T ^ (4 ^ (T + 2)) := tPsiC_L_upper η hΘ T
      _ ≤ ((b * (Θ + 1)) ^ 3) ^ (4 ^ (T + 2)) := pow_le_pow_left₀
        (zero_le_one.trans (trainingRegularityBase_one_le η hΘ T)) hbase _
      _ = _ := by rw [← pow_mul]; rfl
  have hφ0 : 0 ≤ (tPhiC 2 η Θ T).L := zero_le_one.trans (le_max_left _ _)
  have hψ0 := hφ0.trans (tPhiC_L_le_tPsiC_L (by norm_num : (1 : ℝ) ≤ 2) hΘ η T)
  have hdeg := trainingEnvelopeDegree_ge T
  have hp := tPhiC_degrees 2 η Θ T
  have hs := tPsiC_degrees 2 η Θ T
  refine ⟨⟨hφ0, hLp, ?_, ?_⟩, ⟨hψ0, hLs, ?_, ?_⟩⟩
  · change (tPhiC 2 η Θ T).p ≤ trainingEnvelopeDegree T
    rw [hp.1]; omega
  · change (tPhiC 2 η Θ T).g ≤ trainingEnvelopeDegree T
    rw [hp.2]; omega
  · change (tPsiC 2 η Θ T).p ≤ trainingEnvelopeDegree T
    rw [hs.1]; omega
  · change (tPsiC 2 η Θ T).g ≤ trainingEnvelopeDegree T
    rw [hs.2]; omega

/-- The sharp row envelope keeps the Lipschitz degree separate from its coefficient. -/
def trainingIntegrandDegree (T K : ℕ) : ℕ :=
  sharpIntegrandExp (trainingEnvelopeDegree T) (T + 2) K

theorem training_integrands_upper {b η Θ : ℝ} {T K cm k : ℕ}
    (hb : 3 ≤ b) (hK : (K : ℝ) ≤ b) (ha : trainingRegularityBase η 0 T ≤ b)
    (hΘ : 0 ≤ Θ) (hk : k ≤ K) :
    QEnvelope (b * (Θ + 1)) (trainingIntegrandDegree T K)
      (qGram (fun _ => 1) (fun _ => tPhiC 2 η Θ T) Θ cm k) ∧
    QEnvelope (b * (Θ + 1)) (trainingIntegrandDegree T K)
      (qRes (fun _ => 1) (fun _ => tPhiC 2 η Θ T) Θ cm k
        (qSt (fun _ => 1) (fun _ => tPhiC 2 η Θ T) Θ cm k)) ∧
    QEnvelope (b * (Θ + 1)) (trainingIntegrandDegree T K)
      (qZd (fun _ => 1) (fun _ => tPhiC 2 η Θ T) Θ cm k) ∧
    QEnvelope (b * (Θ + 1)) (trainingIntegrandDegree T K)
      (qHs (fun _ => 1) (fun _ => tPhiC 2 η Θ T) Θ cm k) ∧
    QEnvelope (b * (Θ + 1)) (trainingIntegrandDegree T K)
      (qMom (fun _ => 1) (fun _ => tPhiC 2 η Θ T) Θ cm (fun _ => tPsiC 2 η Θ T) k) := by
  have hqc := training_QEnvelope (by linarith : 1 ≤ b) ha hΘ
  have hp := tPhiC_degrees 2 η Θ T
  have hs := tPsiC_degrees 2 η Θ T
  apply qIntegrands_sharp_power_envelope (by nlinarith) hΘ (by nlinarith)
    (hK.trans (by nlinarith)) hqc.1 hqc.2 (P := T + 2)
      (by rw [hp.1]; omega) (by rw [hp.2]; omega)
      (by rw [hs.1]) (by rw [hs.2]; omega) cm hk

/-- An explicit base for the elementary upper envelope. Its only model-dependent
quantity is the stated inverse pivot floor. -/
def trainingEnvelopeBase (η lam : ℝ) (T K cm : ℕ) : ℝ :=
  3 + K + cm + |lam⁻¹| + trainingRegularityBase η 0 T +
    gaussianMomentUpper K (trainingIntegrandDegree T K)

lemma trainingEnvelopeBase_bounds (η lam : ℝ) (T K cm : ℕ) :
    let b := trainingEnvelopeBase η lam T K cm
    3 ≤ b ∧ (K : ℝ) ≤ b ∧ (cm : ℝ) ≤ b ∧ lam⁻¹ ≤ b ∧
      trainingRegularityBase η 0 T ≤ b ∧
      gm K (trainingIntegrandDegree T K) ≤ b := by
  have hA := trainingRegularityBase_one_le η (le_refl 0) T
  have hG := gaussianMomentUpper_nonneg K (trainingIntegrandDegree T K)
  have hGU := gm_le_gaussianMomentUpper K (trainingIntegrandDegree T K)
  have hK : (0 : ℝ) ≤ K := Nat.cast_nonneg K
  have hcm : (0 : ℝ) ≤ cm := Nat.cast_nonneg cm
  have hlam := abs_nonneg lam⁻¹
  have hlam' := le_abs_self lam⁻¹
  dsimp [trainingEnvelopeBase]
  exact ⟨by linarith, by linarith, by linarith, by linarith, by linarith, by linarith⟩

/-- Closed elementary upper bound on the precise `thBd` used by constant-rate training. -/
theorem training_thBd_upper (η lam : ℝ) (T K cm : ℕ) :
    thBd (fun _ => 1) (fun Θ _ => tPhiC 2 η Θ T) (fun Θ _ => tPsiC 2 η Θ T) lam cm K + 1 ≤
      trainingEnvelopeBase η lam T K cm ^
        ((4 * trainingIntegrandDegree T K + 10) ^ (K + 1)) := by
  obtain ⟨hb, hK, hcm, hlam, ha, hgm⟩ := trainingEnvelopeBase_bounds η lam T K cm
  have hb1 : 1 ≤ trainingEnvelopeBase η lam T K cm := by linarith
  exact thBd_upper_of_integrands hb hK hcm hlam hgm
    (fun Θ hΘ k hk => (training_integrands_upper hb hK ha hΘ hk).1)
    (fun Θ hΘ k hk => (training_integrands_upper hb hK ha hΘ hk).2.2.1)
    (fun Θ hΘ k hk => (training_integrands_upper hb hK ha hΘ hk).2.2.2.2)

#print axioms training_QEnvelope
#print axioms training_thBd_upper

/-- Closed power bound on the parameter magnitude plus one. -/
def parameterThetaUpper (b : ℝ) (F K : ℕ) : ℝ :=
  b ^ ((4 * F + 10) ^ (K + 1))

/-- An elementary scalar base for the final moment-tail coefficients. -/
def parameterRateUpperBase (b : ℝ) (F K : ℕ) : ℝ :=
  let U := parameterThetaUpper b F K
  16 + b + U + (b * U) ^ F + 16 ^ F + gaussianMomentUpper (K + 1) (4 * F)

def parameterCoefficientUpper (b : ℝ) (F K : ℕ) : ℝ :=
  parameterRateUpperBase b F K ^ (64 * (K + 1) ^ 2)

def trainingThetaUpper (b : ℝ) (T K : ℕ) : ℝ :=
  parameterThetaUpper b (trainingIntegrandDegree T K) K

def trainingRateUpperBase (b : ℝ) (T K : ℕ) : ℝ :=
  parameterRateUpperBase b (trainingIntegrandDegree T K) K

def trainingCoefficientUpper (b : ℝ) (T K : ℕ) : ℝ :=
  parameterCoefficientUpper b (trainingIntegrandDegree T K) K

/-- A direct elementary bound on the complete training-rate recursion. This form
accepts any base majorizing the inverse pivot floor and the displayed data. -/
theorem rMom_upper_of_integrands {b lam : ℝ} (F K cm : ℕ) (cφ cψ : ℝ → QC)
    (hb : 3 ≤ b) (hK : (K : ℝ) ≤ b) (hcm : (cm : ℝ) ≤ b)
    (hlam : 0 < lam) (hl : lam⁻¹ ≤ b) (hgm : gm K F ≤ b)
    (hcapsAll : ∀ Θ, 0 ≤ Θ → ∀ k ≤ K,
      QEnvelope (b * (Θ + 1)) F (qGram (fun _ => 1) (fun _ => cφ Θ) Θ cm k) ∧
      QEnvelope (b * (Θ + 1)) F
        (qRes (fun _ => 1) (fun _ => cφ Θ) Θ cm k (qSt (fun _ => 1) (fun _ => cφ Θ) Θ cm k)) ∧
      QEnvelope (b * (Θ + 1)) F (qZd (fun _ => 1) (fun _ => cφ Θ) Θ cm k) ∧
      QEnvelope (b * (Θ + 1)) F (qHs (fun _ => 1) (fun _ => cφ Θ) Θ cm k) ∧
      QEnvelope (b * (Θ + 1)) F (qMom (fun _ => 1) (fun _ => cφ Θ) Θ cm (fun _ => cψ Θ) k)) :
    let Θ := thBd (fun _ => 1) (fun Θ _ => cφ Θ) (fun Θ _ => cψ Θ) lam cm K
    RateCap (rMom (fun _ => 1) (fun _ => cφ Θ) (fun _ => cψ Θ) lam Θ cm K)
      (parameterCoefficientUpper b F K) := by
  intro Θ
  let U := parameterThetaUpper b F K
  let M := parameterRateUpperBase b F K
  have hb1 : 1 ≤ b := by linarith
  have hU0 : 0 ≤ U := by dsimp [U, parameterThetaUpper]; positivity
  have hR0 : 0 ≤ (b * U) ^ F := by positivity
  have hP0 : (0 : ℝ) ≤ 16 ^ F := by positivity
  have hG0 := gaussianMomentUpper_nonneg (K + 1) (4 * F)
  have hG := gm_le_gaussianMomentUpper (K + 1) (4 * F)
  have hM : 16 ≤ M := by dsimp [M, parameterRateUpperBase]; linarith
  have hbM : b ≤ M := by dsimp [M, parameterRateUpperBase]; linarith
  have hUM : U ≤ M := by dsimp [M, parameterRateUpperBase]; linarith
  have hRM : (b * U) ^ F ≤ M := by dsimp [M, parameterRateUpperBase]; linarith
  have hPM : (16 : ℝ) ^ F ≤ M := by dsimp [M, parameterRateUpperBase]; linarith
  have hGM : gm (K + 1) (4 * F) ≤ M := by dsimp [M, parameterRateUpperBase]; linarith
  have hΘ0 : 0 ≤ Θ := thBd_nonneg _ _ _ _ _ _
  have hΘU : Θ + 1 ≤ U := thBd_upper_of_integrands hb hK hcm hl hgm
    (fun X hX k hk => (hcapsAll X hX k hk).1)
    (fun X hX k hk => (hcapsAll X hX k hk).2.2.1)
    (fun X hX k hk => (hcapsAll X hX k hk).2.2.2.2)
  let B := b * (Θ + 1)
  have hbB : b ≤ B := by dsimp [B]; nlinarith
  have hB : 3 ≤ B := hb.trans hbB
  have hΘB : Θ + 1 ≤ B := by dsimp [B]; nlinarith
  have hBU : B ≤ b * U := mul_le_mul_of_nonneg_left hΘU (by linarith)
  have hB0 : 0 ≤ B := by linarith
  have hcaps := hcapsAll Θ hΘ0
  have lift : ∀ {k : ℕ} {c : QC}, k ≤ K → QEnvelope B F c → RateCertCap M (k + 1) c := by
    intro k c hk hc
    exact RateCertCap.of_majorants hRM hPM hGM (by omega) hc.1
      (hc.2.1.trans (pow_le_pow_left₀ hB0 hBU F)) hc.2.2.1 hc.2.2.2
  have hdata : RateProgramCap M (fun _ => 1) (fun _ => cφ Θ)
      (fun _ => cψ Θ) Θ cm K :=
    ⟨fun k hk => lift hk (hcaps k hk).1,
      fun k hk => lift hk (hcaps k hk).2.1,
      fun k hk => lift hk (hcaps k hk).2.2.1,
      fun k hk => lift hk (hcaps k hk).2.2.2.1,
      fun k hk => lift hk (hcaps k hk).2.2.2.2⟩
  exact rMom_cap (fun _ => 1) (fun _ => cφ Θ) (fun _ => cψ Θ)
    cm K hM (hK.trans hbM) hlam (hl.trans hbM) hΘ0 (le_trans (by linarith) hUM) hdata


theorem training_rMom_upper {b η lam : ℝ} (T K cm : ℕ)
    (hb : 3 ≤ b) (hK : (K : ℝ) ≤ b) (hcm : (cm : ℝ) ≤ b)
    (hlam : 0 < lam) (hl : lam⁻¹ ≤ b)
    (ha : trainingRegularityBase η 0 T ≤ b)
    (hgm : gm K (trainingIntegrandDegree T K) ≤ b) :
    let Θ := thBd (fun _ => 1) (fun Θ _ => tPhiC 2 η Θ T) (fun Θ _ => tPsiC 2 η Θ T) lam cm K
    RateCap (rMom (fun _ => 1) (fun _ => tPhiC 2 η Θ T) (fun _ => tPsiC 2 η Θ T) lam Θ cm K)
      (trainingCoefficientUpper b T K) := by
  exact rMom_upper_of_integrands _ _ _ (fun Θ => tPhiC 2 η Θ T) (fun Θ => tPsiC 2 η Θ T)
    hb hK hcm hlam hl hgm (fun Θ hΘ k hk => training_integrands_upper hb hK ha hΘ hk)

#print axioms rMom_upper_of_integrands
#print axioms training_rMom_upper

end TensorEngine.RatesGen

namespace TensorEngine.LongTraining

open RatesGen Programs Programs.GenX

/-- Closed width majorant obtained from the elementary coefficient bound. -/
def parameterWidthUpper (b : ℝ) (F T K : ℕ) : ℕ :=
  ⌈((T : ℝ) + 1) ^ 2 *
    (parameterCoefficientUpper b F K * ((T : ℝ) + 1) ^ 2 + parameterCoefficientUpper b F K)⌉₊ + 1

/-- The actual Gaussian-training width budget is bounded by a closed expression,
provided the stated inverse-pivot and regularity majorants hold. -/
theorem trainingWidthBudget_upper_of_integrands (act dact dl : ℝ → ℝ) (η : ℝ) (T F : ℕ)
    {b : ℝ} (hb : 3 ≤ b) (hK : (tK T : ℝ) ≤ b)
    (hcm : (cMax (cls (tMat T) (tTr T)) (tK T) : ℝ) ≤ b)
    (hl : (trainingPivotFloor act dact dl η T)⁻¹ ≤ b) (hgm : gm (tK T) F ≤ b)
    (hcapsAll : ∀ Θ, 0 ≤ Θ → ∀ k ≤ tK T,
      let cm := cMax (cls (tMat T) (tTr T)) (tK T)
      QEnvelope (b * (Θ + 1)) F (qGram (fun _ => 1) (fun _ => tPhiC 2 η Θ T) Θ cm k) ∧
      QEnvelope (b * (Θ + 1)) F
        (qRes (fun _ => 1) (fun _ => tPhiC 2 η Θ T) Θ cm k
          (qSt (fun _ => 1) (fun _ => tPhiC 2 η Θ T) Θ cm k)) ∧
      QEnvelope (b * (Θ + 1)) F (qZd (fun _ => 1) (fun _ => tPhiC 2 η Θ T) Θ cm k) ∧
      QEnvelope (b * (Θ + 1)) F (qHs (fun _ => 1) (fun _ => tPhiC 2 η Θ T) Θ cm k) ∧
      QEnvelope (b * (Θ + 1)) F
        (qMom (fun _ => 1) (fun _ => tPhiC 2 η Θ T) Θ cm (fun _ => tPsiC 2 η Θ T) k)) :
    trainingWidthBudget act dact dl 2 η T ≤ parameterWidthUpper b F T (tK T) := by
  have hr : RateCap (trainingRate act dact dl 2 η T) (parameterCoefficientUpper b F (tK T)) :=
    rMom_upper_of_integrands F (tK T) (cMax (cls (tMat T) (tTr T)) (tK T))
      (fun Θ => tPhiC 2 η Θ T) (fun Θ => tPsiC 2 η Θ T) hb hK hcm
      (trainingPivotFloor_pos act dact dl η T) hl hgm hcapsAll
  unfold trainingWidthBudget trainingVarianceBudget parameterWidthUpper
  rw [abs_of_nonneg hr.1.1, abs_of_nonneg hr.1.2]
  apply Nat.add_le_add_right (Nat.ceil_le_ceil ?_) 1
  gcongr
  · exact hr.2.1
  · exact hr.2.2

/-- An unconditional upper expression for the actual κ=2 certificate, explicitly
in terms of its inverse pivot floor. Eliminating this last input requires a
quantitative nondegeneracy theorem for the chosen activation and loss. -/
theorem trainingWidthBudget_elementary_upper (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) :
    let K := tK T
    let cm := cMax (cls (tMat T) (tTr T)) K
    let lam := trainingPivotFloor act dact dl η T
    let b := trainingEnvelopeBase η lam T K cm
    let F := trainingIntegrandDegree T K
    trainingWidthBudget act dact dl 2 η T ≤ parameterWidthUpper b F T K := by
  dsimp only
  obtain ⟨hb, hK, hcm, hl, ha, hgm⟩ := trainingEnvelopeBase_bounds η
    (trainingPivotFloor act dact dl η T) T (tK T) (cMax (cls (tMat T) (tTr T)) (tK T))
  apply trainingWidthBudget_upper_of_integrands act dact dl η T _ hb hK hcm hl hgm
  intro Θ hΘ k hk
  exact training_integrands_upper hb hK ha hΘ hk


#print axioms trainingWidthBudget_upper_of_integrands
#print axioms trainingWidthBudget_elementary_upper

end TensorEngine.LongTraining
