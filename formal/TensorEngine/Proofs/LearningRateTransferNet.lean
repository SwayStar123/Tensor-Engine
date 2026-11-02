/- Finite learning-rate nets for the executed GenX network: one rate constant for every learning rate in |η| ≤ |b|
   (`executed_rate_of_abs_le`), the net bound, and its continuum extension on an explicit equicontinuity event; at
   T = 1 the good initialization event (`initialGood`) is such an event (`executed_lipschitz_of_initialGood`). -/
import TensorEngine.Proofs.RatesGeneral.Train
import TensorEngine.Proofs.RatesGeneral.TrainWitness
import TensorEngine.Proofs.LearningRateTransfer.RateMonotone
import TensorEngine.Proofs.LearningRateTransfer.TrainBounds

open MeasureTheory Set Finset

noncomputable section

namespace TensorEngine.LearningRateTransfer

open Programs.GenX RatesGen

/-- The output of the executed network, with the learning rate left free. -/
def executedOutput (act dact dl : ℝ → ℝ) (T t n : ℕ)
    (Ws : Programs.Idx (tK T + 1) n → ℝ) (η : ℝ) : ℝ :=
  netOut act (tState act dact dl η T Ws t).2.1
    (tState act dact dl η T Ws t).1 (tState act dact dl η T Ws t).2.2 ![1, 0]

/-- The corresponding deterministic limit moment. -/
def limitingOutput (act dact dl : ℝ → ℝ) (T t : ℕ) (η : ℝ) : ℝ :=
  ∫ ξ, tPsi act dact dl η T (outIdx T t)
      (fun c : Fin (outIdx T t) => pg (thetaStarG (tMat T) (tTr T) (fun _ => 1)
        (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T) (outIdx T t)) 4 c c)
      (zG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (outIdx T t)
        (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T)
          (tPsi act dact dl η T) (tK T) (outIdx T t)) ξ) ∂(Programs.stdPi (outIdx T t))

/-- The pivot assumption used by the quantitative training theorem, at one learning rate. -/
def TrainingPivots (act dact dl : ℝ → ℝ) (T : ℕ) (lam η : ℝ) : Prop :=
  ∀ u < tK T, PivotOK lam
    (Programs.cholRec (Programs.cls (tMat T) (tTr T))
      (gramG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) u
        (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T)
          (tPsi act dact dl η T) (tK T) u)) u u)
    (Programs.usedLater (tMat T) (tK T) u)

/-- The explicit constants from `netsor_mlp_t_steps_rate`. -/
def trainingRate (κ lam η : ℝ) (T : ℕ) : RC :=
  let cm := cMax (Programs.cls (tMat T) (tTr T)) (tK T)
  let Θ := thBd (fun _ => 1) (fun Θ _ => tPhiC κ η Θ T)
    (fun Θ _ => tPsiC κ η Θ T) lam cm (tK T)
  rMom (fun _ => 1) (fun _ => tPhiC κ η Θ T) (fun _ => tPsiC κ η Θ T) lam Θ cm (tK T)

/-- The rate of `netsor_mlp_t_steps_rate` at a bound b holds for every learning rate with |η| ≤ |b| and limit pivots
    bounded below by lam. -/
theorem executed_rate_of_abs_le {act dact dl : ℝ → ℝ} {κ lam η b : ℝ} {T t : ℕ}
    (ha : ∀ x y, |act x - act y| ≤ κ * |x - y|) (hd : ∀ x y, |dact x - dact y| ≤ κ * |x - y|)
    (hl : ∀ x y, |dl x - dl y| ≤ κ * |x - y|) (ha0 : |act 0| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ) (hl0 : |dl 0| ≤ κ)
    (hη : |η| ≤ |b|) (hlam : 0 < lam) (hpiv : TrainingPivots act dact dl T lam η) (ht : t ≤ T)
    (n : ℕ) (hn : 1 ≤ n) (ε : ℝ) (hε : 0 < ε) :
    Programs.matsLaw (tK T + 1) n
        {Ws | ε ≤ |executedOutput act dact dl T t n Ws η - limitingOutput act dact dl T t η|}
      ≤ ENNReal.ofReal ((trainingRate κ lam b T).A / (n * ε ^ 2) + (trainingRate κ lam b T).B / n) := by
  have hκ : 0 ≤ κ := (abs_nonneg _).trans ha0
  exact t_steps_rate_of_reg (fun Θ _ => tPhiC κ b Θ T) (fun Θ _ => tPsiC κ b Θ T)
    (fun Θ hΘ a haK m₀ hm => (phiReg_tPhi ha ha0 hd hdb hl hl0 Θ a haK m₀ hm).mono (tPhiC_le T hκ hΘ hη))
    (fun Θ hΘ a haK m₀ hm => (phiReg_tPsi ha ha0 hd hdb hl hl0 Θ a haK m₀ hm).mono (tPsiC_le T hκ hΘ hη))
    hlam hpiv t ht n hn ε hε

/-- A simultaneous bound on a finite net of learning rates in |η| ≤ |b| for the actual executed T-step network. -/
theorem executed_finite_net_rate {act dact dl : ℝ → ℝ} {κ lam b : ℝ} {T t : ℕ}
    (ha : ∀ x y, |act x - act y| ≤ κ * |x - y|)
    (hd : ∀ x y, |dact x - dact y| ≤ κ * |x - y|)
    (hl : ∀ x y, |dl x - dl y| ≤ κ * |x - y|)
    (ha0 : |act 0| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ) (hl0 : |dl 0| ≤ κ)
    (hlam : 0 < lam) (ht : t ≤ T) (N : Finset ℝ) (hb : ∀ η ∈ N, |η| ≤ |b|)
    (hpiv : ∀ η ∈ N, TrainingPivots act dact dl T lam η)
    (n : ℕ) (hn : 1 ≤ n) (ε : ℝ) (hε : 0 < ε) :
    Programs.matsLaw (tK T + 1) n
        {Ws | ∃ η ∈ N, ε ≤ |executedOutput act dact dl T t n Ws η - limitingOutput act dact dl T t η|}
      ≤ N.card * ENNReal.ofReal ((trainingRate κ lam b T).A / (n * ε ^ 2) + (trainingRate κ lam b T).B / n) := by
  have hset : {Ws : Programs.Idx (tK T + 1) n → ℝ |
      ∃ η ∈ N, ε ≤ |executedOutput act dact dl T t n Ws η - limitingOutput act dact dl T t η|}
      = ⋃ η ∈ N, {Ws | ε ≤ |executedOutput act dact dl T t n Ws η - limitingOutput act dact dl T t η|} := by
    ext Ws
    simp
  rw [hset, ← nsmul_eq_mul, ← sum_const]
  exact (measure_biUnion_finset_le _ _).trans (sum_le_sum fun η hη =>
    executed_rate_of_abs_le ha hd hl ha0 hdb hl0 (hb η hη) hlam (hpiv η hη) ht n hn ε hε)

/-- A compact interval has an r-net of at most (b − a)/r + 1 points. -/
lemma interval_net {a b r : ℝ} (hab : a ≤ b) (hr : 0 < r) : ∃ N : Finset ℝ, (N.card : ℝ) ≤ (b - a) / r + 1 ∧
    (∀ ζ ∈ N, ζ ∈ Icc a b) ∧ ∀ η ∈ Icc a b, ∃ ζ ∈ N, |η - ζ| ≤ r := by
  have hL : 0 ≤ (b - a) / r := div_nonneg (by linarith) hr.le
  refine ⟨(range (⌊(b - a) / r⌋₊ + 1)).image fun k : ℕ => a + k * r, ?_, ?_, ?_⟩
  · refine (Nat.cast_le.mpr card_image_le).trans ?_
    rw [card_range, Nat.cast_add, Nat.cast_one]
    linarith [Nat.floor_le hL]
  · intro ζ hζ
    obtain ⟨k, hk, rfl⟩ := mem_image.mp hζ
    have hk' : (k : ℝ) ≤ (b - a) / r :=
      (Nat.cast_le.mpr (Nat.lt_succ_iff.mp (mem_range.mp hk))).trans (Nat.floor_le hL)
    rw [le_div_iff₀ hr] at hk'
    constructor <;> nlinarith [k.cast_nonneg (α := ℝ)]
  · intro η hη
    have hx : 0 ≤ (η - a) / r := div_nonneg (by linarith [hη.1]) hr.le
    have hmem : ⌊(η - a) / r⌋₊ ∈ range (⌊(b - a) / r⌋₊ + 1) :=
      mem_range.mpr (Nat.lt_succ_of_le (Nat.floor_le_floor
        (div_le_div_of_nonneg_right (by linarith [hη.2]) hr.le)))
    refine ⟨a + ⌊(η - a) / r⌋₊ * r, mem_image.mpr ⟨_, hmem, rfl⟩, ?_⟩
    have h1 := Nat.floor_le hx
    have h2 := Nat.lt_floor_add_one ((η - a) / r)
    rw [le_div_iff₀ hr] at h1
    rw [div_lt_iff₀ hr] at h2
    rw [abs_le]
    constructor <;> nlinarith

/-- A finite net controls a continuum on an event where both functions are Lipschitz. -/
lemma uniform_bad_subset_net_bad {Ω : Type*} (F : Ω → ℝ → ℝ) (f : ℝ → ℝ)
    (I : Set ℝ) (N : Finset ℝ) (E : Set Ω) (C r ε : ℝ)
    (hC : 0 ≤ C) (hN : ∀ η ∈ N, η ∈ I)
    (hcover : ∀ η ∈ I, ∃ ζ ∈ N, |η - ζ| ≤ r)
    (hF : ∀ ω ∈ E, ∀ η ∈ I, ∀ ζ ∈ I, |F ω η - F ω ζ| ≤ C * |η - ζ|)
    (hf : ∀ η ∈ I, ∀ ζ ∈ I, |f η - f ζ| ≤ C * |η - ζ|) :
    {ω | ∃ η ∈ I, ε + 2 * C * r ≤ |F ω η - f η|} ⊆
      Eᶜ ∪ {ω | ∃ ζ ∈ N, ε ≤ |F ω ζ - f ζ|} := by
  intro ω hω
  by_cases hE : ω ∈ E
  · right
    obtain ⟨η, hη, hbad⟩ := hω
    obtain ⟨ζ, hζ, hdist⟩ := hcover η hη
    refine ⟨ζ, hζ, ?_⟩
    have h1 := (hF ω hE η hη ζ (hN ζ hζ)).trans (mul_le_mul_of_nonneg_left hdist hC)
    have h2 := (hf η hη ζ (hN ζ hζ)).trans (mul_le_mul_of_nonneg_left hdist hC)
    have htri : |F ω η - f η| ≤ |F ω η - F ω ζ| + |F ω ζ - f ζ| + |f η - f ζ| := by
      calc
        |F ω η - f η| = |(F ω η - F ω ζ) + (F ω ζ - f ζ) - (f η - f ζ)| := by
          congr 1
          ring
        _ ≤ |(F ω η - F ω ζ) + (F ω ζ - f ζ)| + |f η - f ζ| := abs_sub _ _
        _ ≤ |F ω η - F ω ζ| + |F ω ζ - f ζ| + |f η - f ζ| :=
          add_le_add (abs_add_le _ _) le_rfl
    linarith
  · exact Or.inl hE

/-- The finite-net estimate with its remaining equicontinuity event exposed. -/
theorem executed_uniform_rate_on_event {act dact dl : ℝ → ℝ} {κ lam b : ℝ} {T t : ℕ}
    (ha : ∀ x y, |act x - act y| ≤ κ * |x - y|)
    (hd : ∀ x y, |dact x - dact y| ≤ κ * |x - y|)
    (hl : ∀ x y, |dl x - dl y| ≤ κ * |x - y|)
    (ha0 : |act 0| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ) (hl0 : |dl 0| ≤ κ)
    (hlam : 0 < lam) (ht : t ≤ T) (I : Set ℝ) (N : Finset ℝ) (hb : ∀ η ∈ N, |η| ≤ |b|)
    (hpiv : ∀ η ∈ N, TrainingPivots act dact dl T lam η)
    (n : ℕ) (hn : 1 ≤ n) (E : Set (Programs.Idx (tK T + 1) n → ℝ)) (C r ε : ℝ)
    (hε : 0 < ε) (hC : 0 ≤ C) (hN : ∀ η ∈ N, η ∈ I)
    (hcover : ∀ η ∈ I, ∃ ζ ∈ N, |η - ζ| ≤ r)
    (hF : ∀ Ws ∈ E, ∀ η ∈ I, ∀ ζ ∈ I,
      |executedOutput act dact dl T t n Ws η - executedOutput act dact dl T t n Ws ζ| ≤ C * |η - ζ|)
    (hf : ∀ η ∈ I, ∀ ζ ∈ I,
      |limitingOutput act dact dl T t η - limitingOutput act dact dl T t ζ| ≤ C * |η - ζ|) :
    Programs.matsLaw (tK T + 1) n
        {Ws | ∃ η ∈ I, ε + 2 * C * r ≤ |executedOutput act dact dl T t n Ws η - limitingOutput act dact dl T t η|}
      ≤ Programs.matsLaw (tK T + 1) n Eᶜ + N.card * ENNReal.ofReal
          ((trainingRate κ lam b T).A / (n * ε ^ 2) + (trainingRate κ lam b T).B / n) :=
  (measure_mono (uniform_bad_subset_net_bad _ _ I N E C r ε hC hN hcover hF hf)).trans
    ((measure_union_le _ _).trans (add_le_add le_rfl
      (executed_finite_net_rate ha hd hl ha0 hdb hl0 hlam ht N hb hpiv n hn ε hε)))

section OneStep

open TrainBounds LearningRateTransferOneStep

/-- The executed one-step output is the step map of the learning-rate-free Gaussian initialization. -/
lemma executedOutput_eq_stepOutput (act dact dl : ℝ → ℝ) {n : ℕ} (Ws : Programs.Idx (tK 1 + 1) n → ℝ) (η : ℝ) :
    executedOutput act dact dl 1 1 n Ws η = stepOutput act dact dl (Programs.blk Ws 0)
      (fun i => ![gaussianColumn Ws ⟨1, by decide⟩ i, 0]) (initialV Ws) η := by
  have h0 (i : Fin n) : tRw act dact dl η 1 Ws i 0 = gaussianColumn Ws ⟨1, by decide⟩ i :=
    congrFun (tG_zero_eq_gaussianColumn act dact dl η 1 n Ws) i
  have h1 (i : Fin n) : tRw act dact dl η 1 Ws i 1 = initialV Ws i :=
    congrFun (tG_one_eq_gaussianColumn act dact dl η 1 n Ws) i
  simp only [executedOutput, tState, stepOutput, h0, h1]

/-- On the good initialization event the executed one-step output is η-Lipschitz with a width-free constant. -/
theorem executed_lipschitz_of_initialGood {act dact dl : ℝ → ℝ} {κ b : ℝ} (hκ : 0 ≤ κ)
    (ha : ∀ x y, |act x - act y| ≤ κ * |x - y|) (hab : ∀ x, |act x| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ)
    (hl : ∀ x y, |dl x - dl y| ≤ κ * |x - y|) (hl0 : |dl 0| ≤ κ) {n : ℕ} (hn : 0 < n)
    {Ws : Programs.Idx (tK 1 + 1) n → ℝ} (hgood : initialGood Ws) (η ζ : ℝ) (hζ : |ζ| ≤ b) :
    |executedOutput act dact dl 1 1 n Ws η - executedOutput act dact dl 1 1 n Ws ζ| ≤
      Real.sqrt (modulusSq κ (κ * (1 + κ * Real.sqrt 2)) 8 2 b) * |η - ζ| := by
  rw [executedOutput_eq_stepOutput, executedOutput_eq_stepOutput]
  exact step_output_lipschitz hκ (mul_nonneg hκ (add_nonneg zero_le_one (mul_nonneg hκ (Real.sqrt_nonneg 2))))
    (by norm_num) ha hab hdb hn _ _ _ hgood.1 hgood.2
    (initial_derivative_bound hκ (by norm_num) hab hl hl0 hn _ _ _ hgood.2) η ζ hζ

end OneStep

/-- The existing Gaussian linear witness satisfies a common pivot bound on an
    interval containing its strictly positive optimal learning rate. -/
theorem linear_interval_pivots (η : ℝ) (hη : η ∈ Icc (1 / 4 : ℝ) (1 / 2 : ℝ)) :
    TrainingPivots (fun x => x) (fun _ => 1) (fun f => f - 1) 1 (1 / 4) η := by
  have hη0 : 0 < η := lt_of_lt_of_le (by norm_num) hη.1
  have h := (netsor_mlp_t_steps_rate_witness_hyps 1 η (by norm_num) hη0.ne').1
  have hmin : min 1 (min |(1 : ℝ)| |η * 1|) = η := by
    simp only [abs_one, mul_one, abs_of_pos hη0]
    have hη1 : η ≤ 1 := by linarith [hη.2]
    simp only [min_eq_right hη1]
  rw [hmin] at h
  intro u hu
  exact ⟨fun _ => hη.1.trans (h u hu), Or.inr (hη.1.trans (h u hu))⟩

theorem linear_interval_limit (η : ℝ) (hη : η ∈ Icc (1 / 4 : ℝ) (1 / 2 : ℝ)) :
    limitingOutput (fun x => x) (fun _ => 1) (fun f => f - 1) 1 1 η = 3 * η := by
  have hη0 : 0 < η := lt_of_lt_of_le (by norm_num) hη.1
  simpa [limitingOutput] using
    (netsor_mlp_t_steps_rate_witness_hyps 1 η (by norm_num) hη0.ne').2.2

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.executed_finite_net_rate
#print axioms TensorEngine.LearningRateTransfer.executed_uniform_rate_on_event
#print axioms TensorEngine.LearningRateTransfer.linear_interval_pivots
