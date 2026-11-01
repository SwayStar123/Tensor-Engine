/- Finite learning-rate nets for the executed GenX network. The continuum estimate keeps
   its equicontinuity event explicit; no probability bound for that event is asserted. -/
import TensorEngine.Proofs.LearningRateTransfer
import TensorEngine.Proofs.RatesGeneral.Train
import TensorEngine.Proofs.RatesGeneral.TrainWitness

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

/-- A simultaneous finite-net bound for the actual executed T-step network. -/
theorem executed_finite_net_rate {act dact dl : ℝ → ℝ} {κ lam : ℝ} {T t : ℕ}
    (ha : ∀ x y, |act x - act y| ≤ κ * |x - y|)
    (hd : ∀ x y, |dact x - dact y| ≤ κ * |x - y|)
    (hl : ∀ x y, |dl x - dl y| ≤ κ * |x - y|)
    (ha0 : |act 0| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ) (hl0 : |dl 0| ≤ κ)
    (hlam : 0 < lam) (ht : t ≤ T) (N : Finset ℝ)
    (hpiv : ∀ η ∈ N, TrainingPivots act dact dl T lam η)
    (n : ℕ) (hn : 1 ≤ n) (ε : ℝ) (hε : 0 < ε) :
    Programs.matsLaw (tK T + 1) n
        {Ws | ∃ η ∈ N, ε ≤ |executedOutput act dact dl T t n Ws η - limitingOutput act dact dl T t η|}
      ≤ ∑ η ∈ N, ENNReal.ofReal
          ((trainingRate κ lam η T).A / (n * ε ^ 2) + (trainingRate κ lam η T).B / n) := by
  have hset : {Ws : Programs.Idx (tK T + 1) n → ℝ |
      ∃ η ∈ N, ε ≤ |executedOutput act dact dl T t n Ws η - limitingOutput act dact dl T t η|}
      = ⋃ η ∈ N, {Ws | ε ≤ |executedOutput act dact dl T t n Ws η - limitingOutput act dact dl T t η|} := by
    ext Ws
    simp
  rw [hset]
  refine (measure_biUnion_finset_le _ _).trans (sum_le_sum fun η hη => ?_)
  exact (netsor_mlp_t_steps_rate ha hd hl ha0 hdb hl0).2 hlam (hpiv η hη) t ht n hn ε hε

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
        |F ω η - f η| = |(F ω η - F ω ζ) + (F ω ζ - f ζ) - (f η - f ζ)| := by congr 1; ring
        _ ≤ |(F ω η - F ω ζ) + (F ω ζ - f ζ)| + |f η - f ζ| := abs_sub _ _
        _ ≤ |F ω η - F ω ζ| + |F ω ζ - f ζ| + |f η - f ζ| :=
          add_le_add (abs_add_le _ _) le_rfl
    linarith
  · exact Or.inl hE

/-- The finite-net estimate with its remaining equicontinuity event exposed. -/
theorem executed_uniform_rate_on_event {act dact dl : ℝ → ℝ} {κ lam : ℝ} {T t : ℕ}
    (ha : ∀ x y, |act x - act y| ≤ κ * |x - y|)
    (hd : ∀ x y, |dact x - dact y| ≤ κ * |x - y|)
    (hl : ∀ x y, |dl x - dl y| ≤ κ * |x - y|)
    (ha0 : |act 0| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ) (hl0 : |dl 0| ≤ κ)
    (hlam : 0 < lam) (ht : t ≤ T) (I : Set ℝ) (N : Finset ℝ)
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
      ≤ Programs.matsLaw (tK T + 1) n Eᶜ + ∑ η ∈ N, ENNReal.ofReal
          ((trainingRate κ lam η T).A / (n * ε ^ 2) + (trainingRate κ lam η T).B / n) := by
  exact (measure_mono (uniform_bad_subset_net_bad _ _ I N E C r ε hC hN hcover hF hf)).trans
    ((measure_union_le _ _).trans (add_le_add le_rfl
      (executed_finite_net_rate ha hd hl ha0 hdb hl0 hlam ht N hpiv n hn ε hε)))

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
