import TensorEngine.Proofs.SpanBatch.FrozenLimit
import TensorEngine.Proofs.SpanBatch.Rows
import TensorEngine.Proofs.SpanBatch.Sums

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.SpanBatch

open MuonBatch

variable {C : Cfg} {dec : ℕ → ℝ} {K : Core C.B} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam : ℝ}

variable (C dec K act dact dl η lam) in
/-- The trained quantities after t steps as row functions: 0 = h1, 1 = h2 on input b, 2 = the readout weights. -/
def trainedRow (k : Fin 3) (t b : ℕ) (u m : ℕ → ℝ) : ℝ :=
  ![h1 C dec K act dact η lam u m (t * C.B + b), h2 C dec K act dact dl η lam u m (t * C.B + b),
    readout C dec K act dact dl η lam u m (t * C.B)] k

lemma trainedRow_congr (hK : Causal C K) (k : Fin 3) {t b : ℕ} (ht : t ≤ C.T) (hb : b < C.B) {u u' m m' : ℕ → ℝ}
    (hu : ∀ i < C.lay.tK, u i = u' i) (hm : ∀ c < C.lay.tK, m c = m' c) :
    trainedRow C dec K act dact dl η lam k t b u m = trainedRow C dec K act dact dl η lam k t b u' m' := by
  have hp := lt_nb (C := C) ht hb
  have hq : t * C.B < C.lay.nb := lt_of_le_of_lt (Nat.le_add_right _ _) (lt_nb (C := C) ht (show 0 < C.B by omega))
  have hf : ∀ {p}, p < C.lay.nb → C.lay.fIdx p < C.lay.tK := fun h => C.lay.fIdx_lt_tK h
  have hS : C.lay.bS (t * C.B + b) ≤ C.lay.tK := C.lay.bS_le_tK hp.le
  fin_cases k
  · exact h1_congr hK u u' m m' _ hp (fun i hi => hu i (by omega)) fun c hc => hm c (by omega)
  · exact (h2_congr hK u u' m m' _ hp (fun i hi => hu i (by have := hf hp; omega))
      fun c hc => hm c (by have := hf hp; omega)).1
  · exact (h2_congr hK u u' m m' _ hq (fun i hi => hu i (by have := hf hq; omega))
      fun c hc => hm c (by have := hf hq; omega)).2

local notation "PHI" => phi C dec K act dact dl η lam
local notation "PSI" => psi C dec K act dact dl η lam
local notation "MS" => limitMoment C dec K act dact dl η lam
local notation "MK" k:max =>
  fun j : Fin k => momStar C.lay.tMat C.lay.tTr (fun _ => 1) PHI PSI C.lay.tK j

/-- Gaussian expectation of a trained coordinate test. -/
def trainedLimit (C : Cfg) (dec : ℕ → ℝ) (K : Core C.B) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ)
    (η lam : ℝ) (k : Fin 3) (t b : ℕ) (f : ℝ → ℝ) : ℝ :=
  ∫ ξ, f (trainedRow C dec K act dact dl η lam k t b
    (eg (zG C.lay.tMat C.lay.tTr (fun _ => 1) (phi C dec K act dact dl η lam) C.lay.tK
      (thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1) (phi C dec K act dact dl η lam)
        (psi C dec K act dact dl η lam) C.lay.tK C.lay.tK) ξ))
    (limitMoment C dec K act dact dl η lam)) ∂(stdPi C.lay.tK)

/-- Convergence for a trained coordinate identified with the program row. -/
theorem trained_avg {Bd : ℝ} (ha : Lip act) (hd : Lip dact) (hdB : ∀ x, |dact x| ≤ Bd)
    (hl : ∀ b, Continuous (dl b)) (hK : Causal C K) (hc : ContinuousAtLimits C dec K act dact dl η lam)
    (hterminal : ∀ w < C.T, ∀ i j, ContinuousAt (fun m => K (eg m) w i j) (MK C.lay.tK))
    {t b : ℕ} (ht : t ≤ C.T) (hb : b < C.B) (k : Fin 3) {f : ℝ → ℝ} (hf : Lip f)
    (Q : (n : ℕ) → (Idx (C.lay.tK + 1) n → ℝ) → Fin n → ℝ)
    (hQ : ∀ n Ws i, Q n Ws i = trainedRow C dec K act dact dl η lam k t b
      (row C dec K act dact dl η lam Ws i) (moments C dec K act dact dl η lam Ws)) :
    ∀ ε > 0, Tendsto (fun n => matsLaw (C.lay.tK + 1) n {Ws | ε ≤
      |(∑ i, f (Q n Ws i)) / n - trainedLimit C dec K act dact dl η lam k t b f|}) atTop (𝓝 0) := by
  have hp : (t * C.B + b) / C.B = t := col_div hb
  have hq : t * C.B / C.B = t := Nat.mul_div_cancel _ (by omega)
  have htS : MsStab (fun m u : Fin C.lay.tK → ℝ => trainedRow C dec K act dact dl η lam k t b (eg u) (eg m))
      (MK C.lay.tK) := by
    fin_cases k
    · exact msStab_h1 ha hd hdB hterminal _ (hp.le.trans ht)
    · exact msStab_h2 ha hd hdB hterminal hl _ (hp.le.trans ht)
    · exact msStab_readout ha hd hdB hterminal hl _ (hq.le.trans ht)
  let R := zG C.lay.tMat C.lay.tTr (fun _ => 1) PHI C.lay.tK
    (thetaStarG C.lay.tMat C.lay.tTr (fun _ => 1) PHI PSI C.lay.tK C.lay.tK)
  have hlim (ξ : Fin C.lay.tK → ℝ) :
      trainedRow C dec K act dact dl η lam k t b (eg (R ξ)) (eg (MK C.lay.tK)) =
        trainedRow C dec K act dact dl η lam k t b (eg (R ξ)) MS :=
    trainedRow_congr hK k ht hb (fun _ _ => rfl) fun _ hj => dif_pos hj
  have h := master_frozen_avg_lt C.lay.tMat C.lay.tTr (fun _ => 1) (K := C.lay.tK)
    (fun k hk => msStab_phi ha hd hdB hl (hc k hk))
    (fun k hk => avgStab_psi ha hd hdB hl (hc k hk))
    (F := fun m u => f (trainedRow C dec K act dact dl η lam k t b (eg u) (eg m)))
    (avgStab_congr (avgStab_mul (msStab_comp hf htS) (msStab_const 1)) fun _ _ => mul_one _)
  intro ε hε
  refine (h ε hε).congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  have hInt : (∫ ξ, f (trainedRow C dec K act dact dl η lam k t b (eg (R ξ)) (eg (MK C.lay.tK)))
      ∂(stdPi C.lay.tK)) = trainedLimit C dec K act dact dl η lam k t b f :=
    integral_congr_ae (ae_of_all _ fun ξ => congrArg f (hlim ξ))
  have he (i : Fin n) : trainedRow C dec K act dact dl η lam k t b (row C dec K act dact dl η lam Ws i)
      (eg fun j : Fin C.lay.tK => moments C dec K act dact dl η lam Ws j) = Q n Ws i :=
    by
      rw [hQ]
      exact trainedRow_congr hK k ht hb (fun _ _ => rfl) fun j hj => by simp only [eg, dif_pos hj]
  change _ ≤ |(∑ i, f (trainedRow C dec K act dact dl η lam k t b (row C dec K act dact dl η lam Ws i)
      (eg fun j : Fin C.lay.tK => moments C dec K act dact dl η lam Ws j))) / n -
      (∫ ξ, f (trainedRow C dec K act dact dl η lam k t b (eg (R ξ)) (eg (MK C.lay.tK))) ∂(stdPi C.lay.tK))| ↔ _
  simp only [he, hInt, Set.mem_ofPred_eq]

end TensorEngine.Programs.GenX.SpanBatch
