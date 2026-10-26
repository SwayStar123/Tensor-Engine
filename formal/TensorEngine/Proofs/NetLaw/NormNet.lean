/- The iid network law for T executed μP SGD steps of the RMS-normalised MLP (`NormNet`): the output limit of
   `norm_mlp_executed_limits` holds when U (n × 2), W (n × n), v (n) have iid N(0, 1) entries (`netLawD 2`), not only
   when they are read from the program's arrays (`stateN`).

   * U's second column is unused (x0 = (1, 0)): every normalised-network quantity reads U only through `netH1 U x0`
     (`netAN_replace_second`, ...), so filling the column changes only that column of the run (`runN_replace_second`);
   * the program's first two G-vars are the Gaussian columns of blocks 1 and 2 (`RwN_eq_gaussianColumn`), and
     `stateN` is the run from them (`stateN_eq_runN`);
   * the run is measurable in the weights (`measurable_runN`), and `netLaw_tendsto_cols` transports. -/
import TensorEngine.Proofs.NetLaw.Transport
import TensorEngine.Proofs.NormLimit.InitScale
import TensorEngine.Proofs.NormLimit.Limits

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.NormNet

open GenX

/-! ### U's second column is unused -/

section Replace

variable (act dact dl : ℝ → ℝ) (ε γ : ℝ) {n : ℕ} (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v z : Fin n → ℝ)

lemma netAN_replace_second : netAN act (replaceSecond U z) ![1, 0] = netAN act U ![1, 0] := by
  funext i
  simp only [netAN, netH1_replace_second]

lemma netX1_replace_second : netX1 act ε γ (replaceSecond U z) ![1, 0] = netX1 act ε γ U ![1, 0] := by
  simp only [netX1, netAN_replace_second]

lemma netH2N_replace_second : netH2N act ε γ W (replaceSecond U z) ![1, 0] = netH2N act ε γ W U ![1, 0] := by
  simp only [netH2N, netX1_replace_second]

lemma netOutN_replace_second :
    netOutN act ε γ W (replaceSecond U z) v ![1, 0] = netOutN act ε γ W U v ![1, 0] := by
  simp only [netOutN, netH2N_replace_second]

lemma netDelta2N_replace_second :
    netDelta2N act dact dl ε γ W (replaceSecond U z) v ![1, 0] = netDelta2N act dact dl ε γ W U v ![1, 0] := by
  unfold netDelta2N
  rw [netOutN_replace_second, netH2N_replace_second]

lemma netDAN_replace_second :
    netDAN act dact dl ε γ W (replaceSecond U z) v ![1, 0] = netDAN act dact dl ε γ W U v ![1, 0] := by
  unfold netDAN netDx1N
  rw [netDelta2N_replace_second, netAN_replace_second]

end Replace

/-! ### The executed run from any weights -/

section Run

variable (act dact dl : ℝ → ℝ) (ε η γ : ℝ) {n : ℕ}

/-- The executed network's weights after t SGD steps on x0 = (1, 0) from the weights θ = (U, W, v). -/
def runN (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) :
    ℕ → (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)
  | 0 => θ
  | t + 1 => (netStepUN act dact dl ε γ η (runN θ t).2.1 (runN θ t).1 (runN θ t).2.2 ![1, 0],
      netStepWN act dact dl ε γ η (runN θ t).2.1 (runN θ t).1 (runN θ t).2.2 ![1, 0],
      netStepVN act dl ε γ η (runN θ t).2.1 (runN θ t).1 (runN θ t).2.2 ![1, 0])

lemma stateN_eq_runN (s : ℝ → ℝ) (T : ℕ) (Ws : Idx (kN T + 1) n → ℝ) (t : ℕ) :
    stateN act dact dl s ε η γ T Ws t = runN act dact dl ε η γ ((fun i => ![RwN act dact dl s η γ T Ws i 0, 0]),
      blk Ws 0, fun i => RwN act dact dl s η γ T Ws i 1) t := by
  induction t with
  | zero => rfl
  | succ t ih => simp only [stateN, runN, ih]

/-- Filling U's unused second column changes only that column of the run. -/
lemma runN_replace_second (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) (z : Fin n → ℝ) (t : ℕ) :
    runN act dact dl ε η γ (replaceSecond θ.1 z, θ.2) t =
      (replaceSecond (runN act dact dl ε η γ θ t).1 z, (runN act dact dl ε η γ θ t).2) := by
  induction t with
  | zero => rfl
  | succ t ih =>
    simp only [runN, ih]
    refine Prod.ext (funext fun i => funext fun j => ?_) (Prod.ext (funext fun i => funext fun j => ?_)
      (funext fun i => ?_))
    · fin_cases j <;> simp [replaceSecond, netStepUN, netGradUN, netH1_replace_second, netDAN_replace_second]
    · simp only [netStepWN, netGradWN, netDelta2N_replace_second, netX1_replace_second]
    · simp only [netStepVN, netGradVN, netOutN_replace_second, netH2N_replace_second]

lemma measurable_runN (ha : Measurable act) (hd : Measurable dact) (hl : Measurable dl) (t : ℕ) :
    Measurable fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) => runN act dact dl ε η γ θ t := by
  induction t with
  | zero => exact measurable_id
  | succ t ih =>
    simp only [runN]
    unfold netStepUN netStepWN netStepVN netGradUN netGradWN netGradVN netDAN netDx1N netDelta2N netOutN netH2N netX1
      netAN netH1
    simp only [Ops.rmsnormGainVjp, Ops.rmsnormVjp, Ops.rmsnormGain, Ops.rmsnorm,
      Ops.meanSquare, Ops.linear, Ops.linearT, Ops.dot, Ops.sumFin_eq_sum, Ops.sqrt_real, Ops.ofNat_real]
    have hs : Measurable Real.sqrt := Real.continuous_sqrt.measurable
    fun_prop

end Run

/-- The program's first two G-vars are the Gaussian columns of blocks 1 and 2. -/
lemma RwN_eq_gaussianColumn (act dact dl s : ℝ → ℝ) (η γ : ℝ) (T : ℕ) {n : ℕ} (Ws : Idx (kN T + 1) n → ℝ) {k : ℕ}
    (hk : k < 2) :
    (fun i => RwN act dact dl s η γ T Ws i k) = gaussianColumn Ws ⟨k + 1, by unfold kN bzN; omega⟩ := by
  funext i
  have hkK : k < kN T := by unfold kN bzN; omega
  have hW : ¬ isWN T k := by unfold isWN; omega
  have hmat : matN T k = ⟨k + 1, by unfold kN bzN; omega⟩ := by
    unfold matN; simp only [hW, ↓reduceIte]; exact Fin.ext (by simp; unfold kN bzN; omega)
  have htr : trN T k = false := by unfold trN; simp; omega
  simp only [RwN, eg, dif_pos hkK]
  rw [GN_col act dact dl s η γ T Ws hkK i]
  simp only [htr, Bool.false_eq_true, ↓reduceIte, hmat, phiN_lt_two act dact dl s η γ T hk, gaussianColumn]

/-- **iid network law: the executed output after t ≤ T μP SGD steps of the normalised MLP converges in probability**
    to its limit moment f*_t when U, W, v have iid N(0, 1) entries (`netLawD 2`), under the hypotheses of
    `normNet_executed_limits`. -/
theorem normNet_out_limit_netLaw {act dact dl : ℝ → ℝ} {B : ℝ} (ha : Lip act) (hd : Lip dact)
    (hB : ∀ x, |dact x| ≤ B) (hl : Lip dl) {ε : ℝ} (hε : 0 < ε) (η γ : ℝ) (T : ℕ) {t : ℕ} (htT : t ≤ T) :
    ∀ ζ : ℝ, 0 < ζ → Tendsto (fun n => netLawD 2 n {θ | ζ ≤ |netOutN act ε γ (runN act dact dl ε η γ θ t).2.1
      (runN act dact dl ε η γ θ t).1 (runN act dact dl ε η γ θ t).2.2 ![1, 0]
        - momStarN act dact dl (sN ε) η γ T (oI T t)|}) atTop (𝓝 0) := by
  have hK : 3 < kN T + 1 := by
    have : 7 ≤ bzN T * (T + 1) := le_trans (by unfold bzN; omega) (Nat.le_mul_of_pos_right _ (Nat.succ_pos T))
    unfold kN; omega
  refine netLaw_tendsto_cols hK
    (fun n θ => netOutN act ε γ (runN act dact dl ε η γ θ t).2.1 (runN act dact dl ε η γ θ t).1
      (runN act dact dl ε η γ θ t).2.2 ![1, 0]) (fun n => ?_) (fun n θ z => ?_)
    (fun n Ws i k => RwN act dact dl (sN ε) η γ T Ws i k)
    (fun n Ws => RwN_eq_gaussianColumn act dact dl (sN ε) η γ T Ws (k := 0) (by omega))
    (fun n Ws => RwN_eq_gaussianColumn act dact dl (sN ε) η γ T Ws (k := 1) (by omega)) ?_
  · have hr := measurable_runN act dact dl ε η γ (n := n) ha.continuous.measurable hd.continuous.measurable
      hl.continuous.measurable t
    have ha' := ha.continuous.measurable
    have hs : Measurable Real.sqrt := Real.continuous_sqrt.measurable
    simp only [netOutN, netH2N, netX1, netAN, netH1, Ops.rmsnormGain, Ops.rmsnorm, Ops.meanSquare, Ops.linear,
      Ops.dot, Ops.sumFin_eq_sum, Ops.sqrt_real, Ops.ofNat_real]
    fun_prop
  · simp only [runN_replace_second, netOutN_replace_second]
  · refine fun ζ hζ => ((normNet_executed_limits ha hd hB hl hε η γ T htT).2.1 ζ hζ).congr fun n => ?_
    simp only [stateN_eq_runN]
    rfl

end TensorEngine.Programs.NormNet
