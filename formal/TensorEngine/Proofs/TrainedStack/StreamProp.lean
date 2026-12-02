/- The stream's change through the blocks' INIT maps at alpha = 1: the part the engine reads in the prop channel,
   independent over depth (`rules.depth_coherence`), of scale depth^-1/2. The trained stacks' decomposition (`PNNet.q`)
   reads the stream's whole change through the grown maps, so the stream tensors' and the norms' prop entries are zero;
   this file bounds the init-map part itself, s^P_j = k Σ_(l<j) db_l,P (the blocks' prop changes, `db_two`:
   db_l,P = dbW_l; the embedding's change has none), and the change it causes in the RMS norm that reads the stream (the
   blocks' norms, j < L, and the final norm, j = L), for any optimizer that supplies the layers' gains (`Gs`: Adam,
   Muon), under the sign symmetry of the blocks' second init matrices (`BSym`). `E_ms_Sw` makes the blocks' parts orthogonal, each is at most
   gB Gc times the stream change it reads (bounded by the stream control S of `stream_one_c`), so
   E[1_E ms s^P_j] ≤ k² L gB Gc S with k² L = depth^-1 at alpha = 1, and the norm's part is at most 4/eps times that.
   Without the symmetry the parts may add coherently (k² L² = O(1)): the depth^-1/2 reading is then the engine's stated
   independence assumption, not shown to follow from `PNCore`. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedDeep.Witness6
import TensorEngine.Proofs.TrainedStack.CoreC

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 1000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m d3 : ℝ → ℕ} {A : Finset String} {r : String → ℝ}

/-- The stream's change before block j through the blocks' init maps: k Σ_(l<j) db_l,P (the blocks' prop changes). -/
noncomputable def PNNet.ssP (M : PNNet Ω d0 n m d3) (N : ℝ) (ω : Ω N) (j : ℕ) : Fin (n N) → ℝ :=
  fun i => M.kres N * ∑ l ∈ range j, M.db N ω l 2 i

/-- The change s^P_j causes in the RMS norm reading the stream x_j (block j's norm, or the final norm at j = L). -/
noncomputable def PNNet.nsP (M : PNNet Ω d0 n m d3) (N : ℝ) (ω : Ω N) (j : ℕ) : Fin (n N) → ℝ :=
  fun i => Ops.rmsnorm M.eps (fun k => M.xs N ω j k + M.ssP N ω j k) i - Ops.rmsnorm M.eps (M.xs N ω j) i

/-- **alpha = 1: the stream's change through the init maps, and the norms' change it causes, are depth^-1/2** for every
    network whose hypotheses `PNCore` hold with the engine's alpha = 1 scales, whose optimizer supplies the gains `Gs`
    and whose blocks have the sign symmetry (`PNHalfS`). -/
theorem stream_init_of_gs (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    {gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ} (H : PNCore M Lb E A r (PreNorm.depth (-1)))
    (G : Gs M Lb E 0 gE sE tE gA sA tA gB sB tB gO sO tO) (Hs : PNHalfS M Lb E) :
    ∃ B : ℝ → ℝ, Upper A r B (PreNorm.depth (-1/2)) ∧ ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N,
      EQT E (fun N ω => M.ssP N ω j) N ≤ B N ∧ EQT E (fun N ω => M.nsP N ω j) N ≤ B N := by
  have hk2 : UB (fun N => M.kres N ^ 2 * (Lb N : ℝ) ^ 2) 0 := by
    have a := ub_of_upper H.kres
    have b := (ub_size H.hL).pow_two (size_nonneg Lb)
    rw [val_depth] at a
    exact (UB.mul a b (fun N _ => sq_nonneg _) (fun N _ => by positivity)).mono (by push_cast; linarith)
  obtain ⟨S, -, hS, -, hSc, -⟩ := stream_one_c hr H G le_rfl hk2
  have heps := H.heps
  have hS0 : ∀ N : ℝ, 1 ≤ N → 0 ≤ S N := fun N hN => S_nonneg_c H hSc hN
  set Gc := fun N => 2 * (3 * (gA N + tA N) * (4 / M.eps))
  have nGc : ∀ N, 0 ≤ Gc N := fun N => by
    simp only [Gc]; obtain ⟨_, _, _⟩ := G.nA N; positivity
  have nc : ∀ N, 0 ≤ gB N * Gc N := fun N => mul_nonneg (G.nB N).1 (nGc N)
  have hkL : UB (fun N => M.kres N ^ 2 * (Lb N : ℝ)) (2 * val A r (PreNorm.depth (-1/2))) := by
    have a := ub_of_upper H.kres
    have b := ub_size H.hL
    have hd : val A r (PreNorm.depth (-1/2)) = -1/2 * val A r (PreNorm.depth 1) := by
      rw [val_depth]; push_cast; ring
    have hd1 : val A r (PreNorm.depth (-1)) = -1 * val A r (PreNorm.depth 1) := by
      rw [val_depth]; push_cast; ring
    exact (UB.mul a b (fun N _ => sq_nonneg _) (fun N _ => Nat.cast_nonneg _)).mono (by rw [hd, hd1]; linarith)
  have hcB : UB (fun N => gB N * Gc N) 0 := by
    have a := ub_prod (w := 0) G.uB.1 (UB.add G.uA.1 G.uA.2.2) (fun N => (G.nB N).1)
      (fun N _ => add_nonneg (G.nA N).1 (G.nA N).2.2) (by norm_num)
    refine (UB.const_mul (2 * 3 * (4 / M.eps)) (by positivity) a).of_le fun N _ => le_of_eq ?_
    simp only [Gc]; ring
  -- the bound: (1 + 4/eps) k² L gB Gc S, of the scale depth^-1
  set Bs := fun N => M.kres N ^ 2 * (Lb N : ℝ) * (gB N * Gc N * S N)
  have nBs : ∀ N : ℝ, 1 ≤ N → 0 ≤ Bs N := fun N hN => mul_nonneg (by positivity) (mul_nonneg (nc N) (hS0 N hN))
  have hBs : UB Bs (2 * val A r (PreNorm.depth (-1/2))) :=
    ub_prod hkL (ub_prod (w := 0) hcB hS nc hS0 (by norm_num)) (fun N => by positivity)
      (fun N hN => mul_nonneg (nc N) (hS0 N hN)) (by norm_num)
  have hc : (0 : ℝ) ≤ 1 + 4 / M.eps := by positivity
  refine ⟨fun N => (1 + 4 / M.eps) * Bs N, upper_of_bound (UB.const_mul _ hc hBs) fun N _ => le_rfl,
    fun N hN j hj => ?_⟩
  obtain ⟨Bp, hBp0, hBp⟩ := ss_pt H.hX heps G N
  obtain ⟨iSw, hsw⟩ := E_ms_Sw Hs.meas Hs.hEm heps N (fun l hl => Hs.sym N l hl) (mul_nonneg (nc N) hBp0)
    (fun ω hω l hl => (dbW_le heps (G.gb N ω hω l hl)).trans (mul_le_mul_of_nonneg_left (hBp ω hω l hl.le) (nc N)))
    j hj
  -- E[1_E ms s^P_j] = k² Σ_(l<j) E[1_E ms dbW_l] ≤ k² L gB Gc S
  have e : (E N).indicator (fun ω => ms (n N) (M.ssP N ω j))
      = fun ω => M.kres N ^ 2 * (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range j, M.dbW N ω l i)) ω := by
    funext ω
    by_cases hω : ω ∈ E N
    · have e2 : M.ssP N ω j = fun i => M.kres N * ∑ l ∈ range j, M.dbW N ω l i := by
        funext i
        show M.kres N * ∑ l ∈ range j, M.db N ω l 2 i = _
        simp only [M.db_two]
      simp only [Set.indicator_of_mem hω]
      rw [e2, ms_smul]
    · simp only [Set.indicator_of_notMem hω, mul_zero]
  have hblk : ∀ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.dbW N ω l)) ω ≤ gB N * Gc N * S N :=
    fun l hl => hSc N hN l (by have := Finset.mem_range.1 hl; omega) (n N) (fun ω => M.dbW N ω l) _ (nc N)
      fun ω hω => dbW_le heps (G.gb N ω hω l (by have := Finset.mem_range.1 hl; omega))
  have hsum : ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) (M.dbW N ω l)) ω
      ≤ (Lb N : ℝ) * (gB N * Gc N * S N) :=
    calc _ ≤ ∑ _l ∈ range j, gB N * Gc N * S N := Finset.sum_le_sum hblk
      _ = j * (gB N * Gc N * S N) := by simp
      _ ≤ _ := mul_le_mul_of_nonneg_right (by exact_mod_cast hj) (mul_nonneg (nc N) (hS0 N hN))
  have hss : EQT E (fun N ω => M.ssP N ω j) N ≤ Bs N := by
    show ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ssP N ω j)) ω ≤ _
    rw [e, integral_const_mul, hsw]
    calc M.kres N ^ 2 * _ ≤ M.kres N ^ 2 * ((Lb N : ℝ) * (gB N * Gc N * S N)) :=
          mul_le_mul_of_nonneg_left hsum (sq_nonneg _)
      _ = Bs N := by simp only [Bs]; ring
  -- the norm reading the stream: ms(rmsnorm(x + s^P) - rmsnorm x) ≤ 4/eps ms s^P
  have iS : Integrable ((E N).indicator fun ω => ms (n N) (M.ssP N ω j)) := by
    rw [e]; exact iSw.const_mul _
  have hns : EQT E (fun N ω => M.nsP N ω j) N ≤ 4 / M.eps * EQT E (fun N ω => M.ssP N ω j) N := by
    show ∫ ω, (E N).indicator (fun ω => ms (n N) (M.nsP N ω j)) ω
      ≤ 4 / M.eps * ∫ ω, (E N).indicator (fun ω => ms (n N) (M.ssP N ω j)) ω
    rw [← integral_const_mul]
    refine integral_mono_of_nonneg (ae_of_all _ fun ω => Set.indicator_nonneg (fun _ _ => ms_nonneg _ _) ω)
      (iS.const_mul _) (ae_of_all _ fun ω => ?_)
    by_cases hω : ω ∈ E N
    · simp only [Set.indicator_of_mem hω]
      exact (ms_rmsnorm_change (n N) M.eps heps (M.xs N ω j) (M.ssP N ω j)).trans
        (mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right (by norm_num) heps.le) (ms_nonneg _ _))
    · simp only [Set.indicator_of_notMem hω, mul_zero]; exact le_rfl
  have hBs0 := nBs N hN
  have h4 : 0 ≤ 4 / M.eps := by positivity
  show EQT E (fun N ω => M.ssP N ω j) N ≤ (1 + 4 / M.eps) * Bs N ∧
    EQT E (fun N ω => M.nsP N ω j) N ≤ (1 + 4 / M.eps) * Bs N
  constructor
  · nlinarith
  · nlinarith [mul_le_mul_of_nonneg_left hss h4]

/-- **alpha = 1, Adam, Gaussian init, sign-symmetric history** (natural form of `stream_init_of_gs`). -/
theorem prenorm_stream_init_part_one_natural (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ}
    (H0 : PNBase0 M Lb A r (PreNorm.width (-1)) (PreNorm.depth (-1)))
    {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ} {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ}
    {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ} {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (hg : PNIsGauss M Lb Ze Za Zb Zo)
    (hmeas : PNMeas M) (hsym : ∀ N, ∀ l < Lb N, BSym M (PNEvent Lb Ze Za Zb Zo) N l)
    (hme : ∀ N i j, Measurable (Ze N i j)) (hma : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Za l N i j))
    (hmb : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Zb l N i j)) (hmo : ∀ N i j, Measurable (Zo N i j))
    (hinde : ∀ N, iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Ze N q.1 q.2))
    (hlawe : ∀ N i j, HasLaw (Ze N i j) (gaussianReal 0 1))
    (hinda : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (m N) × Fin (n N) => Za l N q.1 q.2))
    (hlawa : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Za l N i j) (gaussianReal 0 1))
    (hindb : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (n N) × Fin (m N) => Zb l N q.1 q.2))
    (hlawb : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Zb l N i j) (gaussianReal 0 1))
    (hindo : ∀ N, iIndepFun (fun q : Fin (d3 N) × Fin (n N) => Zo N q.1 q.2))
    (hlawo : ∀ N i j, HasLaw (Zo N i j) (gaussianReal 0 1)) :
    (∃ B : ℝ → ℝ, Upper A r B (PreNorm.depth (-1/2)) ∧ ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N,
      EQT (PNEvent Lb Ze Za Zb Zo) (fun N ω => M.ssP N ω j) N ≤ B N ∧
        EQT (PNEvent Lb Ze Za Zb Zo) (fun N ω => M.nsP N ω j) N ≤ B N) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) := by
  have H : PNBase M Lb (PNEvent Lb Ze Za Zb Zo) A r (PreNorm.width (-1)) (PreNorm.depth (-1)) :=
    ⟨H0, pnHop_of_gauss hg⟩
  obtain ⟨gE, sE, tE, gA, sA, tA, gB, sB, tB, gO, sO, tO, G⟩ := gs_of_base hr H
  have hu : 2 * val A r (PreNorm.width (-1)) + 2 * val A r (PreNorm.width 1) = 0 := by
    rw [val_width (-1)]; push_cast; ring
  rw [hu] at G
  exact ⟨stream_init_of_gs hr H.toCore G ⟨hmeas, measurableSet_pnEvent hme hma hmb hmo, hsym⟩,
    measure_pnEvent_compl hinde hlawe hinda hlawa hindb hlawb hindo hlawo⟩

/-- **alpha = 1, Muon, Gaussian init, sign-symmetric history** (natural form of `stream_init_of_gs`). -/
theorem prenorm_stream_init_part_one_muon_natural (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ}
    (H0 : PNCore0 M Lb A r (PreNorm.depth (-1))) (hM : PNMuon M A r 0)
    {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ} {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ}
    {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ} {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (hg : PNIsGauss M Lb Ze Za Zb Zo)
    (hmeas : PNMeas M) (hsym : ∀ N, ∀ l < Lb N, BSym M (PNEvent Lb Ze Za Zb Zo) N l)
    (hme : ∀ N i j, Measurable (Ze N i j)) (hma : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Za l N i j))
    (hmb : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Zb l N i j)) (hmo : ∀ N i j, Measurable (Zo N i j))
    (hinde : ∀ N, iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Ze N q.1 q.2))
    (hlawe : ∀ N i j, HasLaw (Ze N i j) (gaussianReal 0 1))
    (hinda : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (m N) × Fin (n N) => Za l N q.1 q.2))
    (hlawa : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Za l N i j) (gaussianReal 0 1))
    (hindb : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (n N) × Fin (m N) => Zb l N q.1 q.2))
    (hlawb : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Zb l N i j) (gaussianReal 0 1))
    (hindo : ∀ N, iIndepFun (fun q : Fin (d3 N) × Fin (n N) => Zo N q.1 q.2))
    (hlawo : ∀ N i j, HasLaw (Zo N i j) (gaussianReal 0 1)) :
    (∃ B : ℝ → ℝ, Upper A r B (PreNorm.depth (-1/2)) ∧ ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N,
      EQT (PNEvent Lb Ze Za Zb Zo) (fun N ω => M.ssP N ω j) N ≤ B N ∧
        EQT (PNEvent Lb Ze Za Zb Zo) (fun N ω => M.nsP N ω j) N ≤ B N) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) := by
  have H : PNCore M Lb (PNEvent Lb Ze Za Zb Zo) A r (PreNorm.depth (-1)) := ⟨H0, pnHop_of_gauss hg⟩
  obtain ⟨gE, sE, tE, gA, sA, tA, gB, sB, tB, gO, sO, tO, G⟩ := gs_of_muon hr H hM
  exact ⟨stream_init_of_gs hr H G ⟨hmeas, measurableSet_pnEvent hme hma hmb hmo, hsym⟩,
    measure_pnEvent_compl hinde hlawe hinda hlawa hindb hlawb hindo hlawo⟩

end TensorEngine.Rules.TrainedDeep

namespace TensorEngine.Rules.TrainedDeep.Witness

open MeasureTheory TensorEngine.Rules Exp Trained.Witness

/-- **`prenorm_stream_init_part_one_natural` has instances with a nonzero training history**: Adam on a frozen gradient
    at alpha = 1, invariant under every block's sign flip (`wnet_bsym`). -/
theorem witness_stream_init_hist {b1 b2 ε : ℝ} (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1)
    (hε : 0 ≤ ε) {t : ℕ} (ht : 1 ≤ t) (c : ℝ) :
    ∃ B : ℝ → ℝ, Upper A r B (PreNorm.depth (-1/2)) ∧ ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N,
      EQT (PNEvent Lb Ze Za Zb Zo) (fun N ω => (histNet b1 b2 ε t c).ssP N ω j) N ≤ B N ∧
        EQT (PNEvent Lb Ze Za Zb Zo) (fun N ω => (histNet b1 b2 ε t c).nsP N ω j) N ≤ B N :=
  (prenorm_stream_init_part_one_natural r_nonneg (histNet_base0 hb1 hb1' hb2 hb2' hε ht c) (wnet_isGauss _ _)
    (wnet_measM _ _).toAE (fun N l hl => wnet_bsym _ _ N l hl) measurable_Ze (fun N l hl => measurable_Za l N)
    (fun N l hl => measurable_Zb l N) measurable_Zo indep_Ze hasLaw_Ze (fun N l hl => indep_Za hl)
    (fun N l hl => hasLaw_Za hl) (fun N l hl => indep_Zb hl) (fun N l hl => hasLaw_Zb hl) indep_Zo hasLaw_Zo).1

end TensorEngine.Rules.TrainedDeep.Witness
