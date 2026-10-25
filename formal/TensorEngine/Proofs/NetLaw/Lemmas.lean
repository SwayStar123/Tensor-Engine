import TensorEngine.Proofs.NetLaw.Defs
import TensorEngine.Proofs.Programs.K4
import TensorEngine.Proofs.Gaussian.Basic
import TensorEngine.Proofs.Programs.General.X.MlpTExec

namespace TensorEngine.Programs.GenX

lemma netH1_replace_second {n : ℕ} (U : Fin n → Fin 2 → ℝ) (z : Fin n → ℝ) :
    netH1 (replaceSecond U z) ![1, 0] = netH1 U ![1, 0] := by
  funext i
  simp [netH1, Ops.linear, replaceSecond]

lemma netOut_replace_second (act : ℝ → ℝ) {n : ℕ} (W : Fin n → Fin n → ℝ)
    (U : Fin n → Fin 2 → ℝ) (v z : Fin n → ℝ) :
    netOut act W (replaceSecond U z) v ![1, 0] = netOut act W U v ![1, 0] := by
  simp only [netOut, netH2, netH1_replace_second]

lemma sgdRun_replace_second (act dact dl : ℝ → ℝ) (η : ℝ) {n : ℕ}
    (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v z : Fin n → ℝ) (t : ℕ) :
    let a := sgdRun act dact dl η (U, W, v) t
    let b := sgdRun act dact dl η (replaceSecond U z, W, v) t
    b.2 = a.2 ∧ b.1 = replaceSecond a.1 z := by
  induction t with
  | zero => simp [sgdRun]
  | succ t ih =>
    simp only [sgdRun]
    dsimp only at ih ⊢
    rcases ih with ⟨hrest, hU⟩
    have hW : (sgdRun act dact dl η (replaceSecond U z, W, v) t).2.1 =
        (sgdRun act dact dl η (U, W, v) t).2.1 := congrArg Prod.fst hrest
    have hv : (sgdRun act dact dl η (replaceSecond U z, W, v) t).2.2 =
        (sgdRun act dact dl η (U, W, v) t).2.2 := congrArg Prod.snd hrest
    rw [hW, hv, hU]
    constructor
    · apply Prod.ext
      · funext i j
        simp [netStepW, netGradW, netDelta2, netH1_replace_second,
          netOut_replace_second, netH2]
      · funext i
        simp [netStepV, netGradV, netH1_replace_second, netOut_replace_second, netH2]
    · funext i j
      fin_cases j <;> simp [replaceSecond, netStepU, netGradU, netDx1, netDelta2,
        netH1_replace_second, netOut_replace_second, netH2]

lemma sgdRun_out_replace_second (act dact dl : ℝ → ℝ) (η : ℝ) {n : ℕ}
    (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v z : Fin n → ℝ) (t : ℕ) :
    let a := sgdRun act dact dl η (U, W, v) t
    let b := sgdRun act dact dl η (replaceSecond U z, W, v) t
    netOut act b.2.1 b.1 b.2.2 ![1, 0] = netOut act a.2.1 a.1 a.2.2 ![1, 0] := by
  obtain ⟨hrest, hU⟩ := sgdRun_replace_second act dact dl η W U v z t
  dsimp only
  rw [hrest, hU]
  exact netOut_replace_second act _ _ _ _

lemma tState_eq_sgdRun (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ) {n : ℕ}
    (Ws : Idx (tK T + 1) n → ℝ) (t : ℕ) :
    tState act dact dl η T Ws t = sgdRun act dact dl η
      ((fun i => ![tRw act dact dl η T Ws i 0, 0]), blk Ws 0,
        fun i => tRw act dact dl η T Ws i 1) t := by
  induction t with
  | zero => rfl
  | succ t ih => simp only [tState, sgdRun, ih]


end TensorEngine.Programs.GenX

namespace TensorEngine.Programs.AdamMlp

open TensorEngine.Programs.GenX

lemma run_replace_second (c : Cfg) {n : ℕ}
    (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ))
    (z : Fin n → ℝ) (t : ℕ) :
    let a := run c (networkState θ) t
    let b := run c (networkState (replaceSecond θ.1 z, θ.2)) t
    b.U = replaceSecond a.U z ∧ b.W = a.W ∧ b.v = a.v ∧
      b.mU = a.mU ∧ b.wU = a.wU ∧ b.mW = a.mW ∧ b.wW = a.wW ∧
      b.mv = a.mv ∧ b.wv = a.wv ∧
      (∀ i, a.mU i 1 = 0) ∧ (∀ i, a.wU i 1 = 0) := by
  induction t with
  | zero =>
      simp [run, networkState]
  | succ t ih =>
      dsimp only at ih ⊢
      rcases ih with ⟨hU, hW, hv, hmU, hwU, hmW, hwW, hmv, hwv, hm1, hw1⟩
      simp only [run]
      unfold step
      simp only
      rw [hU, hW, hv, hmU, hwU, hmW, hwW, hmv, hwv]
      let a := run c (networkState θ) t
      have hout := netOut_replace_second c.act a.W a.U a.v z
      have hh1 := netH1_replace_second a.U z
      have hgu : netGradU c.act c.dact c.dl a.W (replaceSecond a.U z) a.v x0 =
          netGradU c.act c.dact c.dl a.W a.U a.v x0 := by
        funext i j
        fin_cases j
        · simp [netGradU, netDx1, netDelta2, netH2, hh1, hout]
        · simp [netGradU]
      have hgw : netGradW c.act c.dact c.dl a.W (replaceSecond a.U z) a.v x0 =
          netGradW c.act c.dact c.dl a.W a.U a.v x0 := by
        funext i j
        simp [netGradW, netDelta2, netH2, hh1, hout]
      have hgv : netGradV c.act c.dl a.W (replaceSecond a.U z) a.v x0 =
          netGradV c.act c.dl a.W a.U a.v x0 := by
        funext i
        unfold netGradV
        rw [hout]
        simp [netH2, hh1]
      have hgu1 (i : Fin n) : netGradU c.act c.dact c.dl a.W a.U a.v x0 i 1 = 0 := by
        simp [netGradU]
      constructor
      · funext i j
        fin_cases j
        · simp [a, hgu, replaceSecond]
        · simp [a, hgu, hgu1, replaceSecond, hm1, hw1, Training.adamUpd]
      constructor
      · funext i j
        simp [a, hgw]
      constructor
      · funext i
        simp [a, hgv]
      constructor
      · funext i j
        simp [a, hgu]
      constructor
      · funext i j
        simp [a, hgu]
      constructor
      · funext i j
        simp [a, hgw]
      constructor
      · funext i j
        simp [a, hgw]
      constructor
      · funext i
        simp [a, hgv]
      constructor
      · funext i
        simp [a, hgv]
      constructor
      · intro i
        simp [a, netGradU, hm1]
      · intro i
        simp [a, netGradU, hw1]

lemma run_out_replace_second (c : Cfg) {n : ℕ}
    (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ))
    (z : Fin n → ℝ) (t : ℕ) :
    let a := run c (networkState θ) t
    let b := run c (networkState (replaceSecond θ.1 z, θ.2)) t
    netOut c.act b.W b.U b.v x0 = netOut c.act a.W a.U a.v x0 := by
  obtain ⟨hU, hW, hv, -⟩ := run_replace_second c θ z t
  dsimp only
  rw [hU, hW, hv]
  exact netOut_replace_second c.act _ _ _ _

end TensorEngine.Programs.AdamMlp

namespace TensorEngine.Programs.GenX

lemma measurable_sgdRun (act dact dl : ℝ → ℝ) (ha : Measurable act)
    (hd : Measurable dact) (hl : Measurable dl) (η : ℝ) {n : ℕ} (t : ℕ) :
    Measurable fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) =>
      sgdRun act dact dl η θ t := by
  induction t with
  | zero => exact measurable_id
  | succ t ih =>
    simp only [sgdRun]
    unfold netStepU netStepW netStepV netGradU netGradW netGradV netDx1 netDelta2 netOut netH2 netH1
    simp only [Ops.linear, Ops.linearT, Ops.dot, Ops.sumFin_eq_sum]
    fun_prop

lemma measurable_sgdRun_out (act dact dl : ℝ → ℝ) (ha : Measurable act)
    (hd : Measurable dact) (hl : Measurable dl) (η : ℝ) {n : ℕ} (t : ℕ) :
    Measurable fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) =>
      netOut act (sgdRun act dact dl η θ t).2.1 (sgdRun act dact dl η θ t).1 (sgdRun act dact dl η θ t).2.2 ![1, 0] := by
  have hs := measurable_sgdRun act dact dl ha hd hl η (n := n) t
  unfold netOut netH2 netH1
  simp only [Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
  fun_prop

lemma measurableSet_sgdRun_bad (act dact dl : ℝ → ℝ) (ha : Measurable act)
    (hd : Measurable dact) (hl : Measurable dl) (η c ε : ℝ) {n : ℕ} (t : ℕ) :
    MeasurableSet {θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) |
      ε ≤ |netOut act (sgdRun act dact dl η θ t).2.1
        (sgdRun act dact dl η θ t).1 (sgdRun act dact dl η θ t).2.2 ![1, 0] - c|} :=
  measurableSet_le measurable_const ((measurable_sgdRun_out act dact dl ha hd hl η t).sub_const c).abs

end TensorEngine.Programs.GenX

namespace TensorEngine.Programs.GenX

open MeasureTheory ProbabilityTheory

/-- The first program G-variable is exactly the row-sum Gaussian column of its
fresh driving block. -/
lemma tG_zero_eq_gaussianColumn (act dact dl : ℝ → ℝ) (η : ℝ) (T n : ℕ)
    (Ws : Idx (tK T + 1) n → ℝ) :
    (fun i => tRw act dact dl η T Ws i 0) = gaussianColumn Ws ⟨1, by unfold tK bsz; omega⟩ := by
  funext i
  simp only [tRw, eg, tK_ge, dif_pos (show 0 < tK T by have := tK_ge T; omega)]
  rw [tG_col act dact dl η T Ws (show 0 < tK T by have := tK_ge T; omega) i]
  simp [tTr, tMat_zero, tPhi_lt_two, gaussianColumn]

/-- The second program G-variable is exactly the row-sum Gaussian column of
its fresh driving block. -/
lemma tG_one_eq_gaussianColumn (act dact dl : ℝ → ℝ) (η : ℝ) (T n : ℕ)
    (Ws : Idx (tK T + 1) n → ℝ) :
    (fun i => tRw act dact dl η T Ws i 1) = gaussianColumn Ws ⟨2, by unfold tK bsz; omega⟩ := by
  funext i
  simp only [tRw, eg, dif_pos (show 1 < tK T by have := tK_ge T; omega)]
  rw [tG_col act dact dl η T Ws (show 1 < tK T by have := tK_ge T; omega) i]
  simp [tTr, tMat_one, tPhi_lt_two, gaussianColumn]

lemma three_lt_tK (T : ℕ) : 3 < tK T + 1 := by
  have hm : bsz T ≤ bsz T * (T + 1) := Nat.le_mul_of_pos_right _ (Nat.succ_pos T)
  unfold tK
  unfold bsz at hm ⊢
  omega

lemma programNetworkWeights_run_out_eq_tState (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ)
    {n : ℕ} (Ws : Idx (tK T + 1) n → ℝ) (t : ℕ) :
    let θ := programNetworkWeights Ws 0
      ⟨1, by unfold tK bsz; omega⟩ ⟨2, by unfold tK bsz; omega⟩
      ⟨3, three_lt_tK T⟩
    netOut act (sgdRun act dact dl η θ t).2.1 (sgdRun act dact dl η θ t).1
      (sgdRun act dact dl η θ t).2.2 ![1, 0] =
    netOut act (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1
      (tState act dact dl η T Ws t).2.2 ![1, 0] := by
  rw [tState_eq_sgdRun]
  have h0 := tG_zero_eq_gaussianColumn act dact dl η T n Ws
  have h1 := tG_one_eq_gaussianColumn act dact dl η T n Ws
  unfold programNetworkWeights networkWeights
  dsimp only
  rw [← h0, ← h1]
  have hU : (fun i j => if j = 0 then tRw act dact dl η T Ws i 0
      else gaussianColumn Ws ⟨3, three_lt_tK T⟩ i) =
      replaceSecond (fun i => ![tRw act dact dl η T Ws i 0, 0])
        (gaussianColumn Ws ⟨3, three_lt_tK T⟩) := by
    funext i j
    fin_cases j <;> simp [replaceSecond]
  rw [hU]
  apply sgdRun_out_replace_second


lemma measurable_gaussianColumn {M n : ℕ} (w : Fin M) :
    Measurable fun Ws : Idx M n → ℝ => gaussianColumn Ws w := by
  refine measurable_pi_iff.2 fun i => ?_
  simp only [gaussianColumn, Ops.linear, Ops.dot, Ops.sumFin_eq_sum, blk]
  fun_prop

lemma matsLaw_map_gaussianColumn {M n : ℕ} (w : Fin M) :
    (matsLaw M n).map (fun Ws => gaussianColumn Ws w) = Programs.stdPi n := by
  calc
    _ = (Limits.weightLaw n n).map
        (fun W => Ops.linear (1 / Real.sqrt n) W (fun _ => 1)) := by
      rw [← matsLaw_map_blk (M := M) n w, Measure.map_map]
      · rfl
      · refine measurable_pi_iff.2 fun i => ?_
        simp only [Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
        fun_prop
      · exact measurable_blk w
    _ = _ := by
      change (GaussianCond.law n n 1).map
        (fun W => Ops.linear (1 / Real.sqrt n) W (fun _ => 1)) = Programs.stdPi n
      rw [GaussianCond.map_linear_law]
      congr 1
      funext i
      have hn : n ≠ 0 := by intro hn; subst n; exact Fin.elim0 i
      simp [Programs.stdPi, hn, NNReal.eq]

/-- Three distinct blocks of the driving iid array give two independent Gaussian
columns and an independent Gaussian matrix. -/
theorem matsLaw_map_two_columns_blk {M n : ℕ} (w₀ w₁ w₂ : Fin M)
    (h₀₁ : w₀ ≠ w₁) (h₀₂ : w₀ ≠ w₂) (h₁₂ : w₁ ≠ w₂) :
    (matsLaw M n).map (fun Ws => ((gaussianColumn Ws w₁, gaussianColumn Ws w₂), blk Ws w₀)) =
      ((Programs.stdPi n).prod (Programs.stdPi n)).prod (Limits.weightLaw n n) := by
  let mat : ℕ → Fin M := fun k => if k = 0 then w₁ else if k = 1 then w₂ else w₀
  have hm0 : mat 0 = w₁ := by simp [mat]
  have hm1 : mat 1 = w₂ := by simp [mat]
  have hm2 : mat 2 = w₀ := by simp [mat]
  have hi01 : mat 0 ≠ mat 1 := by simpa [hm0, hm1] using h₁₂
  have hi02 : mat 0 ≠ mat 2 := by simpa [hm0, hm2] using h₀₁.symm
  have hi12 : mat 1 ≠ mat 2 := by simpa [hm1, hm2] using h₀₂.symm
  have hi := indepFun_toPS_blk mat n 2 (by
    intro r hr
    interval_cases r
    · exact hi02
    · exact hi12)
  let F : Limits.PSpace n 2 → (Fin n → ℝ) × (Fin n → ℝ) :=
    fun p => (Ops.linear (1 / Real.sqrt n) p.1.2 (fun _ => 1),
      Ops.linear (1 / Real.sqrt n) p.2 (fun _ => 1))
  have hF : Measurable F := by
    refine Measurable.prodMk ?_ ?_
    · refine measurable_pi_iff.2 fun i => ?_
      simp only [F, Ops.linear, Ops.dot, Ops.sumFin_eq_sum, blk]
      fun_prop
    · refine measurable_pi_iff.2 fun i => ?_
      simp only [F, Ops.linear, Ops.dot, Ops.sumFin_eq_sum, blk]
      fun_prop
  have hind : IndepFun (fun Ws => (gaussianColumn Ws w₁, gaussianColumn Ws w₂))
      (fun Ws => blk Ws w₀) (matsLaw M n) := by
    have hc := hi.comp hF measurable_id
    convert hc using 1
    · funext Ws
      rfl
    · funext Ws
      simp [hm2]
  have hind12 : IndepFun (fun Ws => gaussianColumn Ws w₁) (fun Ws => gaussianColumn Ws w₂)
      (matsLaw M n) := by
    have h := indepFun_toPS_blk (fun k => if k = 0 then w₁ else w₂) n 1 (by
      intro r hr
      interval_cases r
      simpa using h₁₂)
    have hcol : Measurable fun p : Limits.PSpace n 1 =>
        Ops.linear (1 / Real.sqrt n) p.2 (fun _ => 1) := by
      refine measurable_pi_iff.2 fun i => ?_
      simp only [Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
      fun_prop
    have hmatcol : Measurable fun W : Fin n → Fin n → ℝ =>
        Ops.linear (1 / Real.sqrt n) W (fun _ => 1) := by
      refine measurable_pi_iff.2 fun i => ?_
      simp only [Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
      fun_prop
    have hc := h.comp hcol hmatcol
    convert hc using 1
    · funext Ws
      rfl
    · rfl
  have hpair := (indepFun_iff_map_prod_eq_prod_map_map
    (measurable_gaussianColumn w₁).aemeasurable
    (measurable_gaussianColumn w₂).aemeasurable).1 hind12
  rw [matsLaw_map_gaussianColumn, matsLaw_map_gaussianColumn] at hpair
  have hout := (indepFun_iff_map_prod_eq_prod_map_map
    ((measurable_gaussianColumn w₁).prodMk (measurable_gaussianColumn w₂)).aemeasurable
    (measurable_blk w₀).aemeasurable).1 hind
  rw [hpair, matsLaw_map_blk] at hout
  exact hout

/-- A fourth distinct block supplies an independent Gaussian column, in
addition to the two columns and matrix in `matsLaw_map_two_columns_blk`. -/
theorem matsLaw_map_three_columns_blk {M n : ℕ} (w₀ w₁ w₂ w₃ : Fin M)
    (h₀₁ : w₀ ≠ w₁) (h₀₂ : w₀ ≠ w₂) (h₀₃ : w₀ ≠ w₃)
    (h₁₂ : w₁ ≠ w₂) (h₁₃ : w₁ ≠ w₃) (h₂₃ : w₂ ≠ w₃) :
    (matsLaw M n).map (fun Ws =>
      (((gaussianColumn Ws w₁, gaussianColumn Ws w₂), blk Ws w₀), gaussianColumn Ws w₃)) =
      (((Programs.stdPi n).prod (Programs.stdPi n)).prod (Limits.weightLaw n n)).prod
        (Programs.stdPi n) := by
  let mat : ℕ → Fin M := fun k =>
    if k = 0 then w₁ else if k = 1 then w₂ else if k = 2 then w₀ else w₃
  have hm0 : mat 0 = w₁ := by simp [mat]
  have hm1 : mat 1 = w₂ := by simp [mat]
  have hm2 : mat 2 = w₀ := by simp [mat]
  have hm3 : mat 3 = w₃ := by simp [mat]
  have hind := indepFun_toPS_blk mat n 3 (by
    intro r hr
    interval_cases r
    · simpa [hm0, hm3] using h₁₃
    · simpa [hm1, hm3] using h₂₃
    · simpa [hm2, hm3] using h₀₃)
  let F : Limits.PSpace n 3 → ((Fin n → ℝ) × (Fin n → ℝ)) × (Fin n → Fin n → ℝ) :=
    fun p => ((Ops.linear (1 / Real.sqrt n) p.1.1.2 (fun _ => 1),
      Ops.linear (1 / Real.sqrt n) p.1.2 (fun _ => 1)), p.2)
  have hF : Measurable F := by
    refine Measurable.prodMk (Measurable.prodMk ?_ ?_) measurable_snd
    · refine measurable_pi_iff.2 fun i => ?_
      simp only [F, Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
      fun_prop
    · refine measurable_pi_iff.2 fun i => ?_
      simp only [F, Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
      fun_prop
  have hprefix : Measurable fun Ws : Idx M n → ℝ =>
      ((gaussianColumn Ws w₁, gaussianColumn Ws w₂), blk Ws w₀) :=
    ((measurable_gaussianColumn w₁).prodMk (measurable_gaussianColumn w₂)).prodMk
      (measurable_blk w₀)
  let H : (Fin n → Fin n → ℝ) → (Fin n → ℝ) :=
    fun W => Ops.linear (1 / Real.sqrt n) W (fun _ => 1)
  have hH : Measurable H := by
    refine measurable_pi_iff.2 fun i => ?_
    simp only [H, Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
    fun_prop
  have hc := hind.comp hF hH
  have hc' : IndepFun
      (fun Ws => ((gaussianColumn Ws w₁, gaussianColumn Ws w₂), blk Ws w₀))
      (fun Ws => gaussianColumn Ws w₃) (matsLaw M n) := by
    convert hc using 1
    · funext Ws
      change ((Ops.linear (1 / Real.sqrt n) (blk Ws w₁) (fun _ => 1),
        Ops.linear (1 / Real.sqrt n) (blk Ws w₂) (fun _ => 1)), blk Ws w₀) = _
      rfl
    · funext Ws
      simp [H, hm3, gaussianColumn]
  have hprod := (indepFun_iff_map_prod_eq_prod_map_map
    hprefix.aemeasurable (measurable_gaussianColumn w₃).aemeasurable).1 hc'
  rw [matsLaw_map_two_columns_blk w₀ w₁ w₂ h₀₁ h₀₂ h₁₂,
    matsLaw_map_gaussianColumn] at hprod
  exact hprod

theorem matsLaw_map_programNetworkWeights {M n : ℕ} (w₀ w₁ w₂ w₃ : Fin M)
    (h₀₁ : w₀ ≠ w₁) (h₀₂ : w₀ ≠ w₂) (h₀₃ : w₀ ≠ w₃)
    (h₁₂ : w₁ ≠ w₂) (h₁₃ : w₁ ≠ w₃) (h₂₃ : w₂ ≠ w₃) :
    (matsLaw M n).map (fun Ws => programNetworkWeights Ws w₀ w₁ w₂ w₃) = netLaw n := by
  unfold programNetworkWeights netLaw
  rw [← matsLaw_map_three_columns_blk w₀ w₁ w₂ w₃ h₀₁ h₀₂ h₀₃ h₁₂ h₁₃ h₂₃,
    Measure.map_map]
  · rfl
  · unfold networkWeights
    refine Measurable.prodMk (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_)
      (by fun_prop)
    by_cases h : j = 0
    · simp [h]
      exact (measurable_pi_apply i).comp measurable_fst.fst.fst
    · simp [h]
      exact (measurable_pi_apply i).comp measurable_snd
  · exact (((measurable_gaussianColumn w₁).prodMk (measurable_gaussianColumn w₂)).prodMk
      (measurable_blk w₀)).prodMk (measurable_gaussianColumn w₃)
