/- Muon at ε0 = 0 without τ*_w > 0: `muon_mlp_t_steps_limit` fails, and the limit program does not determine the
   executed limit. Setting: one step (T = 1), μ = 0, act = id, act' = 1, η = 0 (U and v frozen), the squared-loss
   gradient ℓ' = id (target 0), so f*_0 = 0 and the limit gradient vanishes (τ*_0 = 0).

   * `muon_eps0_degenerate_no_limit` (A2): τ*_0 = 0; the executed output after one step has no limit in
     probability at ε0 = 0 (A1: it is f_0 − λ s sign f_0 √(VH), the sign of an O(n^-1/2) fluctuation, odd under
     v ↦ −v, so a limit would be 0, but |f_1 − f_0| → |λ| s); for every ε0 > 0 it tends to 0;
   * `muon_eps0_degenerate_undetermined` (A3): ℓ' ↦ any ℓ'' with ℓ''(0) = 0 does not change the limit row maps
     (every read of ℓ' is at f*_0 = 0), whatever the normalisation nz, while the executed limits for ℓ'' = |·| and
     −|·| are −λ s and +λ s: one limit program, three executed behaviours. -/
import TensorEngine.Proofs.NetLaw.Sym
import TensorEngine.Proofs.Programs.Muon.Eps0
import TensorEngine.Proofs.Programs.Muon.TauPos
import TensorEngine.Proofs.UpdatesBasic

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs

/-- Observables that agree almost surely (eventually in n) have the same limit in probability. -/
lemma CvP.congr_ae {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} {X Y : ∀ n, Ω n → ℝ}
    {c : ℝ} (h : ∀ᶠ n in atTop, ∀ᵐ ω ∂(μ n), X n ω = Y n ω) (hX : CvP μ X c) : CvP μ Y c := fun ε hε =>
  (hX ε hε).congr' (h.mono fun n hn => measure_congr (Filter.eventuallyEq_set.2
    (hn.mono fun ω hω => by simp only [Set.mem_ofPred_eq, hω])))

end TensorEngine.Programs

namespace TensorEngine.Programs.GenX.Muon

/-! ### The executed output after one step -/

/-- The executed output after one step from the network weights θ (μ = 0, act = id, act' = 1, η = 0). -/
def muOut1 (ks : ℕ) (dl : ℝ → ℝ) (lam ε0 : ℝ) (n : ℕ)
    (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) : ℝ :=
  netOut id (muRun 0 ks id (fun _ => 1) dl 0 lam ε0 θ 1).2.1 (muRun 0 ks id (fun _ => 1) dl 0 lam ε0 θ 1).1
    (muRun 0 ks id (fun _ => 1) dl 0 lam ε0 θ 1).2.2.1 ![1, 0]

/-- The same from the program's arrays (the form of `muon_mlp_t_steps_limit`, conclusion (3), at t = 1). -/
def muF (ks : ℕ) (dl : ℝ → ℝ) (lam ε0 : ℝ) (n : ℕ) (Ws : Idx (tK 1 + 1) n → ℝ) : ℝ :=
  netOut id (muState 1 0 ks id (fun _ => 1) dl 0 lam Ws ε0 1).2.1 (muState 1 0 ks id (fun _ => 1) dl 0 lam Ws ε0 1).1
    (muState 1 0 ks id (fun _ => 1) dl 0 lam Ws ε0 1).2.2.1 ![1, 0]

variable (ks : ℕ) (dl : ℝ → ℝ) (lam ε0 : ℝ)

lemma measurable_muOut1 (hdl : Continuous dl) (n : ℕ) : Measurable (muOut1 ks dl lam ε0 n) := by
  have hm := measurable_muRun 0 ks id (fun _ => 1) dl 0 lam ε0 (n := n) continuous_id continuous_const hdl 1
  have ha' : Measurable (id : ℝ → ℝ) := measurable_id
  unfold muOut1 netOut netH2 netH1
  simp only [Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
  fun_prop

/-- **P6 for the Muon output**: convergence in probability of `muF` under the array law is that of `muOut1` under
    `netLawD 2`. -/
lemma cvP_muF_iff (hdl : Continuous dl) (L : ℝ) :
    CvP (fun n => matsLaw (tK 1 + 1) n) (muF ks dl lam ε0) L ↔ CvP (fun n => netLawD 2 n) (muOut1 ks dl lam ε0) L := by
  have e : muF ks dl lam ε0 = fun n Ws => muOut1 ks dl lam ε0 n
      ((fun i => ![muRw 1 0 ks (nzExec ε0) id (fun _ => 1) dl 0 lam Ws i 0, 0]), blk Ws (blkI (by have := three_lt_tK 1; omega) 0),
        fun i => muRw 1 0 ks (nzExec ε0) id (fun _ => 1) dl 0 lam Ws i 1) := by
    funext n Ws
    simp only [muF, muOut1, muState_eq_muRun]
    rfl
  rw [e]
  refine cvP_matsLaw_iff_netLawD (by have := three_lt_tK 1; omega) (fun n θ => muOut1 ks dl lam ε0 n θ)
    (measurable_muOut1 ks dl lam ε0 hdl) (fun n θ z => ?_)
    (fun n Ws i k => muRw 1 0 ks (nzExec ε0) id (fun _ => 1) dl 0 lam Ws i k)
    (fun n Ws => (muRw_eq_gaussianColumn 0 ks id (fun _ => 1) dl 0 lam ε0 1 Ws).1)
    (fun n Ws => (muRw_eq_gaussianColumn 0 ks id (fun _ => 1) dl 0 lam ε0 1 Ws).2) L
  obtain ⟨hrest, hU⟩ := muRun_replace_second 0 ks id (fun _ => 1) dl 0 lam ε0 θ z 1
  simp only [muOut1, hU, congrArg (fun p => p.1) hrest, congrArg (fun p => p.2.1) hrest, netOut_replace_second]


/-! ### Symmetry and the output at init -/

lemma lip_id : Lip (id : ℝ → ℝ) := ⟨1, zero_le_one, fun x y => by simp⟩

lemma muOut1_flipV (n : ℕ) (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) :
    muOut1 ks id lam ε0 n (θ.1, θ.2.1, -θ.2.2) = -muOut1 ks id lam ε0 n θ := by
  obtain ⟨U, W, v⟩ := θ
  have hout : netOut id W U (-v) ![1, 0] = -netOut id W U v ![1, 0] := by
    simp [netOut_apply, Finset.sum_neg_distrib]
  have hG : netGradW id (fun _ => 1) id W U (-v) ![1, 0] = netGradW id (fun _ => 1) id W U v ![1, 0] := by
    funext i j
    simp only [netGradW, netDelta2, hout, Pi.neg_apply, id]
    ring
  have hU : ∀ v' : Fin n → ℝ, (muRun 0 ks id (fun _ => 1) id 0 lam ε0 (U, W, v') 1).1 = U := fun v' => by
    funext i j
    simp [muRun, netStepU]
  have hv : ∀ v' : Fin n → ℝ, (muRun 0 ks id (fun _ => 1) id 0 lam ε0 (U, W, v') 1).2.2.1 = v' := fun v' => by
    funext i
    simp [muRun, netStepV]
  have hW : (muRun 0 ks id (fun _ => 1) id 0 lam ε0 (U, W, -v) 1).2.1
      = (muRun 0 ks id (fun _ => 1) id 0 lam ε0 (U, W, v) 1).2.1 := by
    simp only [muRun, muonStep, hG]
  unfold muOut1
  dsimp only
  rw [hU, hU, hv, hv, hW, netOut_apply, netOut_apply]
  simp [Finset.sum_neg_distrib]

lemma measurable_netOut0 (n : ℕ) :
    Measurable fun θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) =>
      netOut id θ.2.1 θ.1 θ.2.2 ![1, 0] := by
  have ha' : Measurable (id : ℝ → ℝ) := measurable_id
  unfold netOut netH2 netH1
  simp only [Ops.linear, Ops.dot, Ops.sumFin_eq_sum]
  fun_prop

lemma netOut0_flipV (n : ℕ) (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) :
    netOut id θ.2.1 θ.1 (-θ.2.2) ![1, 0] = -netOut id θ.2.1 θ.1 θ.2.2 ![1, 0] := by
  simp [netOut_apply, Finset.sum_neg_distrib]

/-- **M1.** The output at init tends to 0 (its limit exists by `muon_out_limit_netLaw` and is 0 by symmetry). -/
lemma out0_cvp_zero : CvP (fun n => netLawD 2 n) (fun n θ => netOut id θ.2.1 θ.1 θ.2.2 ![1, 0]) 0 := by
  have h := muon_out_limit_netLaw (T := 1) (μ := 0) (ks := 0) (act := id) (dact := fun _ => 1) (dl := id)
    (η := 0) (lam := 0) (ε0 := 1) (B := 1) (ha := lip_id) (hd := ⟨0, le_rfl, by simp⟩) (hdB := fun x => by simp)
    (hl := lip_id) (hε := zero_le_one) (hτ := Or.inl one_pos) (t := 0) (ht := Nat.zero_le _)
  have hc := CvP.eq_zero_of_odd (fun n => measurable_netOut0 n) (fun n θ => (θ.1, θ.2.1, -θ.2.2))
    (fun n => netLawD_flipV 2 n) (fun n θ => netOut0_flipV n θ) h
  rw [hc] at h
  exact h

/-! ### The limit program at the degenerate point: f*_0 = 0, hence ℓ'(f*_0) = 0 and τ*_0 = 0 -/

section Degenerate

variable {T : ℕ} {μ : ℝ} {ks : ℕ} {nz : ℝ → ℝ} {dact dl : ℝ → ℝ} {η lam : ℝ}

/-- **f*_0 = 0** (act = id): the integrand ξ_1 · (L ξ_f) of the limit moment of f_0 is odd in ξ_1. -/
lemma momStar_out0 (hT : 0 < T) : muMomStar T μ ks nz id dact dl η lam (outIdx T 0) = 0 := by
  set b := outIdx T 0 with hbdef
  have hf : fIdx T 0 < b := by rw [hbdef]; unfold fIdx outIdx; omega
  have h1 : 1 < b := by rw [hbdef]; unfold outIdx; omega
  have hfirst : ∀ s < fIdx T 0, tMat T s ≠ tMat T (fIdx T 0) := by
    intro s hs hm
    rw [tMat_fIdx] at hm
    have hsK : s < tK T := hs.trans (fIdx_lt_tK T (Nat.zero_le T))
    refine tMat_ne_zero T hsK (fun hW => ?_) hm
    rcases (isW_iff T).1 hW with ⟨t, rfl⟩ | ⟨t, _, rfl⟩
    · exact absurd hs (not_lt.2 (by unfold fIdx; have := Nat.zero_le (bsz T * t); omega))
    · exact absurd hs (not_lt.2 (by unfold fIdx bIdx; have := Nat.zero_le (bsz T * t); omega))
  set θ := muTh T μ ks nz id dact dl η lam b
  set Lf := pg θ 0 (fIdx T 0) (fIdx T 0)
  have hint : ∀ ξ : Fin b → ℝ,
      muPsi T μ ks nz id dact dl η lam b (fun c : Fin b => pg θ 4 c c)
          (zG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz id dact dl η lam) b θ ξ)
        = ξ ⟨1, h1⟩ * (Lf * ξ ⟨fIdx T 0, hf⟩) := by
    intro ξ
    have hp : posOf T b = T + 1 := posOf_eq T (by unfold bsz; omega)
    have hs : stepOf T b = 0 := stepOf_eq T (by unfold bsz; omega)
    unfold muPsi
    rw [hp, hs, if_neg (by omega), if_pos ⟨by rw [hbdef]; unfold outIdx; omega, rfl⟩]
    have hx1 := muRow_first T μ ks nz id dact dl η lam (k := 1) (by norm_num) h1 ξ
    simp only [muRow] at hx1
    have hzf : eg (zG (tMat T) (tTr T) (fun _ => 1) (muPhi T μ ks nz id dact dl η lam) b θ ξ) (fIdx T 0)
        = Lf * ξ ⟨fIdx T 0, hf⟩ := by
      simp only [eg, dif_pos hf]
      exact zG_first_use (tMat T) (tTr T) (fun _ => 1) _ hfirst b hf θ ξ
    simp only [vM, h2M_eq, Finset.univ_eq_empty, Finset.sum_empty, mul_zero, sub_zero, id]
    rw [hx1, hzf]
  unfold muMomStar
  refine (integral_congr_ae (ae_of_all _ hint)).trans ?_
  have hne : (⟨fIdx T 0, hf⟩ : Fin b) ≠ ⟨1, h1⟩ := by
    simp only [ne_eq, Fin.mk.injEq]
    unfold fIdx
    omega
  exact integral_odd_zero {⟨1, h1⟩} (G := fun ξ : Fin b → ℝ => ξ ⟨1, h1⟩ * (Lf * ξ ⟨fIdx T 0, hf⟩)) (by fun_prop)
    fun ξ => by simp [flipA, hne]

/-- The limit moment ⟨δ_0, δ_0⟩* vanishes when ℓ' vanishes at f*_0 (δ_0 = ℓ'(f_0) v act'(h2)). -/
lemma momStar_q00_zero {act : ℝ → ℝ} (hT : 0 < T)
    (h : dl (muMomStar T μ ks nz act dact dl η lam (outIdx T 0)) = 0) :
    muMomStar T μ ks nz act dact dl η lam (qIdx T 0 0) = 0 := by
  have hb : outIdx T 0 < qIdx T 0 0 := by unfold outIdx qIdx; omega
  unfold muMomStar
  refine integral_eq_zero_of_ae (ae_of_all _ fun ξ => ?_)
  simp only [Pi.zero_apply]
  rw [muPsi_q le_rfl hT]
  simp only [d2M]
  rw [pg_mom hb, h]
  simp

/-- **τ*_0 = 0** when ℓ'(f*_0) = 0: the limit gradient vanishes. -/
lemma tau0_eq_zero {act : ℝ → ℝ} (hT : 0 < T)
    (h : dl (muMomStar T μ ks nz act dact dl η lam (outIdx T 0)) = 0) :
    tauM T μ (muMomStar T μ ks nz act dact dl η lam) 0 = 0 := by
  have hgd : gd T (muMomStar T μ ks nz act dact dl η lam) 0
      = Matrix.of fun _ _ : Fin 1 => muMomStar T μ ks nz act dact dl η lam (qIdx T 0 0) := by
    ext r s
    simp [gd, Fin.fin_one_eq_zero r, Fin.fin_one_eq_zero s]
  have hgx : gx T (muMomStar T μ ks nz act dact dl η lam) 0
      = Matrix.of fun _ _ : Fin 1 => muMomStar T μ ks nz act dact dl η lam (pIdx T 0 0) := by
    ext r s
    simp [gx, Fin.fin_one_eq_zero r, Fin.fin_one_eq_zero s]
  have hn : nest μ 0 = Matrix.diagonal fun _ : Fin 1 => 1 + μ := by
    unfold nest
    congr 1
    funext s
    simp [Fin.fin_one_eq_zero s]
  unfold tauM
  rw [hgd, hgx, hn, gramTr_one, momStar_q00_zero hT h]
  ring

end Degenerate

/-! ### The executed output at ε0 = 0 and at ε0 > 0 -/

lemma nsPoly_iter_pos : 0 < Updates.nsPoly^[ks] 1 :=
  lt_of_lt_of_le (lt_min (by positivity) (by norm_num))
    (Updates.nsPoly_iterate (t := 1) zero_le_one (by norm_num) ks).1

lemma VH_nonneg (n : ℕ) (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)) :
    0 ≤ (∑ i, θ.2.2 i ^ 2) / n * ((∑ i, θ.1 i 0 ^ 2) / n) :=
  mul_nonneg (div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg n))
    (div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg n))

/-- **The ε0 = 0 output follows f_0 − λ s σ √(VH) in probability when sign ℓ' is constant off 0**, σ = ±1. -/
lemma muOut1_limit (σ : ℝ) (hdl : ∀ x, x ≠ 0 → Real.sign (dl x) = σ) :
    CvP (fun n => netLawD 2 n) (muOut1 ks dl lam 0) (-(lam * Updates.nsPoly^[ks] 1 * σ)) := by
  have h0 := out0_cvp_zero
  have hX : CvP (fun n => netLawD 2 n) (fun n θ => netOut id θ.2.1 θ.1 θ.2.2 ![1, 0]
      - lam * Updates.nsPoly^[ks] 1 * σ * Real.sqrt ((∑ i, θ.2.2 i ^ 2) / n * ((∑ i, θ.1 i 0 ^ 2) / n)))
      (0 - lam * Updates.nsPoly^[ks] 1 * σ * Real.sqrt (1 * 1)) :=
    h0.sub ((CvP.const _).mul (((cvp_V 2).mul cvp_H).sqrt))
  have e : (0 : ℝ) - lam * Updates.nsPoly^[ks] 1 * σ * Real.sqrt (1 * 1) = -(lam * Updates.nsPoly^[ks] 1 * σ) := by
    simp
  rw [e] at hX
  refine CvP.congr_ae ?_ hX
  filter_upwards [eventually_gt_atTop 0] with n hn
  filter_upwards [measure_eq_zero_iff_ae_notMem.1 (netLawD_out0_null (act := id) measurable_id (fun x h => h) hn)]
    with θ hθ
  have hθ' : netOut id θ.2.1 θ.1 θ.2.2 ![1, 0] ≠ 0 := hθ
  have h1 := muon_eps0_one_step dl ks lam hn θ
  have h2 := hdl _ hθ'
  unfold muOut1
  rw [h1, h2]

/-- **A2 (ii) core.** No limit in probability at ε0 = 0 when ℓ' = id. -/
lemma muOut1_no_limit (hlam : lam ≠ 0) (c : ℝ) :
    ¬ CvP (fun n => netLawD 2 n) (muOut1 ks id lam 0) c := by
  intro h
  have hc : c = 0 := CvP.eq_zero_of_odd (measurable_muOut1 ks id lam 0 continuous_id) (fun n θ => (θ.1, θ.2.1, -θ.2.2))
    (fun n => netLawD_flipV 2 n) (fun n θ => muOut1_flipV ks lam 0 n θ) h
  have hd := h.sub out0_cvp_zero
  have h1 := hd.mul hd
  have h2 : CvP (fun n => netLawD 2 n) (fun n θ => (muOut1 ks id lam 0 n θ - netOut id θ.2.1 θ.1 θ.2.2 ![1, 0])
      * (muOut1 ks id lam 0 n θ - netOut id θ.2.1 θ.1 θ.2.2 ![1, 0]))
      ((lam * Updates.nsPoly^[ks] 1) ^ 2 * (1 * 1)) := by
    refine CvP.congr_ae ?_ ((CvP.const ((lam * Updates.nsPoly^[ks] 1) ^ 2)).mul ((cvp_V 2).mul cvp_H))
    filter_upwards [eventually_gt_atTop 0] with n hn
    filter_upwards [measure_eq_zero_iff_ae_notMem.1 (netLawD_out0_null (act := id) measurable_id (fun x h => h) hn)]
      with θ hθ
    have hθ' : netOut id θ.2.1 θ.1 θ.2.2 ![1, 0] ≠ 0 := hθ
    have h1 := muon_eps0_one_step id ks lam hn θ
    have hsg : Real.sign (netOut id θ.2.1 θ.1 θ.2.2 ![1, 0]) ^ 2 = 1 := by
      rcases lt_or_gt_of_ne hθ' with h | h
      · simp [Real.sign_of_neg h]
      · simp [Real.sign_of_pos h]
    have hsq := Real.mul_self_sqrt (VH_nonneg n θ)
    unfold muOut1
    rw [h1]
    have hsg' : Real.sign (id (netOut id θ.2.1 θ.1 θ.2.2 ![1, 0])) ^ 2 = 1 := hsg
    linear_combination (-(lam * Updates.nsPoly^[ks] 1) ^ 2 * Real.sign (id (netOut id θ.2.1 θ.1 θ.2.2 ![1, 0])) ^ 2) * hsq
      + (-(lam * Updates.nsPoly^[ks] 1) ^ 2 * ((∑ i, θ.2.2 i ^ 2) / n * ((∑ i, θ.1 i 0 ^ 2) / n))) * hsg'
  have h3 := h2.unique h1
  rw [hc] at h3
  have hs := nsPoly_iter_pos ks
  have h4 : (lam * Updates.nsPoly^[ks] 1) ^ 2 = 0 := by simpa using h3
  exact mul_ne_zero hlam hs.ne' (pow_eq_zero_iff two_ne_zero |>.1 h4)

/-- For every ε0 > 0 the output after one step tends to 0 (the limit exists, and is 0 by symmetry). -/
lemma muOut1_eps0_pos {ε0 : ℝ} (hε : 0 < ε0) :
    CvP (fun n => netLawD 2 n) (muOut1 ks id lam ε0) 0 := by
  have h := muon_out_limit_netLaw (T := 1) (μ := 0) (ks := ks) (act := id) (dact := fun _ => 1) (dl := id)
    (η := 0) (lam := lam) (ε0 := ε0) (B := 1) (ha := lip_id) (hd := ⟨0, le_rfl, by simp⟩) (hdB := fun x => by simp)
    (hl := lip_id) (hε := hε.le) (hτ := Or.inl hε) (t := 1) (ht := le_rfl)
  have hc := CvP.eq_zero_of_odd (measurable_muOut1 ks id lam ε0 continuous_id) (fun n θ => (θ.1, θ.2.1, -θ.2.2))
    (fun n => netLawD_flipV 2 n) (fun n θ => muOut1_flipV ks lam ε0 n θ) h
  rw [hc] at h
  exact h

/-- **A2.** Setting: T = 1, μ = 0, act = id, act' = 1, η = 0 (U and v frozen), ℓ' = id (squared loss, target 0),
    ε0 = 0 and any ks, λ ≠ 0. (1) The limit Frobenius moment τ*_0 is 0. (2) The executed output after one step has no
    limit in probability. (3) For every ε0 > 0 it tends to 0. -/
theorem muon_eps0_degenerate_no_limit (ks : ℕ) {lam : ℝ} (hlam : lam ≠ 0) :
    tauM 1 0 (muMomStar 1 0 ks (nzExec 0) id (fun _ => 1) id 0 lam) 0 = 0 ∧
    (∀ c : ℝ, ¬ CvP (fun n => matsLaw (tK 1 + 1) n) (muF ks id lam 0) c) ∧
    (∀ ε0 > 0, CvP (fun n => matsLaw (tK 1 + 1) n) (muF ks id lam ε0) 0) :=
  ⟨tau0_eq_zero one_pos (by rw [momStar_out0 one_pos]; rfl),
    fun c h => muOut1_no_limit ks lam hlam c ((cvP_muF_iff ks id lam 0 continuous_id c).1 h),
    fun ε0 hε => (cvP_muF_iff ks id lam ε0 continuous_id 0).2 (muOut1_eps0_pos ks lam hε)⟩

/-- **The τ alternative of `muon_mlp_t_steps_limit` cannot be dropped**: at the witness all its other hypotheses hold
    (act = id, act' = 1, ℓ' = id Lipschitz, act' bounded, ε0 = 0 ≥ 0) while τ*_0 = 0 and conclusion (3) fails at t = 1. -/
theorem muon_tau_alternative_needed (ks : ℕ) {lam : ℝ} (hlam : lam ≠ 0) :
    Lip (id : ℝ → ℝ) ∧ Lip (fun _ : ℝ => (1 : ℝ)) ∧ Lip (id : ℝ → ℝ) ∧ (∃ B : ℝ, ∀ _ : ℝ, |(1 : ℝ)| ≤ B) ∧
    (0 : ℝ) ≤ 0 ∧
    ¬ (0 < (0 : ℝ) ∨ ∀ w < 1, 0 < tauM 1 0 (muMomStar 1 0 ks (nzExec 0) id (fun _ => 1) id 0 lam) w) ∧
    ¬ (∀ t ≤ 1, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (tK 1 + 1) n {Ws | ε ≤
        |netOut id (muState 1 0 ks id (fun _ => 1) id 0 lam Ws 0 t).2.1 (muState 1 0 ks id (fun _ => 1) id 0 lam Ws 0 t).1
          (muState 1 0 ks id (fun _ => 1) id 0 lam Ws 0 t).2.2.1 ![1, 0]
          - muMomStar 1 0 ks (nzExec 0) id (fun _ => 1) id 0 lam (outIdx 1 t)|}) atTop (𝓝 0)) := by
  obtain ⟨h0, hno, -⟩ := muon_eps0_degenerate_no_limit ks hlam
  refine ⟨lip_id, ⟨0, le_rfl, by simp⟩, lip_id, ⟨1, fun _ => by simp⟩, le_rfl, ?_, fun h => hno _ (h 1 le_rfl)⟩
  rintro (h | h)
  · exact lt_irrefl _ h
  · exact lt_irrefl _ (h0 ▸ h 0 one_pos)

/-! ### A3: one limit program, three executed behaviours -/

section DlCongr

variable {T : ℕ} {μ : ℝ} {ks : ℕ} {nz : ℝ → ℝ} {act dact dl dl' : ℝ → ℝ} {η lam : ℝ} {u m : ℕ → ℝ}

lemma d2M_zero {s : ℕ} (hz : dl (m (outIdx T s)) = 0) : d2M T μ ks nz act dact dl η lam u m s = 0 := by
  unfold d2M
  rw [hz, zero_mul, zero_mul]

lemma h2M_dl_zero {t : ℕ} (hz : ∀ s < T, dl (m (outIdx T s)) = 0) (ht : t ≤ T) :
    h2M T μ ks nz act dact dl η lam u m t = u (fIdx T t) := by
  rw [h2M_eq, Finset.sum_eq_zero, mul_zero, sub_zero]
  intro w _
  refine Finset.sum_eq_zero fun s _ => ?_
  have := s.isLt
  have := w.isLt
  rw [d2M_zero (hz s (by omega)), mul_zero]

lemma vM_dl_zero {t : ℕ} (hz : ∀ s < T, dl (m (outIdx T s)) = 0) (ht : t ≤ T) :
    vM T μ ks nz act dact dl η lam u m t = u 1 := by
  unfold vM
  rw [Finset.sum_eq_zero, mul_zero, sub_zero]
  intro s _
  have := s.isLt
  rw [hz s (by omega), zero_mul]

/-- ℓ' and ℓ'' that vanish at the stored limit moments f*_s (s < T) give the same inputs and moment maps. -/
lemma dl_agree {a : ℕ} (ha : a < tK T) (m u : Fin a → ℝ) (hz : ∀ s < T, dl (eg m (outIdx T s)) = 0)
    (hz' : ∀ s < T, dl' (eg m (outIdx T s)) = 0) :
    muPhi T μ ks nz act dact dl η lam a m u = muPhi T μ ks nz act dact dl' η lam a m u ∧
    muPsi T μ ks nz act dact dl η lam a m u = muPsi T μ ks nz act dact dl' η lam a m u := by
  have hst := stepOf_le_of_lt_tK ha
  constructor
  · unfold muPhi
    split_ifs with h1 h2
    · rfl
    · rw [d2M_zero (hz _ h2.2.2), d2M_zero (hz' _ h2.2.2)]
    · rfl
  · unfold muPsi
    split_ifs with h1 h2 h3
    · rfl
    · rw [vM_dl_zero hz hst, vM_dl_zero hz' hst, h2M_dl_zero hz hst, h2M_dl_zero hz' hst]
    · have : posOf T a - (T + 2) < T := by omega
      rw [d2M_zero (hz _ this), d2M_zero (hz' _ this), zero_mul, zero_mul]
    · rfl

end DlCongr

section A3

variable (nz dl₂ : ℝ → ℝ)

/-- The stored limit moment f*_0 of the program (ℓ' = id) is 0 (or not yet stored), so ℓ' vanishes there when ℓ'(0) = 0. -/
lemma stored_out0 {dl : ℝ → ℝ} (h0 : dl 0 = 0) (a : ℕ) :
    ∀ s < 1, dl (eg (fun b : Fin a => pg (thetaStarG (tMat 1) (tTr 1) (fun _ => 1)
      (muPhi 1 0 ks nz id (fun _ => 1) id 0 lam) (muPsi 1 0 ks nz id (fun _ => 1) id 0 lam) (tK 1) a) 4 b b)
      (outIdx 1 s)) = 0 := by
  intro s hs
  obtain rfl : s = 0 := by omega
  by_cases h : outIdx 1 0 < a
  · rw [pg_mom (T := 1) (μ := 0) (ks := ks) (nz := nz) (act := id) (dact := fun _ => 1) (dl := id) (η := 0)
      (lam := lam) h, momStar_out0 one_pos]
    exact h0
  · simpa [eg, h] using h0

/-- **The limit program does not depend on ℓ' once ℓ'(0) = 0** (all reads of ℓ' are at f*_0 = 0), for every
    normalisation nz: the limit parameters at every stage. -/
lemma thetaStar_dl_congr (h0 : dl₂ 0 = 0) {k : ℕ} (hk : k ≤ tK 1) :
    thetaStarG (tMat 1) (tTr 1) (fun _ => 1) (muPhi 1 0 ks nz id (fun _ => 1) dl₂ 0 lam)
        (muPsi 1 0 ks nz id (fun _ => 1) dl₂ 0 lam) (tK 1) k
      = thetaStarG (tMat 1) (tTr 1) (fun _ => 1) (muPhi 1 0 ks nz id (fun _ => 1) id 0 lam)
        (muPsi 1 0 ks nz id (fun _ => 1) id 0 lam) (tK 1) k :=
  thetaStarG_congr_at (tMat 1) (tTr 1) (fun _ => 1) (tK 1) k fun a ha u =>
    dl_agree (dl := id) (dl' := dl₂) (lt_of_lt_of_le ha hk) _ u (stored_out0 ks lam nz rfl a)
      (stored_out0 ks lam nz h0 a)

lemma zG_dl_congr (h0 : dl₂ 0 = 0) {k : ℕ} (hk : k ≤ tK 1) :
    zG (tMat 1) (tTr 1) (fun _ => 1) (muPhi 1 0 ks nz id (fun _ => 1) dl₂ 0 lam) k
        (thetaStarG (tMat 1) (tTr 1) (fun _ => 1) (muPhi 1 0 ks nz id (fun _ => 1) dl₂ 0 lam)
          (muPsi 1 0 ks nz id (fun _ => 1) dl₂ 0 lam) (tK 1) k)
      = zG (tMat 1) (tTr 1) (fun _ => 1) (muPhi 1 0 ks nz id (fun _ => 1) id 0 lam) k
        (thetaStarG (tMat 1) (tTr 1) (fun _ => 1) (muPhi 1 0 ks nz id (fun _ => 1) id 0 lam)
          (muPsi 1 0 ks nz id (fun _ => 1) id 0 lam) (tK 1) k) := by
  rw [thetaStar_dl_congr ks lam nz dl₂ h0 hk]
  refine zG_congr_phi (tMat 1) (tTr 1) (fun _ => 1) _ fun a ha u => ?_
  have hm : (fun b : Fin a => pg (thetaStarG (tMat 1) (tTr 1) (fun _ => 1)
      (muPhi 1 0 ks nz id (fun _ => 1) id 0 lam) (muPsi 1 0 ks nz id (fun _ => 1) id 0 lam) (tK 1) k) 4 b b)
      = fun b : Fin a => pg (thetaStarG (tMat 1) (tTr 1) (fun _ => 1)
        (muPhi 1 0 ks nz id (fun _ => 1) id 0 lam) (muPsi 1 0 ks nz id (fun _ => 1) id 0 lam) (tK 1) a) 4 b b :=
    funext fun b => pg_thetaStarGM_stage (tMat 1) (tTr 1) (fun _ => 1) _ _ ha.le 4 b.isLt b.isLt
  rw [hm]
  exact (dl_agree (dl := dl₂) (dl' := id) (lt_of_lt_of_le ha hk) _ u (stored_out0 ks lam nz h0 a)
    (stored_out0 ks lam nz rfl a)).1

lemma momStar_dl_congr (h0 : dl₂ 0 = 0) {b : ℕ} (hb : b < tK 1) :
    muMomStar 1 0 ks nz id (fun _ => 1) dl₂ 0 lam b = muMomStar 1 0 ks nz id (fun _ => 1) id 0 lam b := by
  unfold muMomStar
  rw [zG_dl_congr ks lam nz dl₂ h0 hb.le, thetaStar_dl_congr ks lam nz dl₂ h0 hb.le]
  refine integral_congr_ae (ae_of_all _ fun ξ => ?_)
  exact (dl_agree (dl := dl₂) (dl' := id) hb _ _ (stored_out0 ks lam nz h0 b) (stored_out0 ks lam nz rfl b)).2

end A3

/-- **A3.** One limit program, three executed behaviours. Setting of A2 (T = 1, μ = 0, act = id, act' = 1, η = 0,
    ε0 = 0, λ ≠ 0, any ks). (1) For every normalisation map nz and every ℓ'' with ℓ''(0) = 0 (e.g. |·|, −|·|) the limit
    row map of the program with ℓ'' is that of the squared loss ℓ' = id, at every stage, and so are all limit
    moments. (2) The executed output has no limit for ℓ' = id; (3) it tends to −λ s_ks for ℓ'' = |·| and (4) to
    +λ s_ks for ℓ'' = −|·|, s_ks = `nsPoly^[ks] 1`. So the executed limit is not a function of the limit program. -/
theorem muon_eps0_degenerate_undetermined (ks : ℕ) {lam : ℝ} (hlam : lam ≠ 0) :
    (∀ (nz dl₂ : ℝ → ℝ), dl₂ 0 = 0 →
      (∀ a ≤ tK 1, thetaStarG (tMat 1) (tTr 1) (fun _ => 1) (muPhi 1 0 ks nz id (fun _ => 1) dl₂ 0 lam)
          (muPsi 1 0 ks nz id (fun _ => 1) dl₂ 0 lam) (tK 1) a
        = thetaStarG (tMat 1) (tTr 1) (fun _ => 1) (muPhi 1 0 ks nz id (fun _ => 1) id 0 lam)
          (muPsi 1 0 ks nz id (fun _ => 1) id 0 lam) (tK 1) a) ∧
      ∀ b < tK 1, muMomStar 1 0 ks nz id (fun _ => 1) dl₂ 0 lam b
        = muMomStar 1 0 ks nz id (fun _ => 1) id 0 lam b) ∧
    (∀ c : ℝ, ¬ CvP (fun n => matsLaw (tK 1 + 1) n) (muF ks id lam 0) c) ∧
    CvP (fun n => matsLaw (tK 1 + 1) n) (muF ks (fun x => |x|) lam 0) (-(lam * Updates.nsPoly^[ks] 1)) ∧
    CvP (fun n => matsLaw (tK 1 + 1) n) (muF ks (fun x => -|x|) lam 0) (lam * Updates.nsPoly^[ks] 1) := by
  refine ⟨fun nz dl₂ h0 => ⟨fun a ha => thetaStar_dl_congr ks lam nz dl₂ h0 ha,
      fun b hb => momStar_dl_congr ks lam nz dl₂ h0 hb⟩,
    (muon_eps0_degenerate_no_limit ks hlam).2.1, ?_, ?_⟩
  · refine ((cvP_muF_iff ks (fun x => |x|) lam 0 continuous_abs _).2 (muOut1_limit ks _ lam 1 fun x hx => ?_)).congr_lim
      (by ring)
    exact Real.sign_of_pos (abs_pos.2 hx)
  · refine ((cvP_muF_iff ks (fun x => -|x|) lam 0 (continuous_abs.neg) _).2
      (muOut1_limit ks _ lam (-1) fun x hx => ?_)).congr_lim (by ring)
    exact Real.sign_of_neg (neg_neg_of_pos (abs_pos.2 hx))

end TensorEngine.Programs.GenX.Muon
