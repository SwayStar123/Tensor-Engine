/- Additive HDEPTH (κ = 0) for the gain-free pre-norm relu MLP at alpha = 1/2, reduced to the init maps' dyadic
   Hölder bound (`InitHolder`) with a constant K of bounded twelfth moment, a hypothesis on the init maps only
   (proved for jointly iid Gaussian blocks: `pnInitHolder_of_blockLaw`). The trained stream y_l = x_l + s_l is a
   path of the init maps F_l(y) = y + k b_l(y) forced by e_l = k (db_S + db_L + db_PG + k_B W0_B dh_PG) (`es_eq`), and the
   base-point stream x_l an unforced path. On the gains every forcing is O(1/L) without the stream's change, because the
   RMS norm's outputs have mean square at most 1 (`ms_es_le`). The channel identity (`kres_sum_db_two`) writes
   the scaled prop prefix sum k Σ_(l<j) db_l,P through both paths, so the dyadic sewing estimate (`Sewing.sewing`) bounds
   it pointwise on the event by C (1 + K)^6 (`prefix_pt`), and HDEPTH's slack is C E[(1 + K)^12] (`hdepth_of_flow`). -/
import TensorEngine.Proofs.TrainedDeep.Sewing
import TensorEngine.Proofs.TrainedDeep.ThmHalf

set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp

/-- The root mean square √(ms v) as a seminorm. -/
noncomputable def rmsSN (n : ℕ) : AddGroupSeminorm (Fin n → ℝ) where
  toFun v := Real.sqrt (ms n v)
  map_zero' := by
    change Real.sqrt (ms n (fun _ => 0)) = 0
    rw [ms_zero', Real.sqrt_zero]
  add_le' := by
    intro v w
    change Real.sqrt (ms n (v + w)) ≤ Real.sqrt (ms n v) + Real.sqrt (ms n w)
    have hcross_sq : crossN v w ^ 2 ≤ ms n v * ms n w := by
      simp only [crossN, ms, Ops.meanSquare_eq]
      rw [div_pow, div_mul_div_comm, ← sq]
      exact div_le_div_of_nonneg_right
        (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ v w) (sq_nonneg (n : ℝ))
    have hcross : crossN v w ≤ Real.sqrt (ms n v) * Real.sqrt (ms n w) := by
      rw [← Real.sqrt_mul (ms_nonneg n v) (ms n w)]
      exact Real.le_sqrt_of_sq_le hcross_sq
    have hsum : ms n (v + w) = ms n v + ms n w + 2 * crossN v w := by
      have h := ms_add_smul n 1 v w
      simp only [one_pow, one_mul, mul_one] at h
      exact h
    have hsq : ms n (v + w) ≤ (Real.sqrt (ms n v) + Real.sqrt (ms n w)) ^ 2 := by
      rw [hsum]
      nlinarith only [hcross, Real.sq_sqrt (ms_nonneg n v), Real.sq_sqrt (ms_nonneg n w)]
    calc
      Real.sqrt (ms n (v + w)) ≤
          Real.sqrt ((Real.sqrt (ms n v) + Real.sqrt (ms n w)) ^ 2) :=
        Real.sqrt_le_sqrt hsq
      _ = _ := Real.sqrt_sq (add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
  neg' := by
    intro v
    change Real.sqrt (ms n (fun i => -v i)) = Real.sqrt (ms n v)
    simp only [ms, Ops.meanSquare_eq, neg_sq]

namespace PNNet

variable {Ω : ℝ → Type} {d0 n m d3 : ℝ → ℕ} (M : PNNet Ω d0 n m d3)

/-- Block l's init map F_l(y) = y + k b_l(y) (every matrix at its init value). -/
noncomputable def Fi (N : ℝ) (ω : Ω N) (l : ℕ) (y : Fin (n N) → ℝ) : Fin (n N) → ℝ :=
  fun i => y i + M.kres N * M.bb l N ω y i

/-- The init maps padded by the identity after the L blocks. -/
noncomputable def Fpad (L : ℕ) (N : ℝ) (ω : Ω N) (l : ℕ) : (Fin (n N) → ℝ) → Fin (n N) → ℝ :=
  if l < L then M.Fi N ω l else fun y => y

/-- The trained stream y_l = x_l + s_l. -/
noncomputable def ys (N : ℝ) (ω : Ω N) (l : ℕ) : Fin (n N) → ℝ := fun i => M.xs N ω l i + M.ss N ω l i

/-- Block l's forcing e_l = y_(l+1) - F_l(y_l). -/
noncomputable def es (N : ℝ) (ω : Ω N) (l : ℕ) : Fin (n N) → ℝ :=
  fun i => M.ys N ω (l + 1) i - M.Fi N ω l (M.ys N ω l) i

/-- Block l's grown hidden change read by the second init matrix, k_B W0_B,l dh_l,PG. -/
noncomputable def bhG (N : ℝ) (ω : Ω N) (l : ℕ) : Fin (n N) → ℝ := linAt (M.Wb l) N ω (M.dh N ω l 3)

/-- The channel identity: b_l(y_l) - b_l(x_l) = db_l,P - k_B W0_B,l dh_l,PG. -/
theorem bb_ys_sub (N : ℝ) (ω : Ω N) (l : ℕ) :
    (fun i => M.bb l N ω (M.ys N ω l) i - M.b N ω l i) = fun i => M.db N ω l 2 i - M.bhG N ω l i := by
  let x := M.xs N ω l
  let y := M.ys N ω l
  have lin_sub {p q : ℝ → ℕ} (L : LinLayer Ω p q) (v w : Fin (q N) → ℝ)
      (i : Fin (p N)) :
      linAt L N ω (fun j => v j - w j) i = linAt L N ω v i - linAt L N ω w i := by
    simp only [linAt, Ops.linear_apply, mul_sub, Finset.sum_sub_distrib, sub_mul]
  have hdu2 : M.du N ω l 2 = fun _ => 0 := by
    have h23 : (2 : Fin 4) ≠ 3 := by decide
    funext j
    simp only [du, bdu, normChg, inGrown, if_neg h23, add_zero, sub_self]
  have hdu3 : M.du N ω l 3 = fun j => M.bu N y j - M.bu N x j := by
    funext j
    simp only [du, bdu, normChg, inGrown, bu, x, y]
    rfl
  have hda (i : Fin (m N)) :
      M.da N ω l 2 i = M.ba l N ω y i - M.ba l N ω x i := by
    simp only [da, bda, chgAt, linChg, add_zero]
    change linAt (M.Wa l) N ω (M.du N ω l 2) i +
      linAt (M.Wa l) N ω (M.du N ω l 3) i = _
    rw [hdu2, hdu3, lin_sub (M.Wa l) (M.bu N y) (M.bu N x) i]
    simp only [ba, linAt, linear_zero_vec, zero_add]
  have hdh : M.dh N ω l 2 = fun j => M.bh l N ω y j - M.bh l N ω x j := by
    funext j
    change Ops.relu (M.ba l N ω x j + M.da N ω l 2 j) - Ops.relu (M.ba l N ω x j) =
      Ops.relu (M.ba l N ω y j) - Ops.relu (M.ba l N ω x j)
    rw [hda j, ← add_sub_assoc, add_sub_cancel_left]
  funext i
  calc
    _ = linAt (M.Wb l) N ω (M.dh N ω l 2) i := by
      change linAt (M.Wb l) N ω (M.bh l N ω y) i -
        linAt (M.Wb l) N ω (M.bh l N ω x) i = _
      rw [hdh, lin_sub (M.Wb l) (M.bh l N ω y) (M.bh l N ω x) i]
    _ = _ := by
      simp only [db, bdb, chgAt, linChg, dh, bhG, linAt, add_zero, add_sub_cancel_right]

/-- **The channel identity**: k Σ_(l<j) db_l,P = (y_j - y_0) - (x_j - x_0) - Σ_(l<j) e_l
    + k Σ_(l<j) k_B W0_B,l dh_l,PG. -/
theorem kres_sum_db_two (N : ℝ) (ω : Ω N) (j : ℕ) :
    (fun i => M.kres N * ∑ l ∈ range j, M.db N ω l 2 i) = fun i =>
      (M.ys N ω j i - M.ys N ω 0 i) - (M.xs N ω j i - M.xs N ω 0 i) - ∑ l ∈ range j, M.es N ω l i
        + M.kres N * ∑ l ∈ range j, M.bhG N ω l i := by
  funext i
  induction j with
  | zero =>
      simp only [Finset.sum_range_zero, mul_zero, sub_self, sub_zero, add_zero]
  | succ j ih =>
      have hx : M.xs N ω (j + 1) i = M.xs N ω j i + M.kres N * M.b N ω j i :=
        congrFun (M.xs_succ N ω j) i
      have hy : M.ys N ω (j + 1) i =
          M.ys N ω j i + M.kres N * M.bb j N ω (M.ys N ω j) i + M.es N ω j i := by
        simp only [es, Fi]
        ring
      have hbb : M.bb j N ω (M.ys N ω j) i =
          M.db N ω j 2 i - M.bhG N ω j i + M.b N ω j i :=
        sub_eq_iff_eq_add.mp (congrFun (M.bb_ys_sub N ω j) i)
      simp only [Finset.sum_range_succ, mul_add]
      rw [ih, hy, hx, hbb]
      ring

/-- The forcing through the channels: e_l = k (db_l,S + db_l,L + db_l,PG + k_B W0_B,l dh_l,PG). -/
theorem es_eq (N : ℝ) (ω : Ω N) (l : ℕ) :
    M.es N ω l = fun i => M.kres N * (M.db N ω l 0 i + M.db N ω l 1 i + M.db N ω l 3 i + M.bhG N ω l i) := by
  funext i
  have hbb : M.bb l N ω (M.ys N ω l) i =
      M.db N ω l 2 i - M.bhG N ω l i + M.b N ω l i :=
    sub_eq_iff_eq_add.mp (congrFun (M.bb_ys_sub N ω l) i)
  change (M.xs N ω (l + 1) i + M.ss N ω (l + 1) i) -
    (M.ys N ω l i + M.kres N * M.bb l N ω (M.ys N ω l) i) = _
  rw [M.xs_succ N ω l, M.ss_succ N ω l, hbb]
  simp only [ys, propSum]
  ring

/-- The forcing's gain constant. -/
noncomputable def esU (gA sA tA gB sB tB : ℝ) : ℝ :=
  4 * (blkU0 gA sA tA gB sB tB + blkU1 gA sA tA gB sB tB + 36 * tB * (gA + tA) + 12 * gB * tA)

/-- **The forcings on the gains, without the stream's change** (the RMS norm's outputs have mean square ≤ 1). -/
theorem ms_es_le (heps : 0 < M.eps) {N : ℝ} {ω : Ω N} {l : ℕ} {gA sA tA gB sB tB : ℝ}
    (hg : M.BlockGains N ω l gA sA tA gB sB tB) :
    ms (n N) (M.bhG N ω l) ≤ 12 * gB * tA ∧ ms (n N) (M.es N ω l) ≤ M.kres N ^ 2 * esU gA sA tA gB sB tB := by
  have hdu2 : ms (n N) (M.du N ω l 2) = 0 := by
    have hzero : M.du N ω l 2 = fun _ => 0 :=
      normChg_ne M.eps (M.xs N ω l) (M.ss N ω l) (c := 2) (by decide)
    rw [hzero, ms_zero']
  have hdu3 : ms (n N) (M.du N ω l 3) ≤ 4 := by
    let uTrain := Ops.rmsnorm M.eps (M.ys N ω l)
    let uInit := Ops.rmsnorm M.eps (M.xs N ω l)
    have hdiff : M.du N ω l 3 = fun i => uTrain i + (-1 : ℝ) * uInit i := by
      funext i
      simp only [du, bdu, normChg, inGrown, uTrain, uInit, sub_eq_add_neg, neg_one_mul]
      rfl
    have hTrain : ms (n N) uTrain ≤ 1 := ms_rmsnorm_le (n N) M.eps heps.le (M.ys N ω l)
    have hInit : ms (n N) uInit ≤ 1 := ms_rmsnorm_le (n N) M.eps heps.le (M.xs N ω l)
    have hadd := ms_add2 (n N) uTrain (fun i => (-1 : ℝ) * uInit i)
    rw [ms_smul (n N) (-1) uInit] at hadd
    rw [hdiff]
    exact hadd.trans (by linarith only [hTrain, hInit])
  obtain ⟨-, -, hda2, hda3⟩ :=
    ms_linChg_le _ _ _ _ (M.u N ω l) (M.du N ω l) gA sA tA hg.1.g0 hg.1.gs hg.1.gt
  have hdh2 : ms (m N) (M.dh N ω l 2) ≤ 12 * gA := by
    refine (ms_reluChg_le (M.a N ω l) (M.da N ω l) 2).trans (hda2.trans ?_)
    rw [hdu2]
    nlinarith only [mul_le_mul_of_nonneg_left hdu3 hg.1.n0]
  have hdh3 : ms (m N) (M.dh N ω l 3) ≤ 12 * tA := by
    refine (ms_reluChg_le (M.a N ω l) (M.da N ω l) 3).trans (hda3.trans ?_)
    rw [hdu2]
    nlinarith only [mul_le_mul_of_nonneg_left hdu3 hg.1.nt]
  have hbhG : ms (n N) (M.bhG N ω l) ≤ 12 * gB * tA := by
    calc
      _ ≤ gB * ms (m N) (M.dh N ω l 3) := hg.2.g0 (M.dh N ω l 3)
      _ ≤ gB * (12 * tA) := mul_le_mul_of_nonneg_left hdh3 hg.2.n0
      _ = _ := by ring
  have hdb3 : ms (n N) (M.db N ω l 3) ≤ 36 * tB * (gA + tA) := by
    have hB :=
      ms_linChg_le _ _ _ _ (M.h N ω l) (M.dh N ω l) gB sB tB hg.2.g0 hg.2.gs hg.2.gt
    refine hB.2.2.2.trans ?_
    nlinarith only [mul_le_mul_of_nonneg_left hdh2 hg.2.nt,
      mul_le_mul_of_nonneg_left hdh3 hg.2.nt]
  obtain ⟨hdb0, hdb1, -⟩ := M.db_bounds heps hg
  refine ⟨hbhG, ?_⟩
  rw [M.es_eq N ω l, ms_smul]
  refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg (M.kres N))
  unfold esU
  have hadd := ms_add4 (n N) (M.db N ω l 0) (M.db N ω l 1) (M.db N ω l 3) (M.bhG N ω l)
  exact hadd.trans (by nlinarith only [hdb0, hdb1, hdb3, hbhG])

/-- The dyadic Hölder bound (`Sewing.DyadicHolder`) of the network's init maps at one draw: the padded maps on the
    grid of 2^⌈log₂ L⌉ steps, constant K. -/
def InitHolder (Lb : ℝ → ℕ) (N : ℝ) (ω : Ω N) (K : ℝ) : Prop :=
  Sewing.DyadicHolder (rmsSN (n N)) (M.Fpad (Lb N) N ω) (Nat.clog 2 (Lb N)) K

/-- **The scaled prop prefix sums, pointwise**: on the gains (all their products below at most c ≥ 1), a bounded
    input and `InitHolder` with constant K, ms(k Σ_(l<j) db_l,P) ≤ 9 sewC² (1 + 6c)^12 (1 + K)^12 for every j ≤ L. -/
theorem prefix_pt [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (heps : 0 < M.eps) {N : ℝ} {ω : Ω N} {L : ℕ} (hL : 0 < L) {gE sE tE gA sA tA gB sB tB Cx c : ℝ}
    (hge : Gains (M.We.kf N) (M.We.W0' N ω) (M.We.G N ω) (M.We.ΔW N ω) gE sE tE)
    (hg : ∀ l < L, M.BlockGains N ω l gA sA tA gB sB tB) (hx : ms (d0 N) (M.X0 N ω) ≤ Cx) (hCx : 0 ≤ Cx)
    (hc : 1 ≤ c) (hcE : gE * Cx ≤ c) (hcS : 9 * (sE * Cx) ≤ c) (hck : M.kres N ^ 2 * L ≤ c)
    (hcU : L * esU gA sA tA gB sB tB ≤ c) (hcG : L * (12 * gB * tA) ≤ c) {K : ℝ} (hK : 0 ≤ K)
    (hF : Sewing.DyadicHolder (rmsSN (n N)) (M.Fpad L N ω) (Nat.clog 2 L) K) :
    ∀ j ≤ L, ms (n N) (fun i => M.kres N * ∑ l ∈ range j, M.db N ω l 2 i)
      ≤ 9 * Sewing.sewC ^ 2 * (1 + 6 * c) ^ 12 * (1 + K) ^ 12 := by
  intro j hj
  let p := rmsSN (n N)
  let k := M.kres N
  let r := Nat.clog 2 L
  let T : ℝ := (2 : ℝ) ^ r
  have hc0 : 0 ≤ c := zero_le_one.trans hc
  have hL0 : (0 : ℝ) ≤ L := Nat.cast_nonneg L
  have hLT : L ≤ (2 : ℕ) ^ r := Nat.le_pow_clog (by norm_num) L
  have hTL : (2 : ℕ) ^ r ≤ 2 * L := by
    by_cases h : 1 < L
    · have hr : 0 < r := Nat.clog_pos (by norm_num) h
      have hprev : (2 : ℕ) ^ r.pred < L :=
        Nat.pow_pred_clog_lt_self (by norm_num) h
      calc
        (2 : ℕ) ^ r = 2 ^ (r.pred + 1) :=
          congrArg (fun s : ℕ => (2 : ℕ) ^ s) (Nat.succ_pred_eq_of_pos hr).symm
        _ = 2 ^ r.pred * 2 := pow_succ _ _
        _ ≤ 2 * L := by omega
    · have h1 : L = 1 := by omega
      norm_num [r, h1]
  have hT : T ≤ 2 * (L : ℝ) := by
    change (2 : ℝ) ^ r ≤ 2 * (L : ℝ)
    exact_mod_cast hTL
  have hTpos : 0 < T := by
    dsimp only [T]
    positivity

  have hBudget {u : ℝ} (hu : (L : ℝ) * u ≤ c) :
      (L : ℝ) ^ 2 * (k ^ 2 * u) ≤ c ^ 2 := by
    calc
      _ = (k ^ 2 * (L : ℝ)) * ((L : ℝ) * u) := by ring
      _ ≤ (k ^ 2 * (L : ℝ)) * c :=
        mul_le_mul_of_nonneg_left hu (mul_nonneg (sq_nonneg k) hL0)
      _ ≤ c * c := mul_le_mul_of_nonneg_right hck hc0
      _ = c ^ 2 := (pow_two c).symm
  let a := Real.sqrt (k ^ 2 * esU gA sA tA gB sB tB)
  let H := T * a
  have ha : 0 ≤ a := Real.sqrt_nonneg _
  have hLa : (L : ℝ) * a ≤ c := by
    calc
      (L : ℝ) * a = Real.sqrt ((L : ℝ) ^ 2 * (k ^ 2 * esU gA sA tA gB sB tB)) := by
        rw [Real.sqrt_mul (sq_nonneg (L : ℝ)), Real.sqrt_sq hL0]
      _ ≤ c := (Real.sqrt_le_left hc0).2 (hBudget hcU)
  have hH0 : 0 ≤ H := mul_nonneg hTpos.le ha
  have hH : H ≤ 2 * c := by
    calc
      H ≤ (2 * (L : ℝ)) * a := mul_le_mul_of_nonneg_right hT ha
      _ = 2 * ((L : ℝ) * a) := mul_assoc _ _ _
      _ ≤ 2 * c := mul_le_mul_of_nonneg_left hLa (by norm_num)

  let x := M.xs N ω
  let y := M.ys N ω
  let e := M.es N ω
  let xp : ℕ → Fin (n N) → ℝ := fun l => x (min l L)
  let yp : ℕ → Fin (n N) → ℝ := fun l => y (min l L)
  let ep : ℕ → Fin (n N) → ℝ := fun l => if l < L then e l else 0
  have hpad (z f : ℕ → Fin (n N) → ℝ)
      (hz : ∀ l < L, z (l + 1) = M.Fi N ω l (z l) + f l) (l : ℕ) :
      z (min (l + 1) L) = M.Fpad L N ω l (z (min l L)) + (if l < L then f l else 0) := by
    by_cases hl : l < L
    · have hl' : l + 1 ≤ L := Nat.succ_le_of_lt hl
      simpa only [Fpad, if_pos hl, min_eq_left hl.le, min_eq_left hl'] using hz l hl
    · have hl' : L ≤ l := by omega
      have hl'' : L ≤ l + 1 := by omega
      simp only [Fpad, if_neg hl, min_eq_right hl', min_eq_right hl'', add_zero]
  have hxstep (l : ℕ) (_ : l < L) : x (l + 1) = M.Fi N ω l (x l) + 0 := by
    calc
      x (l + 1) = M.Fi N ω l (x l) := M.xs_succ N ω l
      _ = _ := (add_zero _).symm
  have hystep (l : ℕ) (_ : l < L) : y (l + 1) = M.Fi N ω l (y l) + e l := by
    funext i
    change y (l + 1) i = M.Fi N ω l (y l) i + (y (l + 1) i - M.Fi N ω l (y l) i)
    ring
  have hep (l : ℕ) (_ : l < (2 : ℕ) ^ r) : p (ep l) ≤ H / (2 : ℝ) ^ r := by
    change p (ep l) ≤ T * a / T
    rw [mul_div_cancel_left₀ a hTpos.ne']
    by_cases hl : l < L
    · have he : p (e l) ≤ a := Real.sqrt_le_sqrt (M.ms_es_le heps (hg l hl)).2
      simpa only [ep, if_pos hl] using he
    · simpa only [ep, if_neg hl, map_zero] using ha
  have hX := Sewing.sewing p (M.Fpad L N ω) r (H := 0) hK le_rfl hF xp (fun _ => 0)
    (fun l _ => by simpa only [ite_self] using hpad x (fun _ => 0) hxstep l)
    (fun _ _ => by simpa only [map_zero, zero_div] using (le_rfl : (0 : ℝ) ≤ 0))
  have hY := Sewing.sewing p (M.Fpad L N ω) r (H := H) hK hH0 hF yp ep
    (fun l _ => hpad y e hystep l) hep

  have hroot : Real.sqrt c ≤ c := Real.sqrt_le_self_iff.2 (Or.inr hc)
  have hmx0 : ms (n N) (x 0) ≤ c :=
    ((hge.g0 (M.X0 N ω)).trans (mul_le_mul_of_nonneg_left hx hge.n0)).trans hcE
  have hx0 : p (x 0) ≤ c := (Real.sqrt_le_sqrt hmx0).trans hroot
  have hs0 : p (M.ss N ω 0) ≤ c :=
    (Real.sqrt_le_sqrt ((M.ss0_bound hge hx).trans hcS)).trans hroot
  have hy0 : p (y 0) ≤ 2 * c := by
    change p (x 0 + M.ss N ω 0) ≤ 2 * c
    calc
      _ ≤ p (x 0) + p (M.ss N ω 0) := map_add_le_add p _ _
      _ ≤ c + c := add_le_add hx0 hs0
      _ = 2 * c := by ring

  let A := (1 + 6 * c) * (1 + K)
  let B := Sewing.sewC * A ^ 6
  have hC : 1 ≤ Sewing.sewC := by norm_num [Sewing.sewC]
  have hC0 : 0 ≤ Sewing.sewC := zero_le_one.trans hC
  have hSewBound {F u : ℝ} (hF0 : 0 ≤ F) (hu : 0 ≤ u) (hFu : F + u ≤ 4 * c) :
      Sewing.sewC * (1 + K + F + u) ^ 6 ≤ B := by
    have hbase : 1 + K + F + u ≤ A := by
      dsimp only [A]
      nlinarith only [hFu, hc0, mul_nonneg hc0 hK]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hbase 6) hC0
  have hxj : p (x j) ≤ B := by
    have hb : p (x j) ≤ Sewing.sewC * (1 + K + 0 + p (x 0)) ^ 6 := by
      simpa only [xp, min_eq_left hj, min_eq_left (Nat.zero_le L)] using hX j (hj.trans hLT)
    exact hb.trans (hSewBound le_rfl (apply_nonneg p _) (by linarith only [hx0, hc0]))
  have hyj : p (y j) ≤ B := by
    have hb : p (y j) ≤ Sewing.sewC * (1 + K + H + p (y 0)) ^ 6 := by
      simpa only [yp, min_eq_left hj, min_eq_left (Nat.zero_le L)] using hY j (hj.trans hLT)
    exact hb.trans (hSewBound hH0 (apply_nonneg p _) (by linarith only [hH, hy0]))
  have hA1 : 1 ≤ A := by
    dsimp only [A]
    nlinarith only [hc0, hK, mul_nonneg hc0 hK]
  have hBcost : 5 * c ≤ B := by
    calc
      5 * c ≤ A := by
        dsimp only [A]
        nlinarith only [hc0, hK, mul_nonneg hc0 hK]
      _ ≤ A ^ 6 := le_self_pow₀ hA1 (by norm_num)
      _ ≤ B := by
        simpa only [B, one_mul] using
          mul_le_mul_of_nonneg_right hC (pow_nonneg (zero_le_one.trans hA1) 6)

  have hjR : (j : ℝ) ≤ L := by exact_mod_cast hj
  have hj0 : (0 : ℝ) ≤ j := Nat.cast_nonneg j
  have hsum (v : ℕ → Fin (n N) → ℝ) {u : ℝ} (hu : (L : ℝ) * u ≤ c)
      (hv : ∀ l < L, ms (n N) (v l) ≤ k ^ 2 * u) :
      p (fun i => ∑ l ∈ range j, v l i) ≤ c := by
    have hu0 : 0 ≤ k ^ 2 * u := (ms_nonneg (n N) (v 0)).trans (hv 0 hL)
    change Real.sqrt (ms (n N) (fun i => ∑ l ∈ range j, v l i)) ≤ c
    apply (Real.sqrt_le_left hc0).2
    calc
      _ ≤ (j : ℝ) * ∑ l ∈ range j, ms (n N) (v l) := ms_sum_range_le (n N) j v
      _ ≤ (j : ℝ) * ∑ l ∈ range j, k ^ 2 * u :=
        mul_le_mul_of_nonneg_left
          (Finset.sum_le_sum fun l hl => hv l (lt_of_lt_of_le (Finset.mem_range.1 hl) hj)) hj0
      _ = (j : ℝ) ^ 2 * (k ^ 2 * u) := by
        rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
        ring
      _ ≤ (L : ℝ) ^ 2 * (k ^ 2 * u) :=
        mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hj0 hjR 2) hu0
      _ ≤ c ^ 2 := hBudget hu

  let E : Fin (n N) → ℝ := fun i => ∑ l ∈ range j, e l i
  let G : Fin (n N) → ℝ := fun i => k * ∑ l ∈ range j, M.bhG N ω l i
  let v : Fin (n N) → ℝ := fun i => k * ∑ l ∈ range j, M.db N ω l 2 i
  have hE : p E ≤ c := hsum e hcU (fun l hl => (M.ms_es_le heps (hg l hl)).2)
  have hG : p G ≤ c := by
    have hsplit : G = (fun i => ∑ l ∈ range j, k * M.bhG N ω l i) := by
      funext i
      exact Finset.mul_sum (range j) (fun l => M.bhG N ω l i) k
    rw [hsplit]
    refine hsum (fun l i => k * M.bhG N ω l i) hcG (fun l hl => ?_)
    rw [ms_smul]
    exact mul_le_mul_of_nonneg_left (M.ms_es_le heps (hg l hl)).1 (sq_nonneg k)
  have hv : v = (y j - y 0) - (x j - x 0) - E + G := M.kres_sum_db_two N ω j
  have hvB : p v ≤ 3 * B := by
    rw [hv]
    calc
      _ ≤ p ((y j - y 0) - (x j - x 0) - E) + p G := map_add_le_add p _ _
      _ ≤ p ((y j - y 0) - (x j - x 0)) + p E + p G :=
        add_le_add (map_sub_le_add p _ _) le_rfl
      _ ≤ p (y j - y 0) + p (x j - x 0) + p E + p G :=
        add_le_add (add_le_add (map_sub_le_add p _ _) le_rfl) le_rfl
      _ ≤ 3 * B := by
        linarith only [map_sub_le_add p (y j) (y 0), map_sub_le_add p (x j) (x 0),
          hxj, hyj, hx0, hy0, hE, hG, hBcost]
  change ms (n N) v ≤ _
  calc
    ms (n N) v = (p v) ^ 2 := (Real.sq_sqrt (ms_nonneg (n N) v)).symm
    _ ≤ (3 * B) ^ 2 := pow_le_pow_left₀ (apply_nonneg p v) hvB 2
    _ = _ := by
      simp only [B, A, mul_pow, ← pow_mul, mul_assoc]
      norm_num

end PNNet

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m d3 : ℝ → ℕ}

/-- A constant K ≥ 0 of `InitHolder` for the init maps on the event, with E[(1 + K)^12] = O(1) (init-only). -/
def PNInitHolder (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N)) : Prop :=
  ∃ K : ∀ N, Ω N → ℝ, (∀ N ω, 0 ≤ K N ω) ∧ (∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, M.InitHolder Lb N ω (K N ω)) ∧
    (∀ N : ℝ, 1 ≤ N → Integrable (fun ω => (1 + K N ω) ^ 12)) ∧ UB (fun N => ∫ ω, (1 + K N ω) ^ 12) 0

/-- **HDEPTH from the init maps' Hölder bound** (additive form, κ = 0), for ANY history with the alpha = 1/2
    gains on the event (`Gs`, k² L = O(1), L (sA + tA + sB + tB) = O(1)) and a bounded input. -/
theorem hdepth_of_flow {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {uS : ℝ}
    {gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ} (G : Gs M Lb E uS gE sE tE gA sA tA gB sB tB gO sO tO)
    (heps : 0 < M.eps) (hX : ∃ Cx, ∀ N ω, ms (d0 N) (M.X0 N ω) ≤ Cx) (huS0 : uS ≤ 0)
    (hk : UB (fun N => M.kres N ^ 2 * (Lb N : ℝ)) 0)
    (hLU : UB (fun N => (Lb N : ℝ) * (sA N + tA N + sB N + tB N)) 0)
    (hKH : PNInitHolder M Lb E) : PNHDepth M Lb E := by
  obtain ⟨K, hK0, hKF, hKi, hKm⟩ := hKH
  obtain ⟨Cx0, hX0⟩ := hX
  let Cx := max Cx0 0
  have hCx : 0 ≤ Cx := le_max_right _ _
  have hx (N : ℝ) (ω : Ω N) : ms (d0 N) (M.X0 N ω) ≤ Cx :=
    (hX0 N ω).trans (le_max_left _ _)
  obtain ⟨CE, hCE, hgE⟩ := UB.bound0 G.uE.1
  obtain ⟨CsE, hCsE, hsE⟩ := UB.bound0 G.uE.2.1
  obtain ⟨CA, hCA, hgA⟩ := UB.bound0 G.uA.1
  obtain ⟨CtA, hCtA, htA⟩ := UB.bound0 (G.uA.2.2.mono huS0)
  obtain ⟨CB, hCB, hgB⟩ := UB.bound0 G.uB.1
  obtain ⟨CsB, hCsB, hsB⟩ := UB.bound0 (G.uB.2.1.mono huS0)
  obtain ⟨CtB, hCtB, htB⟩ := UB.bound0 (G.uB.2.2.mono huS0)
  obtain ⟨Ck, hCk, hk'⟩ := UB.bound0 hk
  obtain ⟨CLU, hCLU, hLU'⟩ := UB.bound0 hLU
  let D := CA + CtA + CB + CsB + CtB
  have hD : 0 ≤ D := by
    dsimp only [D]
    linarith only [hCA, hCtA, hCB, hCsB, hCtB]
  let Q := CLU * D
  have hQ : 0 ≤ Q := mul_nonneg hCLU hD
  have hE0 : 0 ≤ CE * Cx := mul_nonneg hCE hCx
  have hS0 : 0 ≤ CsE * Cx := mul_nonneg hCsE hCx
  let c := 1 + CE * Cx + 9 * (CsE * Cx) + Ck + 276 * Q
  have hc : 1 ≤ c := by
    dsimp only [c]
    linarith only [hE0, hS0, hCk, hQ]
  let C : ℝ := 9 * Sewing.sewC ^ 2 * (1 + 6 * c) ^ 12
  have hC : 0 ≤ C := by
    have hc0 : 0 ≤ c := by linarith only [hc]
    dsimp only [C]
    positivity
  have hpow (N : ℝ) (ω : Ω N) : 0 ≤ (1 + K N ω) ^ 12 :=
    pow_nonneg (add_nonneg (by norm_num) (hK0 N ω)) 12
  let R : ℝ → ℝ := fun N => C * (∫ ω, (1 + K N ω) ^ 12)
  have hR (N : ℝ) : 0 ≤ R N :=
    mul_nonneg hC (integral_nonneg (hpow N))
  refine ⟨0, le_rfl, R, hR, UB.const_mul C hC hKm, ?_⟩
  intro N hN j hj
  simp only [zero_mul, zero_add]
  by_cases hj0 : j = 0
  · subst j
    have hz : (E N).indicator (fun _ : Ω N => (0 : ℝ)) = fun _ => 0 :=
      Set.indicator_zero ℝ (E N)
    simpa only [Finset.sum_range_zero, ms_zero', hz, integral_zero, mul_zero] using hR N
  have hLpos : 0 < Lb N := lt_of_lt_of_le (Nat.pos_of_ne_zero hj0) hj
  let L : ℝ := (Lb N : ℝ)
  have hL : 0 ≤ L := Nat.cast_nonneg _
  have hLU_N : L * (sA N + tA N + sB N + tB N) ≤ CLU := hLU' N hN
  obtain ⟨hgA0, hsA0, htA0⟩ := G.nA N
  obtain ⟨hgB0, hsB0, htB0⟩ := G.nB N
  have hAt : gA N + tA N ≤ D := by
    dsimp only [D]
    linarith only [hgA N hN, htA N hN, hCB, hCsB, hCtB]
  have hA : gA N ≤ D := by linarith only [hAt, htA0]
  have hB : gB N ≤ D := by
    dsimp only [D]
    linarith only [hgB N hN, hCA, hCtA, hCsB, hCtB]
  have hBt : sB N + tB N ≤ D := by
    dsimp only [D]
    linarith only [hsB N hN, htB N hN, hCA, hCtA, hCB]
  have hprod (x y : ℝ) (hx' : x ≤ sA N + tA N + sB N + tB N)
      (hy : y ≤ D) (hy0 : 0 ≤ y) : L * x * y ≤ Q :=
    mul_le_mul ((mul_le_mul_of_nonneg_left hx' hL).trans hLU_N) hy hy0 hCLU
  have hsA_le : sA N ≤ sA N + tA N + sB N + tB N := by
    linarith only [htA0, hsB0, htB0]
  have h1 := hprod (sB N) (gA N)
    (by linarith only [hsA0, htA0, htB0]) hA hgA0
  have h2 := hprod (sA N) (sB N + tB N) hsA_le hBt (add_nonneg hsB0 htB0)
  have h3 := hprod (sA N) (gB N) hsA_le hB hgB0
  have h4 := hprod (tB N) (gA N + tA N)
    (by linarith only [hsA0, htA0, hsB0]) hAt (add_nonneg hgA0 htA0)
  have h5 := hprod (tA N) (gB N)
    (by linarith only [hsA0, hsB0, htB0]) hB hgB0
  have hcE : gE N * Cx ≤ c := by
    dsimp only [c]
    linarith only [mul_le_mul_of_nonneg_right (hgE N hN) hCx, hS0, hCk, hQ]
  have hcS : 9 * (sE N * Cx) ≤ c := by
    dsimp only [c]
    linarith only [mul_le_mul_of_nonneg_right (hsE N hN) hCx, hE0, hCk, hQ]
  have hck : M.kres N ^ 2 * L ≤ c := by
    have hkN : M.kres N ^ 2 * L ≤ Ck := hk' N hN
    dsimp only [c]
    linarith only [hkN, hE0, hS0, hQ]
  have hcU : L * PNNet.esU (gA N) (sA N) (tA N) (gB N) (sB N) (tB N) ≤ c := by
    dsimp only [c, PNNet.esU, blkU0, blkU1]
    nlinarith only [h1, h2, h3, h4, h5, hE0, hS0, hCk]
  have hcG : L * (12 * gB N * tA N) ≤ c := by
    dsimp only [c]
    nlinarith only [h5, hQ, hE0, hS0, hCk]
  let v : Ω N → Fin (n N) → ℝ := fun ω i => ∑ l ∈ range j, M.db N ω l 2 i
  let f : Ω N → ℝ := (E N).indicator (fun ω => ms (n N) (v ω))
  change M.kres N ^ 2 * (∫ ω, f ω) ≤ R N
  have hf (ω : Ω N) : 0 ≤ f ω :=
    Set.indicator_nonneg (s := E N) (fun u _ => ms_nonneg (n N) (v u)) ω
  have hpt (ω : Ω N) : M.kres N ^ 2 * f ω ≤ C * (1 + K N ω) ^ 12 := by
    change M.kres N ^ 2 * (E N).indicator (fun u => ms (n N) (v u)) ω ≤ _
    by_cases hω : ω ∈ E N
    · rw [Set.indicator_of_mem hω, ← ms_smul (n N) (M.kres N) (v ω)]
      exact M.prefix_pt heps hLpos (G.ge N ω hω) (G.gb N ω hω) (hx N ω) hCx
        hc hcE hcS hck hcU hcG (hK0 N ω) (hKF N hN ω hω) j hj
    · rw [Set.indicator_of_notMem hω, mul_zero]
      exact mul_nonneg hC (hpow N ω)
  calc
    M.kres N ^ 2 * (∫ ω, f ω) = (∫ ω, M.kres N ^ 2 * f ω) :=
      (integral_const_mul (M.kres N ^ 2) f).symm
    _ ≤ (∫ ω, C * (1 + K N ω) ^ 12) :=
      integral_mono_of_nonneg (ae_of_all _ fun ω => mul_nonneg (sq_nonneg _) (hf ω))
        ((hKi N hN).const_mul C) (ae_of_all _ hpt)
    _ = R N := integral_const_mul C (fun ω => (1 + K N ω) ^ 12)

variable {A : Finset String} {r : String → ℝ}

/-- **HDEPTH from the init maps' Hölder bound under the alpha = 1/2 base hypotheses**: `hdepth_of_flow` on the
    gains of `half_gains`, for ANY Adam history. -/
theorem hdepth_of_initHolder (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    (H : PNBase M Lb E A r muHalf (PreNorm.depth (-1/2))) (hKH : PNInitHolder M Lb E) : PNHDepth M Lb E := by
  obtain ⟨gE, sE, tE, gA, sA, tA, gB, sB, tB, gO, sO, tO, G, huS0, hk, hLU⟩ := half_gains hr H
  exact hdepth_of_flow G H.heps H.hX huS0 hk hLU hKH

/-- **alpha = 1/2, the trained stack with HDEPTH reduced to the init maps**: `prenorm_trained_half` with HDEPTH replaced
    by the init maps' Hölder bound `InitHolder` with a constant K of bounded twelfth moment (`hdepth_of_flow`), for ANY
    Adam history. `pnInitHolder_of_blockLaw` proves the bound for jointly iid Gaussian blocks with a bounded aspect ratio
    (`prenorm_trained_half_gauss`). -/
theorem prenorm_trained_half_flow (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    (H : PNBase M Lb E A r muHalf (PreNorm.depth (-1/2))) (hmeas : PNMeas M)
    (horth : ∀ N, ∀ l < Lb N, ∫ ω, (E N).indicator (fun ω => crossN (M.xs N ω l) (M.b N ω l)) ω = 0)
    (hEm : ∀ N, MeasurableSet (E N))
    (hKH : PNInitHolder M Lb E) :
    ∀ i (hi : i < PreNorm.valsHalf.length), ChangeR A r (M.q E Lb i) PreNorm.valsHalf[i] :=
  prenorm_trained_half_of hr H fun _ _ _ _ _ _ _ _ _ _ _ _ _ G huS0 hk hLU =>
    ⟨⟨hmeas, horth, hdepth_of_flow G H.heps H.hX huS0 hk hLU hKH⟩, hEm⟩

end TensorEngine.Rules.TrainedDeep
