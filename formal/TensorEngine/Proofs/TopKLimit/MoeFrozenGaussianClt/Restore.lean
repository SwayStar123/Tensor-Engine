import TensorEngine.Proofs.TopKLimit.MoeFrozenGaussianClt.Frozen
import TensorEngine.Proofs.Programs.Tight

/-! Restore the *executed* moment feedback.  In contrast to the auxiliary resampling
chart, all derivatives below hold the original matrix draw W (not its Gaussian
regression coefficients) fixed. No rank condition is imposed on the live tape. -/
noncomputable section
open MeasureTheory Filter Topology
namespace TensorEngine.TopKLimit.B6
open Programs

namespace Restoration

abbrev Mat (k : ℕ) := Matrix (Fin k) (Fin k) ℝ
abbrev Param (p : Tape) := ∀ n, p.Draw n → Vec p.K

def rows (p : Tape) (n : ℕ) (W : p.Draw n) (s : Vec p.K) : Fin n → Vec p.K :=
  GenX.gvarsT p.mat p.tr (GenX.xM (fun _ => 1) (p.clamp p.φ s) (p.clamp p.ψ s)) n p.K W

def coordinateD {k : ℕ} (f : Vec k → ℝ) (s : Vec k) (a : Fin k) : ℝ :=
  fderiv ℝ f s (Pi.single a 1)

def jac (p : Tape) (n : ℕ) (W : p.Draw n) : Mat p.K :=
  fun j a => coordinateD (fun s => p.atParam n W s j) p.star a

/-- A direction of the tangent program needs only pseudo-Lipschitz maps: the
derivatives of the original maps need not themselves be differentiable. -/
structure Dual (p : Tape) where
  K : ℕ
  mat : ℕ → Fin p.M
  tr : ℕ → Bool
  φ : Slot
  mf : GenX.MomentFree φ
  pl : GenX.JointPL φ
  base : Fin p.K → Fin K
  slope : Fin p.K → Fin p.K → Fin K
  test : Fin p.K → Fin p.K → Vec K → ℝ
  test_pl : ∀ j a, ∃ L q, Limits.PseudoLipschitz (test j a) L q

def Dual.run {p : Tape} (d : Dual p) (n : ℕ) (W : p.Draw n) : Fin n → Vec d.K :=
  GenX.gvarsT d.mat d.tr (GenX.xM (fun _ => 1) d.φ (fun _ _ _ => 0)) n d.K W

def Encodes {p : Tape} (d : Dual p) : Prop :=
  (∀ n W i j, d.run n W i (d.base j) = rows p n W p.star i j) ∧
  (∀ n W i j a, d.run n W i (d.slope j a) =
      coordinateD (fun s => rows p n W s i j) p.star a) ∧
  (∀ n W j a, jac p n W j a = (∑ i, d.test j a (d.run n W i)) / n)

private lemma slot_diff {f : Slot} (hf : Regular f) (k : ℕ) (x : Vec k × Vec k) :
    DifferentiableAt ℝ (Function.uncurry (f k)) x := by
  obtain ⟨r, hr, _, _, h⟩ := hf k x.1
  exact (h x x (by simpa using hr) (by simpa using hr)).1

/-- At a fixed scalar prefix the derivative grows only polynomially in the row. -/
private lemma slot_growth {f : Slot} (hf : Regular f) (k : ℕ) (u : Vec k) :
    ∃ B ≥ 0, ∃ b : ℕ, ∀ z : Vec k,
      ‖fderiv ℝ (Function.uncurry (f k)) (u, z)‖ ≤ B * (1 + ‖z‖) ^ b := by
  let D := fderiv ℝ (Function.uncurry (f k))
  obtain ⟨r, hr, C, b, H⟩ := hf k u
  refine ⟨|C| + ‖D (u, 0)‖, by positivity, b + 1, fun z => ?_⟩
  have hd := (H (u, z) (u, 0) (by simpa using hr) (by simpa using hr)).2
  change ‖D (u, z) - D (u, 0)‖ ≤ _ at hd
  simp [Prod.norm_mk] at hd
  have hz : 1 ≤ (1 + ‖z‖) ^ (b + 1) := one_le_pow₀ (by linarith [norm_nonneg z])
  calc
    ‖D (u, z)‖ ≤ ‖D (u, z) - D (u, 0)‖ + ‖D (u, 0)‖ := by linarith [norm_sub_norm_le (D (u, z)) (D (u, 0))]
    _ ≤ |C| * (1 + ‖z‖) ^ b * ‖z‖ + ‖D (u, 0)‖ := by
      gcongr
      apply hd.trans
      gcongr
      exact le_abs_self C
    _ ≤ |C| * (1 + ‖z‖) ^ (b + 1) + ‖D (u, 0)‖ * (1 + ‖z‖) ^ (b + 1) := by
      apply add_le_add
      · rw [pow_succ, ← mul_assoc]
        gcongr
        linarith
      · exact le_mul_of_one_le_right (norm_nonneg _) hz
    _ = _ := by ring

/-- The clamped execution uses fixed matrices, so each row coordinate is differentiable. -/
private lemma row_diff (p : Tape) (n : ℕ) (W : p.Draw n) (i : Fin n) (j : Fin p.K)
    (s : Vec p.K) : DifferentiableAt ℝ (fun t => rows p n W t i j) s := by
  let G (k : ℕ) (t : Vec p.K) := GenX.gvarsT p.mat p.tr
    (GenX.xM (fun _ => 1) (p.clamp p.φ t) (p.clamp p.ψ t)) n k W
  suffices H : ∀ k (i : Fin n) (a : Fin k), DifferentiableAt ℝ (fun t => G k t i a) s from
    H _ i j
  intro k
  induction k with
  | zero => exact fun _ a => Fin.elim0 a
  | succ k ih =>
    intro i a
    refine Fin.lastCases ?_ (fun b => ?_) a
    · let X (t : Vec p.K) := GenX.xin
        (GenX.xM (fun _ => 1) (p.clamp p.φ t) (p.clamp p.ψ t)) (G k t) k
      have hX (l : Fin n) : DifferentiableAt ℝ (fun t => X t l) s := by
        let u (t : Vec p.K) : Vec k := fun a => if h : a.val < p.K then t ⟨_, h⟩ else 0
        have hu : DifferentiableAt ℝ u s := differentiableAt_pi.mpr fun a => by
          by_cases h : a.val < p.K
          · simpa [u, h] using (differentiableAt_apply (𝕜 := ℝ) (⟨a.val, h⟩ : Fin p.K) s)
          · simp [u, h, differentiableAt_const]
        have hz := differentiableAt_pi.mpr (ih l)
        simpa [X, GenX.xin, GenX.xM, Tape.clamp, u, Function.comp_def, Function.uncurry]
          using (slot_diff p.regφ k (u s, G k s l)).comp s (hu.prodMk hz)
      simp only [G, GenX.gvarsT, Fin.snoc_last]
      change DifferentiableAt ℝ (fun t => (if p.tr k then Ops.linearT _ _ (X t)
        else Ops.linear _ _ (X t)) i) s
      cases p.tr k <;> simp only [Bool.false_eq_true, ite_false, ite_true,
        Ops.linear_apply, Ops.linearT_apply] <;> fun_prop (disch := assumption)
    · simpa only [G, GenX.gvarsT, Fin.snoc_castSucc] using ih i b

private abbrev prior {K : ℕ} (j : Fin K) (a : Fin j.val) : Fin K := ⟨_, a.isLt.trans j.isLt⟩

private def arguments (p : Tape) (j : Fin p.K) (n : ℕ) (W : p.Draw n) (i : Fin n)
    (s : Vec p.K) : Vec j.val × Vec j.val :=
  (fun a => s (prior j a), fun a => rows p n W s i (prior j a))

/-- Coordinate selection, shared by compiled queries and readout tests. -/
private abbrev selectCols {k l : ℕ} (ix : Fin l → Fin k) : Vec k →L[ℝ] Vec l :=
  ContinuousLinearMap.pi fun a => ContinuousLinearMap.proj (R := ℝ) (ix a)

private lemma selectCols_norm {k l : ℕ} (ix : Fin l → Fin k) (v : Vec k) :
    ‖selectCols ix v‖ ≤ ‖v‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg v)).mpr fun a => norm_le_pi_norm v (ix a)

private def sliceJet (f : Slot) {j : ℕ} (u e : Vec j) (zv : Vec j × Vec j) : ℝ :=
  fderiv ℝ (Function.uncurry (f j)) (u, zv.1) (e, zv.2)

private lemma slice_pl {f : Slot} (hf : Regular f) {j : ℕ} (u : Vec j) :
    ∃ B q, Limits.PLn (f j u) B q := by
  obtain ⟨B, hB, q, hbound⟩ := slot_growth hf j u
  refine ⟨B, q, fun x y => ?_⟩
  let I : Vec j →L[ℝ] (Vec j × Vec j) := ContinuousLinearMap.inr ℝ _ _
  let D (z : Vec j) := (fderiv ℝ (Function.uncurry (f j)) (u, z)).comp I
  let S := Metric.closedBall (0 : Vec j) (‖x‖ + ‖y‖)
  have hder (z) (hz : z ∈ S) : HasFDerivWithinAt (f j u) (D z) S z := by
    have H := (slot_diff hf j (u, z)).hasFDerivAt.comp z
      ((hasFDerivAt_const u z).prodMk (hasFDerivAt_id z))
    exact H.hasFDerivWithinAt
  have hb (z) (hz : z ∈ S) : ‖D z‖ ≤ B * (1 + ‖x‖ + ‖y‖) ^ q := by
    calc
      ‖D z‖ ≤ ‖fderiv ℝ (Function.uncurry (f j)) (u, z)‖ := by
        apply ContinuousLinearMap.opNorm_le_bound _ (norm_nonneg _)
        intro v
        simpa [D, I, Prod.norm_mk] using
          (fderiv ℝ (Function.uncurry (f j)) (u, z)).le_opNorm (0, v)
      _ ≤ B * (1 + ‖z‖) ^ q := hbound z
      _ ≤ _ := by
        have h := mem_closedBall_zero_iff.mp hz
        exact mul_le_mul_of_nonneg_left
          (pow_le_pow_left₀ (by positivity) (by linarith) q) hB
  have H := (convex_closedBall (0 : Vec j) (‖x‖ + ‖y‖)).norm_image_sub_le_of_norm_hasFDerivWithin_le
    hder hb (mem_closedBall_zero_iff.mpr (le_add_of_nonneg_left (norm_nonneg x)))
    (mem_closedBall_zero_iff.mpr (le_add_of_nonneg_right (norm_nonneg y)))
  simpa only [Real.norm_eq_abs] using H

private lemma sliceJet_pl {f : Slot} (hf : Regular f) {j : ℕ} (u e : Vec j) :
    ∃ L q, Limits.PLn (sliceJet f u e) L q := by
  obtain ⟨B, hB, b, hb⟩ := slot_growth hf j u
  obtain ⟨r, hr, C, l, hl⟩ := hf j u
  let q := max (l + 1) b
  refine ⟨|C| * (‖e‖ + 1) + B, q, fun x y => ?_⟩
  let D := fderiv ℝ (Function.uncurry (f j))
  let T := 1 + ‖x‖ + ‖y‖
  have hT : 1 ≤ T := by
    dsimp [T]
    linarith [norm_nonneg x, norm_nonneg y]
  have hd : ‖D (u, x.1) - D (u, y.1)‖ ≤ |C| * T ^ l * ‖x - y‖ := by
    have H := (hl (u, x.1) (u, y.1) (by simpa using hr) (by simpa using hr)).2
    change ‖D (u, x.1) - D (u, y.1)‖ ≤ _ at H
    simp only [Prod.mk_sub_mk, sub_self, Prod.norm_mk, norm_zero,
      max_eq_right (norm_nonneg _)] at H
    apply H.trans
    gcongr
    · exact le_abs_self C
    · dsimp [T]
      linarith [norm_fst_le x, norm_fst_le y]
    · exact norm_fst_le (x - y)
  have hxy : ‖(e, x.2)‖ ≤ (‖e‖ + 1) * T := by
    rw [Prod.norm_mk]
    apply max_le
    · exact (le_add_of_nonneg_right zero_le_one).trans (le_mul_of_one_le_right (by positivity) hT)
    · calc
        ‖x.2‖ ≤ ‖x‖ := norm_snd_le x
        _ ≤ T := by
          dsimp [T]
          linarith [norm_nonneg y]
        _ ≤ (‖e‖ + 1) * T := le_mul_of_one_le_left (by positivity) (le_add_of_nonneg_left (norm_nonneg e))
  have hy : ‖D (u, y.1)‖ ≤ B * T ^ q := by
    refine (hb y.1).trans ?_
    apply mul_le_mul_of_nonneg_left _ hB
    refine (pow_le_pow_left₀ (by positivity) ?_ _).trans (pow_le_pow_right₀ hT (le_max_right ..))
    dsimp [T]
    linarith [norm_fst_le y, norm_nonneg x]
  have hsplit : sliceJet f u e x - sliceJet f u e y =
      (D (u, x.1) - D (u, y.1)) (e, x.2) + D (u, y.1) (0, x.2 - y.2) := by
    rw [show ((0 : Vec j), x.2 - y.2) = (e, x.2) - (e, y.2) by simp]
    simp only [sliceJet, sub_apply, map_sub, D]
    ring
  rw [hsplit, ← Real.norm_eq_abs]
  calc
    _ ≤ ‖D (u, x.1) - D (u, y.1)‖ * ‖(e, x.2)‖ +
        ‖D (u, y.1)‖ * ‖((0 : Vec j), x.2 - y.2)‖ :=
      (norm_add_le ..).trans (add_le_add (ContinuousLinearMap.le_opNorm ..) (ContinuousLinearMap.le_opNorm ..))
    _ ≤ (|C| * T ^ l * ‖x - y‖) * ((‖e‖ + 1) * T) + (B * T ^ q) * ‖x - y‖ := by
      have hs : ‖((0 : Vec j), x.2 - y.2)‖ ≤ ‖x - y‖ := by
        simpa [Prod.norm_mk] using norm_snd_le (x - y)
      gcongr
    _ = (|C| * (‖e‖ + 1)) * T ^ (l + 1) * ‖x - y‖ + (B * T ^ q) * ‖x - y‖ := by
      rw [pow_succ]
      ring
    _ ≤ (|C| * (‖e‖ + 1) + B) * T ^ q * ‖x - y‖ := by
      rw [add_mul, add_mul]
      gcongr
      exact le_max_left ..

private lemma select_slice_pl {k j : ℕ} {f : Slot} (hf : Regular f) (u : Vec j)
    (ix : Fin j → Fin k) : ∃ L q, Limits.PseudoLipschitz (fun x => f j u (selectCols ix x)) L q := by
  obtain ⟨L, q, H⟩ := slice_pl hf u
  exact ⟨|L|, q, H.comp_hom (selectCols ix).toLinearMap.toAddMonoidHom (selectCols_norm ix)⟩

private lemma select_jet_pl {k j : ℕ} {f : Slot} (hf : Regular f) (u e : Vec j)
    (ix iy : Fin j → Fin k) :
    ∃ L q, Limits.PseudoLipschitz (fun x => sliceJet f u e (selectCols ix x, selectCols iy x)) L q := by
  obtain ⟨L, q, H⟩ := sliceJet_pl hf u e
  exact ⟨|L|, q, H.comp_hom ((selectCols ix).prod (selectCols iy)).toLinearMap.toAddMonoidHom
    (fun x => max_le (selectCols_norm ix x) (selectCols_norm iy x))⟩

/-- Block offset zero is the primal; successor offsets are the basis directions. -/
private def blockIx {K : ℕ} (j : Fin K) (r : Fin (K + 1)) : ℕ := j.val * (K + 1) + r.val

private lemma blockIx_lt {K : ℕ} (j : Fin K) (r : Fin (K + 1)) :
    blockIx j r < (j.val + 1) * (K + 1) := by
  simpa [blockIx, Nat.succ_mul] using Nat.add_lt_add_left r.isLt (j.val * (K + 1))

private def blockCol {K : ℕ} (j : Fin K) (r : Fin (K + 1)) : Fin (K * (K + 1)) :=
  ⟨blockIx j r, (blockIx_lt j r).trans_le (Nat.mul_le_mul_right _ j.isLt)⟩

private def blockHistory {K k : ℕ} (j : Fin K) (r : Fin (K + 1))
    (h : j.val * (K + 1) ≤ k) (t : Fin j.val) : Fin k :=
  ⟨blockIx (prior j t) r, (blockIx_lt (prior j t) r).trans_le
    ((Nat.mul_le_mul_right _ t.isLt).trans h)⟩

private lemma block_div {K : ℕ} (j : Fin K) (r : Fin (K + 1)) :
    blockIx j r / (K + 1) = j.val := by
  rw [blockIx, Nat.mul_comm j.val, Nat.mul_add_div (Nat.succ_pos _), Nat.div_eq_of_lt r.isLt, Nat.add_zero]

private lemma block_mod {K : ℕ} (j : Fin K) (r : Fin (K + 1)) :
    blockIx j r % (K + 1) = r.val :=
  Nat.mul_add_mod_of_lt r.isLt

private def evalBlock (p : Tape) (j : Fin p.K) (r : Fin (p.K + 1))
    (read : Fin (p.K + 1) → Vec j.val) : ℝ :=
  let u := selectCols (prior j) p.star
  Fin.cases (p.φ j u (read 0))
    (fun a => sliceJet p.φ u (selectCols (prior j) (Pi.single a 1)) (read 0, read a.succ)) r

private def compileSlot (p : Tape) : Slot := fun k _ x =>
  if hj : k / (p.K + 1) < p.K then
    let j : Fin p.K := ⟨_, hj⟩
    evalBlock p j ⟨k % (p.K + 1), Nat.mod_lt _ (Nat.succ_pos _)⟩
      (fun r => selectCols (blockHistory j r (Nat.div_mul_le_self k (p.K + 1))) x)
  else 0

private lemma compileSlot_pl (p : Tape) : GenX.JointPL (compileSlot p) := by
  intro k
  unfold compileSlot
  split
  next hj =>
    let j : Fin p.K := ⟨_, hj⟩
    let ix r := fun t => Fin.natAdd k (blockHistory j r (Nat.div_mul_le_self k (p.K + 1)) t)
    let u := selectCols (prior j) p.star
    change ∃ L q, Limits.PseudoLipschitz
      (fun x => evalBlock p j ⟨k % (p.K + 1), Nat.mod_lt _ (Nat.succ_pos _)⟩
        (fun r => selectCols (ix r) x)) L q
    generalize (⟨k % (p.K + 1), Nat.mod_lt _ (Nat.succ_pos _)⟩ : Fin (p.K + 1)) = r
    refine Fin.cases ?_ (fun a => ?_) r
    · exact select_slice_pl p.regφ u (ix 0)
    · exact select_jet_pl p.regφ u (selectCols (prior j) (Pi.single a 1)) (ix 0) (ix a.succ)
  next =>
    exact ⟨0, 0, by simp [Limits.PseudoLipschitz]⟩

private abbrev compileDual (p : Tape) : Dual p where
  K := p.K * (p.K + 1)
  mat k := p.mat (k / (p.K + 1))
  tr k := p.tr (k / (p.K + 1))
  φ := compileSlot p
  mf := fun _ _ _ _ => rfl
  pl := compileSlot_pl p
  base j := blockCol j 0
  slope j a := blockCol j a.succ
  test j a x := sliceJet p.ψ (selectCols (prior j) p.star) (selectCols (prior j) (Pi.single a 1))
    (selectCols (fun t => blockCol (prior j t) 0) x, selectCols (fun t => blockCol (prior j t) a.succ) x)
  test_pl j a := select_jet_pl p.regψ (selectCols (prior j) p.star)
    (selectCols (prior j) (Pi.single a 1)) _ _

/-- Evaluate a compiled slot on a prefix of the final row. -/
private lemma compileSlot_at (p : Tape) (j : Fin p.K) (r : Fin (p.K + 1))
    (m : Vec (blockIx j r)) (x : Vec (p.K * (p.K + 1))) :
    compileSlot p (blockIx j r) m (fun t => x (Fin.castLE (blockCol j r).isLt.le t)) =
      evalBlock p j r (fun b => selectCols (fun t => blockCol (prior j t) b) x) := by
  unfold compileSlot
  rw [dite_eq_left (show blockIx j r / (p.K + 1) < p.K from block_div j r ▸ j.isLt)]
  have h : (⟨blockIx j r % (p.K + 1), Nat.mod_lt _ (Nat.succ_pos _)⟩ : Fin (p.K + 1)) = r :=
    Fin.ext (block_mod j r)
  rw [h]
  let J : Fin p.K := ⟨_, block_div j r ▸ j.isLt⟩
  have hJ : J = j := Fin.ext (block_div j r)
  suffices H : ∀ (J' : Fin p.K), J' = j → ∀ h' : J'.val * (p.K + 1) ≤ blockIx j r,
      evalBlock p J' r (fun b => selectCols (blockHistory J' b h')
          (fun t => x (Fin.castLE (blockCol j r).isLt.le t))) =
        evalBlock p j r (fun b => selectCols (fun t => blockCol (prior j t) b) x)
    from H J hJ (Nat.div_mul_le_self ..)
  intro J' hj _
  subst J'
  rfl

/-- One row of the fixed normalized matrix, with the instruction's orientation. -/
private def drawRow {M n : ℕ} (W : Idx M n → ℝ) (m : Fin M) (tr : Bool) (i : Fin n) :
    Vec n →L[ℝ] ℝ :=
  (1 / Real.sqrt n) • ∑ l : Fin n,
    (if tr then blk W m l i else blk W m i l) • ContinuousLinearMap.proj (R := ℝ) l

private lemma drawRow_apply {M n : ℕ} (W : Idx M n → ℝ) (m : Fin M) (tr : Bool) (i : Fin n)
    (x : Vec n) :
    drawRow W m tr i x =
      (if tr then Ops.linearT (1 / Real.sqrt n) (blk W m) x
       else Ops.linear (1 / Real.sqrt n) (blk W m) x) i := by
  cases tr <;>
    simp [drawRow, Ops.linear_apply, Ops.linearT_apply, mul_comm]

/-- A column can be replayed from its input on the final transcript. -/
private lemma exec_step {M n K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap)
    (W : Idx M n → ℝ) (i : Fin n) (j : Fin K) :
    let G := GenX.gvarsT mat tr X n K W
    G i j = drawRow W (mat j) (tr j) i (GenX.xin X G j) := by
  dsimp only
  have H := congrFun (congrFun (GenX.gvarsT_restrictD mat tr X j.isLt W) i) (Fin.last j.val)
  change GenX.gvarsT mat tr X n K W i j = _ at H
  rw [H, GenX.xin_gvarsT_stage mat tr X le_rfl j.isLt.le, drawRow_apply]
  simp only [GenX.gvarsT, Fin.snoc_last]

private lemma clamp_prefix (p : Tape) (f : Slot) (j : Fin p.K) (s : Vec p.K) (m z : Vec j.val) :
    p.clamp f s j m z = f j (selectCols (prior j) s) z := by
  unfold Tape.clamp
  congr 1
  funext t
  exact dite_eq_left (prior j t).isLt

private lemma rows_step (p : Tape) (n : ℕ) (W : p.Draw n) (i : Fin n) (j : Fin p.K)
    (s : Vec p.K) :
    rows p n W s i j = drawRow W (p.mat j) (p.tr j) i
      (fun l => p.φ j (arguments p j n W l s).1 (arguments p j n W l s).2) := by
  unfold rows
  rw [exec_step]
  congr 1
  funext l
  rw [GenX.xin_xM _ _ _ _ j.isLt.le, one_mul, clamp_prefix]
  rfl

private lemma dual_step (p : Tape) (n : ℕ) (W : p.Draw n) (i : Fin n)
    (j : Fin p.K) (r : Fin (p.K + 1)) :
    let G := (compileDual p).run n W
    G i (blockCol j r) = drawRow W (p.mat j) (p.tr j) i
      (fun l => evalBlock p j r (fun b => selectCols (fun t => blockCol (prior j t) b) (G l))) := by
  unfold Dual.run
  dsimp only
  rw [exec_step]
  change drawRow W (p.mat (blockIx j r / (p.K + 1))) (p.tr (blockIx j r / (p.K + 1))) i _ = _
  rw [block_div]
  congr 1
  funext l
  rw [GenX.xin_xM _ _ _ _ (blockCol j r).isLt.le, one_mul]
  exact compileSlot_at p j r _ _

private lemma arguments_diff (p : Tape) (j : Fin p.K) (n : ℕ) (W : p.Draw n) (i : Fin n)
    (s : Vec p.K) : DifferentiableAt ℝ (arguments p j n W i) s :=
  (selectCols (prior j)).differentiableAt.prodMk
    (differentiableAt_pi.mpr fun t => row_diff p n W i (prior j t) s)

/-- Differentiate a slot along one scalar basis vector, propagating all earlier row tangents. -/
private lemma slot_chain (p : Tape) (n : ℕ) (W : p.Draw n) (j a : Fin p.K) (i : Fin n)
    {f : Slot} (hf : Regular f) :
    coordinateD (fun s => f j (arguments p j n W i s).1 (arguments p j n W i s).2) p.star a =
      sliceJet f (selectCols (prior j) p.star) (selectCols (prior j) (Pi.single a 1))
        ((arguments p j n W i p.star).2,
         fun t => coordinateD (fun s => rows p n W s i (prior j t)) p.star a) := by
  let G := arguments p j n W i
  let F := Function.uncurry (f j)
  let L := selectCols (prior j)
  have hz := fun t => row_diff p n W i (prior j t) p.star
  change fderiv ℝ (F ∘ G) p.star (Pi.single a 1) = _
  rw [fderiv_comp p.star (slot_diff hf j _) (arguments_diff p j n W i p.star)]
  change fderiv ℝ F (G p.star) (fderiv ℝ (fun s => (L s, fun t => rows p n W s i (prior j t)))
    p.star (Pi.single a 1)) = _
  rw [L.differentiableAt.fderiv_prodMk (differentiableAt_pi.mpr hz), L.fderiv, fderiv_pi hz]
  rfl

private lemma rows_chain (p : Tape) (n : ℕ) (W : p.Draw n) (i : Fin n) (j a : Fin p.K) :
    coordinateD (fun s => rows p n W s i j) p.star a = drawRow W (p.mat j) (p.tr j) i
      (fun l => sliceJet p.φ (selectCols (prior j) p.star) (selectCols (prior j) (Pi.single a 1))
        ((arguments p j n W l p.star).2,
         fun t => coordinateD (fun s => rows p n W s l (prior j t)) p.star a)) := by
  let X (s : Vec p.K) (l : Fin n) := p.φ j (arguments p j n W l s).1 (arguments p j n W l s).2
  have hX (l) : DifferentiableAt ℝ (fun s => X s l) p.star :=
    (slot_diff p.regφ j _).comp p.star (arguments_diff p j n W l p.star)
  rw [show (fun s => rows p n W s i j) = drawRow W (p.mat j) (p.tr j) i ∘ X from
    funext (rows_step p n W i j)]
  unfold coordinateD
  rw [fderiv_comp p.star (ContinuousLinearMap.differentiableAt _) (differentiableAt_pi.mpr hX),
    ContinuousLinearMap.fderiv, fderiv_pi hX]
  change drawRow W (p.mat j) (p.tr j) i
    (fun l => coordinateD (fun s => X s l) p.star a) = _
  simp only [X, slot_chain p n W j a _ p.regφ]
  rfl

private lemma compile_columns (p : Tape) (n : ℕ) (W : p.Draw n) (j : Fin p.K) :
    let G := (compileDual p).run n W
    (∀ i, G i (blockCol j 0) = rows p n W p.star i j) ∧
    (∀ i a, G i (blockCol j a.succ) = coordinateD (fun s => rows p n W s i j) p.star a) := by
  let G := (compileDual p).run n W
  let P (k : ℕ) := ∀ j : Fin p.K, j.val = k →
    (∀ i, G i (blockCol j 0) = rows p n W p.star i j) ∧
    (∀ i a, G i (blockCol j a.succ) = coordinateD (fun s => rows p n W s i j) p.star a)
  suffices H : ∀ k, P k from H j.val j rfl
  intro k
  induction k using Nat.strong_induction_on with
  | h k ih =>
    intro j hj
    have H (t : Fin j.val) := ih t.val (hj ▸ t.isLt) (prior j t) rfl
    have hbase (l : Fin n) :
        selectCols (fun t => blockCol (prior j t) 0) (G l) = (arguments p j n W l p.star).2 :=
      funext fun t => (H t).1 l
    have hslope (l : Fin n) (a : Fin p.K) :
        selectCols (fun t => blockCol (prior j t) a.succ) (G l) =
          fun t => coordinateD (fun s => rows p n W s l (prior j t)) p.star a :=
      funext fun t => (H t).2 l a
    constructor
    · intro i
      change (compileDual p).run n W i (blockCol j 0) = _
      rw [dual_step p n W i j 0, rows_step]
      simp only [evalBlock, Fin.cases_zero]
      change drawRow W (p.mat j) (p.tr j) i (fun l => p.φ j _ (selectCols _ (G l))) = _
      simp only [hbase]
      rfl
    · intro i a
      change (compileDual p).run n W i (blockCol j a.succ) = _
      rw [dual_step p n W i j a.succ, rows_chain]
      simp only [evalBlock, Fin.cases_succ]
      change drawRow W (p.mat j) (p.tr j) i (fun l => sliceJet p.φ _ _ (selectCols _ (G l), selectCols _ (G l))) = _
      simp only [hbase, hslope]

private lemma jac_readout (p : Tape) (n : ℕ) (W : p.Draw n) (j a : Fin p.K) :
    jac p n W j a =
      (∑ i, sliceJet p.ψ (selectCols (prior j) p.star) (selectCols (prior j) (Pi.single a 1))
        ((arguments p j n W i p.star).2,
         fun t => coordinateD (fun s => rows p n W s i (prior j t)) p.star a)) / n := by
  let ψ (i : Fin n) (s : Vec p.K) :=
    p.ψ j (arguments p j n W i s).1 (arguments p j n W i s).2
  have hψ (i) : DifferentiableAt ℝ (ψ i) p.star :=
    (slot_diff p.regψ j _).comp p.star (arguments_diff p j n W i p.star)
  have h (s : Vec p.K) : p.atParam n W s j = (∑ i, ψ i s) / n := by
    unfold Tape.atParam
    rw [GenX.momF_eq, dite_eq_left j.isLt.le]
    simp only [clamp_prefix]
    rfl
  unfold jac coordinateD
  rw [show (fun s => p.atParam n W s j) = _ from funext h]
  simp only [div_eq_mul_inv]
  rw [fderiv_mul_const (DifferentiableAt.fun_sum fun i _ => hψ i)]
  rw [fderiv_fun_sum (fun i _ => hψ i)]
  simp only [smul_apply, sum_apply, smul_eq_mul]
  rw [mul_comm (↑n : ℝ)⁻¹]
  change (∑ i, coordinateD (ψ i) p.star a) * _ = _
  congr 1
  exact Finset.sum_congr rfl fun i _ => slot_chain p n W j a i p.regψ

/-- P420 Astra §2, scalar restoration (M); P423 fixed-probe qualification.
Compile each base query followed by its K tangent queries with the SAME label and orientation;
the chain rule gives the readout Jacobian as averages of PL tests of this single transcript. -/
lemma encode_tangent (p : Tape) : ∃ d : Dual p, Encodes d := by
  refine ⟨compileDual p, fun n W i j => (compile_columns p n W j).1 i,
    fun n W i j a => (compile_columns p n W j).2 i a, ?_⟩
  intro n W j a
  rw [jac_readout]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  unfold compileDual
  apply congrArg (sliceJet p.ψ _ _)
  exact Prod.ext (funext fun t => ((compile_columns p n W (prior j t)).1 i).symm)
    (funext fun t => ((compile_columns p n W (prior j t)).2 i a).symm)

/-- P420 Astra §2, tangent LLN (S); P422 zero-pivot scope.
Use the moment-free rank theorem and NETSOR⊤+ master theorem on the augmented tape;
all PL tests, not just first-degree tests, then have deterministic limits. -/
lemma dual_good {p : Tape} (d : Dual p) :
    ∃ Z : Vec d.K → Vec d.K, GenX.Good d.run Z p.law := by
  let σ : ℕ → ℝ := fun _ => 1
  let ψ : Slot := fun _ _ _ => 0
  let θ := GenX.thetaStarG d.mat d.tr σ d.φ ψ d.K d.K
  have hψ : GenX.JointPL ψ := fun k => ⟨0, 0, fun u v => by simp [ψ]⟩
  have hOK := GenX.pivotsOK_of_rankStable d.mat d.tr σ
    (GenX.rankStableG_of_momentFree d.mat d.tr σ d.pl hψ d.mf d.K) d.K
  refine ⟨GenX.zG d.mat d.tr σ d.φ d.K θ, ?_, ?_⟩
  · intro c
    exact (GenX.locPL_stGM d.mat d.tr σ d.φ d.pl d.K θ c 0).pl_at
  · exact GenX.netsorGenM_master_deg d.mat d.tr σ d.pl hψ le_rfl hOK

def JacLimit (p : Tape) (D : Mat p.K) : Prop :=
  (∀ j a, j ≤ a → D j a = 0) ∧
  ∀ j a, InProbTo p.law (fun n W => jac p n W j a) (D j a)

/-- The clamped execution at stage k cannot see parameters at or after k. -/
private lemma clamped_prefix_eq (p : Tape) (n : ℕ) (W : p.Draw n) (s t : Vec p.K)
    (k : ℕ) (h : ∀ a : Fin p.K, a.val < k → s a = t a) :
    GenX.gvarsT p.mat p.tr (GenX.xM (fun _ => 1) (p.clamp p.φ s) (p.clamp p.ψ s)) n k W =
      GenX.gvarsT p.mat p.tr (GenX.xM (fun _ => 1) (p.clamp p.φ t) (p.clamp p.ψ t)) n k W := by
  induction k with
  | zero => rfl
  | succ k ih =>
    let X (v : Vec p.K) : GenX.InMap := GenX.xM (fun _ => 1) (p.clamp p.φ v) (p.clamp p.ψ v)
    let G (v : Vec p.K) := GenX.gvarsT p.mat p.tr (X v) n k W
    have hG : G s = G t := ih fun a ha => h a (Nat.lt_succ_of_lt ha)
    have hX : GenX.xin (X s) (G s) k = GenX.xin (X t) (G t) k := by
      funext i
      rw [hG]
      simp only [X, GenX.xin_xM _ _ _ _ le_rfl, Tape.clamp]
      congr 2
      funext a
      split
      · exact h _ (Nat.lt_succ_of_lt a.isLt)
      · rfl
    change GenX.gvarsT p.mat p.tr (X s) n (k + 1) W =
      GenX.gvarsT p.mat p.tr (X t) n (k + 1) W
    simp only [GenX.gvarsT]
    rw [show GenX.xin (X s) (GenX.gvarsT p.mat p.tr (X s) n k W) k = _ from hX]
    rw [show GenX.gvarsT p.mat p.tr (X s) n k W = _ from hG]

/-- Restricting the readout to its prefix removes all later scalar parameters. -/
private lemma atParam_prefix_eq (p : Tape) (n : ℕ) (W : p.Draw n) (j : Fin p.K)
    (s t : Vec p.K) (h : ∀ a : Fin p.K, a.val < j.val → s a = t a) :
    p.atParam n W s j = p.atParam n W t j := by
  let X (v : Vec p.K) : GenX.InMap := GenX.xM (fun _ => 1) (p.clamp p.φ v) (p.clamp p.ψ v)
  have hstage (v : Vec p.K) :
      p.atParam n W v j =
        GenX.momF (p.clamp p.ψ v) (GenX.gvarsT p.mat p.tr (X v) n j W) j := by
    unfold Tape.atParam
    rw [← GenX.gvarsT_restrictD p.mat p.tr (X v) j.isLt.le W]
    exact (GenX.momF_restrict _ _ j.isLt.le j le_rfl).symm
  rw [hstage s, hstage t, clamped_prefix_eq p n W s t j.val h]
  simp only [GenX.momF_eq _ _ j.val, dite_eq_left le_rfl, Tape.clamp]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  congr 1
  funext a
  split
  · exact h _ a.isLt
  · rfl

/-- A direction outside the readout prefix has zero derivative. -/
private lemma jac_eq_zero (p : Tape) (n : ℕ) (W : p.Draw n) (j a : Fin p.K) (hja : j ≤ a) :
    jac p n W j a = 0 := by
  let f := fun s => p.atParam n W s j
  let v : Vec p.K := Pi.single a 1
  change fderiv ℝ f p.star v = 0
  by_cases hf : DifferentiableAt ℝ f p.star
  · let g := fun x : ℝ => p.star + x • v
    have hg : HasDerivAt g v 0 := by
      simpa [g] using ((hasDerivAt_id (0 : ℝ)).smul_const v).const_add p.star
    have hg0 : g 0 = p.star := by simp [g]
    have hconst : f ∘ g = fun _ => f p.star := by
      funext x
      apply atParam_prefix_eq
      intro b hb
      have hba : b ≠ a := ne_of_lt (lt_of_lt_of_le hb hja)
      simp [g, v, Pi.single_eq_of_ne hba]
    have hcomp := fderiv_comp_deriv_of_eq 0 hf hg.differentiableAt hg0.symm
    rw [hconst, deriv_const, hg0, hg.deriv] at hcomp
    exact hcomp.symm
  · rw [fderiv_zero_of_not_differentiableAt hf, zero_apply]

/-- P420 Astra (7), tangent LLN (S); P423 derivative at fixed matrices.
Integrate each tangent readout test under the same population row law; response j ignores
scalar inputs indexed ≥ j, so this matrix of deterministic limits is strictly lower triangular. -/
lemma tangent_lln {p : Tape} {d : Dual p} (hd : Encodes d)
    {Z : Vec d.K → Vec d.K} (hg : GenX.Good d.run Z p.law) :
    ∃ D, JacLimit p D := by
  let D : Mat p.K := fun j a => ∫ ξ, d.test j a (Z ξ) ∂(stdPi d.K)
  have hD (j a : Fin p.K) : CvP p.law (fun n W => jac p n W j a) (D j a) := by
    obtain ⟨L, q, hpl⟩ := d.test_pl j a
    simpa only [CvP, hd.2.2, D] using hg.2 (d.test j a) L q hpl
  refine ⟨D, ?_, hD⟩
  intro j a hja
  let (n : ℕ) : IsProbabilityMeasure (p.law n) :=
    inferInstanceAs (IsProbabilityMeasure (matsLaw p.M n))
  exact (hD j a).unique (by simpa only [jac_eq_zero p _ _ j a hja] using CvP.const (μ := p.law) 0)

def SlowMax (p : Tape) : Prop :=
  ∀ δ : ℝ, 0 < δ →
    Tight p.law (fun n W => (n : ℝ) ^ (-δ) *
      (‖rows p n W p.star‖ +
        ‖(fun (i : Fin n) (j a : Fin p.K) =>
          coordinateD (fun s => rows p n W s i j) p.star a)‖))

/-- P420 Astra §2, random Taylor estimate (M); no independence from the perturbation.
Apply the augmented master theorem to arbitrarily high fixed powers; the largest base
and tangent entries cost at most an arbitrarily small power of n, jointly. -/
lemma tangent_max {p : Tape} {d : Dual p} (hd : Encodes d)
    {Z : Vec d.K → Vec d.K} (hg : GenX.Good d.run Z p.law) : SlowMax p := by
  intro δ hδ
  obtain ⟨q, hq⟩ := exists_nat_ge (1 / δ)
  let m := q + 1
  have hm : m ≠ 0 := Nat.succ_ne_zero q
  have hexp : -δ * (m : ℝ) ≤ -1 := by
    have := (div_le_iff₀ hδ).mp hq
    dsimp [m]
    push_cast
    nlinarith
  let f (z : Vec d.K) := (1 + ‖z‖) ^ m
  let avg (n : ℕ) (W : p.Draw n) := (∑ i, f (d.run n W i)) / n
  have ht : Tight p.law avg :=
    Stab.bddInProb_of_tendsto _ (hg.2 f _ _ (Limits.pseudoLipschitz_one_add_norm_pow q))
  have hslow : Tight p.law (fun n W => (n : ℝ) ^ (-δ) * ‖d.run n W‖) := by
    intro ε hε
    obtain ⟨B, hB⟩ := ht ε hε
    refine ⟨max 1 B, ?_⟩
    filter_upwards [hB, eventually_ge_atTop (1 : ℕ)] with n htail hn
    refine (measure_mono ?_).trans htail
    intro W hbad
    change B < avg n W
    by_contra! hcap
    have hN : (1 : ℝ) ≤ n := by exact_mod_cast hn
    have hscale : 0 ≤ (n : ℝ) ^ (-δ) := by positivity
    have hcoord (i : Fin n) : (n : ℝ) ^ (-δ) * ‖d.run n W i‖ ≤ max 1 B := by
      have hpow : ((n : ℝ) ^ (-δ) * ‖d.run n W i‖) ^ m ≤ avg n W := by
        rw [mul_pow, ← Real.rpow_mul_natCast (Nat.cast_nonneg n)]
        calc
          _ ≤ (n : ℝ) ^ (-1 : ℝ) * ∑ l, f (d.run n W l) := by
            apply mul_le_mul (Real.rpow_le_rpow_of_exponent_le hN hexp) _
              (by positivity) (by positivity)
            refine le_trans ?_ (Finset.single_le_sum (f := fun l => f (d.run n W l))
              (fun l _ => by
                dsimp [f]
                positivity) (Finset.mem_univ i))
            dsimp [f]
            gcongr
            linarith
          _ = _ := by simp [avg, Real.rpow_neg_one, div_eq_mul_inv, mul_comm]
      exact (pow_le_pow_iff_left₀ (by positivity) (by positivity) hm).mp
        (hpow.trans (hcap.trans ((le_max_right _ _).trans
          (le_self_pow₀ (le_max_left 1 B) hm))))
    have hle : (n : ℝ) ^ (-δ) * ‖d.run n W‖ ≤ max 1 B := by
      rw [← Real.norm_of_nonneg hscale, ← norm_smul]
      apply (pi_norm_le_iff_of_nonneg (by positivity)).mpr fun i => ?_
      simpa only [Pi.smul_apply, norm_smul, Real.norm_of_nonneg hscale] using hcoord i
    exact (not_lt_of_ge hle) hbad
  apply Tight.mono _ (hslow.const_mul (a := 2) (by norm_num))
  refine Eventually.of_forall fun n W => ?_
  have hrows : ‖rows p n W p.star‖ ≤ ‖d.run n W‖ := by
    apply (pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr fun i => ?_
    apply (pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr fun j => ?_
    rw [← hd.1 n W i j]
    exact (norm_le_pi_norm _ _).trans (norm_le_pi_norm _ _)
  have hslopes :
      ‖(fun (i : Fin n) (j a : Fin p.K) =>
        coordinateD (fun s => rows p n W s i j) p.star a)‖ ≤ ‖d.run n W‖ := by
    apply (pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr fun i => ?_
    apply (pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr fun j => ?_
    apply (pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr fun a => ?_
    rw [← hd.2.1 n W i j a]
    exact (norm_le_pi_norm _ _).trans (norm_le_pi_norm _ _)
  rw [mul_left_comm]
  exact mul_le_mul_of_nonneg_left (by linarith) (by positivity)

def RootTight (p : Tape) (h : Param p) : Prop :=
  Tight p.law (fun n W => Real.sqrt n * ‖h n W‖)

def inputCol (p : Tape) (j : Fin p.K) (n : ℕ) (W : p.Draw n) (s : Vec p.K) : Vec n :=
  fun i => p.φ j (fun a : Fin j.val => s ⟨a.val, a.isLt.trans j.isLt⟩)
    (fun a : Fin j.val => rows p n W s i ⟨a.val, a.isLt.trans j.isLt⟩)

def ansCol (p : Tape) (j : Fin p.K) (n : ℕ) (W : p.Draw n) (s : Vec p.K) : Vec n :=
  fun i => rows p n W s i j

/-- Normalized Euclidean Taylor remainder O_p(n⁻¹⁺ᵟ), for each δ > 0. -/
def ColumnRate (p : Tape) (h : Param p) (f : ∀ n, p.Draw n → Vec p.K → Vec n) : Prop :=
  ∀ δ : ℝ, 0 < δ → Tight p.law (fun n W => (n : ℝ) ^ (1-δ) *
    Real.sqrt (Stab.ms (fun i => f n W (p.star + h n W) i - f n W p.star i -
      ∑ a, coordinateD (fun s => f n W s i) p.star a * h n W a)))

/-- Usable Taylor inequality at two rows: only their scalar components must lie
in the localization ball, and the weight is allowed to grow in the row variables. -/
def RowTaylor (f : Slot) : Prop :=
  ∀ k (s : Vec k), ∃ r > 0, ∃ C : ℝ, ∃ q : ℕ, ∀ x y : Vec k × Vec k,
    ‖x.1 - s‖ < r → ‖y.1 - s‖ < r →
    |f k y.1 y.2 - f k x.1 x.2 - fderiv ℝ (Function.uncurry (f k)) x (y-x)| ≤
      C * (1 + ‖x.2‖ + ‖y.2‖)^q * ‖y-x‖^2

/-- P420 sol §1 / Astra §2, primitive Taylor bound (S); both derivative arguments vary.
Integrate the weighted Lipschitz bound for the full derivative on the segment x..y;
convexity of the scalar ball keeps the entire segment inside the localization. -/
lemma weighted_taylor {f : Slot} (hf : Regular f) : RowTaylor f := by
  intro k s
  obtain ⟨r, hr, C, q, hreg⟩ := hf k s
  refine ⟨r, hr, |C| * 2 ^ q, q, ?_⟩
  intro x y hx hy
  let F := Function.uncurry (f k)
  let A := fderiv ℝ F x
  let B : ℝ := 1 + ‖x.2‖ + ‖y.2‖
  have hscalar : ∀ z ∈ segment ℝ x y, ‖z.1 - s‖ < r := by
    intro z hz
    simp only [← dist_eq_norm, ← Metric.mem_ball] at hx hy ⊢
    exact (convex_ball s r).segment_subset hx hy (Prod.segment_subset x y hz).1
  have hrow : ∀ z ∈ segment ℝ x y, ‖z.2‖ ≤ ‖x.2‖ + ‖y.2‖ := by
    intro z hz
    rw [← mem_closedBall_zero_iff]
    exact (convex_closedBall (0 : Vec k) (‖x.2‖ + ‖y.2‖)).segment_subset
      (mem_closedBall_zero_iff.mpr (le_add_of_nonneg_right (norm_nonneg _)))
      (mem_closedBall_zero_iff.mpr (le_add_of_nonneg_left (norm_nonneg _)))
      (Prod.segment_subset x y hz).2
  have hder : ∀ z ∈ segment ℝ x y,
      HasFDerivWithinAt (fun w => F w - A w) (fderiv ℝ F z - A) (segment ℝ x y) z := by
    intro z hz
    exact ((hreg z x (hscalar z hz) hx).1.hasFDerivAt.sub A.hasFDerivAt).hasFDerivWithinAt
  have hbound : ∀ z ∈ segment ℝ x y,
      ‖fderiv ℝ F z - A‖ ≤ (|C| * 2 ^ q) * B ^ q * ‖y - x‖ := by
    intro z hz
    calc
      ‖fderiv ℝ F z - A‖ ≤ C * (1 + ‖z.2‖ + ‖x.2‖) ^ q * ‖z - x‖ :=
        (hreg z x (hscalar z hz) hx).2
      _ ≤ |C| * (2 * B) ^ q * ‖y - x‖ := by
        gcongr
        · exact le_abs_self C
        · dsimp [B]
          linarith [hrow z hz, norm_nonneg y.2]
        · exact norm_sub_le_of_mem_segment hz
      _ = _ := by rw [mul_pow, ← mul_assoc]
  have hm := (convex_segment x y).norm_image_sub_le_of_norm_hasFDerivWithin_le
    hder hbound (left_mem_segment ℝ x y) (right_mem_segment ℝ x y)
  change |F y - F x - A (y - x)| ≤ (|C| * 2 ^ q) * B ^ q * ‖y - x‖ ^ 2
  have hsub : F y - F x - A (y - x) = (F y - A y) - (F x - A x) := by
    rw [map_sub]
    ring
  rw [hsub, ← Real.norm_eq_abs, pow_two, ← mul_assoc]
  exact hm

private lemma deriv_basis {k : ℕ} (f : Vec k → ℝ) (s v : Vec k) :
    ∑ a, coordinateD f s a * v a = fderiv ℝ f s v := by
  conv_rhs =>
    arg 2
    rw [pi_eq_sum_univ' v]
  simp [coordinateD, mul_comm]

private abbrev rms {n : ℕ} (v : Vec n) := Real.sqrt (Stab.ms v)

/-- Taking a supremum over width costs at most √n. -/
private lemma coord_le_rms {n : ℕ} (v : Vec n) (i : Fin n) :
    |v i| ≤ Real.sqrt n * rms v := by
  have hn : (0 : ℝ) < n := by exact_mod_cast (Nat.zero_lt_of_lt i.isLt)
  rw [← Real.sqrt_mul (Nat.cast_nonneg _)]
  apply Real.le_sqrt_of_sq_le
  unfold Stab.ms
  rw [mul_div_cancel₀ _ hn.ne']
  simpa using Finset.single_le_sum (f := fun l => v l ^ 2)
    (fun l _ => sq_nonneg _) (Finset.mem_univ i)

/-- The row sup norm has RMS bounded by the sum of column RMS norms. -/
private lemma row_rms {k n : ℕ} (E : Fin n → Vec k) :
    rms (fun i => ‖E i‖) ≤ ∑ a, rms (fun i => E i a) := by
  apply Real.sqrt_le_iff.mpr
  refine ⟨Finset.sum_nonneg fun _ _ => Real.sqrt_nonneg _, ?_⟩
  calc
    _ ≤ (∑ i, ∑ a, E i a ^ 2) / n := by
      apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg n)
      apply Finset.sum_le_sum
      intro i _
      have h : ‖E i‖ ≤ Real.sqrt (∑ a, E i a ^ 2) := by
        apply (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)).mpr
        intro a
        apply Real.le_sqrt_of_sq_le
        simpa [Real.norm_eq_abs] using Finset.single_le_sum
          (f := fun a => E i a ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ a)
      simpa [Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)] using
        pow_le_pow_left₀ (norm_nonneg _) h 2
    _ = ∑ a, (rms (fun i => E i a)) ^ 2 := by
      rw [Finset.sum_comm, Finset.sum_div]
      simp only [rms, Real.sq_sqrt (Stab.ms_nonneg _)]
      rfl
    _ ≤ _ := Finset.sum_sq_le_sq_sum_of_nonneg fun _ _ => Real.sqrt_nonneg _

/-- Convert a rowwise affine majorant into a normalized Euclidean bound. -/
private lemma rms_affine {n : ℕ} {u v : Vec n} {A B : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B)
    (h : ∀ i, |u i| ≤ A + B * v i) :
    rms u ≤ 2 * (A + B * rms v) := by
  apply Real.sqrt_le_iff.mpr
  refine ⟨by positivity, ?_⟩
  have hu : Stab.ms u ≤ 2 * A ^ 2 + 2 * B ^ 2 * Stab.ms v := by
    rcases n.eq_zero_or_pos with rfl | hn
    · simp [Stab.ms, sq_nonneg]
    unfold Stab.ms
    have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
    apply (div_le_iff₀ hn').mpr
    rw [add_mul, mul_assoc (2 * B ^ 2), div_mul_cancel₀ _ hn'.ne', Finset.mul_sum]
    calc
      _ ≤ ∑ i, (2 * A ^ 2 + 2 * B ^ 2 * v i ^ 2) := by
        apply Finset.sum_le_sum
        intro i _
        have hh := pow_le_pow_left₀ (abs_nonneg _) (h i) 2
        rw [sq_abs] at hh
        nlinarith [sq_nonneg (A - B * v i)]
      _ = _ := by simp [Finset.sum_add_distrib, mul_comm]
  have hs : (rms v) ^ 2 = Stab.ms v := Real.sq_sqrt (Stab.ms_nonneg _)
  rw [← hs] at hu
  nlinarith [sq_nonneg A, sq_nonneg (B * rms v), mul_nonneg hA (mul_nonneg hB (Real.sqrt_nonneg (Stab.ms v)))]

private def jetError {K : ℕ} (f : Vec K → ℝ) (s v : Vec K) : ℝ :=
  f (s + v) - f s - ∑ a, coordinateD f s a * v a

private lemma argument_jet (p : Tape) (j : Fin p.K) (n : ℕ) (W : p.Draw n)
    (i : Fin n) (s v : Vec p.K) :
    let G := arguments p j n W i
    G (s + v) - G s - fderiv ℝ G s v =
      (0, fun a => jetError (fun t => rows p n W t i (prior j a)) s v) := by
  let L : Vec p.K →L[ℝ] Vec j.val := ContinuousLinearMap.pi fun a =>
    ContinuousLinearMap.proj (R := ℝ) (prior j a)
  have hz := fun a => row_diff p n W i (prior j a) s
  change _ - _ - fderiv ℝ (fun t => (L t, fun a => rows p n W t i (prior j a))) s v = _
  rw [L.differentiableAt.fderiv_prodMk (differentiableAt_pi.mpr hz), L.fderiv, fderiv_pi hz]
  ext a
  · change (s (prior j a) + v (prior j a)) - s (prior j a) - v (prior j a) = 0
    ring
  · simp only [jetError, deriv_basis]
    rfl

private lemma slot_jet_bound (p : Tape) {f : Slot} (hf : Regular f) (j : Fin p.K) (n : ℕ) (W : p.Draw n)
    (i : Fin n) (s v : Vec p.K) {A : ℝ}
    (ht : let x := arguments p j n W i s
          let y := arguments p j n W i (s + v)
          |f j y.1 y.2 - f j x.1 x.2 -
            fderiv ℝ (Function.uncurry (f j)) x (y - x)| ≤ A) :
    |jetError (fun t => Function.uncurry (f j) (arguments p j n W i t)) s v| ≤ A +
      ‖fderiv ℝ (Function.uncurry (f j)) (arguments p j n W i s)‖ *
      ‖fun a => jetError (fun t => rows p n W t i (prior j a)) s v‖ := by
  let G := arguments p j n W i
  let F := Function.uncurry (f j)
  let D := fderiv ℝ F (G s)
  have hg := arguments_diff p j n W i s
  have he := argument_jet p j n W i s v
  change |jetError (F ∘ G) s v| ≤ _
  rw [jetError, deriv_basis, fderiv_comp s (slot_diff hf _ _) hg]
  change |F (G (s + v)) - F (G s) - D (fderiv ℝ G s v)| ≤ _
  calc
    _ = |(F (G (s + v)) - F (G s) - D (G (s + v) - G s)) +
        D (G (s + v) - G s - fderiv ℝ G s v)| := by
      rw [map_sub D (G _ - G _)]
      ring_nf
    _ ≤ _ := (abs_add_le ..).trans (add_le_add ht (by
      rw [← Real.norm_eq_abs]
      apply (D.le_opNorm _).trans
      rw [show G (s + v) - G s - fderiv ℝ G s v = _ from he]
      simp [Prod.norm_mk, D, F, G]))

private lemma input_jet_bound (p : Tape) (j : Fin p.K) (n : ℕ) (W : p.Draw n)
    (i : Fin n) (s v : Vec p.K) {A : ℝ}
    (ht : let x := arguments p j n W i s
          let y := arguments p j n W i (s + v)
          |p.φ j y.1 y.2 - p.φ j x.1 x.2 -
            fderiv ℝ (Function.uncurry (p.φ j)) x (y - x)| ≤ A) :
    |jetError (fun t => inputCol p j n W t i) s v| ≤ A +
      ‖fderiv ℝ (Function.uncurry (p.φ j)) (arguments p j n W i s)‖ *
      ‖fun a => jetError (fun t => rows p n W t i (prior j a)) s v‖ :=
  slot_jet_bound p p.regφ j n W i s v ht

private def baseSize (p : Tape) (n : ℕ) (W : p.Draw n) :=
  ‖rows p n W p.star‖ + ‖fun (i : Fin n) (j a : Fin p.K) =>
    coordinateD (fun s => rows p n W s i j) p.star a‖

private def earlierSize (p : Tape) (j : Fin p.K) (n : ℕ) (W : p.Draw n) (v : Vec p.K) :=
  ∑ a : Fin j.val, rms (fun i => jetError (fun t => rows p n W t i (prior j a)) p.star v)

/-- Uniform displacement of both arguments; only the earlier errors pay the √n loss. -/
private lemma argument_bounds (p : Tape) (j : Fin p.K) {n : ℕ} (W : p.Draw n)
    (v : Vec p.K) (i : Fin n) {t m : ℝ} (ht : 1 ≤ t) (hm : 0 ≤ m)
    (hbase : baseSize p n W ≤ t) (hv : ‖v‖ ≤ t * m)
    (he : Real.sqrt n * earlierSize p j n W v ≤ t * m) :
    let x := arguments p j n W i p.star
    let y := arguments p j n W i (p.star + v)
    ‖x.2‖ ≤ t ∧ ‖y.1 - x.1‖ ≤ ‖v‖ ∧ ‖y - x‖ ≤ (p.K + 1 : ℝ) * t ^ 2 * m := by
  let slopes := fun (i : Fin n) (j a : Fin p.K) => coordinateD (fun s => rows p n W s i j) p.star a
  change ‖rows p n W p.star‖ + ‖slopes‖ ≤ t at hbase
  have hb : ‖rows p n W p.star‖ ≤ t := by linarith [norm_nonneg slopes]
  have hs : ‖slopes‖ ≤ t := by linarith [norm_nonneg (rows p n W p.star)]
  have htm : t * m ≤ t ^ 2 * m := by
    gcongr
    nlinarith
  have htm' : t * m ≤ (p.K + 1 : ℝ) * t ^ 2 * m := by
    calc
      _ ≤ t ^ 2 * m := htm
      _ ≤ _ := by nlinarith [mul_nonneg (Nat.cast_nonneg p.K) (mul_nonneg (sq_nonneg t) hm)]
  have h1 : ‖(arguments p j n W i (p.star + v)).1 - (arguments p j n W i p.star).1‖ ≤ ‖v‖ := by
    apply (pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr
    intro a
    simpa [arguments] using norm_le_pi_norm v (prior j a)
  refine ⟨(pi_norm_le_iff_of_nonneg (by linarith)).mpr (fun a =>
    ((norm_le_pi_norm (rows p n W p.star i) (prior j a)).trans
      (norm_le_pi_norm (rows p n W p.star) i)).trans hb), h1, ?_⟩
  apply max_le (h1.trans (hv.trans htm'))
  apply (pi_norm_le_iff_of_nonneg (by positivity)).mpr
  intro a
  let f := fun s => rows p n W s i (prior j a)
  have herr := (coord_le_rms (fun l => jetError (fun s => rows p n W s l (prior j a)) p.star v) i).trans
    ((mul_le_mul_of_nonneg_left (Finset.single_le_sum (f := fun b =>
      rms (fun l => jetError (fun s => rows p n W s l (prior j b)) p.star v))
      (fun _ _ => Real.sqrt_nonneg _) (Finset.mem_univ a)) (Real.sqrt_nonneg _)).trans he)
  have hlin : |∑ b, coordinateD f p.star b * v b| ≤ p.K * (t * (t * m)) := by
    apply (Finset.abs_sum_le_sum_abs ..).trans
    calc
      _ ≤ ∑ _ : Fin p.K, t * (t * m) := by
        apply Finset.sum_le_sum
        intro b _
        rw [abs_mul]
        apply mul_le_mul _ ((norm_le_pi_norm v b).trans hv) (abs_nonneg _) (by linarith)
        exact (norm_le_pi_norm (slopes i (prior j a)) b).trans
          ((norm_le_pi_norm (slopes i) (prior j a)).trans ((norm_le_pi_norm slopes i).trans hs))
      _ = _ := by simp
  change |f (p.star + v) - f p.star| ≤ _
  have hid : f (p.star + v) - f p.star = jetError f p.star v + ∑ b, coordinateD f p.star b * v b := by
    simp [jetError]
  rw [hid]
  apply (abs_add_le ..).trans
  change |jetError f p.star v| ≤ _ at herr
  nlinarith [add_le_add herr hlin]

private def HasEnvelope (p : Tape) (j : Fin p.K)
    (F : ∀ n, p.Draw n → Vec p.K → Vec n) : Prop :=
    ∃ r > 0, ∃ C ≥ 0, ∃ d : ℕ, ∀ {n : ℕ} (W : p.Draw n) (v : Vec p.K) (t : ℝ),
      0 < n → 1 ≤ t → baseSize p n W ≤ t → Real.sqrt n * ‖v‖ ≤ t →
      (n : ℝ) * earlierSize p j n W v ≤ t → ‖v‖ < r →
      (p.K + 1 : ℝ) * t ^ 2 / Real.sqrt n ≤ 1 →
      (n : ℝ) * rms (fun i => jetError (fun s => F n W s i) p.star v) ≤ C * t ^ d

/-- On one good event the normalized error loses only a fixed power of its envelope. -/
private lemma slot_envelope (p : Tape) (j : Fin p.K) {f : Slot} (hf : Regular f)
    (htay : RowTaylor f)
    (hjet : ∀ n W i s v A,
      (let x := arguments p j n W i s
       let y := arguments p j n W i (s + v)
       |f j y.1 y.2 - f j x.1 x.2 - fderiv ℝ (Function.uncurry (f j)) x (y - x)| ≤ A) →
      |jetError (fun t => Function.uncurry (f j) (arguments p j n W i t)) s v| ≤ A +
        ‖fderiv ℝ (Function.uncurry (f j)) (arguments p j n W i s)‖ *
        ‖fun a => jetError (fun t => rows p n W t i (prior j a)) s v‖) :
    HasEnvelope p j (fun n W s i => Function.uncurry (f j) (arguments p j n W i s)) := by
  let u := fun a => p.star (prior j a)
  obtain ⟨r, hr, C, q, ht⟩ := htay j u
  obtain ⟨B, hB, b, hg⟩ := slot_growth hf j u
  let K := (p.K + 1 : ℝ)
  let A := |C| * 4 ^ q * K ^ 2
  let D := B * 2 ^ b
  have hA : 0 ≤ A := by
    dsimp [A]
    positivity
  have hD : 0 ≤ D := by
    dsimp [D]
    positivity
  refine ⟨r, hr, 2 * (A + D), by positivity, q + 4 + b + 1, ?_⟩
  intro n W v t hn ht1 hbase hv he hloc hsmall
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  let m := (Real.sqrt (n : ℝ))⁻¹
  have hm : 0 < m := inv_pos.mpr (Real.sqrt_pos.mpr hn')
  have hm2 : (n : ℝ) * m ^ 2 = 1 := by
    dsimp [m]
    rw [inv_pow, Real.sq_sqrt hn'.le, mul_inv_cancel₀ hn'.ne']
  have hv' : ‖v‖ ≤ t * m := (le_div_iff₀ (Real.sqrt_pos.mpr hn')).mpr (by linarith)
  have he' : Real.sqrt n * earlierSize p j n W v ≤ t * m := by
    apply (le_div_iff₀ (Real.sqrt_pos.mpr hn')).mpr
    rwa [mul_right_comm, ← sq, Real.sq_sqrt hn'.le]
  let E := fun (i : Fin n) (a : Fin j.val) =>
    jetError (fun s => rows p n W s i (prior j a)) p.star v
  have hp (i : Fin n) :
      |jetError (fun s => Function.uncurry (f j) (arguments p j n W i s)) p.star v| ≤
        A * t ^ (q + 4) * m ^ 2 + D * t ^ b * ‖E i‖ := by
    let x := arguments p j n W i p.star
    let y := arguments p j n W i (p.star + v)
    obtain ⟨hx, hsc, hd⟩ := argument_bounds p j W v i ht1 hm.le hbase hv' he'
    change ‖y - x‖ ≤ K * t ^ 2 * m at hd
    have hy : ‖y.2‖ ≤ t + 1 := by
      have hyx : ‖y.2 - x.2‖ ≤ ‖y - x‖ := le_max_right ..
      linarith [norm_sub_norm_le y.2 x.2, hd.trans hsmall]
    have hweight : 1 + ‖x.2‖ + ‖y.2‖ ≤ 4 * t := by linarith
    have hquad := ht x y (by simpa [x, arguments, u] using hr) (hsc.trans_lt hloc)
    apply (hjet n W i p.star v _ hquad).trans
    apply add_le_add
    · calc
        _ ≤ |C| * (4 * t) ^ q * (K * t ^ 2 * m) ^ 2 := by
          apply mul_le_mul
          · exact mul_le_mul (le_abs_self C) (pow_le_pow_left₀ (by positivity) hweight q)
              (by positivity) (abs_nonneg C)
          · exact pow_le_pow_left₀ (norm_nonneg _) hd 2
          · positivity
          · positivity
        _ = _ := by
          dsimp [A]
          rw [mul_pow, pow_add]
          ring
    · apply mul_le_mul_of_nonneg_right _ (norm_nonneg _)
      calc
        _ ≤ B * (1 + ‖x.2‖) ^ b := hg x.2
        _ ≤ B * (2 * t) ^ b := by
          gcongr
          linarith
        _ = _ := by simp [D, mul_pow, mul_assoc]
  have hR := rms_affine (by positivity) (by positivity) hp
  have hagg : rms (fun i => ‖E i‖) ≤ earlierSize p j n W v := row_rms E
  have hcoeff : 0 ≤ D * t ^ b := by positivity
  calc
    _ ≤ n * (2 * (A * t ^ (q + 4) * m ^ 2 + D * t ^ b * earlierSize p j n W v)) := by
      apply mul_le_mul_of_nonneg_left _ hn'.le
      exact hR.trans (by gcongr)
    _ = 2 * (A * t ^ (q + 4) * (n * m ^ 2) + D * t ^ b * (n * earlierSize p j n W v)) := by ring
    _ ≤ 2 * (A * t ^ (q + 4) + D * t ^ (b + 1)) := by
      rw [hm2, mul_one, pow_succ t b, ← mul_assoc D]
      gcongr
    _ ≤ _ := by
      rw [mul_assoc 2 (A + D), add_mul]
      apply mul_le_mul_of_nonneg_left _ (by norm_num)
      exact add_le_add
        (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ ht1 (by omega)) hA)
        (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ ht1 (by omega)) hD)

private lemma input_envelope (p : Tape) (j : Fin p.K) (htay : RowTaylor p.φ) :
    ∃ r > 0, ∃ C ≥ 0, ∃ d : ℕ, ∀ {n : ℕ} (W : p.Draw n) (v : Vec p.K) (t : ℝ),
      0 < n → 1 ≤ t → baseSize p n W ≤ t → Real.sqrt n * ‖v‖ ≤ t →
      (n : ℝ) * earlierSize p j n W v ≤ t → ‖v‖ < r →
      (p.K + 1 : ℝ) * t ^ 2 / Real.sqrt n ≤ 1 →
      (n : ℝ) * rms (fun i => jetError (fun s => inputCol p j n W s i) p.star v) ≤ C * t ^ d :=
  slot_envelope p j p.regφ htay (fun n W i s v _ => input_jet_bound p j n W i s v)

private lemma tight_earlier (p : Tape) (h : Param p) (j : Fin p.K)
    (ih : ∀ k < j, ColumnRate p h (ansCol p k)) {η : ℝ} (hη : 0 < η) :
    Tight p.law fun n W => (n : ℝ) ^ (1 - η) * earlierSize p j n W (h n W) := by
  simp only [earlierSize, Finset.mul_sum]
  apply Tight.sum
  intro a _
  exact ih (prior j a) a.isLt η hη

/-- An envelope with fixed polynomial growth yields a rate losing any small power of width. -/
private lemma column_rate_of_envelope {p : Tape} {h : Param p} (hm : SlowMax p)
    (hh : RootTight p h) (j : Fin p.K) (ih : ∀ k < j, ColumnRate p h (ansCol p k))
    {F : ∀ n, p.Draw n → Vec p.K → Vec n} (henv : HasEnvelope p j F) :
    ColumnRate p h F := by
  intro δ hδ
  obtain ⟨r, hr, C, _, d, hdet⟩ := henv
  let η := min (1 / 16 : ℝ) (δ / (2 * (d + 1)))
  -- The good-event envelope is n^(2η); its square still vanishes after division by √n.
  have hη : 0 < η := lt_min (by norm_num) (by positivity)
  have hη1 : η ≤ 1 / 16 := min_le_left ..
  have hηd : (2 * η) * (d : ℝ) ≤ δ := by
    have hle : η ≤ δ / (2 * (d + 1)) := min_le_right ..
    have := (le_div_iff₀ (by positivity)).mp hle
    nlinarith
  -- A single tight sum bounds all three sizes, without conditioning on the shift.
  have hgood := ((hm η hη).add hh).add (tight_earlier p h j ih hη)
  intro ε hε
  obtain ⟨B, htail⟩ := hgood ε hε
  refine ⟨C, ?_⟩
  have grow : Tendsto (fun n : ℕ => (n : ℝ) ^ η) atTop atTop := (tendsto_rpow_atTop hη).comp tendsto_natCast_atTop_atTop
  have decay (a : ℝ) (ha : a < 0) :
      Tendsto (fun n : ℕ => (n : ℝ) ^ a) atTop (𝓝 0) := by
    simpa [Function.comp_def] using (tendsto_rpow_neg_atTop (neg_pos.mpr ha)).comp tendsto_natCast_atTop_atTop
  have loc := (decay (2 * η - 1 / 2) (by linarith)).eventually_lt_const hr
  have small := (decay (4 * η - 1 / 2) (by linarith)).eventually_lt_const
    (show (0 : ℝ) < 1 / (p.K + 1 : ℝ) by positivity)
  filter_upwards [htail, eventually_ge_atTop 1, grow.eventually_ge_atTop B, loc, small]
    with n htail hn hB hloc hsmall
  apply (measure_mono ?_).trans htail
  intro W hbad
  by_contra hnot
  let N := (n : ℝ)
  have hN : 1 ≤ N := by
    dsimp [N]
    exact_mod_cast hn
  have hN0 : 0 < N := by linarith
  let t := N ^ (2 * η)
  have ht1 : 1 ≤ t := Real.one_le_rpow hN (by positivity)
  let v := h n W
  let S := baseSize p n W
  let E := earlierSize p j n W v
  change ¬ B < N ^ (-η) * S + Real.sqrt N * ‖v‖ + N ^ (1 - η) * E at hnot
  have hcap := (not_lt.mp hnot).trans hB
  have hS0 : 0 ≤ S := add_nonneg (norm_nonneg _) (norm_nonneg _)
  have hE0 : 0 ≤ E := Finset.sum_nonneg fun _ _ => Real.sqrt_nonneg _
  have hscaledS := mul_nonneg (Real.rpow_nonneg hN0.le (-η)) hS0
  have hscaledE := mul_nonneg (Real.rpow_nonneg hN0.le (1 - η)) hE0
  have hscaledV := mul_nonneg (Real.sqrt_nonneg N) (norm_nonneg v)
  have hcapS : N ^ (-η) * S ≤ N ^ η := by linarith
  have hcapE : N ^ (1 - η) * E ≤ N ^ η := by linarith
  have hroot : Real.sqrt N * ‖v‖ ≤ t := by
    apply le_trans _ (Real.rpow_le_rpow_of_exponent_le hN (show η ≤ 2 * η by linarith))
    linarith
  have hpow (a b : ℝ) : N ^ a * N ^ b = N ^ (a + b) := (Real.rpow_add hN0 ..).symm
  have henv := hdet W v t hn ht1 (by
    have := mul_le_mul_of_nonneg_left hcapS (Real.rpow_nonneg hN0.le η)
    rwa [← mul_assoc, hpow, add_neg_cancel, Real.rpow_zero, one_mul, hpow, ← two_mul] at this)
    hroot (by
      have := mul_le_mul_of_nonneg_left hcapE (Real.rpow_nonneg hN0.le η)
      rwa [← mul_assoc, hpow, add_sub_cancel, Real.rpow_one, hpow, ← two_mul] at this)
    (by
      apply lt_of_le_of_lt ((le_div_iff₀ (Real.sqrt_pos.mpr hN0)).mpr (by linarith : ‖v‖ * Real.sqrt N ≤ t))
      simpa only [t, Real.sqrt_eq_rpow, ← Real.rpow_sub hN0] using hloc)
    (by
      change (p.K + 1 : ℝ) * t ^ 2 / Real.sqrt N ≤ 1
      rw [mul_div_assoc, show t ^ 2 / Real.sqrt N = N ^ (4 * η - 1 / 2) by
        dsimp only [t]
        rw [← Real.rpow_mul_natCast hN0.le, Real.sqrt_eq_rpow, ← Real.rpow_sub hN0]
        congr 1
        push_cast
        ring]
      have := (lt_div_iff₀ (show 0 < (p.K + 1 : ℝ) by positivity)).mp hsmall
      linarith)
  let R := rms fun i => jetError (fun s => F n W s i) p.star v
  change N * R ≤ C * t ^ d at henv
  apply (show C < N ^ (1 - δ) * R from hbad).not_ge
  calc
    _ = N ^ (-δ) * (N * R) := by
      rw [sub_eq_add_neg, Real.rpow_add hN0, Real.rpow_one]
      ring
    _ ≤ N ^ (-δ) * (C * t ^ d) := mul_le_mul_of_nonneg_left henv (Real.rpow_nonneg hN0.le _)
    _ = C * N ^ (-δ + 2 * η * d) := by
      rw [mul_left_comm, ← Real.rpow_mul_natCast hN0.le, hpow]
    _ ≤ C * 1 := by
      gcongr
      exact Real.rpow_le_one_of_one_le_of_nonpos hN (by linarith)
    _ = C := mul_one _

/-- P420 Astra §2, weighted row Taylor induction (L, research); P423 fixes matrices, not moving inputs.
An earlier normalized error bounds its sup norm at a cost √n; localize the scalar parameter
and apply weighted C¹,¹ at the base row plus tangent, spending arbitrarily small powers of n. -/
lemma input_rate {p : Tape} {h : Param p} (hm : SlowMax p) (hh : RootTight p h)
    (ht : RowTaylor p.φ) (j : Fin p.K) (ih : ∀ k < j, ColumnRate p h (ansCol p k)) :
    ColumnRate p h (inputCol p j) :=
  column_rate_of_envelope hm hh j ih (input_envelope p j ht)
/-- The selected matrix in the query's orientation and normalization. -/
private def queryMatrix (p : Tape) (j : Fin p.K) (n : ℕ) (W : p.Draw n) :
    Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i l =>
    (if p.tr j then blk W (p.mat j) l i else blk W (p.mat j) i l) / Real.sqrt n

/-- The clamped query applies the same normalized matrix at every parameter. -/
private lemma ansCol_mulVec (p : Tape) (j : Fin p.K) (n : ℕ) (W : p.Draw n) (s : Vec p.K) :
    ansCol p j n W s =
      (queryMatrix p j n W).mulVec (inputCol p j n W s) := by
  let X : GenX.InMap := fun {k} => GenX.xM (n := k) (fun _ => 1) (p.clamp p.φ s) (p.clamp p.ψ s)
  have hprior (a : Fin j.val) : a.val < p.K := a.isLt.trans j.isLt
  have hx : GenX.xin X (GenX.gvarsT p.mat p.tr X n j.val W) j.val = inputCol p j n W s := by
    funext i
    rw [← GenX.xin_gvarsT_stage p.mat p.tr X (le_refl j.val) j.isLt.le W,
      GenX.xin_xM _ _ _ _ j.isLt.le]
    simp [Tape.clamp, inputCol, rows, X, hprior, Fin.castLE]
  funext i
  change GenX.gvarsT p.mat p.tr X n p.K W i j = _
  rw [GenX.gvarsT_colD p.mat p.tr X j.isLt W i, hx]
  unfold queryMatrix
  cases p.tr j <;> simp only [Bool.false_eq_true, ite_false, ite_true, Matrix.mulVec,
    dotProduct, Matrix.of_apply, Ops.linear_apply, Ops.linearT_apply, Finset.sum_mul] <;>
    exact Finset.sum_congr rfl fun _ _ => by ring

/-- A fixed linear query acts on the entire Taylor remainder. -/
private lemma matrix_jet (p : Tape) (j : Fin p.K) (n : ℕ) (W : p.Draw n) (s v : Vec p.K) :
    (fun i => jetError (fun t => ansCol p j n W t i) s v) =
      (queryMatrix p j n W).mulVec
          (fun i => jetError (fun t => inputCol p j n W t i) s v) := by
  let F := inputCol p j n W
  let A := queryMatrix p j n W
  let L : Vec n →L[ℝ] Vec n := A.mulVecLin.toContinuousLinearMap
  have hF (i : Fin n) : DifferentiableAt ℝ (fun t => F t i) s := by
    have hu : DifferentiableAt ℝ (fun t : Vec p.K => fun a : Fin j.val => t (prior j a)) s :=
      differentiableAt_pi.mpr fun a => differentiableAt_apply (prior j a) s
    have hz : DifferentiableAt ℝ (fun t => fun a : Fin j.val => rows p n W t i (prior j a)) s :=
      differentiableAt_pi.mpr fun a => row_diff p n W i (prior j a) s
    exact (slot_diff p.regφ _ _).comp s (hu.prodMk hz)
  have hjet (G : Vec p.K → Vec n)
      (hG : ∀ i, DifferentiableAt ℝ (fun t => G t i) s) :
      (fun i => jetError (fun t => G t i) s v) = G (s + v) - G s - fderiv ℝ G s v := by
    rw [fderiv_pi hG]
    funext i
    simp [jetError, deriv_basis]
  have hA : ansCol p j n W = L ∘ F := funext (ansCol_mulVec p j n W)
  have hLF : DifferentiableAt ℝ (L ∘ F) s :=
    L.differentiableAt.comp s (differentiableAt_pi.mpr hF)
  have hLF' := differentiableAt_pi.mp hLF
  rw [hA, hjet (L ∘ F) hLF', hjet F hF,
    fderiv_comp s L.differentiableAt (differentiableAt_pi.mpr hF), L.fderiv]
  change L (F (s + v)) - L (F s) - L (fderiv ℝ F s v) = L _
  simp only [map_sub]

/-- P420 Astra §2, matrix Taylor induction (S); P422 never skips a live zero pivot.
The remainder of a linear query is the very same initial matrix (or transpose) on the input
remainder; apply Stab.opNormBoundC_eight, also for the transposed normalized matrix. -/
lemma matrix_rate {p : Tape} {h : Param p} (j : Fin p.K)
    (hin : ColumnRate p h (inputCol p j)) : ColumnRate p h (ansCol p j) := by
  intro δ hδ ε hε
  obtain ⟨B, hB⟩ := (hin δ hδ).const_mul (a := 8) (by norm_num)
    (ε / 2) (ENNReal.half_pos hε.ne')
  have hop := ENNReal.tendsto_nhds_zero.1 (Stab.opNormBoundC_eight p.M (p.mat j))
    (ε / 2) (ENNReal.half_pos hε.ne')
  refine ⟨B, ?_⟩
  filter_upwards [hB, hop] with n hn hop
  refine (measure_mono (t := _ ∪ _) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add hn hop).trans (ENNReal.add_halves ε).le))
  intro W hbad
  by_contra hgood
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt, not_not] at hgood
  obtain ⟨hin, hW⟩ := hgood
  let x := fun i => jetError (fun t => inputCol p j n W t i) p.star (h n W)
  let A := queryMatrix p j n W
  have hnorm : Stab.OpNormLe A 8 := by
    change Stab.OpNormLe (fun i l => blk W (p.mat j) i l / Real.sqrt n) 8 at hW
    cases hb : p.tr j
    · simp only [A, queryMatrix, hb, Bool.false_eq_true, ite_false]
      exact hW
    · simp only [A, queryMatrix, hb, ite_true]
      exact Stab.opNormLe_transpose hW
  have hms : Stab.ms (A.mulVec x) ≤ 8 ^ 2 * Stab.ms x := by
    unfold Stab.ms
    rw [mul_div_assoc']
    exact div_le_div_of_nonneg_right (hnorm x) (Nat.cast_nonneg n)
  have hrms : rms (A.mulVec x) ≤ 8 * rms x := by
    calc
      _ ≤ Real.sqrt (8 ^ 2 * Stab.ms x) := Real.sqrt_le_sqrt hms
      _ = _ := by rw [Real.sqrt_mul (by positivity), Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 8)]
  change B < (n : ℝ) ^ (1 - δ) *
    rms (fun i => jetError (fun t => ansCol p j n W t i) p.star (h n W)) at hbad
  rw [matrix_jet] at hbad
  change _ < (n : ℝ) ^ (1 - δ) * rms (A.mulVec x) at hbad
  change 8 * ((n : ℝ) ^ (1 - δ) * rms x) ≤ B at hin
  exact hbad.not_ge (calc
    _ ≤ (n : ℝ) ^ (1 - δ) * (8 * rms x) := mul_le_mul_of_nonneg_left hrms (by positivity)
    _ = _ := mul_left_comm ..
    _ ≤ B := hin)

private def readoutCol (p : Tape) (j : Fin p.K) (n : ℕ) (W : p.Draw n)
    (s : Vec p.K) : Vec n :=
  fun i => Function.uncurry (p.ψ j) (arguments p j n W i s)

private lemma atParam_eq_average (p : Tape) (n : ℕ) (W : p.Draw n) (j : Fin p.K)
    (s : Vec p.K) :
    p.atParam n W s j = (∑ i, readoutCol p j n W s i) / n := by
  unfold Tape.atParam
  rw [GenX.momF_eq, dite_eq_left j.isLt.le]
  simp [Tape.clamp, readoutCol, arguments, rows, Function.uncurry,
    fun a : Fin j.val => a.isLt.trans j.isLt]
  rfl

/-- At fixed matrices the derivative passes through the empirical average. -/
private lemma average_jet (p : Tape) (n : ℕ) (W : p.Draw n) (j : Fin p.K)
    (s v : Vec p.K) :
    jetError (fun t => p.atParam n W t j) s v =
      (∑ i, jetError (fun t => readoutCol p j n W t i) s v) / n := by
  let F (i : Fin n) (t : Vec p.K) := readoutCol p j n W t i
  have hF (i : Fin n) : DifferentiableAt ℝ (F i) s :=
    (slot_diff p.regψ j _).comp s (arguments_diff p j n W i s)
  have he : (fun t => p.atParam n W t j) = fun t => (∑ i, F i t) * (n : ℝ)⁻¹ :=
    funext fun t => (atParam_eq_average p n W j t).trans (div_eq_mul_inv ..)
  have hs := HasFDerivAt.fun_sum (u := Finset.univ) (fun i _ => (hF i).hasFDerivAt)
  rw [he, jetError, deriv_basis, (hs.mul_const ((n : ℝ)⁻¹)).fderiv]
  simp only [smul_apply, smul_eq_mul, sum_apply,
    jetError, deriv_basis, Finset.sum_sub_distrib, div_eq_mul_inv]
  change (∑ i, F i (s + v)) * _ - (∑ i, F i s) * _ -
    _ * (∑ i, fderiv ℝ (F i) s v) = _
  ring

private lemma abs_average_le_rms {n : ℕ} (u : Vec n) :
    |(∑ i, u i) / n| ≤ rms u := by
  rcases n.eq_zero_or_pos with rfl | hn
  · simp
  apply Real.le_sqrt_of_sq_le
  have h := Stab.avg_mul_sq_le u (fun _ => 1)
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  simpa [Stab.ms, hn', sq_abs] using h

/-- P420 Astra §2, averaged Taylor remainder (M); initialization-dependent h is allowed.
Use weighted Taylor on ψ with all column remainders and average the result via Cauchy–Schwarz.
This controls the actual error, stronger than VectorDelta's distributional delta theorem. -/
lemma average_error {p : Tape} {h : Param p} (hm : SlowMax p) (hh : RootTight p h)
    (ht : RowTaylor p.ψ) (hcol : ∀ j, ColumnRate p h (ansCol p j)) :
    InProbTo p.law (fun n W => Real.sqrt n *
      ‖p.atParam n W (p.star + h n W) - p.fixed n W - mv (jac p n W) (h n W)‖) 0 := by
  let R (j : Fin p.K) (n : ℕ) (W : p.Draw n) := rms fun i =>
    jetError (fun t => readoutCol p j n W t i) p.star (h n W)
  have hr (j : Fin p.K) : ColumnRate p h (readoutCol p j) :=
    column_rate_of_envelope hm hh j (fun k _ => hcol k)
      (slot_envelope p j p.regψ ht (fun n W i s v _ => slot_jet_bound p p.regψ j n W i s v))
  have htight : Tight p.law fun n W => (n : ℝ) ^ (3 / 4 : ℝ) * ∑ j, R j n W := by
    simp only [Finset.mul_sum]
    apply Tight.sum
    intro j _
    simpa only [R, jetError, show (1 : ℝ) - 1 / 4 = 3 / 4 by norm_num] using hr j (1 / 4) (by norm_num)
  let E (n : ℕ) (W : p.Draw n) :=
    p.atParam n W (p.star + h n W) - p.fixed n W - mv (jac p n W) (h n W)
  have hnorm (n : ℕ) (W : p.Draw n) : ‖E n W‖ ≤ ∑ j, R j n W := by
    apply (pi_norm_le_iff_of_nonneg (Finset.sum_nonneg fun _ _ => Real.sqrt_nonneg _)).mpr
    intro j
    rw [Real.norm_eq_abs]
    change |jetError (fun t => p.atParam n W t j) p.star (h n W)| ≤ _
    rw [average_jet]
    exact (abs_average_le_rms _).trans
      (Finset.single_le_sum (f := fun k => R k n W) (fun _ _ => Real.sqrt_nonneg _) (Finset.mem_univ j))
  intro ε hε
  simp only [sub_zero, abs_of_nonneg (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _))]
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  obtain ⟨B, hB⟩ := htight δ hδ
  have hd : Tendsto (fun n : ℕ => (n : ℝ) ^ (-(1 / 4 : ℝ)) * B) atTop (𝓝 0) := by
    simpa using ((tendsto_rpow_neg_atTop (by norm_num : (0 : ℝ) < 1 / 4)).comp
      tendsto_natCast_atTop_atTop).mul_const B
  filter_upwards [hB, eventually_ge_atTop 1, hd.eventually_lt_const hε] with n hnB hn hsmall
  apply (measure_mono ?_).trans hnB
  intro W hW
  by_contra hw
  have hN : 0 < (n : ℝ) := by exact_mod_cast (show 0 < n by omega)
  apply (not_lt_of_ge (show ε ≤ Real.sqrt n * ‖E n W‖ from hW))
  calc
    _ ≤ Real.sqrt n * ∑ j, R j n W := mul_le_mul_of_nonneg_left (hnorm n W) (Real.sqrt_nonneg _)
    _ = (n : ℝ) ^ (-(1 / 4 : ℝ)) * ((n : ℝ) ^ (3 / 4 : ℝ) * ∑ j, R j n W) := by
      rw [← mul_assoc, ← Real.rpow_add hN, Real.sqrt_eq_rpow]
      norm_num
    _ ≤ (n : ℝ) ^ (-(1 / 4 : ℝ)) * B :=
      mul_le_mul_of_nonneg_left (not_lt.mp hw) (Real.rpow_nonneg hN.le _)
    _ < ε := hsmall

def Responds (p : Tape) (D : Mat p.K) : Prop :=
  ∀ h : Param p, RootTight p h → InProbTo p.law (fun n W => Real.sqrt n *
    ‖p.atParam n W (p.star + h n W) - p.fixed n W - mv D (h n W)‖) 0

/-- Nonnegative errors have only an upper tail. -/
private lemma inProbTo_zero_iff_toZeroAbove {p : Tape} {X : ∀ n, p.Draw n → ℝ}
    (hX : ∀ n W, 0 ≤ X n W) : InProbTo p.law X 0 ↔ GenX.ToZeroAbove X p.law := by
  simp only [InProbTo, GenX.ToZeroAbove, sub_zero,
    show ∀ n W, |X n W| = X n W from fun n W => abs_of_nonneg (hX n W)]

/-- P420 Astra §2, Slutsky on tangent coefficients (S); P423 fixed-matrix derivative.
An o_p(1) Jacobian error times a tight rescaled shift vanishes jointly;
no independent copy of the Jacobian or shift is introduced. -/
lemma replace_jac {p : Tape} {D : Mat p.K} (hD : JacLimit p D)
    {h : Param p} (hh : RootTight p h)
    (he : InProbTo p.law (fun n W => Real.sqrt n *
      ‖p.atParam n W (p.star + h n W) - p.fixed n W - mv (jac p n W) (h n W)‖) 0) :
    InProbTo p.law (fun n W => Real.sqrt n *
      ‖p.atParam n W (p.star + h n W) - p.fixed n W - mv D (h n W)‖) 0 := by
  let J := jac p
  let Δ := fun n W => ∑ j, ∑ a, |J n W j a - D j a|
  have hΔ (n : ℕ) (W : p.Draw n) : 0 ≤ Δ n W := by
    dsimp [Δ]
    positivity
  have hentry (j a : Fin p.K) : CvP p.law (fun n W => |J n W j a - D j a|) 0 := by
    have hja : CvP p.law (fun n W => J n W j a) (D j a) := hD.2 j a
    simpa only [sub_self, abs_zero] using
      hja.comp (fun z => |z - D j a|) (continuous_abs.comp (continuous_id.sub continuous_const)).continuousAt
  have hsum : CvP p.law Δ 0 := by
    simpa only [Finset.sum_const_zero] using
      CvP.finset_sum Finset.univ (fun j _ => CvP.finset_sum Finset.univ (fun a _ => hentry j a))
  have hz := (inProbTo_zero_iff_toZeroAbove hΔ).mp hsum
  let E := fun n W => p.atParam n W (p.star + h n W) - p.fixed n W
  let err := fun (n : ℕ) W => Real.sqrt n * ‖E n W - mv (J n W) (h n W)‖
  have hnonneg (n : ℕ) (W : p.Draw n) : 0 ≤ err n W :=
    mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _)
  have herr := (inProbTo_zero_iff_toZeroAbove hnonneg).mp he
  have htotal := GenX.toZeroAbove_add herr (GenX.toZeroAbove_mul_bdd hz hΔ hh)
  change InProbTo p.law (fun n W => Real.sqrt n * ‖E n W - mv D (h n W)‖) 0
  refine (inProbTo_zero_iff_toZeroAbove (fun _ _ =>
    mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _))).mpr ?_
  intro ε hε
  refine Stab.tendsto_measure_zero_of_subset' (fun n W hW => ?_) (htotal ε hε)
  have hle : ‖E n W - mv D (h n W)‖ ≤ ‖E n W - mv (J n W) (h n W)‖ + Δ n W * ‖h n W‖ := by
    calc
      _ ≤ ‖E n W - mv (J n W) (h n W)‖ + ‖mv (J n W) (h n W) - mv D (h n W)‖ := by
        simpa only [dist_eq_norm] using dist_triangle (E n W) (mv (J n W) (h n W)) (mv D (h n W))
      _ ≤ _ := by
        apply add_le_add_right
        exact (congrArg norm (mv_sub_left (J n W) D (h n W))).le.trans
          (norm_mv_le (fun j a => J n W j a - D j a) (h n W))
  have hW' : ε ≤ Real.sqrt n * ‖E n W - mv D (h n W)‖ := hW
  apply hW'.trans
  calc
    _ ≤ Real.sqrt n * (‖E n W - mv (J n W) (h n W)‖ + Δ n W * ‖h n W‖) :=
      mul_le_mul_of_nonneg_left hle (Real.sqrt_nonneg _)
    _ = _ := by
      dsimp [err]
      ring

def Causal (p : Tape) : Prop :=
  (∀ n W j (s t : Vec p.K), (∀ a < j, s a = t a) → p.atParam n W s j = p.atParam n W t j) ∧
  (∀ n W, p.live n W = p.atParam n W (p.live n W))

private lemma moment_at_stage (p : Tape) (n : ℕ) (W : p.Draw n) (X : GenX.InMap)
    (ψ : Slot) {k l b : ℕ} (hkl : k ≤ l) (hb : b ≤ k) :
    GenX.momF ψ (GenX.gvarsT p.mat p.tr X n l W) b =
      GenX.momF ψ (GenX.gvarsT p.mat p.tr X n k W) b := by
  rw [← GenX.momF_restrict ψ _ hkl b hb, GenX.gvarsT_restrictD]

/-- Queries that agree on the reference prefixes produce the same execution. -/
private lemma prefix_eq_of_queries (p : Tape) (n : ℕ) (W : p.Draw n)
    (X Y : GenX.InMap) (l : ℕ)
    (h : ∀ k < l, GenX.xin X (GenX.gvarsT p.mat p.tr Y n k W) k =
      GenX.xin Y (GenX.gvarsT p.mat p.tr Y n k W) k) :
    GenX.gvarsT p.mat p.tr X n l W = GenX.gvarsT p.mat p.tr Y n l W := by
  induction l with
  | zero => rfl
  | succ k ih =>
    have hk := ih (fun a ha => h a (ha.trans (Nat.lt_succ_self k)))
    simp only [GenX.gvarsT, hk, h k (Nat.lt_succ_self k)]

/-- P420 Astra scalar recursion before (7) (M); no pivot assumption.
Restrict momF and gvarsT to each chronological prefix; replaying the executed scalar
values as parameters reproduces exactly the same columns and moments on W. -/
lemma causal (p : Tape) : Causal p := by
  let X (s : Vec p.K) : GenX.InMap := GenX.xM (fun _ => 1) (p.clamp p.φ s) (p.clamp p.ψ s)
  let Y : GenX.InMap := GenX.xM (fun _ => 1) p.φ p.ψ
  constructor
  · intro n W j s t hst
    have hc (k : ℕ) (hk : k ≤ j.val) (f : Slot) (u v z : Vec k) :
        p.clamp f s k u z = p.clamp f t k v z := by
      unfold Tape.clamp
      congr 1
      funext a
      have ha := a.isLt.trans_le hk
      rw [dite_eq_left (ha.trans j.isLt), dite_eq_left (ha.trans j.isLt)]
      exact hst _ ha
    have hprefix := prefix_eq_of_queries p n W (X s) (X t) j fun k hk => by
      funext i
      dsimp only [X]
      rw [GenX.xin_xM _ _ _ _ le_rfl, GenX.xin_xM _ _ _ _ le_rfl]
      simp only [one_mul]
      exact hc k hk.le p.φ _ _ _
    change GenX.momF (p.clamp p.ψ s) (GenX.gvarsT p.mat p.tr (X s) n p.K W) j =
      GenX.momF (p.clamp p.ψ t) (GenX.gvarsT p.mat p.tr (X t) n p.K W) j
    rw [moment_at_stage p n W (X s) _ j.isLt.le le_rfl,
      moment_at_stage p n W (X t) _ j.isLt.le le_rfl, hprefix,
      GenX.momF_eq, GenX.momF_eq, dite_eq_left le_rfl, dite_eq_left le_rfl]
    congr 1
    exact Finset.sum_congr rfl fun i _ => hc j le_rfl p.ψ _ _ _
  · intro n W
    let s := p.live n W
    have hm (k : ℕ) (hk : k ≤ p.K) :
        (fun a : Fin k => GenX.momF p.ψ (GenX.gvarsT p.mat p.tr Y n k W) a) =
          fun a => if ha : a.val < p.K then s ⟨a.val, ha⟩ else 0 := by
      funext a
      rw [dite_eq_left (a.isLt.trans_le hk)]
      exact (moment_at_stage p n W Y p.ψ hk a.isLt.le).symm
    have hp := prefix_eq_of_queries p n W (X s) Y p.K fun k hk => by
      funext i
      dsimp only [X, Y]
      rw [GenX.xin_xM _ _ _ _ le_rfl, GenX.xin_xM _ _ _ _ le_rfl]
      simp only [Tape.clamp, one_mul]
      rw [hm k hk.le]
    funext j
    change GenX.momF p.ψ (GenX.gvarsT p.mat p.tr Y n p.K W) j =
      GenX.momF (p.clamp p.ψ s) (GenX.gvarsT p.mat p.tr (X s) n p.K W) j
    rw [hp, moment_at_stage p n W Y p.ψ j.isLt.le le_rfl,
      moment_at_stage p n W Y (p.clamp p.ψ s) j.isLt.le le_rfl,
      GenX.momF_eq, GenX.momF_eq, dite_eq_left le_rfl, dite_eq_left le_rfl]
    simp only [Tape.clamp, hm j j.isLt.le]

local instance (p : Tape) (n : ℕ) : IsProbabilityMeasure (p.law n) := by
  unfold Tape.law
  infer_instance

private lemma continuous_mv {k : ℕ} (R : Mat k) : Continuous (mv R) :=
  continuous_const.matrix_mulVec continuous_id

/-- View the Gaussian test limit on the standard Gaussian sample space. -/
private lemma inLawTo_gaussLaw_iff {p : Tape} {v : Param p} {R : Mat p.K} :
    InLawTo p.law v (gaussLaw R) ↔
      TendstoInDistribution v atTop (mv R) p.law (stdG (Fin p.K)) := by
  have hm := (continuous_mv R).measurable.aemeasurable (μ := stdG (Fin p.K))
  have hi (g : Vec p.K → ℝ) (hg : Continuous g) :
      (∫ x, g x ∂gaussLaw R) = ∫ ξ, g (mv R ξ) ∂stdG (Fin p.K) :=
    integral_map hm hg.aestronglyMeasurable
  constructor
  · intro ⟨hv, ht⟩
    apply (tendstoInDistribution_iff_forall_integral_rclike_tendsto ℝ hv hm).2
    intro g
    rw [← hi g g.continuous]
    exact ht g g.continuous ⟨‖g‖, fun x => by
      simpa only [Real.norm_eq_abs] using g.norm_coe_le_norm x⟩
  · intro h
    refine ⟨h.forall_aemeasurable, ?_⟩
    intro g hg ⟨C, hC⟩
    let f : BoundedContinuousFunction (Vec p.K) ℝ := BoundedContinuousFunction.mkOfBound ⟨g, hg⟩ (C + C)
      (fun x y => (Real.dist_eq _ _).trans_le ((abs_sub _ _).trans (add_le_add (hC x) (hC y))))
    rw [hi g hg]
    exact (tendstoInDistribution_iff_forall_integral_rclike_tendsto ℝ
      h.forall_aemeasurable hm).1 h f

/-- Closed norm tails of the limiting law control the eventual tails of the sequence. -/
private lemma tight_of_gaussLaw {p : Tape} {v : Param p} {R : Mat p.K}
    (h : InLawTo p.law v (gaussLaw R)) : Tight p.law (fun n W => ‖v n W‖) := by
  have hw := inLawTo_gaussLaw_iff.mp h
  let E (j : ℕ) : Set (Vec p.K) := {x | (j : ℝ) ≤ ‖x‖}
  have hclosed (j : ℕ) : IsClosed (E j) := isClosed_le continuous_const continuous_norm
  have hanti : Antitone E := fun i j hij x hx => (Nat.cast_le.mpr hij : (i : ℝ) ≤ j).trans hx
  have hempty : (⋂ j, E j) = ∅ := by
    ext x
    simp only [Set.mem_iInter, E, Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false]
    intro hx
    obtain ⟨j, hj⟩ := exists_nat_gt ‖x‖
    exact (not_le_of_gt hj) (hx j)
  let ν := (stdG (Fin p.K)).map (mv R)
  have : IsProbabilityMeasure ν := by
    dsimp only [ν]
    infer_instance
  have ht := tendsto_measure_iInter_atTop (μ := ν)
    (fun j => (hclosed j).measurableSet.nullMeasurableSet) hanti ⟨0, measure_ne_top _ _⟩
  rw [hempty, measure_empty] at ht
  intro δ hδ
  obtain ⟨j, hj⟩ := (ht.eventually (gt_mem_nhds hδ)).exists
  have hls := ProbabilityMeasure.limsup_measure_closed_le_of_tendsto hw.tendsto (hclosed j)
  have hev : ∀ᶠ n in atTop, (p.law n).map (v n) (E j) < δ :=
    eventually_lt_of_limsup_lt (hls.trans_lt hj)
  refine ⟨j, hev.mono fun n hn => ?_⟩
  rw [Measure.map_apply_of_aemeasurable (h.1 n) (hclosed j).measurableSet] at hn
  exact (measure_mono (fun W (hW : (j : ℝ) < ‖v n W‖) => hW.le)).trans hn.le

private lemma rootTight_of_coordinates {p : Tape} {h : Param p}
    (hh : ∀ a, Tight p.law (fun n W => Real.sqrt n * |h n W a|)) : RootTight p h := by
  have hs := Tight.sum Finset.univ (fun a _ => hh a)
  refine Tight.mono (Eventually.of_forall fun n W => ?_) hs
  rw [← Real.norm_of_nonneg (Real.sqrt_nonneg n), ← norm_smul]
  refine (pi_norm_le_iff_of_nonneg (Finset.sum_nonneg fun a _ => by positivity)).2 fun a => ?_
  simpa only [Pi.smul_apply, norm_smul, Real.norm_eq_abs,
    abs_of_nonneg (Real.sqrt_nonneg n)] using
    (Finset.single_le_sum (f := fun b => Real.sqrt n * |h n W b|)
      (fun b _ => by positivity) (Finset.mem_univ a))

/-- P420 Astra (7), tightness bootstrap (M); no independence hypothesis.
Use zero-padded shifts supported below j and induction on j, starting with tight frozen noise.
Causality makes the j-th response unchanged by the padding. -/
lemma live_tight {p : Tape} {R D : Mat p.K} (hc : Causal p) (hr : Responds p D)
    (hf : InLawTo p.law (p.fine p.fixed) (gaussLaw R)) :
    RootTight p (fun n W => p.live n W - p.star) := by
  let u : Param p := fun n W => p.live n W - p.star
  have hfixed := tight_of_gaussLaw hf
  suffices hu : ∀ j, Tight p.law (fun n W => Real.sqrt n * |u n W j|) by
    exact rootTight_of_coordinates hu
  intro j
  induction j using WellFoundedLT.induction with
  | _ j ih =>
    let h : Param p := fun n W a => if a < j then u n W a else 0
    have hh : RootTight p h := rootTight_of_coordinates fun a => by
      by_cases ha : a < j
      · simpa only [h, ite_eq_left ha] using ih a ha
      · simpa only [h, ite_eq_right ha, abs_zero, mul_zero] using
          (tight_const (μ := p.law) 0)
    let e : Param p := fun n W =>
      p.atParam n W (p.star + h n W) - p.fixed n W - mv D (h n W)
    have hprob : InProbTo p.law (fun n W => Real.sqrt n * ‖e n W‖) 0 := hr h hh
    have herr : Tight p.law (fun n W => Real.sqrt n * ‖e n W‖) := by
      intro δ hδ
      refine ⟨1, ?_⟩
      filter_upwards [(tendsto_order.1 (hprob 1 one_pos)).2 δ hδ] with n hn
      refine (measure_mono fun W (hW : 1 < Real.sqrt n * ‖e n W‖) => ?_).trans hn.le
      simpa only [Set.mem_ofPred_eq, sub_zero, abs_of_nonneg (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _))]
        using hW.le
    let C : ℝ := ∑ a, |D j a|
    have hC : 0 ≤ C := Finset.sum_nonneg fun _ _ => abs_nonneg _
    refine Tight.mono (Eventually.of_forall fun n W => ?_) ((hfixed.add (hh.const_mul hC)).add herr)
    have hread : p.atParam n W (p.star + h n W) j = p.live n W j := by
      rw [hc.1 n W j _ (p.live n W), ← hc.2 n W]
      intro a ha
      simp only [Pi.add_apply, h, ite_eq_left ha, u, Pi.sub_apply]
      ring
    have hlinear : |mv D (h n W) j| ≤ C * ‖h n W‖ := by
      unfold mv C
      rw [Finset.sum_mul]
      refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun a _ => ?_)
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (norm_le_pi_norm (h n W) a) (abs_nonneg _)
    have hcoord : u n W j =
        (p.fixed n W j - p.star j) + mv D (h n W) j + e n W j := by
      simp only [e, Pi.sub_apply, hread, u]
      ring
    calc
      Real.sqrt n * |u n W j| ≤
          Real.sqrt n * (|p.fixed n W j - p.star j| + |mv D (h n W) j| + |e n W j|) := by
        rw [hcoord]
        exact mul_le_mul_of_nonneg_left
          ((abs_add_le _ _).trans (add_le_add_left (abs_add_le _ _) _)) (Real.sqrt_nonneg _)
      _ ≤ ‖p.fine p.fixed n W‖ + C * (Real.sqrt n * ‖h n W‖) + Real.sqrt n * ‖e n W‖ := by
        rw [mul_add, mul_add, mul_left_comm C]
        refine add_le_add (add_le_add ?_ (mul_le_mul_of_nonneg_left hlinear (Real.sqrt_nonneg _)))
          (mul_le_mul_of_nonneg_left (norm_le_pi_norm (e n W) j) (Real.sqrt_nonneg _))
        simpa only [Real.norm_eq_abs, Tape.fine, abs_mul, abs_of_nonneg (Real.sqrt_nonneg n)] using
          norm_le_pi_norm (p.fine p.fixed n W) j

/-- The inverse of 1-D for a strictly lower triangular D (empty matrix allowed). -/
def resolve {k : ℕ} (D : Mat k) : Mat k := ∑ j : Fin k, D ^ (j : ℕ)

/-- Each multiplication by a strict lower triangle shifts the possible support down one row. -/
private lemma resolve_mul_one_sub {k : ℕ} (D : Mat k)
    (hD : ∀ i j, i ≤ j → D i j = 0) : resolve D * (1 - D) = 1 := by
  have hpow (m : ℕ) (i j : Fin k) (hij : i.val < j.val + m) : (D ^ m) i j = 0 := by
    induction m generalizing i j with
    | zero =>
      have hne : i ≠ j := by
        rintro rfl
        simp at hij
      rw [pow_zero, Matrix.one_apply_ne hne]
    | succ m ih =>
      rw [pow_succ, Matrix.mul_apply]
      apply Finset.sum_eq_zero
      intro a _
      by_cases ha : i.val < a.val + m
      · rw [ih i a ha, zero_mul]
      · have haj : a ≤ j := by
          change a.val ≤ j.val
          omega
        rw [hD a j haj, mul_zero]
  have hnil : D ^ k = 0 := by
    ext i j
    exact hpow k i j (by omega)
  rw [resolve, Fin.sum_univ_eq_sum_range (fun m => D ^ m), geom_sum_mul_neg, hnil, sub_zero]

/-- P420 Astra (7), triangular substitution (M); keep the joint field.
Apply the same-W Taylor formula at the live shift. Since D^K = 0, the finite geometric
sum sends the centered frozen vector to the centered live vector up to o_p(1). -/
lemma feedback_error {p : Tape} {D : Mat p.K} (hD : JacLimit p D) (hc : Causal p)
    (hr : Responds p D) (ht : RootTight p (fun n W => p.live n W - p.star)) :
    InProbTo p.law (fun n W =>
      ‖p.fine p.live n W - mv (resolve D) (p.fine p.fixed n W)‖) 0 := by
  let X := p.fine p.fixed
  let Y := p.fine p.live
  let e : Param p := fun n W => Y n W - X n W - mv D (Y n W)
  have he (n : ℕ) (W : p.Draw n) :
      e n W = Real.sqrt n • (p.live n W - p.fixed n W - mv D (p.live n W - p.star)) := by
    change Real.sqrt n • (p.live n W - p.star) - Real.sqrt n • (p.fixed n W - p.star) -
      D.mulVec (Real.sqrt n • (p.live n W - p.star)) =
      Real.sqrt n • (p.live n W - p.fixed n W - D.mulVec (p.live n W - p.star))
    rw [Matrix.mulVec_smul, ← smul_sub, ← smul_sub, sub_sub_sub_cancel_right]
  have hprob : InProbTo p.law (fun n W => ‖e n W‖) 0 := by
    have h := hr (fun n W => p.live n W - p.star) ht
    have hshift (n : ℕ) (W : p.Draw n) :
        p.star + (p.live n W - p.star) = p.live n W := by abel
    simpa only [hshift, ← hc.2, he, norm_smul,
      Real.norm_of_nonneg (Real.sqrt_nonneg _)] using h
  have hid (n : ℕ) (W : p.Draw n) :
      mv (resolve D) (e n W) = Y n W - mv (resolve D) (X n W) := by
    change (resolve D).mulVec (Y n W - X n W - D.mulVec (Y n W)) =
      Y n W - (resolve D).mulVec (X n W)
    have hsplit : Y n W - X n W - D.mulVec (Y n W) = (1 - D).mulVec (Y n W) - X n W := by
      rw [Matrix.sub_mulVec, Matrix.one_mulVec]
      abel
    rw [hsplit, Matrix.mulVec_sub, Matrix.mulVec_mulVec, resolve_mul_one_sub D hD.1,
      Matrix.one_mulVec]
  have hnonneg (n : ℕ) (W : p.Draw n) : 0 ≤ ‖e n W‖ := norm_nonneg _
  apply (inProbTo_zero_iff_toZeroAbove (fun _ _ => norm_nonneg _)).mpr
  refine GenX.toZeroAbove_of_le ((inProbTo_zero_iff_toZeroAbove hnonneg).mp hprob) hnonneg
    (∑ i, ∑ j, |resolve D i j|) (fun n W => ?_)
  change ‖Y n W - mv (resolve D) (X n W)‖ ≤ _
  rw [← hid n W]
  exact norm_mv_le (resolve D) (e n W)

private lemma measurable_regular {f : Slot} (hf : Regular f) (k : ℕ) :
    Measurable (Function.uncurry (f k)) := by
  apply Continuous.measurable
  apply continuous_iff_continuousAt.2
  intro x
  obtain ⟨r, hr, C, q, h⟩ := hf k x.1
  have hx : ‖x.1 - x.1‖ < r := by simpa only [sub_self, norm_zero] using hr
  exact (h x x hx hx).1.continuousAt

/-- Measurable slots give measurable readouts after executing the whole tape. -/
private lemma measurable_readouts (p : Tape) {φ ψ : Slot}
    (hφ : ∀ k, Measurable (Function.uncurry (φ k)))
    (hψ : ∀ k, Measurable (Function.uncurry (ψ k))) (n : ℕ) :
    Measurable (fun (W : p.Draw n) (j : Fin p.K) =>
      GenX.momF ψ (GenX.gvarsT p.mat p.tr (GenX.xM (fun _ => 1) φ ψ) n p.K W) j) := by
  refine measurable_pi_iff.2 fun j => (GenX.measurable_momF_of_meas hψ j).comp ?_
  exact GenX.measurable_gvarsTM p.mat p.tr _ (GenX.meas_xM_of_meas _ hφ hψ) p.K

private lemma measurable_fine {p : Tape} {v : Param p} {n : ℕ} (hv : Measurable (v n)) :
    Measurable (p.fine v n) :=
  measurable_pi_iff.2 fun j =>
    (((measurable_pi_apply j).comp hv).sub_const (p.star j)).const_mul (Real.sqrt n)

/-- P420 Astra (7), pushforward and Slutsky (M); singular covariance allowed.
Use the varying-space Slutsky theorem in VectorDelta, the bounded-continuous-test bridge,
and gaussLaw's linear image formula, checking live measurability by program recursion. -/
lemma feedback_law {p : Tape} {R L : Mat p.K}
    (hf : InLawTo p.law (p.fine p.fixed) (gaussLaw R))
    (he : InProbTo p.law (fun n W => ‖p.fine p.live n W - mv L (p.fine p.fixed n W)‖) 0) :
    InLawTo p.law (p.fine p.live) (gaussLaw (L * R)) := by
  have hmLive (n : ℕ) : Measurable (p.fine p.live n) :=
    measurable_fine (measurable_readouts p (measurable_regular p.regφ) (measurable_regular p.regψ) n)
  have hclamp {f : Slot} (hf : Regular f) (k : ℕ) :
      Measurable (Function.uncurry (p.clamp f p.star k)) :=
    (measurable_regular hf k).comp (measurable_const.prodMk measurable_snd)
  have hmFixed (n : ℕ) : Measurable (p.fine p.fixed n) :=
    measurable_fine (measurable_readouts p (hclamp p.regφ) (hclamp p.regψ) n)
  let e : Param p := fun n W => p.fine p.live n W - mv L (p.fine p.fixed n W)
  have hm (n : ℕ) : Measurable (e n) :=
    (hmLive n).sub ((continuous_mv L).measurable.comp (hmFixed n))
  have hzero : CLT.CvPDist p.law e 0 := by
    intro ε hε
    simpa only [dist_zero_right, sub_zero, abs_norm, e] using he ε hε
  have hs := CLT.varying_continuous_comp_prodMk_cvpDist (inLawTo_gaussLaw_iff.mp hf) hm hzero
    (g := fun z : Vec p.K × Vec p.K => mv L z.1 + z.2)
    (((continuous_mv L).comp continuous_fst).add continuous_snd)
  have hjoin (n : ℕ) (W : p.Draw n) : mv L (p.fine p.fixed n W) + e n W = p.fine p.live n W := by
    dsimp only [e]
    abel
  have hlim (ξ : Vec p.K) : mv L (mv R ξ) = mv (L * R) ξ :=
    Matrix.mulVec_mulVec ξ L R
  apply inLawTo_gaussLaw_iff.mpr
  simpa only [hjoin, add_zero, hlim] using hs

end Restoration
open Restoration

/-- P420 Astra §2 (7), scalar restoration (S, assembly).
Differentiate the executed scalar response, never a pseudoinverse at a rank change;
apply the triangular transform to the single, joint frozen Gaussian. -/
theorem live_clt (p : Tape) : ∃ R, InLawTo p.law (p.fine p.live) (gaussLaw R) := by
  obtain ⟨R, hf⟩ := fixed_clt p
  obtain ⟨d, hd⟩ := encode_tangent p
  obtain ⟨Z, hg⟩ := dual_good d
  obtain ⟨D, hD⟩ := tangent_lln hd hg
  have hm := tangent_max hd hg
  have hr : Responds p D := by
    intro h hh
    have hc : ∀ j, ColumnRate p h (ansCol p j) := by
      intro j
      induction j using WellFoundedLT.induction with
      | _ j ih => exact matrix_rate j (input_rate hm hh (weighted_taylor p.regφ) j ih)
    exact replace_jac hD hh (average_error hm hh (weighted_taylor p.regψ) hc)
  have hc := causal p
  exact ⟨_, feedback_law hf (feedback_error hD hc hr (live_tight hc hr hf))⟩

end TensorEngine.TopKLimit.B6
