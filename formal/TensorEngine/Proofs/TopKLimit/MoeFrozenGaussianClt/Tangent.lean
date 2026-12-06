import TensorEngine.Proofs.Programs.Degenerate.Cvp
import TensorEngine.Proofs.Programs.Degenerate.FrozenStab
import TensorEngine.Proofs.Programs.Degenerate.Rank
import TensorEngine.Proofs.TopKLimit.MoeFrozenGaussianClt.Core

/-! Compile fixed-matrix tangents and show convergence of the empirical Jacobian. -/
noncomputable section
open MeasureTheory Filter Topology
namespace TensorEngine.TopKLimit.FrozenClt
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

/-- Primal and tangent instructions with pseudo-Lipschitz readout tests. -/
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

lemma slot_diff {f : Slot} (hf : Regular f) (k : ℕ) (x : Vec k × Vec k) :
    DifferentiableAt ℝ (Function.uncurry (f k)) x := by
  obtain ⟨r, hr, _, _, h⟩ := hf k x.1
  exact (h x x (by simpa using hr) (by simpa using hr)).1

/-- The clamped execution uses fixed matrices, so each row coordinate is differentiable. -/
lemma row_diff (p : Tape) (n : ℕ) (W : p.Draw n) (i : Fin n) (j : Fin p.K)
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
      cases p.tr k
      all_goals simp only [Bool.false_eq_true, ite_false, ite_true,
        Ops.linear_apply, Ops.linearT_apply]
      all_goals fun_prop (disch := assumption)
    · simpa only [G, GenX.gvarsT, Fin.snoc_castSucc] using ih i b

abbrev prior {K : ℕ} (j : Fin K) (a : Fin j.val) : Fin K := ⟨_, a.isLt.trans j.isLt⟩

def arguments (p : Tape) (j : Fin p.K) (n : ℕ) (W : p.Draw n) (i : Fin n)
    (s : Vec p.K) : Vec j.val × Vec j.val :=
  (fun a => s (prior j a), fun a => rows p n W s i (prior j a))

private def sliceJet (f : Slot) {j : ℕ} (u e : Vec j) (zv : Vec j × Vec j) : ℝ :=
  fderiv ℝ (Function.uncurry (f j)) (u, zv.1) (e, zv.2)

private lemma sliceJet_pl {f : Slot} (hf : Regular f) {j : ℕ} (u e : Vec j) :
    ∃ L q, Limits.PLn (sliceJet f u e) L q := by
  obtain ⟨B, hB, b, hb⟩ := hf.slot_growth j u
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
    (ix : Fin j → Fin k) : ∃ L q, Limits.PseudoLipschitz (fun x => f j u (selectCLM ix x)) L q := by
  obtain ⟨L, q, H⟩ := hf.row_pl j u
  exact ⟨|L|, q, H.comp_hom (selectCLM ix).toLinearMap.toAddMonoidHom (norm_selectCLM ix)⟩

private lemma select_jet_pl {k j : ℕ} {f : Slot} (hf : Regular f) (u e : Vec j)
    (ix iy : Fin j → Fin k) :
    ∃ L q, Limits.PseudoLipschitz (fun x => sliceJet f u e (selectCLM ix x, selectCLM iy x)) L q := by
  obtain ⟨L, q, H⟩ := sliceJet_pl hf u e
  exact ⟨|L|, q, H.comp_hom ((selectCLM ix).prod (selectCLM iy)).toLinearMap.toAddMonoidHom
    (fun x => max_le (norm_selectCLM ix x) (norm_selectCLM iy x))⟩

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
  let u := selectCLM (prior j) p.star
  Fin.cases (p.φ j u (read 0))
    (fun a => sliceJet p.φ u (selectCLM (prior j) (Pi.single a 1)) (read 0, read a.succ)) r

private def compileSlot (p : Tape) : Slot := fun k _ x =>
  if hj : k / (p.K + 1) < p.K then
    let j : Fin p.K := ⟨_, hj⟩
    evalBlock p j ⟨k % (p.K + 1), Nat.mod_lt _ (Nat.succ_pos _)⟩
      (fun r => selectCLM (blockHistory j r (Nat.div_mul_le_self k (p.K + 1))) x)
  else 0

private lemma compileSlot_pl (p : Tape) : GenX.JointPL (compileSlot p) := by
  intro k
  unfold compileSlot
  split
  next hj =>
    let j : Fin p.K := ⟨_, hj⟩
    let ix r := fun t => Fin.natAdd k (blockHistory j r (Nat.div_mul_le_self k (p.K + 1)) t)
    let u := selectCLM (prior j) p.star
    change ∃ L q, Limits.PseudoLipschitz
      (fun x => evalBlock p j ⟨k % (p.K + 1), Nat.mod_lt _ (Nat.succ_pos _)⟩
        (fun r => selectCLM (ix r) x)) L q
    generalize (⟨k % (p.K + 1), Nat.mod_lt _ (Nat.succ_pos _)⟩ : Fin (p.K + 1)) = r
    refine Fin.cases ?_ (fun a => ?_) r
    · exact select_slice_pl p.regφ u (ix 0)
    · exact select_jet_pl p.regφ u (selectCLM (prior j) (Pi.single a 1)) (ix 0) (ix a.succ)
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
  test j a x := sliceJet p.ψ (selectCLM (prior j) p.star) (selectCLM (prior j) (Pi.single a 1))
    (selectCLM (fun t => blockCol (prior j t) 0) x, selectCLM (fun t => blockCol (prior j t) a.succ) x)
  test_pl j a := select_jet_pl p.regψ (selectCLM (prior j) p.star)
    (selectCLM (prior j) (Pi.single a 1)) _ _

/-- Evaluate a compiled slot on a prefix of the final row. -/
private lemma compileSlot_at (p : Tape) (j : Fin p.K) (r : Fin (p.K + 1))
    (m : Vec (blockIx j r)) (x : Vec (p.K * (p.K + 1))) :
    compileSlot p (blockIx j r) m (fun t => x (Fin.castLE (blockCol j r).isLt.le t)) =
      evalBlock p j r (fun b => selectCLM (fun t => blockCol (prior j t) b) x) := by
  unfold compileSlot
  rw [dite_eq_left (show blockIx j r / (p.K + 1) < p.K from block_div j r ▸ j.isLt)]
  have h : (⟨blockIx j r % (p.K + 1), Nat.mod_lt _ (Nat.succ_pos _)⟩ : Fin (p.K + 1)) = r :=
    Fin.ext (block_mod j r)
  rw [h]
  let J : Fin p.K := ⟨_, block_div j r ▸ j.isLt⟩
  have hJ : J = j := Fin.ext (block_div j r)
  suffices H : ∀ (J' : Fin p.K), J' = j → ∀ h' : J'.val * (p.K + 1) ≤ blockIx j r,
      evalBlock p J' r (fun b => selectCLM (blockHistory J' b h')
          (fun t => x (Fin.castLE (blockCol j r).isLt.le t))) =
        evalBlock p j r (fun b => selectCLM (fun t => blockCol (prior j t) b) x)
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
    p.clamp f s j m z = f j (selectCLM (prior j) s) z := by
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
      (fun l => evalBlock p j r (fun b => selectCLM (fun t => blockCol (prior j t) b) (G l))) := by
  unfold Dual.run
  dsimp only
  rw [exec_step]
  change drawRow W (p.mat (blockIx j r / (p.K + 1))) (p.tr (blockIx j r / (p.K + 1))) i _ = _
  rw [block_div]
  congr 1
  funext l
  rw [GenX.xin_xM _ _ _ _ (blockCol j r).isLt.le, one_mul]
  exact compileSlot_at p j r _ _

lemma arguments_diff (p : Tape) (j : Fin p.K) (n : ℕ) (W : p.Draw n) (i : Fin n)
    (s : Vec p.K) : DifferentiableAt ℝ (arguments p j n W i) s :=
  (selectCLM (prior j)).differentiableAt.prodMk
    (differentiableAt_pi.mpr fun t => row_diff p n W i (prior j t) s)

/-- Differentiate a slot along one scalar basis vector, propagating all earlier row tangents. -/
private lemma slot_chain (p : Tape) (n : ℕ) (W : p.Draw n) (j a : Fin p.K) (i : Fin n)
    {f : Slot} (hf : Regular f) :
    coordinateD (fun s => f j (arguments p j n W i s).1 (arguments p j n W i s).2) p.star a =
      sliceJet f (selectCLM (prior j) p.star) (selectCLM (prior j) (Pi.single a 1))
        ((arguments p j n W i p.star).2,
         fun t => coordinateD (fun s => rows p n W s i (prior j t)) p.star a) := by
  let G := arguments p j n W i
  let F := Function.uncurry (f j)
  let L := selectCLM (prior j)
  have hz := fun t => row_diff p n W i (prior j t) p.star
  change fderiv ℝ (F ∘ G) p.star (Pi.single a 1) = _
  rw [fderiv_comp p.star (slot_diff hf j _) (arguments_diff p j n W i p.star)]
  change fderiv ℝ F (G p.star) (fderiv ℝ (fun s => (L s, fun t => rows p n W s i (prior j t)))
    p.star (Pi.single a 1)) = _
  rw [L.differentiableAt.fderiv_prodMk (differentiableAt_pi.mpr hz), L.fderiv, fderiv_pi hz]
  rfl

private lemma rows_chain (p : Tape) (n : ℕ) (W : p.Draw n) (i : Fin n) (j a : Fin p.K) :
    coordinateD (fun s => rows p n W s i j) p.star a = drawRow W (p.mat j) (p.tr j) i
      (fun l => sliceJet p.φ (selectCLM (prior j) p.star) (selectCLM (prior j) (Pi.single a 1))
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

private lemma compiled_primal_and_tangents (p : Tape) (n : ℕ) (W : p.Draw n) (j : Fin p.K) :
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
        selectCLM (fun t => blockCol (prior j t) 0) (G l) = (arguments p j n W l p.star).2 :=
      funext fun t => (H t).1 l
    have hslope (l : Fin n) (a : Fin p.K) :
        selectCLM (fun t => blockCol (prior j t) a.succ) (G l) =
          fun t => coordinateD (fun s => rows p n W s l (prior j t)) p.star a :=
      funext fun t => (H t).2 l a
    constructor
    · intro i
      change (compileDual p).run n W i (blockCol j 0) = _
      rw [dual_step p n W i j 0, rows_step]
      simp only [evalBlock, Fin.cases_zero]
      change drawRow W (p.mat j) (p.tr j) i (fun l => p.φ j _ (selectCLM _ (G l))) = _
      simp only [hbase]
      rfl
    · intro i a
      change (compileDual p).run n W i (blockCol j a.succ) = _
      rw [dual_step p n W i j a.succ, rows_chain]
      simp only [evalBlock, Fin.cases_succ]
      change drawRow W (p.mat j) (p.tr j) i (fun l => sliceJet p.φ _ _ (selectCLM _ (G l), selectCLM _ (G l))) = _
      simp only [hbase, hslope]

private lemma jac_readout (p : Tape) (n : ℕ) (W : p.Draw n) (j a : Fin p.K) :
    jac p n W j a =
      (∑ i, sliceJet p.ψ (selectCLM (prior j) p.star) (selectCLM (prior j) (Pi.single a 1))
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

/-- Compile the fixed-matrix derivatives into an augmented tape. -/
lemma encode_tangent (p : Tape) : ∃ d : Dual p, Encodes d := by
  refine ⟨compileDual p, fun n W i j => (compiled_primal_and_tangents p n W j).1 i,
    fun n W i j a => (compiled_primal_and_tangents p n W j).2 i a, ?_⟩
  intro n W j a
  rw [jac_readout]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  unfold compileDual
  apply congrArg (sliceJet p.ψ _ _)
  exact Prod.ext (funext fun t => ((compiled_primal_and_tangents p n W (prior j t)).1 i).symm)
    (funext fun t => ((compiled_primal_and_tangents p n W (prior j t)).2 i a).symm)

/-- The tangent tape admits the moment-free population law. -/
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
  ∀ j a, CvP p.law (fun n W => jac p n W j a) (D j a)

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

/-- The fixed-matrix Jacobian converges to a strictly lower triangular limit. -/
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

/-- Largest base and tangent rows grow more slowly than any power of width. -/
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

end Restoration
end TensorEngine.TopKLimit.FrozenClt
