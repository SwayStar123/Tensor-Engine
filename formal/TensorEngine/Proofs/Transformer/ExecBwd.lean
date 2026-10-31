/- The backward half of the executed identity (`ExecEq.lean`): under `Agree` and the forward facts, every backward row
   is n times the network's gradient (`bwdBlock` per block, `bwd` by reverse induction on the stream through
   `gstream`), and n√n (matrix) resp. n (vector) times each gradient of the IR is the network's gradient
   (`mgrad_eq`, `vgrad_*`). The RMS norm backward row is `normBack_eq`. -/
import TensorEngine.Proofs.Transformer.ExecFwd
import TensorEngine.OpsReal.Elementwise
import TensorEngine.OpsReal.Norm

open Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet Ops

variable {c : Cfg} {n : ℕ}

namespace Weights

variable (V : Weights c n)

lemma gstream_castSucc (l : Fin c.L) : V.gstream l.castSucc = (V.bwd l).dx := by
  rw [gstream]
  simp only [Fin.val_castSucc, l.isLt, ↓reduceDIte]
  rfl

lemma gstream_last : V.gstream (Fin.last c.L) =
    fun p => rmsnormGainVjp c.εN V.gF (V.gz p) (V.x (Fin.last c.L) p) := by
  rw [gstream]
  simp only [Fin.val_last, lt_irrefl, ↓reduceDIte]

lemma bwd_dh (l : Fin c.L) (p : Fin c.S) : (V.bwd l).dh p =
    fun j => linearT (1 / Real.sqrt n) (V.W (.down l)) (fun i => c.res * V.gstream l.succ p i) j *
      c.dact ((V.fwd l).hid p j) := rfl

lemma bwd_db (l : Fin c.L) (p : Fin c.S) :
    (V.bwd l).db p = linearT (1 / Real.sqrt n) (V.W (.up l)) ((V.bwd l).dh p) := rfl

lemma bwd_dy (l : Fin c.L) (p : Fin c.S) (i : Fin n) : (V.bwd l).dy p i = V.gstream l.succ p i +
    rmsnormGainVjp c.εN (V.gM l) ((V.bwd l).db p) ((V.fwd l).y p) i := rfl

lemma bwd_dA (l : Fin c.L) (h : Fin c.H) (p : Fin c.S) :
    (V.bwd l).dA h p = linearT (1 / Real.sqrt n) (V.W (.o l h)) (fun i => c.res * (V.bwd l).dy p i) := rfl

lemma bwd_dv (l : Fin c.L) (h : Fin c.H) : (V.bwd l).dv h = attendBackV ((V.fwd l).P h) ((V.bwd l).dA h) := rfl

lemma bwd_dq (l : Fin c.L) (h : Fin c.H) : (V.bwd l).dq h = contractBackA (1 / (n : ℝ))
    (causalSoftmaxBack ((V.fwd l).sc h) (attendBackP ((V.bwd l).dA h) ((V.fwd l).v h))) ((V.fwd l).k h) := rfl

lemma bwd_dk (l : Fin c.L) (h : Fin c.H) : (V.bwd l).dk h = contractBackB (1 / (n : ℝ))
    (causalSoftmaxBack ((V.fwd l).sc h) (attendBackP ((V.bwd l).dA h) ((V.fwd l).v h))) ((V.fwd l).q h) := rfl

lemma bwd_da (l : Fin c.L) (p : Fin c.S) (i : Fin n) : (V.bwd l).da p i = ∑ h,
    (linearT (1 / Real.sqrt n) (V.W (.q l h)) ((V.bwd l).dq h p) i
      + linearT (1 / Real.sqrt n) (V.W (.k l h)) ((V.bwd l).dk h p) i
      + linearT (1 / Real.sqrt n) (V.W (.v l h)) ((V.bwd l).dv h p) i) := rfl

lemma bwd_dx (l : Fin c.L) (p : Fin c.S) (i : Fin n) : (V.bwd l).dx p i = (V.bwd l).dy p i +
    rmsnormGainVjp c.εN (V.gA l) ((V.bwd l).da p) (V.x l.castSucc p) i := rfl

end Weights


lemma linearT_scale {m : ℕ} (k : ℝ) (A : Fin m → Fin n → ℝ) {x y : Fin m → ℝ} (hxy : ∀ i, x i = n * y i)
    (j : Fin n) : linearT k A x j = n * linearT k A y j := by
  have : (∑ i, x i * A i j) = n * ∑ i, y i * A i j := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [hxy]
    ring
  simp only [linearT_apply, this, mul_assoc]

lemma ins_dx_castSucc (l : Fin c.L) (p : Fin c.S) : (tfNet c).ins (.dx l.castSucc p) =
    .row (.sum ![.row (.dy l p), normBack c.εN (.msx l.castSucc p) (.rA l p) (.gA l) (.row (.da l p))
      (.row (.x l.castSucc p))]) := by
  simp only [tfNet, tfIns, Fin.lastCases_castSucc]

lemma ins_dx_last (p : Fin c.S) : (tfNet c).ins (.dx (Fin.last c.L) p) =
    .row (normBack c.εN (.msx (Fin.last c.L) p) (.rF p) .gF (.row (.dz p)) (.row (.x (Fin.last c.L) p))) := by
  simp only [tfNet, tfIns, Fin.lastCases_last]

section Bwd

variable (W : Mat c.L c.H → Fin n → Fin n → ℝ) (w : Vec c.L c.d c.O → Fin n → ℝ) (V : Weights c n)

local notation "ℛ" => Net.reW (tfNet c) W w
local notation "ℳ" => Net.momW (tfNet c) W w

/-- The RMS norm backward row is n times the executed `rmsnormGainVjp`. -/
lemma normBack_eq {ms τ : Tag c.L c.H c.S c.O} {γ : Vec c.L c.d c.O}
    {g e : RE (Tag c.L c.H c.S c.O) (Vec c.L c.d c.O)} {gv x : Fin n → ℝ} (hg : ∀ i, ℛ g i = n * gv i)
    (hx : ∀ i, ℛ e i = x i) (hm : ℳ ms = meanSquare n x)
    (hτ : ℳ τ = (∑ i, ℛ (.vmul γ g) i * ℛ e i) / n) (i : Fin n) :
    ℛ (normBack c.εN ms τ γ g e) i = n * rmsnormGainVjp c.εN (w γ) gv x i := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  have hτ' : ℳ τ = ∑ j, gv j * w γ j * x j := by
    rw [hτ, div_eq_iff hn, Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Net.reW_vmul, hg, hx]
    ring
  have hs := NormNet.sN_of_nonneg c.εN (meanSquare_nonneg n x)
  simp only [normBack, Net.reW_sum2, nrm, Net.reW_scl, Net.reW_vmul, hg, hx, hm, hτ', nbScale, Matrix.cons_val_zero,
    Matrix.cons_val_one, rmsnormGainVjp, rmsnormVjp_apply, hs]
  by_cases hs0 : Real.sqrt (meanSquare n x + c.εN) = 0
  · simp [hs0]
  · field_simp
    ring

/-- The backward facts of block l: its rows are n times the network's gradients. -/
structure BwdBlock (l : Fin c.L) : Prop where
  dh : ∀ p i, ℛ (.row (.dh l p)) i = n * (V.bwd l).dh p i
  db : ∀ p i, ℛ (.row (.db l p)) i = n * (V.bwd l).db p i
  dy : ∀ p i, ℛ (.row (.dy l p)) i = n * (V.bwd l).dy p i
  dA : ∀ h p i, ℛ (.row (.dA l h p)) i = n * (V.bwd l).dA h p i
  dv : ∀ h p i, ℛ (.row (.dv l h p)) i = n * (V.bwd l).dv h p i
  dq : ∀ h p i, ℛ (.row (.dq l h p)) i = n * (V.bwd l).dq h p i
  dk : ∀ h p i, ℛ (.row (.dk l h p)) i = n * (V.bwd l).dk h p i
  da : ∀ p i, ℛ (.row (.da l p)) i = n * (V.bwd l).da p i
  dx : ∀ p i, ℛ (.row (.dx l.castSucc p)) i = n * V.gstream l.castSucc p i

/-- The backward facts of the network. -/
structure Bwd : Prop where
  dx : ∀ l p i, ℛ (.row (.dx l p)) i = n * V.gstream l p i
  dz : ∀ p i, ℛ (.row (.dz p)) i = n * V.gz p i
  block : ∀ l, BwdBlock W w V l

variable {W w V} (hV : Agree V W w)
include hV

lemma bwdBlock (hF : Fwd W w V) (l : Fin c.L)
    (hdx : ∀ p i, ℛ (.row (.dx l.succ p)) i = n * V.gstream l.succ p i) (hn : 0 < n) : BwdBlock W w V l := by
  have hwf := tfNet_wf (c := c)
  have hB := hF.block l
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn.ne'
  have hdd : ∀ p i, ℛ (.row (.dd l p)) i =
      n * linearT (1 / Real.sqrt n) (V.W (.down l)) (fun j => c.res * V.gstream l.succ p j) i := fun p i => by
    rw [reW_bwd_eq W w rfl (x := fun j => c.res * (n * V.gstream l.succ p j))
      (fun j => by
        show c.res * ℛ (.row (.dx l.succ p)) j = _
        rw [hdx]) i, hV.W]
    exact linearT_scale _ _ (fun j => by ring) i
  have hdh : ∀ p i, ℛ (.row (.dh l p)) i = n * (V.bwd l).dh p i := fun p i => by
    rw [Net.reW_row_row W w hwf rfl, Net.reW_bmul, hB.hid, hdd]
    simp only [Weights.bwd_dh]
    ring
  have hdb : ∀ p i, ℛ (.row (.db l p)) i = n * (V.bwd l).db p i := fun p i => by
    rw [reW_bwd_eq W w rfl (hdh p) i, Weights.bwd_db, hV.W]
    exact linearT_scale _ _ (fun j => rfl) i
  have hdy : ∀ p i, ℛ (.row (.dy l p)) i = n * (V.bwd l).dy p i := fun p i => by
    rw [Net.reW_row_row W w hwf rfl, Net.reW_sum2, hdx p i,
      normBack_eq W w (ms := .msy l p) (τ := .rM l p) (γ := .gM l) (hdb p) (hB.y p) (hB.msy p)
        (Net.momW_mom W w hwf (show (tfNet c).ins (.rM l p) = .mom (.vmul (.gM l) (.row (.db l p))) (.row (.y l p))
          from rfl)) i,
      Weights.bwd_dy, hV.gM]
    ring
  have hdA : ∀ h p i, ℛ (.row (.dA l h p)) i = n * (V.bwd l).dA h p i := fun h p i => by
    rw [reW_bwd_eq W w rfl (x := fun j => c.res * (n * (V.bwd l).dy p j))
      (fun j => by
        show c.res * ℛ (.row (.dy l p)) j = _
        rw [hdy]) i, Weights.bwd_dA, hV.W]
    exact linearT_scale _ _ (fun j => by ring) i
  have hdv : ∀ h p i, ℛ (.row (.dv l h p)) i = n * (V.bwd l).dv h p i := fun h r i => by
    rw [Net.reW_row_row W w hwf rfl, Net.reW_sum, Weights.bwd_dv, attendBackV_apply, Finset.mul_sum]
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [Net.reW_scl, hdA h p i, Weights.fwd_P]
    show causalSoftmaxRow p (fun j => ℳ (.s l h p j)) r * _ = _ * (_ * causalSoftmaxRow p ((V.fwd l).sc h p) r)
    simp only [hB.s]
    ring
  have hdP : ∀ h p r, ℳ (.dP l h p r) = attendBackP ((V.bwd l).dA h) ((V.fwd l).v h) p r := fun h p r => by
    rw [Net.momW_mom W w hwf (show (tfNet c).ins (.dP l h p r) = .mom (.row (.dA l h p)) (.row (.v l h r)) from rfl),
      attendBackP_apply, div_eq_iff hn', Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hdA, hB.v]
    ring
  have hsb : ∀ h p r, sBack p r (fun j => ℳ (Fin.append (Tag.s l h p) (Tag.dP l h p) j)) =
      causalSoftmaxBack ((V.fwd l).sc h) (attendBackP ((V.bwd l).dA h) ((V.fwd l).v h)) p r := fun h p r => by
    simp only [sBack, Fin.append_left, Fin.append_right, hB.s, hdP]
    rfl
  have hdq : ∀ h p i, ℛ (.row (.dq l h p)) i = n * (V.bwd l).dq h p i := fun h p i => by
    rw [Net.reW_row_row W w hwf rfl, Net.reW_sum, Weights.bwd_dq, contractBackA_apply, Finset.mul_sum]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [Net.reW_scl, hsb h p r, hB.k h r i]
    field_simp
  have hdk : ∀ h p i, ℛ (.row (.dk l h p)) i = n * (V.bwd l).dk h p i := fun h r i => by
    rw [Net.reW_row_row W w hwf rfl, Net.reW_sum, Weights.bwd_dk, contractBackB_apply, Finset.mul_sum]
    refine Finset.sum_congr rfl fun p _ => ?_
    rw [Net.reW_scl, hsb h p r, hB.q h p i]
    field_simp
  have hbq : ∀ h p i, ℛ (.row (.bq l h p)) i = n * linearT (1 / Real.sqrt n) (V.W (.q l h)) ((V.bwd l).dq h p) i :=
    fun h p i => by
    rw [reW_bwd_eq W w rfl (hdq h p) i, hV.W]
    exact linearT_scale _ _ (fun j => rfl) i
  have hbk : ∀ h p i, ℛ (.row (.bk l h p)) i = n * linearT (1 / Real.sqrt n) (V.W (.k l h)) ((V.bwd l).dk h p) i :=
    fun h p i => by
    rw [reW_bwd_eq W w rfl (hdk h p) i, hV.W]
    exact linearT_scale _ _ (fun j => rfl) i
  have hbv : ∀ h p i, ℛ (.row (.bv l h p)) i = n * linearT (1 / Real.sqrt n) (V.W (.v l h)) ((V.bwd l).dv h p) i :=
    fun h p i => by
    rw [reW_bwd_eq W w rfl (hdv h p) i, hV.W]
    exact linearT_scale _ _ (fun j => rfl) i
  have hda : ∀ p i, ℛ (.row (.da l p)) i = n * (V.bwd l).da p i := fun p i => by
    rw [Net.reW_row_row W w hwf rfl, Net.reW_sum, Weights.bwd_da, Finset.mul_sum]
    refine Finset.sum_congr rfl fun h _ => ?_
    rw [Net.reW_sum3, hbq, hbk, hbv]
    ring
  refine ⟨hdh, hdb, hdy, hdA, hdv, hdq, hdk, hda, fun p i => ?_⟩
  rw [Net.reW_row_row W w hwf (ins_dx_castSucc l p), Net.reW_sum2, hdy p i,
    normBack_eq W w (ms := .msx l.castSucc p) (τ := .rA l p) (γ := .gA l) (hda p) (hF.x _ p) (hF.msx _ p)
      (Net.momW_mom W w hwf (show (tfNet c).ins (.rA l p) = .mom (.vmul (.gA l) (.row (.da l p)))
        (.row (.x l.castSucc p)) from rfl)) i,
    Weights.gstream_castSucc, Weights.bwd_dx, hV.gA]
  ring

lemma bwdTop (hF : Fwd W w V) (hn : 0 < n) :
    (∀ p i, ℛ (.row (.dz p)) i = n * V.gz p i) ∧
      ∀ p i, ℛ (.row (.dx (Fin.last c.L) p)) i = n * V.gstream (Fin.last c.L) p i := by
  have hwf := tfNet_wf (c := c)
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn.ne'
  have hdz : ∀ p i, ℛ (.row (.dz p)) i = n * V.gz p i := fun p i => by
    rw [Net.reW_row_row W w hwf rfl, Net.reW_sum, Weights.gz, linearT_apply]
    have : ∑ o, ℛ (.scl (fun u => c.dl p u o) (Tag.f p) (.vpar (.rd o))) i = ∑ o, c.dl p (V.f p) o * V.R o i :=
      Finset.sum_congr rfl fun o _ => by
        rw [Net.reW_scl, hV.R]
        simp only [hF.f]
        rfl
    rw [this]
    field_simp
  refine ⟨hdz, fun p i => ?_⟩
  rw [Net.reW_row_row W w hwf (ins_dx_last p),
    normBack_eq W w (ms := .msx (Fin.last c.L) p) (τ := .rF p) (γ := .gF) (hdz p) (hF.x _ p) (hF.msx _ p)
      (Net.momW_mom W w hwf (show (tfNet c).ins (.rF p) = .mom (.vmul .gF (.row (.dz p)))
        (.row (.x (Fin.last c.L) p)) from rfl)) i,
    Weights.gstream_last, hV.gF]

theorem bwd (hF : Fwd W w V) (hn : 0 < n) : Bwd W w V := by
  obtain ⟨hdz, hlast⟩ := bwdTop hV hF hn
  have hdx : ∀ (l : Fin (c.L + 1)) p i, ℛ (.row (.dx l p)) i = n * V.gstream l p i := by
    intro l
    induction l using Fin.reverseInduction with
    | last => exact hlast
    | cast l ih => exact (bwdBlock hV hF l ih hn).dx
  exact ⟨hdx, hdz, fun l => bwdBlock hV hF l (hdx _) hn⟩

/-! ### Gradients -/

omit hV in
lemma mOuter_eq {k : Mat c.L c.H} {x y : Fin ((tfNet c).mgrad k).P → Fin n → ℝ}
    (hl : ∀ p i, ℛ (((tfNet c).mgrad k).l p) i = n * x p i) (hr : ∀ p j, ℛ (((tfNet c).mgrad k).r p) j = y p j)
    (hn : 0 < n) (i j : Fin n) :
    (tfNet c).mOuterW W w k i j / (n * Real.sqrt n) = linearWeightVjp (1 / Real.sqrt n) x y i j := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn.ne'
  have hs : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 (Nat.cast_pos.2 hn)).ne'
  have : ∑ p, n * x p i * y p j = n * ∑ p, x p i * y p j := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun p _ => by ring
  simp only [Net.mOuterW, hl, hr, linearWeightVjp_apply, this]
  field_simp

omit hV in
/-- n√n times the matrix gradients are those of the network. -/
theorem mgrad_eq (hF : Fwd W w V) (hB : Bwd W w V) (hn : 0 < n) (k : Mat c.L c.H) (i j : Fin n) :
    (tfNet c).mOuterW W w k i j / (n * Real.sqrt n) = V.gradW k i j := by
  cases k with
  | q l h =>
    exact mOuter_eq (k := .q l h) (x := (V.bwd l).dq h) (y := (V.fwd l).a) (fun p i => (hB.block l).dq h p i)
        (fun p j => (hF.block l).a p j) hn i j
  | k l h =>
    exact mOuter_eq (k := .k l h) (x := (V.bwd l).dk h) (y := (V.fwd l).a) (fun p i => (hB.block l).dk h p i)
        (fun p j => (hF.block l).a p j) hn i j
  | v l h =>
    exact mOuter_eq (k := .v l h) (x := (V.bwd l).dv h) (y := (V.fwd l).a) (fun p i => (hB.block l).dv h p i)
        (fun p j => (hF.block l).a p j) hn i j
  | o l h =>
    exact mOuter_eq (k := .o l h) (x := fun p i => c.res * (V.bwd l).dy p i) (y := (V.fwd l).A h)
        (fun (p : Fin c.S) i => by
          show c.res * ℛ (.row (.dy l p)) i = _
          rw [(hB.block l).dy]
          ring)
        (fun p j => (hF.block l).A h p j) hn i j
  | up l =>
    exact mOuter_eq (k := .up l) (x := (V.bwd l).dh) (y := (V.fwd l).b) (fun p i => (hB.block l).dh p i)
        (fun p j => (hF.block l).b p j) hn i j
  | down l =>
    exact mOuter_eq (k := .down l) (x := fun p i => c.res * V.gstream l.succ p i)
        (y := fun p j => c.act ((V.fwd l).hid p j))
        (fun (p : Fin c.S) i => by
          show c.res * ℛ (.row (.dx l.succ p)) i = _
          rw [hB.dx]
          ring)
        (fun (p : Fin c.S) j => by
          show c.act (ℛ (.row (.hid l p)) j) = _
          rw [(hF.block l).hid]) hn i j

omit hV in
lemma vgrad_emb (hB : Bwd W w V) (hn : 0 < n) (a : Fin c.d) (i : Fin n) :
    (tfNet c).vOuterW W w (.emb a) i / n = linearWeightVjp 1 (V.gstream 0) c.x i a := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn.ne'
  have : ∑ p, n * V.gstream 0 p i * c.x p a = n * ∑ p, V.gstream 0 p i * c.x p a := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun p _ => by ring
  show (∑ p : Fin c.S, ℛ (.row (.dx 0 p)) i * ℛ (.cst (c.x p a)) i) / n = _
  simp only [Net.reW_cst]
  have h0 : ∀ p, ℛ (.row (.dx 0 p)) i = n * V.gstream 0 p i := fun p => by
    simpa using hB.dx 0 p i
  simp only [h0, linearWeightVjp_apply, this]
  field_simp

omit hV in
lemma vgrad_rd (hF : Fwd W w V) (o : Fin c.O) (i : Fin n) :
    (tfNet c).vOuterW W w (.rd o) i / n =
      linearWeightVjp (1 / (n : ℝ)) (fun p => c.dl p (V.f p)) V.z o i := by
  show (∑ p : Fin c.S, ℛ (.scl (fun u => c.dl p u o) (Tag.f p) (.cst 1)) i * ℛ (.row (.z p)) i) / n = _
  rw [linearWeightVjp_apply, div_eq_mul_one_div, mul_comm]
  congr 1
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [Net.reW_scl, hF.z, Net.reW_cst]
  simp only [hF.f]
  ring

omit hV in
lemma vgrad_gA (hF : Fwd W w V) (hB : Bwd W w V) (hn : 0 < n) (l : Fin c.L) (i : Fin n) :
    (tfNet c).vOuterW W w (.gA l) i / n = (V.bwd l).gainA i := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn.ne'
  show (∑ p : Fin c.S, ℛ (.row (.da l p)) i * ℛ (nrm c.εN (.msx l.castSucc p) (.row (.x l.castSucc p))) i) / n =
    gainVjpW (V.bwd l).da (fun p => rmsnorm c.εN (V.x l.castSucc p)) i
  rw [gainVjpW_eq, div_eq_iff hn', Finset.sum_mul]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [(hB.block l).da p i, nrm_eq W w (hF.x _ p) (hF.msx _ p) i]
  ring

omit hV in
lemma vgrad_gM (hF : Fwd W w V) (hB : Bwd W w V) (hn : 0 < n) (l : Fin c.L) (i : Fin n) :
    (tfNet c).vOuterW W w (.gM l) i / n = (V.bwd l).gainM i := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn.ne'
  show (∑ p : Fin c.S, ℛ (.row (.db l p)) i * ℛ (nrm c.εN (.msy l p) (.row (.y l p))) i) / n =
    gainVjpW (V.bwd l).db (fun p => rmsnorm c.εN ((V.fwd l).y p)) i
  rw [gainVjpW_eq, div_eq_iff hn', Finset.sum_mul]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [(hB.block l).db p i, nrm_eq W w ((hF.block l).y p) ((hF.block l).msy p) i]
  ring

omit hV in
lemma vgrad_gF (hF : Fwd W w V) (hB : Bwd W w V) (hn : 0 < n) (i : Fin n) :
    (tfNet c).vOuterW W w .gF i / n = gainVjpW V.gz (fun p => rmsnorm c.εN (V.x (Fin.last c.L) p)) i := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn.ne'
  show (∑ p : Fin c.S, ℛ (.row (.dz p)) i *
    ℛ (nrm c.εN (.msx (Fin.last c.L) p) (.row (.x (Fin.last c.L) p))) i) / n = _
  rw [gainVjpW_eq, div_eq_iff hn', Finset.sum_mul]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [hB.dz p i, nrm_eq W w (hF.x _ p) (hF.msx _ p) i]
  ring

end Bwd

end TensorEngine.Programs.Transformer
