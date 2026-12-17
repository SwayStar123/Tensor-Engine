/- The chain-package calculus of the induction: the constants of the chains of the four tests of a step and of its
   slots (one per scalar, one for the observable), and the step claim with the constants it fixes for the earlier
   steps. -/
import TensorEngine.Proofs.DyckTracking.FitAssemble

open MeasureTheory Finset Real

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ} {R : WithTop ℝ} {U : Usage C M L}
  {N : ι → PosProfile C}

namespace FitData

variable (D : FitData U N p)

/-- The fit data with other slope-cube constants. -/
def withB (B' : ℕ → ℝ) (c' : ℕ → ℕ) : FitData U N p := { D with B := B', c := c' }

lemma Jets.withB {D : FitData U N p} (hJ : D.Jets K) (B' : ℕ → ℝ) (c' : ℕ → ℕ) : (D.withB B' c').Jets K :=
  ⟨hJ.mono, hJ.sep, hJ.rad, hJ.inv_rad, hJ.boxes, hJ.tjet, hJ.reads, hJ.zero⟩

lemma withB_Mn {B B' : ℕ → ℝ} {c c' : ℕ → ℕ} {j : ℕ} (hB : B' j = B j) (hc : c' j = c j) :
    (D.withB B' c').Mn j = (D.withB B c).Mn j := by
  funext i u
  simp [Mn, featJ, pulled, lc, lr, rad, coef, withB, hB, hc]

/-- Matching a sample's prefix only reads the slope-cube constants of the steps it covers. -/
lemma matches_withB {B B' : ℕ → ℝ} {c c' : ℕ → ℕ} (i : ι) (z : Param p) :
    ∀ {k} (x : Sample U K R k), (∀ j < k, B' j = B j ∧ c' j = c j) →
      Matches i D.tt (D.withB B' c').Mn (D.withB B' c').Sd z x → Matches i D.tt (D.withB B c).Mn (D.withB B c).Sd z x
  | 0, _, _, _ => trivial
  | k+1, x, hj, hm => by
    obtain ⟨hB, hc⟩ := hj k (Nat.lt_succ_self k)
    refine ⟨fun u => ?_, hm.2.1, matches_withB i z x.prev (fun j hj' => hj j (hj'.trans (Nat.lt_succ_self k))) hm.2.2⟩
    rw [← D.withB_Mn hB hc]
    exact hm.1 u

/-- A slot test only reads the slope-cube constants of the steps before its own. -/
lemma SlotTest.congr {B B' : ℕ → ℝ} {c c' : ℕ → ℕ} {ix : ι} {a : C} {G : ∀ j, Row j → Jet p} {F : Row k → Jet p}
    {Cb : ℝ} (hBc : ∀ j < k, B' j = B j ∧ c' j = c j) (h : SlotTest K R (D.withB B c) ix a k G F Cb) :
    SlotTest K R (D.withB B' c') ix a k G F Cb :=
  fun x hx thr ε z d hz hd hm hg hη => h x hx thr ε z d hz hd (D.matches_withB ix z x hBc hm) hg hη

lemma Fitted.withB {D : FitData U N p} (hF : D.Fitted K) {B' : ℕ → ℝ} (c' : ℕ → ℕ) (hB : ∀ j, 0 < B' j) :
    (D.withB B' c').Fitted K :=
  ⟨hF.adm, hF.maps, hF.jets.withB B' c', hF.link, hB, hF.kap, hF.kap', hF.kapkap'⟩

/-- The population scalars of a prefix up to `K` are controlled by the size. -/
lemma ctl_thetaStar (H : Population U N D.ρ K) {j : ℕ} (hj : j ≤ K) : Ctl D.ρ fun m => ‖thetaStar U (N m) j‖ :=
  H.theta.mono fun m => by
    rw [abs_of_nonneg (norm_nonneg _), abs_of_nonneg (norm_nonneg _)]
    exact norm_thetaStar_le U (N m) hj

/-- The controlled constants of the chain of one slot. -/
structure SlotBounds where
  Bg : ℝ
  cg : ℕ
  r : ℕ → ℕ
  g_nonneg : 0 ≤ Bg

/-- The chain of one slot of step `k`, read class `c`: controlled constants, jets and read class. -/
structure Slot (U : Usage C M L) (p : ℕ) (ρ : ι → ℝ) (c : C) (k : ℕ) extends SlotBounds where
  G : ι → ∀ j, Row j → Jet p
  fam : ∀ m, ∀ j ≤ k, PFam (Bg * ρ m ^ cg) (r j) (G m j)
  reads : ∀ m, ∀ j ≤ k, ∀ a' y, inside y → Reads U c fun u => G m j u a' y

/-- The chains of the slots of step `k`, each reading its own class. -/
abbrev Slots (U : Usage C M L) (p : ℕ) (ρ : ι → ℝ) (c : C) (k : ℕ) :=
  ∀ x : Fin (L + 1), Slot U p ρ (slotClass U c k x) k

/-- The zero chain. -/
def Slot.zero (U : Usage C M L) (p : ℕ) (ρ : ι → ℝ) (c : C) (k : ℕ) : Slot U p ρ c k where
  Bg := 0
  cg := 0
  r := fun _ => 0
  G := fun _ _ _ => 0
  g_nonneg := le_rfl
  fam _ _ _ := by
    simp only [zero_mul]
    exact ⟨le_rfl, fun _ => measurable_const, fun _ => JReg.zero, fun _ _ _ _ => by simp⟩
  reads _ _ _ _ _ _ _ _ _ := rfl

/-- The same chain read through an equal class. -/
def Slot.cast {p : ℕ} {ρ : ι → ℝ} {c c' : C} (h : c = c') (S : Slot U p ρ c k) : Slot U p ρ c' k := h ▸ S

lemma Slot.cast_bounds {p : ℕ} {ρ : ι → ℝ} {c c' : C} (h : c = c') (S : Slot U p ρ c k) :
    (S.cast h).toSlotBounds = S.toSlotBounds := by
  subst h
  rfl

lemma Slot.cast_G {p : ℕ} {ρ : ι → ℝ} {c c' : C} (h : c = c') (S : Slot U p ρ c k) : (S.cast h).G = S.G := by
  subst h
  rfl

/-- The controlled constants of the four tests of a step and of its slots. -/
structure PkgBounds (L : ℕ) where
  Bsm : ℝ
  csm : ℕ
  Bg : TestIdx L → ℝ
  cg : TestIdx L → ℕ
  r : TestIdx L → ℕ → ℕ
  sm_nonneg : 0 ≤ Bsm
  g_nonneg : ∀ i, 0 ≤ Bg i

/-- The bound `Bg a * ρ ^ cg a` on the constant of test `a` at size `ρ`. -/
abbrev PkgBounds.gcoef (b : PkgBounds L) (a : TestIdx L) (ρ : ℝ) : ℝ := b.Bg a * ρ ^ b.cg a

lemma PkgBounds.gcoef_nonneg (b : PkgBounds L) (a : TestIdx L) {ρ : ℝ} (hρ : 0 ≤ ρ) : 0 ≤ b.gcoef a ρ :=
  mul_nonneg (b.g_nonneg a) (pow_nonneg hρ _)

/-- The constants of four tests with the given constants of the slots. -/
def PkgBounds.append (Bsm : ℝ) (csm : ℕ) (hsm : 0 ≤ Bsm) (Bg : Fin 4 → ℝ) (cg : Fin 4 → ℕ) (r : Fin 4 → ℕ → ℕ)
    (hg : ∀ i, 0 ≤ Bg i) (b : Fin (L + 1) → SlotBounds) : PkgBounds L where
  Bsm := Bsm
  csm := csm
  Bg := Fin.append Bg fun x => (b x).Bg
  cg := Fin.append cg fun x => (b x).cg
  r := Fin.append r fun x => (b x).r
  sm_nonneg := hsm
  g_nonneg i := by
    induction i using Fin.addCases with
    | left i => simpa using hg i
    | right x => simpa using (b x).g_nonneg

/-- The constants of the package with zero oscillating chains. -/
def PkgBounds.ofSlots (b : Fin (L + 1) → SlotBounds) : PkgBounds L :=
  PkgBounds.append 0 0 le_rfl (fun _ => 0) (fun _ => 0) (fun _ _ => 0) (fun _ => le_rfl) b

instance : Inhabited (PkgBounds L) := ⟨PkgBounds.ofSlots fun _ => ⟨0, 0, fun _ => 0, le_rfl⟩⟩

/-- The backward chains of the four tests of step `k` and of its slots: their controlled constants, jets and read
classes. -/
structure ChainPkg (U : Usage C M L) (p : ℕ) (ρ : ι → ℝ) (c : C) (k : ℕ) extends PkgBounds L where
  G : TestIdx L → ι → ∀ j, Row j → Jet p
  fam : ∀ i m, ∀ j ≤ k, PFam (Bg i * ρ m ^ cg i) (r i j) (G i m j)
  reads : ∀ i m, ∀ j ≤ k, ∀ a' y, inside y → Reads U (testClass U c k i) fun u => G i m j u a' y

/-- Under a smallness bound, the record of the prefix, its scalar errors and the good events of the four chains give the
record of the step with constants `Bk`, `ck`. -/
def ChainPkg.Claims (D : FitData U N p) (P : ChainPkg U p D.ρ D.cls k) (K : ℕ) (R : WithTop ℝ) (Bk : ℝ) (ck : ℕ) :
    Prop :=
  ∀ (y : Sample U K R k) {m : ι}, y.i.val = N m → ∀ (thr ε' : TestIdx L → ℕ → ℝ) (ε : ℝ), 0 ≤ ε →
    ε * (P.Bsm * D.ρ m ^ P.csm) ≤ 1 → Record D.B D.c ε (D.ρ m) D.tt y → ThetaRecord ε y → DeadFit D.tt y →
    (∀ i : Fin 4, LocalGood (testClass U D.cls k (i.castAdd (L + 1))) D.tt (P.G (i.castAdd (L + 1)) m)
      (thr (i.castAdd (L + 1))) (ε' (i.castAdd (L + 1))) y) →
    (∀ i : Fin 4, ∀ j, 0 ≤ thr (i.castAdd (L + 1)) j + ε' (i.castAdd (L + 1)) j) →
    (∀ i : Fin 4, i ≠ 3 → ∑ j ∈ range k, (thr (i.castAdd (L + 1)) j + ε' (i.castAdd (L + 1)) j) ≤ ε) →
    U.edgeRatio k y.i.val * ∑ j ∈ range k, (thr (tagged L) j + ε' (tagged L) j) ≤
      ε * floorScale y.i (U.skeleton.outputClass k) →
    (pivot U y.i.val k = 0 → scaleHat y = 0 ∧ slopeHat y (D.tt k) = 0) →
    (U.Opp (D.tt k) k → pivot U y.i.val (D.tt k) = 0 → empiricalD y (D.tt k) = 0) →
    StepRecord Bk ck ε (D.ρ m) (D.tt k) y

/-- The slots of a step from the slot of the observable and the slots of the scalars. -/
def Slots.ofParts {ρ : ι → ℝ} {c : C} (Sl : Slot U p ρ c k)
    (Sm : ∀ ℓ : Fin L, Slot U p ρ (slotClass U c k ℓ.castSucc) k) : Slots U p ρ c k :=
  Fin.lastCases (motive := fun x => Slot U p ρ (slotClass U c k x) k) (Sl.cast (slotClass_last U c k).symm) Sm

@[simp] lemma Slots.ofParts_last_G {ρ : ι → ℝ} {c : C} (Sl : Slot U p ρ c k)
    (Sm : ∀ ℓ : Fin L, Slot U p ρ (slotClass U c k ℓ.castSucc) k) : (Slots.ofParts Sl Sm (Fin.last L)).G = Sl.G := by
  simp [Slots.ofParts, Slot.cast_G]

/-- The package of four oscillating chains with the given slot chains. -/
def ChainPkg.ofFour {ρ : ι → ℝ} {c : C} (Bsm : ℝ) (csm : ℕ) (hsm : 0 ≤ Bsm) (Bg : Fin 4 → ℝ) (cg : Fin 4 → ℕ)
    (r : Fin 4 → ℕ → ℕ) (v : Fin 4 → ι → ℕ → Mask p → ℕ → ℝ) (G : Fin 4 → ι → ∀ j, Row j → Jet p)
    (hg : ∀ i, 0 ≤ Bg i) (hP : ∀ i m, ∀ j ≤ k, POsc (Bg i * ρ m ^ cg i) (r i j) (v i m j) (G i m j))
    (hR : ∀ i m, ∀ j ≤ k, ∀ a' y, inside y → Reads U (testClass U c k (i.castAdd (L + 1))) fun u => G i m j u a' y)
    (S : Slots U p ρ c k) : ChainPkg U p ρ c k where
  toPkgBounds := PkgBounds.append Bsm csm hsm Bg cg r hg fun x => (S x).toSlotBounds
  G := Fin.append (α := ι → ∀ j, Row j → Jet p) G fun x => (S x).G
  fam i m j hj := by
    induction i using Fin.addCases with
    | left i => simpa [PkgBounds.append] using (hP i m j hj).toPFam
    | right x => simpa [PkgBounds.append] using (S x).fam m j hj
  reads i m j hj a' y hy := by
    induction i using Fin.addCases with
    | left i => simpa using hR i m j hj a' y hy
    | right x => simpa using (S x).reads m j hj a' y hy

/-- The package with zero oscillating chains and the given slot chains. -/
def ChainPkg.ofSlots {ρ : ι → ℝ} {c : C} (S : Slots U p ρ c k) : ChainPkg U p ρ c k :=
  ChainPkg.ofFour 0 0 le_rfl (fun _ => 0) (fun _ => 0) (fun _ _ => 0) (fun _ _ _ _ _ => 0) (fun _ _ _ _ => 0)
    (fun _ => le_rfl) (fun i m j hj => by
      simp only [zero_mul]
      exact POsc.zero (fun _ _ => le_rfl) fun _ _ _ _ => le_rfl) (fun _ _ _ _ _ _ _ _ _ _ => rfl) S

/-- The statement of one step of the induction: for every slot chains of the given constants, chains of the given
constants whose good events give the step record. -/
def StepClaim (K : ℕ) (R : WithTop ℝ) (k : ℕ) (b : Fin (L + 1) → SlotBounds) (Q : PkgBounds L) (Bk : ℝ) (ck : ℕ) :
    Prop :=
  ∀ S : Slots U p D.ρ D.cls k, (∀ x, (S x).toSlotBounds = b x) →
    ∃ P : ChainPkg U p D.ρ D.cls k, P.toPkgBounds = Q ∧ (∀ x, P.G (x.natAdd 4) = (S x).G) ∧ P.Claims D K R Bk ck

/-- The step claim only reads the slope-cube constants of the earlier steps. -/
lemma StepClaim.congr {B B' : ℕ → ℝ} {c c' : ℕ → ℕ} {k : ℕ} {b : Fin (L + 1) → SlotBounds} {Q : PkgBounds L} {Bk : ℝ}
    {ck : ℕ} (hBc : ∀ j < k, B' j = B j ∧ c' j = c j) (hE : (D.withB B c).StepClaim K R k b Q Bk ck) :
    (D.withB B' c').StepClaim K R k b Q Bk ck := fun S hS => by
  obtain ⟨P, hQ, hP, T⟩ := hE S hS
  exact ⟨P, hQ, hP, fun y {m} hx thr ε' ε hε hsm hrec hθ hdf hgood hη hS hSc hd1 hd2 =>
    T y hx thr ε' ε hε hsm (hrec.congr y fun j hj => hBc j hj) hθ hdf hgood hη hS hSc hd1 hd2⟩

/-- One step of the induction: constants fixed by the earlier steps and the step claim they give. -/
theorem step_stmt (hJ : D.Jets K) (h : Admissible U K) (hg : PolyMaps U ∨ ∃ s, ∀ i, D.ρ i ≤ s)
    (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ m, 1 ≤ D.ρ m)
    (hρ : ∀ m, size U K (N m) ≤ D.ρ m) (hB : ∀ j, 0 < D.B j) (H : Population U N D.ρ K)
    (hbr : ∀ j < K, Branched U N D.ρ j) (hκ : ∀ j < K, ∀ j' < K, D.κ j = D.κ j' → j = j')
    (hκ' : ∀ j < K, ∀ j' < K, D.κ' j = D.κ' j' → j = j') (hκκ' : ∀ j < K, ∀ j' < K, D.κ j ≠ D.κ' j') (hk : k < K)
    (b : Fin (L + 1) → SlotBounds) :
    ∃ (Bk : ℝ) (ck : ℕ) (Q : PkgBounds L), 0 < Bk ∧ D.StepClaim K R k b Q Bk ck := by
  set Dd : ℝ := 1 + ∑ j ∈ range k, D.B j with hDd
  set cd : ℕ := 1 + ∑ j ∈ range k, D.c j with hcd
  have hDd1 : 1 ≤ Dd := by
    have := sum_nonneg fun j (_ : j ∈ range k) => (hB j).le
    linarith
  have hθ : ∀ j < K, Ctl D.ρ fun m => ‖thetaStar U (N m) j‖ := fun j hj => D.ctl_thetaStar H hj.le
  obtain ⟨Bt, ct, Bg, cg, r, v, G, hBt, hBg, hP, hR, T⟩ := D.tests_close (R := R) hJ hθ h htt h1 hρ
    (fun j => (hB j).le) H hk (zero_le_one.trans hDd1) cd
  obtain ⟨Bk, ck, hBk, Hs⟩ := step_record_close (R := R) h hJ.boxes.jetted hg hk (htt k hk) hbr hθ h1 hρ hBt ct
  refine ⟨Bk, ck, PkgBounds.append (2 * Bt + 2 * Dd) (ct + cd + 1) (by linarith) Bg cg r hBg b, hBk, fun S hSb => ?_⟩
  refine ⟨ChainPkg.ofFour (2 * Bt + 2 * Dd) (ct + cd + 1) (by linarith) Bg cg r v G hBg hP hR S,
    by simp [ChainPkg.ofFour, hSb],
    fun x => by simp [ChainPkg.ofFour],
    fun y {m} hx thr ε' ε hε hsm hrec hθr hdf hgood hη hS hSc hd1 hd2 => ?_⟩
  have hρ1 := h1 m
  have hρ0 : 0 < D.ρ m := zero_lt_one.trans_le hρ1
  have hsm' : ε * (2 * Bt * D.ρ m ^ (ct + 1)) ≤ 1 := by
    refine le_trans (mul_le_mul_of_nonneg_left ?_ hε) hsm
    show 2 * Bt * D.ρ m ^ (ct + 1) ≤ (2 * Bt + 2 * Dd) * D.ρ m ^ (ct + cd + 1)
    have := pow_le_pow_right₀ hρ1 (show ct + 1 ≤ ct + cd + 1 by omega)
    nlinarith [mul_nonneg hBt (sub_nonneg.mpr this), mul_nonneg (zero_le_one.trans hDd1) (sub_nonneg.mpr this),
      pow_nonneg hρ0.le (ct + 1), pow_nonneg hρ0.le (ct + cd + 1)]
  have hρcd : 1 ≤ D.ρ m ^ cd := one_le_pow₀ hρ1
  have hDρ : 1 ≤ Dd * D.ρ m ^ cd := one_le_mul_of_one_le_of_one_le hDd1 hρcd
  have hd0 : 0 ≤ ε * (Dd * D.ρ m ^ cd) := by positivity
  have hdle : ε * (Dd * D.ρ m ^ cd) ≤ 1 / 2 := by
    have hsm0 : ε * ((2 * Bt + 2 * Dd) * D.ρ m ^ (ct + cd + 1)) ≤ 1 := hsm
    have := mul_le_mul_of_nonneg_left (mono_pow hρ1 (a := cd) (c := ct + cd + 1) (b := 2 * Dd) (B := 2 * Bt + 2 * Dd)
      (by linarith) (by linarith) (by omega)) hε
    nlinarith
  have hdl : ε / 2 ≤ ε * (Dd * D.ρ m ^ cd) := by nlinarith
  have hd2' : ∀ j < k, D.coef m j * ε * D.ρ m ≤ ε * (Dd * D.ρ m ^ cd) := by
    intro j hj
    have hBj : D.B j ≤ Dd := by
      have := single_le_sum (f := D.B) (fun i _ => (hB i).le) (mem_range.mpr hj)
      linarith
    have hcj : D.c j + 1 ≤ cd := by
      have := single_le_sum (f := D.c) (fun i _ => Nat.zero_le _) (mem_range.mpr hj)
      omega
    calc D.coef m j * ε * D.ρ m = ε * (D.B j * D.ρ m ^ (D.c j + 1)) := by
          unfold FitData.coef
          ring
      _ ≤ ε * (Dd * D.ρ m ^ cd) := mul_le_mul_of_nonneg_left (mono_pow hρ1 (hB j).le hBj hcj) hε
  have he : ε ≤ 2 * D.rθ m * (ε * (Dd * D.ρ m ^ cd)) := by
    have hrθ := hJ.rad m
    have hr1 := hJ.inv_rad m
    have hcd1 : D.ρ m ≤ D.ρ m ^ cd := le_self_pow₀ hρ1 (by omega)
    have h2 : 1 ≤ 2 * D.rθ m * (Dd * D.ρ m ^ cd) := by
      nlinarith [mul_le_mul_of_nonneg_left hcd1 hrθ.1.le, mul_nonneg hrθ.1.le (sub_nonneg.mpr hDd1),
        mul_nonneg (mul_nonneg hrθ.1.le (sub_nonneg.mpr hDd1)) (pow_nonneg hρ0.le cd)]
    nlinarith [mul_le_mul_of_nonneg_left h2 hε]
  obtain ⟨z, hin, hz, hzt, hm⟩ := D.exists_param ⟨h, hg, hJ, htt, hB, hκ, hκ', hκκ'⟩ m hρ1 (hρ m) hε hdl hdle he y hx hk.le
    hd2' hrec hdf (fun _ => True) (fun _ _ => trivial) (fun ℓ _ hℓ => hθr ℓ hℓ)
  have TC := T y hx (fun i => thr (i.castAdd (L + 1))) (fun i => ε' (i.castAdd (L + 1))) ε _ z hε hd0 le_rfl hin hz
      (fun ℓ hℓ => hzt ℓ trivial hℓ) hm
    (fun i => by simpa [ChainPkg.ofFour] using hgood i) hη hS hSc hd1 hd2
  have e : D.ρ m * (ε * (Bt * D.ρ m ^ ct)) * 2 = ε * (2 * Bt * D.ρ m ^ (ct + 1)) := by ring
  exact Hs y hx ε hε (by linarith) TC

/-- Constants for the first `m` steps, each step claim holding at the constants of the earlier ones, for slot constants
`b` of a step that read only the slope-cube constants of the earlier steps. -/
theorem exists_consts (hJ : D.Jets K) (h : Admissible U K) (hg : PolyMaps U ∨ ∃ s, ∀ i, D.ρ i ≤ s)
    (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ m, 1 ≤ D.ρ m)
    (hρ : ∀ m, size U K (N m) ≤ D.ρ m) (H : Population U N D.ρ K) (hbr : ∀ j < K, Branched U N D.ρ j)
    (hκ : ∀ j < K, ∀ j' < K, D.κ j = D.κ j' → j = j') (hκ' : ∀ j < K, ∀ j' < K, D.κ' j = D.κ' j' → j = j')
    (hκκ' : ∀ j < K, ∀ j' < K, D.κ j ≠ D.κ' j') (b : (ℕ → ℝ) → (ℕ → ℕ) → ℕ → Fin (L + 1) → SlotBounds)
    (hb : ∀ B B' c c' k, (∀ j < k, B' j = B j ∧ c' j = c j) → b B' c' k = b B c k) :
    ∀ m ≤ K, ∃ (B : ℕ → ℝ) (c : ℕ → ℕ) (Q : ℕ → PkgBounds L), (∀ j, 0 < B j) ∧
      ∀ k < m, (D.withB B c).StepClaim K R k (b B c k) (Q k) (B k) (c k) := by
  intro m
  induction m with
  | zero =>
    exact fun _ =>
      ⟨fun _ => 1, fun _ => 0, fun _ => default, fun _ => one_pos, fun k hk => absurd hk (Nat.not_lt_zero k)⟩
  | succ m ih =>
    intro hn
    obtain ⟨B, c, Q, hB, hS⟩ := ih (Nat.le_of_succ_le hn)
    obtain ⟨Bk, ck, Qk, hBk, hC⟩ := (D.withB B c).step_stmt (R := R) (hJ.withB B c) h hg htt h1 hρ hB H hbr hκ hκ' hκκ' hn
        (b B c m)
    refine ⟨Function.update B m Bk, Function.update c m ck, Function.update Q m Qk, fun j => ?_, fun k hk => ?_⟩
    · by_cases hj : j = m
      · subst hj
        simpa using hBk
      · rw [Function.update_of_ne hj]
        exact hB j
    · have hold (j : ℕ) (hj : j < m) : (D.withB (Function.update B m Bk) (Function.update c m ck)).B j = B j ∧
          (D.withB (Function.update B m Bk) (Function.update c m ck)).c j = c j :=
        ⟨Function.update_of_ne hj.ne _ _, Function.update_of_ne hj.ne _ _⟩
      rcases Nat.lt_succ_iff_lt_or_eq.mp hk with hk | rfl
      · have e1 : Function.update B m Bk k = B k := Function.update_of_ne hk.ne _ _
        have e2 : Function.update c m ck k = c k := Function.update_of_ne hk.ne _ _
        have e3 : Function.update Q m Qk k = Q k := Function.update_of_ne hk.ne _ _
        rw [e1, e2, e3, hb B (Function.update B m Bk) c (Function.update c m ck) k fun j hj => hold j (hj.trans hk)]
        exact StepClaim.congr D (fun j hj => hold j (hj.trans hk)) (hS k hk)
      · simp only [Function.update_self]
        rw [hb B (Function.update B k Bk) c (Function.update c k ck) k fun j hj => hold j hj]
        exact StepClaim.congr D (fun j hj => hold j hj) hC

end FitData

end TensorEngine.DyckTracking
