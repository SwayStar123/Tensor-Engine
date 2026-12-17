import TensorEngine.Proofs.DyckTracking.FbInduction

/-! The slots of the forward induction exist: the function of every moment scalar and the observable are parametrised
tests of the fitted cube through θ-jets, so `theta_test_close` gives each a slot chain whose constants depend on the
slope-cube constants of the earlier steps only. -/

open MeasureTheory Finset Real

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k p : ℕ} {R : WithTop ℝ} {U : Usage C M L}
  {N : ι → PosProfile C}

/-- The coordinates of a prefix of output class `a`. -/
def classRead (U : Usage C M L) (a : C) (k : ℕ) : Finset ℕ := (range k).filter fun j => U.skeleton.outputClass j = a

omit [Fintype C] [Nonempty C] in
lemma mask_eq_keepRow (a : C) (u : Row k) : U.skeleton.mask a u = keepRow (classRead U a k) u := by
  funext i
  simp [VarDim.Program.mask, keepRow, classRead]

omit [Fintype C] [Nonempty C] in
lemma classRead_weight {a : C} {j : ℕ} (h : U.skeleton.outputClass j ≠ a) :
    (if j ∈ classRead U a k then (1 : ℝ) else 0) = 0 :=
  if_neg (by simp [classRead, h])

omit [Fintype C] [Nonempty C] in
lemma restrRow_self {u : Row k} : GenX.restrRow le_rfl u = u := rfl

lemma norm_prior_le (ℓ : Fin L) (t : Row L) : ‖prior ℓ t‖ ≤ ‖t‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr fun _ => norm_le_pi_norm t _

omit [Fintype C] [Nonempty C] in
/-- A function of the masked row with a polynomial θ-jet has a θ-jet reading the coordinates of the class. -/
lemma classJet {l : ℕ} {S : Set (Row l)} {g g' : Row k → Row l → ℝ} {A : ℝ} {d e : ℕ} (hg : PolyJetBy A d e S g)
    (a : C) (hg' : ∀ u θ, g' u θ = g (U.skeleton.mask a u) θ) :
    ∃ Γ : Row k → Mask l → Row l → ℝ, (∀ (c : Row l) (r : ℝ), 0 < r → r ≤ 1 → Metric.closedBall c r ⊆ S →
      TJet (A * (2 + ‖c‖) ^ e) d c r g' Γ) ∧
      ∀ u v : Row k, (∀ i : Fin k, i.val ∈ classRead U a k → u i = v i) → Γ u = Γ v := by
  obtain ⟨-, Γ, hT⟩ := hg
  refine ⟨fun u => Γ (keepRow (classRead U a k) u), fun c r hr hr1 hc => ?_, fun u v huv => ?_⟩
  · refine (hT c r hr hr1 hc).comp hr.le _ (measurable_keepRow _) (norm_keepRow_le _) fun u => funext fun θ => ?_
    rw [hg' u θ, mask_eq_keepRow]
  · refine congrArg Γ (funext fun i => ?_)
    by_cases hi : i.val ∈ classRead U a k
    · simp only [keepRow, if_pos hi]
      exact huv i hi
    · simp only [keepRow, if_neg hi]

namespace FitData

variable (D : FitData U N p)

omit [Fintype C] [Nonempty C] in
/-- The cube jets of a polynomial θ-jet of a function of the masked row, with the box centred at `cen`, are controlled
parametrised oscillations reading the class. -/
lemma pulled_class_posc (hJ : D.Jets K) {l : ℕ} {ι' : Fin l → Fin p} (hι : StrictMono ι') {cen : ι → Row l}
    {S : Set (Row l)} (hB : ∀ m, Metric.closedBall (cen m) (D.rθ m) ⊆ S)
    {g g' : Row k → Row l → ℝ} {A : ℝ} {d e : ℕ} (hg : PolyJetBy A d e S g) (a : C)
    (hg' : ∀ u θ, g' u θ = g (U.skeleton.mask a u) θ) :
    ∃ Γ : Row k → Mask l → Row l → ℝ,
      (∀ m, POsc (2 ^ l * (A * (2 + ‖cen m‖) ^ e) * 2) d (fun _ j => if j ∈ classRead U a k then 1 else 0)
        fun u => pullJ ι' (cubeJ (cen m) (D.rθ m) (Γ u))) ∧
      ∀ m u z, pullJ ι' (cubeJ (cen m) (D.rθ m) (Γ u)) (base p) z =
        g' u fun i => cen m i + D.rθ m * (2 * z (ι' i) - 1) := by
  obtain ⟨Γ, hT, hS⟩ := classJet hg a hg'
  refine ⟨Γ, fun m => ?_, fun m u z => ?_⟩
  · exact (hT (cen m) (D.rθ m) (hJ.boxes.pos m).1 (hJ.boxes.pos m).2 (hB m)).posc_pull hι
      (hJ.boxes.pos m).1.le (hJ.boxes.pos m).2 hS
  · have h0 : (univ.filter fun i : Fin l => base l i = true).card = 0 := by simp [base]
    rw [pullJ_base, cubeJ, h0, pow_zero, one_mul]
    exact congrFun ((hT (cen m) (D.rθ m) (hJ.boxes.pos m).1 (hJ.boxes.pos m).2 (hB m)).at_base u) _

/-- Parametrised tests reading the class `a` with weights `w` and constants bounded by `Bv ρ^cv` have slot chains of
common constants through which they are close at matching parameters. -/
theorem exists_slot_of_posc (hJ : D.Jets K) (hθ : ∀ j < K, Ctl D.ρ fun m => ‖thetaStar U (N m) j‖)
    (h : Admissible U K) (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ m, 1 ≤ D.ρ m)
    (hρ : ∀ m, size U K (N m) ≤ D.ρ m) (hB : ∀ j, 0 ≤ D.B j) (H : Population U N D.ρ K) (hk : k ≤ K) (a : C)
    {Bv : ℝ} (hBv : 0 ≤ Bv) (cv q : ℕ) {w : ℕ → ℝ} (hw : ∀ j < k, U.skeleton.outputClass j ≠ a → w j = 0) :
    ∃ (b : SlotBounds) (Bc : ℝ) (cc : ℕ), 0 ≤ Bc ∧ ∀ {V : ι → ℝ}, (∀ m, |V m| ≤ Bv * D.ρ m ^ cv) →
      ∀ {F : ι → Row k → Jet p}, (∀ m, POsc (V m) q (fun _ => w) (F m)) →
      ∃ S : Slot U p D.ρ a k, S.toSlotBounds = b ∧ ∀ m, SlotTest K R D m a k (S.G m) (F m) (Bc * D.ρ m ^ cc) := by
  obtain ⟨B, B₁, c, c₁, r, hB0, hB1, T⟩ := D.theta_test_close (R := R) hJ hθ h htt h1 hρ hB H hk q a
  refine ⟨⟨Bv * B₁, cv + c₁, r, mul_nonneg hBv hB1⟩, Bv * B, cv + c, mul_nonneg hBv hB0, fun {V} hV {F} hF => ?_⟩
  choose G v hG hR hX using fun m =>
    T m (Bv * D.ρ m ^ cv) w (F m) ((hF m).relax ((le_abs_self _).trans (hV m))) hw
  refine ⟨⟨⟨Bv * B₁, cv + c₁, r, mul_nonneg hBv hB1⟩, G, fun m j hj =>
    ((hG m j hj).relax (le_of_eq (by ring))).toPFam, hR⟩, rfl, fun m => ?_⟩
  have := hX m
  rwa [show Bv * D.ρ m ^ cv * B * D.ρ m ^ c = Bv * B * D.ρ m ^ (cv + c) by ring] at this

/-- The slot of the function of a moment scalar at its own step: the parametrised test `ψ` of the cube through the
θ-jet of the moment on the boxes. -/
theorem moment_slot (hF : D.Fitted K) (h1 : ∀ m, 1 ≤ D.ρ m) (hρ : ∀ m, size U K (N m) ≤ D.ρ m)
    (H : Population U N D.ρ K) {ℓ : Fin L} (hℓ : U.skeleton.time ℓ = k) (hk : k ≤ K) :
    ∃ (S : Slot U p D.ρ (U.skeleton.momentClass ℓ) k) (Bc : ℝ) (cc : ℕ), 0 ≤ Bc ∧
      ∀ ψ, U.skeleton.scalar ℓ = .moment ψ → ∃ F : ι → Row k → Jet p,
        (∀ m u z, F m u (base p) z = ψ (GenX.restrRow hℓ.le (U.skeleton.mask (U.skeleton.momentClass ℓ) u),
          prior ℓ (D.thz k m z))) ∧
        ∀ m, SlotTest K R D m (U.skeleton.momentClass ℓ) k (S.G m) (F m) (Bc * D.ρ m ^ cc) := by
  subst hℓ
  cases hs : U.skeleton.scalar ℓ with
  | map Φ => exact ⟨Slot.zero U p D.ρ _ _, 0, 0, le_rfl, fun ψ h => by cases h⟩
  | moment ψ =>
    obtain ⟨Sψ, ⟨A, d, e, hψ⟩, hBψ⟩ := hF.jets.boxes.moments ℓ ψ hs
    obtain ⟨Γ, hP, hv⟩ := D.pulled_class_posc hF.jets (ι' := fun i => D.κθ (Fin.castLT i (i.isLt.trans ℓ.isLt)))
      (fun _ _ hab => hF.jets.mono hab) (cen := fun m => prior ℓ (thetaStar U (N m) (U.skeleton.time ℓ))) hBψ
      (g := fun u θ => ψ (u, θ)) (g' := fun u θ => ψ (U.skeleton.mask (U.skeleton.momentClass ℓ) u, θ)) hψ
      (U.skeleton.momentClass ℓ) fun _ _ => rfl
    have hc : Ctl D.ρ fun m => ‖prior ℓ (thetaStar U (N m) (U.skeleton.time ℓ))‖ :=
      (D.ctl_thetaStar H hk).mono fun m => by
        rw [abs_of_nonneg (norm_nonneg _), abs_of_nonneg (norm_nonneg _)]
        exact norm_prior_le ℓ _
    obtain ⟨Bv, cv, hBv, hVb⟩ := (Ctl.const D.ρ (2 ^ ℓ.val * A)).mul h1
      (((Ctl.const D.ρ 2).add h1 hc).pow h1 e) |>.mul h1 (Ctl.const D.ρ 2)
    obtain ⟨b, Bc, cc, h0, hS⟩ := D.exists_slot_of_posc (R := R) hF.jets (fun j hj => D.ctl_thetaStar H hj.le) hF.adm
      hF.link h1 hρ (fun j => (hF.pos j).le) H hk (U.skeleton.momentClass ℓ) hBv cv d
      (w := fun j => if j ∈ classRead U (U.skeleton.momentClass ℓ) (U.skeleton.time ℓ) then 1 else 0)
      (fun j _ hj => classRead_weight hj)
    obtain ⟨S, -, hS⟩ := hS (fun m => by simpa only [mul_assoc, mul_comm, mul_left_comm] using hVb m) hP
    refine ⟨S, Bc, cc, h0, fun ψ' hψ' => ?_⟩
    cases hψ'
    exact ⟨fun m u => pullJ _ (cubeJ _ (D.rθ m) (Γ u)), fun m u z => by
      beta_reduce
      rw [hv, restrRow_self]
      rfl, hS⟩

/-- The slot of an observable with polynomial θ-jet envelope `(A, d, e)` reading the class of the end: common
constants for all of them. -/
theorem observable_slot (hF : D.Fitted K) (h1 : ∀ m, 1 ≤ D.ρ m) (hρ : ∀ m, size U K (N m) ≤ D.ρ m)
    (H : Population U N D.ρ K) {S₀ : Set (Row L)} (hS₀ : ∀ m, Metric.closedBall (thetaStar U (N m) K) (D.rθ m) ⊆ S₀)
    (A : ℝ) (d e : ℕ) :
    ∃ (b : SlotBounds) (Bc : ℝ) (cc : ℕ), 0 ≤ Bc ∧ ∀ {f : Row K → Row L → ℝ}, PolyJetBy A d e S₀ f →
      (∀ θ, Reads U D.cls fun u => f u θ) →
      ∃ (S : Slot U p D.ρ D.cls K), S.toSlotBounds = b ∧ ∃ F : ι → Row K → Jet p,
        (∀ m u z, F m u (base p) z = f u (D.thz K m z)) ∧
        ∀ m, SlotTest K R D m D.cls K (S.G m) (F m) (Bc * D.ρ m ^ cc) := by
  obtain ⟨Bv, cv, hBv, hVb⟩ := (Ctl.const D.ρ (2 ^ L * A)).mul h1
    (((Ctl.const D.ρ 2).add h1 (D.ctl_thetaStar H le_rfl)).pow h1 e) |>.mul h1 (Ctl.const D.ρ 2)
  obtain ⟨b, Bc, cc, h0, hS⟩ := D.exists_slot_of_posc (R := R) hF.jets (fun j hj => D.ctl_thetaStar H hj.le) hF.adm
    hF.link h1 hρ (fun j => (hF.pos j).le) H le_rfl D.cls hBv cv d
    (w := fun j => if j ∈ classRead U D.cls K then 1 else 0) (fun j _ hj => classRead_weight hj)
  refine ⟨b, Bc, cc, h0, fun {f} hfJ hfR => ?_⟩
  obtain ⟨Γ, hP, hv⟩ := D.pulled_class_posc hF.jets (ι' := D.κθ) hF.jets.mono
    (cen := fun m => thetaStar U (N m) K) hS₀ hfJ D.cls (g' := f) fun u θ => ((hfR θ).mask u).symm
  obtain ⟨S, hSb, hS⟩ := hS (fun m => by simpa only [mul_assoc, mul_comm, mul_left_comm] using hVb m) hP
  exact ⟨S, hSb, fun m u => pullJ _ (cubeJ _ (D.rθ m) (Γ u)), hv, hS⟩

/-- The slots of a step serve the tests of its scalars, and at the last step the observable `f`, with constants
`Bc * ρ ^ cc` of the test. -/
def SlotSpec (K : ℕ) (R : WithTop ℝ) (k : ℕ) (f : Row K → Row L → ℝ) (S : Slots U p D.ρ D.cls k)
    (Bc : Fin (L + 1) → ℝ) (cc : Fin (L + 1) → ℕ) : Prop :=
  (∀ x, 0 ≤ Bc x) ∧
  (∀ (ℓ : Fin L) (hℓ : U.skeleton.time ℓ = k), k ≤ K → ∀ ψ, U.skeleton.scalar ℓ = .moment ψ →
    ∃ F : ι → Row k → Jet p,
      (∀ m u z, F m u (base p) z = ψ (GenX.restrRow hℓ.le (U.skeleton.mask (U.skeleton.momentClass ℓ) u),
        prior ℓ (D.thz k m z))) ∧
      ∀ m, SlotTest K R D m (U.skeleton.momentClass ℓ) k ((S ℓ.castSucc).G m) (F m)
        (Bc ℓ.castSucc * D.ρ m ^ cc ℓ.castSucc)) ∧
  (∀ hkK : k = K, ∃ F : ι → Row k → Jet p, (∀ m u z, F m u (base p) z = f (hkK ▸ u) (D.thz k m z)) ∧
    ∀ m, SlotTest K R D m D.cls k ((S (Fin.last L)).G m) (F m) (Bc (Fin.last L) * D.ρ m ^ cc (Fin.last L)))

/-- Slots of every step exist for the tests of the scalars and for every observable under a polynomial θ-jet envelope,
with constants independent of the observable. -/
theorem exists_slots (hF : D.Fitted K) (h1 : ∀ m, 1 ≤ D.ρ m) (hρ : ∀ m, size U K (N m) ≤ D.ρ m)
    (H : Population U N D.ρ K) {S₀ : Set (Row L)} (hS₀ : ∀ m, Metric.closedBall (thetaStar U (N m) K) (D.rθ m) ⊆ S₀)
    (A : ℝ) (d e : ℕ) (k : ℕ) :
    ∃ (b : Fin (L + 1) → SlotBounds) (Bc : Fin (L + 1) → ℝ) (cc : Fin (L + 1) → ℕ), (∀ x, 0 ≤ Bc x) ∧
      ∀ {f : Row K → Row L → ℝ}, PolyJetBy A d e S₀ f → (∀ θ, Reads U D.cls fun u => f u θ) →
        ∃ S : Slots U p D.ρ D.cls k, (∀ x, (S x).toSlotBounds = b x) ∧ D.SlotSpec K R k f S Bc cc := by
  have hm : ∀ ℓ : Fin L, ∃ (S : Slot U p D.ρ (slotClass U D.cls k ℓ.castSucc) k) (Bc : ℝ) (cc : ℕ), 0 ≤ Bc ∧
      ∀ (hℓ : U.skeleton.time ℓ = k), k ≤ K → ∀ ψ, U.skeleton.scalar ℓ = .moment ψ → ∃ F : ι → Row k → Jet p,
        (∀ m u z, F m u (base p) z = ψ (GenX.restrRow hℓ.le (U.skeleton.mask (U.skeleton.momentClass ℓ) u),
          prior ℓ (D.thz k m z))) ∧
        ∀ m, SlotTest K R D m (U.skeleton.momentClass ℓ) k (S.G m) (F m) (Bc * D.ρ m ^ cc) := fun ℓ => by
    by_cases hh : U.skeleton.time ℓ = k ∧ k ≤ K
    · obtain ⟨S, Bc, cc, h0, hS⟩ := D.moment_slot (R := R) hF h1 hρ H hh.1 hh.2
      refine ⟨S.cast (by simp [slotClass, hh.1]), Bc, cc, h0, fun hℓ _ ψ hψ => ?_⟩
      obtain ⟨F, hv, hT⟩ := hS ψ hψ
      refine ⟨F, hv, fun m => ?_⟩
      rw [Slot.cast_G]
      exact hT m
    · exact ⟨Slot.zero U p D.ρ _ k, 0, 0, le_rfl, fun hℓ hk => absurd ⟨hℓ, hk⟩ hh⟩
  choose Sm Bm cm h0m hSm using hm
  have hl : ∃ (bl : SlotBounds) (Bl : ℝ) (cl : ℕ), 0 ≤ Bl ∧ ∀ {f : Row K → Row L → ℝ}, PolyJetBy A d e S₀ f →
      (∀ θ, Reads U D.cls fun u => f u θ) → ∃ S : Slot U p D.ρ D.cls k, S.toSlotBounds = bl ∧
        ∀ hkK : k = K, ∃ F : ι → Row k → Jet p, (∀ m u z, F m u (base p) z = f (hkK ▸ u) (D.thz k m z)) ∧
          ∀ m, SlotTest K R D m D.cls k (S.G m) (F m) (Bl * D.ρ m ^ cl) := by
    by_cases hkK : k = K
    · subst hkK
      obtain ⟨bl, Bc, cc, h0, hS⟩ := D.observable_slot (R := R) hF h1 hρ H hS₀ A d e
      exact ⟨bl, Bc, cc, h0, fun hf hr => by
        obtain ⟨S, hb, F, hv, hT⟩ := hS hf hr
        exact ⟨S, hb, fun _ => ⟨F, hv, hT⟩⟩⟩
    · exact ⟨(Slot.zero U p D.ρ D.cls k).toSlotBounds, 0, 0, le_rfl, fun _ _ =>
        ⟨Slot.zero U p D.ρ D.cls k, rfl, fun h => absurd h hkK⟩⟩
  obtain ⟨bl, Bl, cl, h0l, hSl⟩ := hl
  have hb (Sl : Slot U p D.ρ D.cls k) (x : Fin (L + 1)) : (Slots.ofParts Sl Sm x).toSlotBounds =
      Fin.lastCases Sl.toSlotBounds (fun ℓ => (Sm ℓ).toSlotBounds) x := by
    induction x using Fin.lastCases with
    | last => simp [Slots.ofParts, Slot.cast_bounds]
    | cast ℓ => simp [Slots.ofParts]
  refine ⟨Fin.lastCases bl fun ℓ => (Sm ℓ).toSlotBounds, Fin.lastCases Bl Bm, Fin.lastCases cl cm, fun x => ?_,
    fun {f} hfJ hfR => ?_⟩
  · induction x using Fin.lastCases with
    | last => simpa using h0l
    | cast ℓ => simpa using h0m ℓ
  obtain ⟨Sl, hSlb, hSlt⟩ := hSl hfJ hfR
  refine ⟨Slots.ofParts Sl Sm, fun x => by rw [hb, hSlb], fun x => ?_, fun ℓ hℓ hk ψ hψ => ?_, fun hkK => ?_⟩
  · induction x using Fin.lastCases with
    | last => simpa using h0l
    | cast ℓ => simpa using h0m ℓ
  · obtain ⟨F, hv, hT⟩ := hSm ℓ hℓ hk ψ hψ
    exact ⟨F, hv, fun m => by simpa [Slots.ofParts] using hT m⟩
  · obtain ⟨F, hv, hT⟩ := hSlt hkK
    refine ⟨F, hv, fun m => ?_⟩
    rw [Slots.ofParts_last_G]
    simpa using hT m

omit [Fintype C] [Nonempty C] in
/-- The coefficient of a slot test with a controlled constant is controlled by the size. -/
lemma slot_budget (h1 : ∀ m, 1 ≤ D.ρ m) (κ : ℝ) (cc k : ℕ) :
    ∃ (Cm : ℝ) (cm : ℕ), ∀ m, 1 + p * (κ * D.ρ m ^ cc) * (D.ρ m + ∑ j ∈ range k, D.coef m j * D.ρ m) ≤
      Cm * D.ρ m ^ cm := by
  have hρ : Ctl D.ρ D.ρ := Ctl.size D.ρ fun m => zero_le_one.trans (h1 m)
  have hq := (Ctl.const D.ρ 1).add h1 (((Ctl.const D.ρ (p : ℝ)).mul h1 ((Ctl.const D.ρ κ).mul h1 (hρ.pow h1 cc))).mul h1
    (hρ.add h1 (Ctl.sum h1 (range k) fun j _ => ((Ctl.const D.ρ (D.B j)).mul h1 (hρ.pow h1 (D.c j))).mul h1 hρ)))
  obtain ⟨Cm, cm, -, hb⟩ := hq
  exact ⟨Cm, cm, fun m => (le_abs_self _).trans (hb m)⟩

end FitData

/-- The slope-cube constants cut off from step `k` on. -/
def cutB (B : ℕ → ℝ) (k : ℕ) : ℕ → ℝ := fun j => if j < k then B j else 1

/-- The slope-cube exponents cut off from step `k` on. -/
def cutc (c : ℕ → ℕ) (k : ℕ) : ℕ → ℕ := fun j => if j < k then c j else 0

lemma cutB_pos {B : ℕ → ℝ} (hB : ∀ j, 0 < B j) (k j : ℕ) : 0 < cutB B k j := by
  unfold cutB
  split_ifs
  exacts [hB j, one_pos]

lemma cut_congr {B B' : ℕ → ℝ} {c c' : ℕ → ℕ} {k : ℕ} (h : ∀ j < k, B' j = B j ∧ c' j = c j) :
    cutB B' k = cutB B k ∧ cutc c' k = cutc c k := by
  refine ⟨funext fun j => ?_, funext fun j => ?_⟩
  · by_cases hj : j < k
    · simp [cutB, hj, (h j hj).1]
    · simp [cutB, hj]
  · by_cases hj : j < k
    · simp [cutc, hj, (h j hj).2]
    · simp [cutc, hj]

namespace FitData

variable (D : FitData U N p)

/-- Chains of every step whose slots are fitted tests of every moment scalar and of every observable under a
polynomial θ-jet envelope: the slope-cube constants, the chain constants and the slot budgets are fixed before the
observable and the chains of an observable have the fixed constants. They are the witness of the hypotheses of
`fb_good_error`, for the same `D.withB B c` that the induction consumes. -/
theorem exists_fb_chains (hF : D.Fitted K) (h1 : ∀ m, 1 ≤ D.ρ m) (hρ : ∀ m, size U K (N m) ≤ D.ρ m)
    (H : Population U N D.ρ K) (hbr : ∀ j < K, Branched U N D.ρ j) {S₀ : Set (Row L)}
    (hS₀ : ∀ m, Metric.closedBall (thetaStar U (N m) K) (D.rθ m) ⊆ S₀) (A : ℝ) (d e : ℕ) :
    ∃ (B : ℕ → ℝ) (c : ℕ → ℕ) (σ : Fin (K + 1) → PkgBounds L) (Cm : Fin L → ℝ) (cm : Fin L → ℕ) (Mf : ℝ) (cf : ℕ),
      (∀ j, 0 < B j) ∧ ∀ {f : Row K → Row L → ℝ}, PolyJetBy A d e S₀ f → (∀ θ, Reads U D.cls fun u => f u θ) →
        ∃ ch : Chains (D.withB B c) K R, ch.bounds = σ ∧ ∀ ix, MomentSlot K R (D.withB B c) ch ix Cm cm ∧
          ObservableSlot K R (D.withB B c) ch ix f Mf cf := by
  have hS : ∀ (k : ℕ) (B : ℕ → ℝ) (c : ℕ → ℕ), ∃ (b : Fin (L + 1) → SlotBounds) (Bc : Fin (L + 1) → ℝ)
      (cc : Fin (L + 1) → ℕ), (∀ j, 0 < B j) → (∀ x, 0 ≤ Bc x) ∧ ∀ {f : Row K → Row L → ℝ},
        PolyJetBy A d e S₀ f → (∀ θ, Reads U D.cls fun u => f u θ) → ∃ S : Slots U p D.ρ D.cls k,
          (∀ x, (S x).toSlotBounds = b x) ∧ (D.withB B c).SlotSpec K R k f S Bc cc := fun k B c => by
    by_cases hB : ∀ j, 0 < B j
    · obtain ⟨b, Bc, cc, h0, hs⟩ := (D.withB B c).exists_slots (R := R) (hF.withB c hB) h1 hρ H hS₀ A d e k
      exact ⟨b, Bc, cc, fun _ => ⟨h0, hs⟩⟩
    · exact ⟨fun _ => (Slot.zero U p D.ρ D.cls k).toSlotBounds, 0, 0, fun h => absurd h hB⟩
  choose bs Bc cc hsl using hS
  obtain ⟨B, c, hB, σ, hch⟩ := exists_chains D (R := R) hF.jets hF.adm hF.maps hF.link h1 hρ H hbr hF.kap hF.kap' hF.kapkap'
    (fun B c k x => bs k (cutB B k) (cutc c k) x) fun B B' c c' k h => by
      obtain ⟨e1, e2⟩ := cut_congr h
      simp only [e1, e2]
  have hBc (k : ℕ) : ∀ j < k, B j = cutB B k j ∧ c j = cutc c k j := fun j hj => by simp [cutB, cutc, hj]
  have h0 : ∀ m, 0 ≤ D.ρ m := fun m => zero_le_one.trans (h1 m)
  choose Cm cm hCm using fun ℓ : Fin L => (D.withB B c).slot_budget h1
    (Bc (U.skeleton.time ℓ) (cutB B (U.skeleton.time ℓ)) (cutc c (U.skeleton.time ℓ)) ℓ.castSucc)
    (cc (U.skeleton.time ℓ) (cutB B (U.skeleton.time ℓ)) (cutc c (U.skeleton.time ℓ)) ℓ.castSucc)
    (U.skeleton.time ℓ)
  obtain ⟨Mf, cf, hMf⟩ := (D.withB B c).slot_budget h1 (Bc K (cutB B K) (cutc c K) (Fin.last L))
    (cc K (cutB B K) (cutc c K) (Fin.last L)) K
  refine ⟨B, c, σ, Cm, cm, Mf, cf, hB, fun {f} hfJ hfR => ?_⟩
  choose S hSb hsp using fun k => ((hsl k (cutB B k) (cutc c k) (cutB_pos hB k)).2 hfJ hfR)
  obtain ⟨ch, hσ, hG⟩ := hch S hSb
  refine ⟨ch, hσ, fun ix => ⟨fun ℓ hℓ ψ hψ => ?_, ?_⟩⟩
  · obtain ⟨F, hv, hT⟩ := (hsp (U.skeleton.time ℓ)).2.1 ℓ rfl hℓ ψ hψ
    refine ⟨F ix, _, mul_nonneg ((hsl _ _ _ (cutB_pos hB _)).1 _) (pow_nonneg (h0 ix) _), hCm ℓ ix, hv ix, ?_⟩
    rw [hG _ _ ℓ.castSucc]
    exact SlotTest.congr D (fun j hj => hBc _ j hj) (hT ix)
  · obtain ⟨F, hv, hT⟩ := (hsp K).2.2 rfl
    refine ⟨F ix, _, mul_nonneg ((hsl K _ _ (cutB_pos hB _)).1 _) (pow_nonneg (h0 ix) _), hMf ix, hv ix, ?_⟩
    rw [hG _ _ (Fin.last L)]
    exact SlotTest.congr D (fun j hj => hBc _ j hj) (hT ix)

end FitData

end TensorEngine.DyckTracking
