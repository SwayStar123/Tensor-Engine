import TensorEngine.Core.Gauss
import TensorEngine.Proofs.Core.Cell
import TensorEngine.Proofs.Core.Program

/-! Soundness of the Gaussian expectation checker (`Core/Gauss.lean`): `expect_sound`. Measurability comes from the
program's structure, integrability and the tails from the growth bound (`growOps`, a Chernoff bound through the
Gaussian mgf), each cell from the midpoint rule (`midpoint_rule`) or the flat rule. -/

open MeasureTheory ProbabilityTheory Set

noncomputable section

namespace TensorEngine.Core.Interval

/-! ### Measurability -/

/-- The algebra with one value, total everywhere. -/
def unitOps : Ops Unit :=
  ⟨fun _ => (), (), fun _ => (), (), fun _ _ => (), fun _ _ => (), fun _ _ => (), fun _ => (), fun _ => (),
    fun _ => some (), fun _ => some (), fun _ => (), fun _ => (), fun _ => (), fun _ => some (), fun _ => some ()⟩

lemma unitOps_run : ∀ (p : List Instr) (st : Slots Unit) (n : ℕ), ∃ st', unitOps.run p st n = some st'
  | [], st, _ => ⟨st, rfl⟩
  | ins :: p, st, n => by
    obtain ⟨a, ha⟩ : ∃ a, unitOps.step st n ins = some a := by cases ins <;> exact ⟨(), rfl⟩
    simpa only [Ops.run, ha, Option.bind_some] using unitOps_run p (st.push a) (n + 1)

lemma continuous_softplusR : Continuous softplusR :=
  (continuous_const.add Real.continuous_exp).log fun t => (add_pos one_pos (Real.exp_pos t)).ne'

lemma measurable_sound (ρ : ℕ → ℝ) :
    Ops.Sound (fun (F : ℝ → RJ) (_ : Unit) => Measurable fun z => (F z).v) (jetOps ρ) unitOps where
  rat _ := measurable_const
  pi := measurable_const
  param _ := measurable_const
  var := measurable_id
  add ha hb := ha.add hb
  sub ha hb := ha.sub hb
  mul ha hb := ha.mul hb
  neg ha := ha.neg
  sq ha := ha.pow_const 2
  inv ha _ := ⟨_, rfl, measurable_inv.comp ha⟩
  sqrt ha _ := ⟨_, rfl, Real.continuous_sqrt.measurable.comp ha⟩
  exp ha := Real.measurable_exp.comp ha
  tanh ha := continuous_tanh'.measurable.comp ha
  erf ha := continuous_erf.measurable.comp ha
  sin ha _ := ⟨_, rfl, Real.measurable_sin.comp ha⟩
  softplus ha _ := ⟨_, rfl, continuous_softplusR.measurable.comp ha⟩

/-- A finished real-jet run computes `denote` in its value components. -/
lemma denote_eq_slot {p : List Instr} {ρ : ℕ → ℝ} {st : Slots (ℝ → RJ)} (hst : (jetOps ρ).run p [] 0 = some st)
    (k : ℕ) : denote p k ρ = fun z => ((jetOps ρ).slot st p.length k z).v :=
  funext fun z => by rw [← realJet_v]; simp only [realJet, hst, Option.elim_some]

theorem measurable_denote (p : List Instr) (k : ℕ) (ρ : ℕ → ℝ) : Measurable (denote p k ρ) := by
  obtain ⟨St, hSt⟩ := unitOps_run p [] 0
  obtain ⟨st, hst, hrel⟩ := Ops.slot_rel (measurable_sound ρ) hSt
  rw [denote_eq_slot hst]
  exact hrel k

/-! ### The density -/

local notation "φ" => gaussianPDFReal 0 1

/-- The density's parameter. -/
def pdfρ (i : ℕ) : ℝ := if i = 0 then (Real.sqrt (2 * Real.pi))⁻¹ else 0

lemma denote_pdf (z : ℝ) : denote pdf 6 pdfρ z = φ z := by
  dsimp_denote [pdf]
  simp only [pdfρ, ite_true, gaussianPDFReal, NNReal.coe_one, mul_one, sub_zero]
  push_cast
  ring_nf

lemma inBox_pdf : InBox [pdfC] pdfρ := by
  intro i
  rcases i with _ | i
  · have h := Ival.mem_mul (Ival.mem_ofInt 2) Ival.mem_pi
    push_cast at h
    exact Ival.mem_inv (Ival.mem_sqrt h) (by decide +kernel)
  · simpa [pdfρ, nth] using Ival.mem_zero

lemma pdf_neg (z : ℝ) : φ (-z) = φ z := by simp [gaussianPDFReal]

lemma integrable_mul_pdf {f : ℝ → ℝ} (hf : Integrable f (gaussianReal 0 1)) : Integrable fun z => f z * φ z := by
  rw [gaussianReal_of_var_ne_zero 0 one_ne_zero, integrable_withDensity_iff_integrable_smul'
    (measurable_gaussianPDF 0 1) (ae_of_all _ fun _ => gaussianPDF_lt_top)] at hf
  simpa only [toReal_gaussianPDF, smul_eq_mul, mul_comm] using hf

lemma integral_eq_mul_pdf (f : ℝ → ℝ) : ∫ z, f z ∂(gaussianReal 0 1) = ∫ z, f z * φ z := by
  rw [integral_gaussianReal_eq_integral_smul one_ne_zero]
  simp only [smul_eq_mul, mul_comm]

lemma integral_exp_mul_pdf (b : ℝ) : ∫ z, Real.exp (b * z) * φ z = Real.exp (b ^ 2 / 2) := by
  rw [← integral_eq_mul_pdf]
  have h := congrFun (mgf_id_gaussianReal (μ := 0) (v := 1)) b
  simp only [mgf, id, zero_mul, NNReal.coe_one, one_mul, zero_add] at h
  exact h

/-! ### Cells -/

lemma grid_div {G : ℕ} (hG : G ≤ P) (n : ℤ) : ((n * Ival.pow2 (P - G) : ℤ) : ℝ) / 2 ^ P = n / 2 ^ G := by
  rw [Ival.pow2_eq]
  push_cast
  rw [pow_sub₀ _ two_ne_zero hG]
  field_simp

lemma mid_div {G : ℕ} (hG : G < P) (a b : ℤ) :
    (((a + b) * Ival.pow2 (P - G - 1) : ℤ) : ℝ) / 2 ^ P = ((a : ℝ) / 2 ^ G + b / 2 ^ G) / 2 := by
  rw [Ival.pow2_eq, Nat.sub_sub]
  push_cast
  rw [pow_sub₀ _ two_ne_zero hG, pow_succ]
  field_simp

lemma mem_grid {G : ℕ} (hG : G ≤ P) {a b : ℤ} {x : ℝ} (hx : x ∈ Icc ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G)) :
    Ival.Mem ⟨a * Ival.pow2 (P - G), b * Ival.pow2 (P - G)⟩ x :=
  ⟨by rw [grid_div hG]; exact hx.1, by rw [grid_div hG]; exact hx.2⟩

lemma Ival.mem_meet {I J : Ival} {x : ℝ} (hI : I.Mem x) (hJ : J.Mem x) : (I.meet J).Mem x := by
  have hp := Ival.two_pow_pos P
  constructor
  · rcases le_total I.lo J.lo with h | h
    · simpa [Ival.meet, max_eq_right h] using hJ.1
    · simpa [Ival.meet, max_eq_left h] using hI.1
  · rcases le_total I.hi J.hi with h | h
    · simpa [Ival.meet, min_eq_left h] using hI.2
    · simpa [Ival.meet, min_eq_right h] using hJ.2

/-- The output of a one-slot run. -/
lemma outs_one {α : Type} {o : Ops α} {p : List Instr} {k : ℕ} {A : α} (h : o.outs p [k] = some [A]) :
    ∃ St, o.run p [] 0 = some St ∧ A = o.slot St p.length k := by
  obtain ⟨St, hSt, he⟩ := Option.map_eq_some_iff.mp h
  exact ⟨St, hSt, (List.cons.inj he).1.symm⟩

lemma densAt_mem {box : List Ival} {ρ : ℕ → ℝ} (hρ : InBox box ρ) {p : List Instr} {k : ℕ} {X I : Ival}
    (h : densAt box p k X = some I) : ∀ x, X.Mem x → I.Mem (denote p k ρ x * φ x) := by
  unfold densAt at h
  split at h
  · rename_i A B hA hB
    obtain rfl := Option.some_inj.mp h
    obtain ⟨F, hF, hFm⟩ := ival_mem hρ hA
    obtain ⟨H, hH, hHm⟩ := ival_mem inBox_pdf hB
    simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at hF hH
    intro x hx
    rw [hF, hH, ← denote_pdf x]
    exact Ival.mem_mul (hFm k (by simp) x hx) (hHm 6 (by simp) x hx)
  · exact absurd h (by simp)

lemma jetRel_of_jetMem {p : List Instr} {ρ : ℕ → ℝ} {X : Ival} {k : ℕ} {A : IJ} (h : JetMem p ρ X k A) :
    JetRel X (realJet p k ρ) A := by
  have hv : (fun z => (realJet p k ρ z).v) = denote p k ρ := funext (realJet_v p k ρ)
  intro y hy
  obtain ⟨h0, h1, h2, h3, h4⟩ := h y hy
  refine ⟨⟨by rw [realJet_v]; exact h0, h1, h2⟩, by rw [hv]; exact h3, h4⟩

lemma densJet_mem {box : List Ival} {ρ : ℕ → ℝ} (hρ : InBox box ρ) {p : List Instr} {k : ℕ} {X : Ival} {C : IJ}
    (h : densJet box p k X = some C) : ∃ f1 f2 : ℝ → ℝ, ∀ x, X.Mem x → C.v.Mem (denote p k ρ x * φ x) ∧
      C.d2.Mem (f2 x) ∧ HasDerivAt (fun z => denote p k ρ z * φ z) (f1 x) x ∧ HasDerivAt f1 (2 * f2 x) x := by
  unfold densJet at h
  split at h
  · rename_i A B hA hB
    obtain rfl := Option.some_inj.mp h
    obtain ⟨F, hF, hFm⟩ := jet_mem hρ hA
    obtain ⟨H, hH, hHm⟩ := jet_mem inBox_pdf hB
    simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at hF hH
    subst hF hH
    have hR := (jet_sound hρ).mul (jetRel_of_jetMem (hFm k (by simp))) (jetRel_of_jetMem (hHm 6 (by simp)))
    set R := (jetOps ρ).mul (realJet p k ρ) (realJet pdf 6 pdfρ)
    have hv : ∀ z, (R z).v = denote p k ρ z * φ z := fun z => by
      simp only [R, jetOps, realJet_v, denote_pdf]
    have hf : (fun z => (R z).v) = fun z => denote p k ρ z * φ z := funext hv
    refine ⟨fun z => (R z).d1, fun z => (R z).d2, fun x hx => ?_⟩
    obtain ⟨⟨m0, -, m2⟩, d0, d1⟩ := hR x hx
    rw [hv] at m0
    rw [hf] at d0
    exact ⟨m0, m2, d0, d1⟩
  · exact absurd h (by simp)

/-- A function measurable and enclosed on [l, r] is integrable there. -/
lemma intervalIntegrable_of_mem {f : ℝ → ℝ} (hf : Measurable f) {l r : ℝ} (hlr : l ≤ r) {J : Ival}
    (hJ : ∀ x ∈ Icc l r, J.Mem (f x)) : IntervalIntegrable f volume l r := by
  rw [intervalIntegrable_iff_integrableOn_Ioc_of_le hlr]
  refine Measure.integrableOn_of_bounded (M := (J.mag : ℝ) / 2 ^ P) measure_Ioc_lt_top.ne
    hf.aestronglyMeasurable ((ae_restrict_iff' measurableSet_Ioc).mpr (ae_of_all _ fun x hx => ?_))
  rw [Real.norm_eq_abs]
  exact Ival.abs_le_mag (hJ x (Ioc_subset_Icc_self hx))

theorem cellInt_mem {G : ℕ} (hG : G < P) {box : List Ival} {ρ : ℕ → ℝ} (hρ : InBox box ρ) {p : List Instr}
    {k : ℕ} {a b : ℤ} (hab : a < b) {I : Ival} (h : cellInt G box p k a b = some I) :
    I.Mem (∫ x in (a : ℝ) / 2 ^ G..(b : ℝ) / 2 ^ G, denote p k ρ x * φ x) ∧
      IntervalIntegrable (fun x => denote p k ρ x * φ x) volume ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G) := by
  have hlr : (a : ℝ) / 2 ^ G ≤ (b : ℝ) / 2 ^ G :=
    div_le_div_of_nonneg_right (by exact_mod_cast hab.le) (Ival.two_pow_pos G).le
  have hmeas : Measurable fun x => denote p k ρ x * φ x :=
    (measurable_denote p k ρ).mul (measurable_gaussianPDFReal 0 1)
  have hX := fun x (hx : x ∈ Icc ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G)) => mem_grid hG.le hx
  set X : Ival := ⟨a * Ival.pow2 (P - G), b * Ival.pow2 (P - G)⟩
  set m := (a + b) * Ival.pow2 (P - G - 1)
  have hint : ∀ {J : Ival}, (∀ x, X.Mem x → J.Mem (denote p k ρ x * φ x)) →
      IntervalIntegrable (fun x => denote p k ρ x * φ x) volume ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G) :=
    fun hJ => intervalIntegrable_of_mem hmeas hlr fun x hx => hJ x (hX x hx)
  have hflat : ∀ {J : Ival}, (∀ x, X.Mem x → J.Mem (denote p k ρ x * φ x)) →
      (flatOf G (b - a) J).Mem (∫ x in (a : ℝ) / 2 ^ G..(b : ℝ) / 2 ^ G, denote p k ρ x * φ x) :=
    fun hJ => flatOf_mem hab.le (hint hJ) fun x hx => hJ x (hX x hx)
  simp only [cellInt] at h
  split at h
  · rename_i C hC
    obtain ⟨f1, f2, hCm⟩ := densJet_mem hρ hC
    have hv : ∀ x, X.Mem x → C.v.Mem (denote p k ρ x * φ x) := fun x hx => (hCm x hx).1
    refine ⟨?_, hint hv⟩
    split at h
    · rename_i V hV
      obtain rfl := Option.some_inj.mp h
      have hVm := densAt_mem hρ hV _ ⟨by rw [mid_div hG], by rw [mid_div hG]⟩
      exact Ival.mem_meet (hflat hv)
        (midOf_mem midpoint_rule (f1 := f1) (f2 := f2) hab.le hVm fun x hx => (hCm x (hX x hx)).2)
    · obtain rfl := Option.some_inj.mp h
      exact hflat hv
  · obtain ⟨D, hD, rfl⟩ := Option.map_eq_some_iff.mp h
    exact ⟨hflat (densAt_mem hρ hD), hint (densAt_mem hρ hD)⟩

theorem cellsInt_mem {G : ℕ} (hG : G < P) {box : List Ival} {ρ : ℕ → ℝ} (hρ : InBox box ρ) {p : List Instr}
    {k : ℕ} : ∀ (pts : List ℤ) (a : ℤ) (acc : Ival) {S : Ival} {v : ℝ}, cellsInt G box p k acc a pts = .ok S →
      acc.Mem v → a ≤ pts.getLastD a ∧
        IntervalIntegrable (fun x => denote p k ρ x * φ x) volume ((a : ℝ) / 2 ^ G) ((pts.getLastD a : ℝ) / 2 ^ G) ∧
        S.Mem (v + ∫ x in (a : ℝ) / 2 ^ G..(pts.getLastD a : ℝ) / 2 ^ G, denote p k ρ x * φ x)
  | [], a, acc, S, v, h, hv => by
    obtain rfl : acc = S := by simpa [cellsInt] using h
    simpa using hv
  | b :: pts, a, acc, S, v, h, hv => by
    simp only [cellsInt] at h
    split_ifs at h with hab
    split at h
    · rename_i I hI
      obtain ⟨hIm, hIi⟩ := cellInt_mem hG hρ hab hI
      obtain ⟨hb, hi, hS⟩ := cellsInt_mem hG hρ pts b (acc.add I) h (Ival.memAt_add hv hIm)
      rw [List.getLastD_cons]
      refine ⟨hab.le.trans hb, hIi.trans hi, ?_⟩
      rwa [← intervalIntegral.integral_add_adjacent_intervals hIi hi, ← add_assoc]
    · exact absurd h (by simp)

/-! ### Growth bounds -/

/-- M·2^−P·e^{μ·2^−P·|z|}. -/
def gb (m u : ℕ) (z : ℝ) : ℝ := m / 2 ^ P * Real.exp (u / 2 ^ P * |z|)

/-- c·2^−P + r·2^−P·|z|. -/
def ab (c r : ℕ) (z : ℝ) : ℝ := c / 2 ^ P + r / 2 ^ P * |z|

/-- `B` bounds the value function of the real jet F: its enclosure for every z, its growth and affine bounds. -/
def GrowRel (F : ℝ → RJ) (B : Grow) : Prop :=
  (∀ I, B.cst = some I → ∀ z, I.Mem (F z).v) ∧ (∀ m u, B.bound = some (m, u) → ∀ z, |(F z).v| ≤ gb m u z) ∧
    ∀ c r, B.aff = some (c, r) → ∀ z, |(F z).v| ≤ ab c r z

lemma gb_nonneg (m u : ℕ) (z : ℝ) : 0 ≤ gb m u z := by unfold gb; positivity

lemma gb_add (m₁ u₁ m₂ u₂ : ℕ) (z : ℝ) : gb m₁ u₁ z + gb m₂ u₂ z ≤ gb (m₁ + m₂) (max u₁ u₂) z := by
  have e : ∀ u : ℕ, u ≤ max u₁ u₂ → Real.exp (u / 2 ^ P * |z|) ≤ Real.exp ((max u₁ u₂ : ℕ) / 2 ^ P * |z|) :=
    fun u hu => Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_right
      (div_le_div_of_nonneg_right (by exact_mod_cast hu) (Ival.two_pow_pos P).le) (abs_nonneg z))
  have hp := Ival.two_pow_pos P
  unfold gb
  have h₁ := mul_le_mul_of_nonneg_left (e u₁ (le_max_left _ _)) (div_nonneg (Nat.cast_nonneg m₁) hp.le)
  have h₂ := mul_le_mul_of_nonneg_left (e u₂ (le_max_right _ _)) (div_nonneg (Nat.cast_nonneg m₂) hp.le)
  push_cast at h₁ h₂ ⊢
  rw [add_div, add_mul]
  exact add_le_add h₁ h₂

lemma gb_mul (m₁ u₁ m₂ u₂ : ℕ) (z : ℝ) : gb m₁ u₁ z * gb m₂ u₂ z ≤ gb (mulUp m₁ m₂) (u₁ + u₂) z := by
  have h := Ival.le_ceShiftN (m₁ * m₂) P
  have hp := Ival.two_pow_pos P
  unfold gb mulUp
  calc _ = (m₁ * m₂ : ℕ) / 2 ^ P / 2 ^ P * Real.exp ((u₁ + u₂ : ℕ) / 2 ^ P * |z|) := by
        push_cast
        rw [add_div, add_mul, Real.exp_add]
        ring
    _ ≤ _ := mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right h hp.le) (Real.exp_pos _).le

/-- Nonnegative upper ends, as naturals. -/
lemma toNat_hi {I : Ival} {x : ℝ} (h : I.Mem x) (hx : 0 ≤ x) : (I.hi.toNat : ℝ) = I.hi := by
  have : (0 : ℝ) ≤ I.hi := by
    have := hx.trans h.2
    rwa [le_div_iff₀ (Ival.two_pow_pos P), zero_mul] at this
  exact_mod_cast Int.toNat_of_nonneg (by exact_mod_cast this)

lemma mem_point (m : ℕ) : Ival.Mem ⟨m, m⟩ ((m : ℝ) / 2 ^ P) := ⟨by simp, by simp⟩

lemma ofIval_rel {F : ℝ → RJ} {I : Ival} (h : ∀ z, I.Mem (F z).v) : GrowRel F (Grow.ofIval I) := by
  have hm : ((I.mag.toNat : ℕ) : ℝ) = I.mag := by
    exact_mod_cast Int.toNat_of_nonneg (by simp [Ival.mag])
  refine ⟨fun J hJ => by obtain rfl := Option.some_inj.mp hJ; exact h, fun m u hb z => ?_, fun c r hb z => ?_⟩
  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some_inj.mp hb)
    simpa [gb, hm] using Ival.abs_le_mag (h z)
  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some_inj.mp hb)
    simpa [ab, hm] using Ival.abs_le_mag (h z)

lemma ofBound_rel {F : ℝ → RJ} {b : Option (ℕ × ℕ)} (h : ∀ m u, b = some (m, u) → ∀ z, |(F z).v| ≤ gb m u z) :
    GrowRel F (Grow.ofBound b) := by
  refine ⟨fun _ h' => absurd h' (by simp [Grow.ofBound]), h, fun c r hc z => ?_⟩
  obtain ⟨⟨m, u⟩, hb, he⟩ := Option.bind_eq_some_iff.mp hc
  cases hu : u == 0 <;> simp only [hu, Bool.cond_true, Bool.cond_false, reduceCtorEq, Option.some_inj] at he
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
  obtain rfl : u = 0 := by simpa using hu
  simpa [gb, ab] using h m 0 hb z

lemma ab_add (c₁ r₁ c₂ r₂ : ℕ) (z : ℝ) : ab c₁ r₁ z + ab c₂ r₂ z = ab (c₁ + c₂) (r₁ + r₂) z := by
  unfold ab
  push_cast
  ring

lemma mulUp_ge (m n : ℕ) : (m : ℝ) / 2 ^ P * (n / 2 ^ P) ≤ mulUp m n / 2 ^ P := by
  have h := Ival.le_ceShiftN (m * n) P
  unfold mulUp
  calc (m : ℝ) / 2 ^ P * (n / 2 ^ P) = (m * n : ℕ) / 2 ^ P / 2 ^ P := by push_cast; ring
    _ ≤ _ := div_le_div_of_nonneg_right h (Ival.two_pow_pos P).le

lemma ab_mul {u v w : ℕ × ℕ} (h : affMul u v = some w) (z : ℝ) : ab u.1 u.2 z * ab v.1 v.2 z ≤ ab w.1 w.2 z := by
  unfold affMul at h
  cases hc : (u.2 == 0 || v.2 == 0) <;> simp only [hc, Bool.cond_true, Bool.cond_false, reduceCtorEq,
    Option.some_inj] at h
  subst h
  have hr : (u.2 : ℝ) / 2 ^ P * (v.2 / 2 ^ P) = 0 := by
    rcases Bool.or_eq_true_iff.mp hc with h0 | h0 <;> simp [beq_iff_eq.mp h0]
  have hz := abs_nonneg z
  have h1 := mul_le_mul_of_nonneg_right (mulUp_ge u.1 v.2) hz
  have h2 := mul_le_mul_of_nonneg_right (mulUp_ge v.1 u.2) hz
  unfold ab
  push_cast
  calc ((u.1 : ℝ) / 2 ^ P + u.2 / 2 ^ P * |z|) * (v.1 / 2 ^ P + v.2 / 2 ^ P * |z|)
      = u.1 / 2 ^ P * (v.1 / 2 ^ P) + (u.1 / 2 ^ P * (v.2 / 2 ^ P) * |z| + v.1 / 2 ^ P * (u.2 / 2 ^ P) * |z|) +
        u.2 / 2 ^ P * (v.2 / 2 ^ P) * |z| ^ 2 := by ring
    _ ≤ _ := by
      rw [hr, zero_mul, add_zero, add_div, add_mul]
      exact add_le_add (mulUp_ge _ _) (add_le_add h1 h2)

lemma lift1_rel {F F' : ℝ → RJ} {A : Grow} (hA : GrowRel F A) {op : ℝ → ℝ} {f : Ival → Ival}
    {b : Grow → Option (ℕ × ℕ)} (hf : ∀ I x, I.Mem x → (f I).Mem (op x))
    (hb : ∀ m u, b A = some (m, u) → ∀ z, |op (F z).v| ≤ gb m u z) (hF : ∀ z, (F' z).v = op (F z).v) :
    GrowRel F' (A.lift1 f b) := by
  unfold Grow.lift1
  split
  · rename_i I hI
    exact ofIval_rel fun z => hF z ▸ hf I _ (hA.1 I hI z)
  · exact ofBound_rel fun m u h z => hF z ▸ hb m u h z

lemma lift2_rel {F₁ F₂ F' : ℝ → RJ} {A B : Grow} (hA : GrowRel F₁ A) (hB : GrowRel F₂ B) {op : ℝ → ℝ → ℝ}
    {f : Ival → Ival → Ival} {b : ℕ × ℕ → ℕ × ℕ → ℕ × ℕ} {a : ℕ × ℕ → ℕ × ℕ → Option (ℕ × ℕ)}
    (hf : ∀ I J x y, I.Mem x → J.Mem y → (f I J).Mem (op x y))
    (hb : ∀ m₁ u₁ m₂ u₂ z, |(F₁ z).v| ≤ gb m₁ u₁ z → |(F₂ z).v| ≤ gb m₂ u₂ z →
      |op (F₁ z).v (F₂ z).v| ≤ gb (b (m₁, u₁) (m₂, u₂)).1 (b (m₁, u₁) (m₂, u₂)).2 z)
    (ha : ∀ c₁ r₁ c₂ r₂ w z, a (c₁, r₁) (c₂, r₂) = some w → |(F₁ z).v| ≤ ab c₁ r₁ z → |(F₂ z).v| ≤ ab c₂ r₂ z →
      |op (F₁ z).v (F₂ z).v| ≤ ab w.1 w.2 z)
    (hF : ∀ z, (F' z).v = op (F₁ z).v (F₂ z).v) : GrowRel F' (A.lift2 f b a B) := by
  unfold Grow.lift2
  split
  · rename_i I J hI hJ
    exact ofIval_rel fun z => hF z ▸ hf I J _ _ (hA.1 I hI z) (hB.1 J hJ z)
  · refine ⟨fun _ h => absurd h (by simp), fun m u h z => ?_, fun c r h z => ?_⟩
    · obtain ⟨⟨m₁, u₁⟩, h₁, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨⟨m₂, u₂⟩, h₂, h⟩ := Option.map_eq_some_iff.mp h
      have hz := hb m₁ u₁ m₂ u₂ z (hA.2.1 m₁ u₁ h₁ z) (hB.2.1 m₂ u₂ h₂ z)
      rw [h] at hz
      rw [hF z]
      exact hz
    · obtain ⟨⟨c₁, r₁⟩, h₁, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨⟨c₂, r₂⟩, h₂, h⟩ := Option.bind_eq_some_iff.mp h
      rw [hF z]
      exact ha c₁ r₁ c₂ r₂ (c, r) z h (hA.2.2 c₁ r₁ h₁ z) (hB.2.2 c₂ r₂ h₂ z)

lemma grow_sound {box : List Ival} {ρ : ℕ → ℝ} (hρ : InBox box ρ) {v : ℕ × ℕ} (hv : ∀ z, |z| ≤ gb v.1 v.2 z) :
    Ops.Sound GrowRel (jetOps ρ) (growOps box v) where
  rat q := ofIval_rel fun _ => Ival.mem_rat q
  pi := ofIval_rel fun _ => Ival.mem_pi
  param i := ofIval_rel fun _ => hρ i
  var := ⟨fun _ h => absurd h (by simp [growOps]), fun m u h z => by
    obtain rfl := Option.some_inj.mp h
    exact hv z, fun c r h z => by
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some_inj.mp h)
    simp [ab, jetOps]⟩
  add ha hb := lift2_rel ha hb (fun _ _ _ _ => Ival.memAt_add) (fun m₁ u₁ m₂ u₂ z h₁ h₂ =>
    (abs_add_le _ _).trans ((add_le_add h₁ h₂).trans (gb_add m₁ u₁ m₂ u₂ z))) (fun c₁ r₁ c₂ r₂ w z h h₁ h₂ => by
    obtain rfl := Option.some_inj.mp h
    exact (abs_add_le _ _).trans ((add_le_add h₁ h₂).trans (ab_add c₁ r₁ c₂ r₂ z).le)) fun _ => rfl
  sub ha hb := lift2_rel ha hb (fun _ _ _ _ => Ival.memAt_sub) (fun m₁ u₁ m₂ u₂ z h₁ h₂ =>
    (abs_sub _ _).trans ((add_le_add h₁ h₂).trans (gb_add m₁ u₁ m₂ u₂ z))) (fun c₁ r₁ c₂ r₂ w z h h₁ h₂ => by
    obtain rfl := Option.some_inj.mp h
    exact (abs_sub _ _).trans ((add_le_add h₁ h₂).trans (ab_add c₁ r₁ c₂ r₂ z).le)) fun _ => rfl
  mul ha hb := lift2_rel ha hb (fun _ _ _ _ => Ival.mem_mul) (fun m₁ u₁ m₂ u₂ z h₁ h₂ => by
    rw [abs_mul]
    exact (mul_le_mul h₁ h₂ (abs_nonneg _) (gb_nonneg _ _ _)).trans (gb_mul m₁ u₁ m₂ u₂ z))
    (fun c₁ r₁ c₂ r₂ w z h h₁ h₂ => by
      rw [abs_mul]
      exact (mul_le_mul h₁ h₂ (abs_nonneg _) ((abs_nonneg _).trans h₁)).trans (ab_mul h z)) fun _ => rfl
  neg {a A} ha := by
    simp only [growOps]
    split
    · rename_i I hI
      exact ofIval_rel fun z => Ival.memAt_neg (ha.1 I hI z)
    · rename_i hI
      refine ⟨fun I h => by simp [hI] at h, fun m u h z => ?_, fun c r h z => ?_⟩
      · simpa only [jetOps, abs_neg] using ha.2.1 m u h z
      · simpa only [jetOps, abs_neg] using ha.2.2 c r h z
  sq ha := lift1_rel ha (fun _ _ => Ival.mem_sq) (fun m u h z => by
    obtain ⟨⟨m', u'⟩, h', he⟩ := Option.map_eq_some_iff.mp h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
    have h₁ := ha.2.1 m' u' h' z
    rw [abs_pow, pow_two]
    refine (mul_le_mul h₁ h₁ (abs_nonneg _) (gb_nonneg _ _ _)).trans ?_
    simpa only [two_mul] using gb_mul m' u' m' u' z) fun _ => rfl
  inv {a A B} ha hB := by
    simp only [growOps] at hB
    split at hB
    · rename_i I hI
      cases hok : I.invOk <;> simp only [hok, Bool.cond_true, Bool.cond_false, reduceCtorEq,
        Option.some_inj] at hB
      exact ⟨_, rfl, hB ▸ ofIval_rel fun z => Ival.mem_inv (ha.1 I hI z) hok⟩
    · exact absurd hB (by simp)
  sqrt {a A B} ha hB := by
    simp only [growOps, Option.some_inj] at hB
    refine ⟨_, rfl, hB ▸ lift1_rel ha (fun _ _ => Ival.mem_sqrt) (fun m u h z => ?_) fun _ => rfl⟩
    obtain ⟨⟨m', u'⟩, h', he⟩ := Option.map_eq_some_iff.mp h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
    have hp := Ival.two_pow_pos P
    have hs := Ival.mem_sqrt (mem_point m')
    have hm : 0 ≤ (m' : ℝ) / 2 ^ P := by positivity
    rw [abs_of_nonneg (Real.sqrt_nonneg _), gb, toNat_hi hs (Real.sqrt_nonneg _)]
    have hu : (u' : ℝ) / 2 ^ P / 2 ≤ ((u' + 1) / 2 : ℕ) / 2 ^ P := by
      rw [div_right_comm]
      refine div_le_div_of_nonneg_right ?_ hp.le
      rw [div_le_iff₀ two_pos]
      exact_mod_cast (by omega : u' ≤ (u' + 1) / 2 * 2)
    have hexp : Real.exp (u' / 2 ^ P * |z|) = Real.exp (u' / 2 ^ P / 2 * |z|) ^ 2 := by
      rw [← Real.exp_nat_mul]
      ring_nf
    calc Real.sqrt (a z).v ≤ Real.sqrt (gb m' u' z) :=
          Real.sqrt_le_sqrt ((le_abs_self _).trans (ha.2.1 m' u' h' z))
      _ = Real.sqrt ((m' : ℝ) / 2 ^ P) * Real.exp (u' / 2 ^ P / 2 * |z|) := by
          rw [gb, hexp, Real.sqrt_mul hm, Real.sqrt_sq (Real.exp_pos _).le]
      _ ≤ _ := mul_le_mul hs.2 (Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_right hu (abs_nonneg z)))
          (Real.exp_pos _).le ((Real.sqrt_nonneg _).trans hs.2)
  exp {a A} ha := lift1_rel ha (fun _ _ => Ival.mem_exp) (fun m u h z => by
    obtain ⟨⟨c, r⟩, h', he⟩ := Option.map_eq_some_iff.mp h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
    have hE := Ival.mem_exp (mem_point c)
    have h₁ := (le_abs_self _).trans (ha.2.2 c r h' z)
    rw [gb, abs_of_pos (Real.exp_pos _), toNat_hi hE (Real.exp_pos _).le]
    calc Real.exp (a z).v ≤ Real.exp (c / 2 ^ P) * Real.exp (r / 2 ^ P * |z|) := by
          rw [← Real.exp_add]
          exact Real.exp_le_exp.mpr h₁
      _ ≤ _ := mul_le_mul_of_nonneg_right hE.2 (Real.exp_pos _).le) fun _ => rfl
  tanh {a A} ha := lift1_rel ha (fun _ _ => Ival.mem_tanh) (fun m u h z => by
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some_inj.mp h)
    simp only [gb, Nat.pow_eq, Nat.cast_pow, Nat.cast_ofNat, div_self (Ival.two_pow_pos P).ne', CharP.cast_eq_zero,
      zero_div, zero_mul, Real.exp_zero, mul_one]
    exact (Real.abs_tanh_lt_one _).le) fun _ => rfl
  erf {a A} ha := lift1_rel ha (fun _ _ => Ival.mem_erf) (fun m u h z => by
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some_inj.mp h)
    simp only [gb, Nat.pow_eq, Nat.cast_pow, Nat.cast_ofNat, div_self (Ival.two_pow_pos P).ne', CharP.cast_eq_zero,
      zero_div, zero_mul, Real.exp_zero, mul_one]
    exact abs_erf_le_one _) fun _ => rfl
  sin {a A B} ha hB := by
    simp only [growOps, Option.some_inj] at hB
    refine ⟨_, rfl, hB ▸ lift1_rel ha (fun _ _ => Ival.mem_sin) (fun m u h z => ?_) fun _ => rfl⟩
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some_inj.mp h)
    simp only [gb, Nat.pow_eq, Nat.cast_pow, Nat.cast_ofNat, div_self (Ival.two_pow_pos P).ne', CharP.cast_eq_zero,
      zero_div, zero_mul, Real.exp_zero, mul_one]
    exact Real.abs_sin_le_one _
  softplus {a A B} ha hB := by
    simp only [growOps, Option.some_inj] at hB
    subst hB
    refine ⟨_, rfl, ?_⟩
    split
    · rename_i I hI
      exact ofIval_rel fun z => Ival.mem_softplus (ha.1 I hI z)
    · refine ⟨fun I h => absurd h (by simp), fun m u h z => ?_, fun c r h z => ?_⟩
      · obtain ⟨⟨m', u'⟩, h', he⟩ := Option.map_eq_some_iff.mp h
        obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
        have h1 : gb (Nat.pow 2 P) 0 z = 1 := by simp [gb, (Ival.two_pow_pos P).ne']
        have h2 := gb_add m' u' (Nat.pow 2 P) 0 z
        rw [h1, max_eq_left (Nat.zero_le u')] at h2
        exact (Ival.abs_softplusR_le (a z).v).trans (by linarith [ha.2.1 m' u' h' z])
      · obtain ⟨⟨c', r'⟩, h', he⟩ := Option.map_eq_some_iff.mp h
        obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
        have h2 : ab (c' + Nat.pow 2 P) r' z = ab c' r' z + 1 := by
          simp only [ab, Nat.pow_eq]
          push_cast
          rw [add_div, div_self (Ival.two_pow_pos P).ne']
          ring
        exact (Ival.abs_softplusR_le (a z).v).trans (by linarith [ha.2.2 c' r' h' z])

/-- |z| ≤ c e^{|z|/c − 1} at c = n·2^−G, rounded up (`varGrow`). -/
lemma varGrow_bound {G n : ℕ} (hG : G ≤ P) (hn : 0 < n) (z : ℝ) : |z| ≤ gb (varGrow G n).1 (varGrow G n).2 z := by
  have hp := Ival.two_pow_pos P
  set c : ℝ := n / 2 ^ G with hcdef
  have hc : 0 < c := div_pos (by exact_mod_cast hn) (Ival.two_pow_pos G)
  have hX : Ival.Mem ⟨n * Ival.pow2 (P - G), n * Ival.pow2 (P - G)⟩ c := by
    have e := grid_div hG n
    rw [Int.cast_natCast] at e
    exact ⟨e.le, e.ge⟩
  have hE : (Ival.exp (Ival.ofInt (-1))).Mem (Real.exp (-1)) := by
    simpa using Ival.mem_exp (Ival.mem_ofInt (-1))
  have hM := Ival.mem_mul hX hE
  have hcd : (0 : ℤ) < n := by exact_mod_cast hn
  have hmu := Ival.le_cdiv (Ival.pow2 (P + G)) n hcd
  have hmu0 : (0 : ℝ) ≤ Ival.cdiv (Ival.pow2 (P + G)) n :=
    (div_nonneg (by rw [Ival.pow2_eq]; positivity) (by positivity)).trans hmu
  have hinv : 1 / c ≤ ((Ival.cdiv (Ival.pow2 (P + G)) n).toNat : ℝ) / 2 ^ P := by
    rw [show (((Ival.cdiv (Ival.pow2 (P + G)) n).toNat : ℕ) : ℝ) = Ival.cdiv (Ival.pow2 (P + G)) n by
      exact_mod_cast Int.toNat_of_nonneg (by exact_mod_cast hmu0)]
    refine le_trans (le_of_eq ?_) (div_le_div_of_nonneg_right hmu hp.le)
    rw [Ival.pow2_eq]
    push_cast
    rw [pow_add, hcdef]
    field_simp
  have hy := Real.add_one_le_exp (|z| / c - 1)
  unfold gb varGrow
  rw [toNat_hi hM (by positivity)]
  calc |z| = c * (|z| / c - 1 + 1) := by field_simp; ring
    _ ≤ c * Real.exp (|z| / c - 1) := mul_le_mul_of_nonneg_left hy hc.le
    _ = c * Real.exp (-1) * Real.exp (1 / c * |z|) := by
        rw [mul_assoc, ← Real.exp_add]
        ring_nf
    _ ≤ _ := mul_le_mul hM.2 (Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_right hinv (abs_nonneg z)))
        (Real.exp_pos _).le ((by positivity : (0 : ℝ) ≤ c * Real.exp (-1)).trans hM.2)

/-! ### Tails -/

/-- Chernoff: ∫_b^∞ |f| φ ≤ M e^{μb − b²/2} when |f(z)| ≤ M e^{μ|z|} and 0 ≤ μ ≤ b. -/
lemma tail_right {f : ℝ → ℝ} (hf : Integrable fun z => f z * φ z) {M μ b : ℝ} (hμ : 0 ≤ μ) (hb : μ ≤ b)
    (hfb : ∀ z, |f z| ≤ M * Real.exp (μ * |z|)) : |∫ z in Ioi b, f z * φ z| ≤ M * Real.exp (μ * b - b ^ 2 / 2) := by
  have hM : 0 ≤ M := by simpa using (abs_nonneg _).trans (hfb 0)
  set B := fun z => M * Real.exp (-(b - μ) * b) * (Real.exp (b * z) * φ z)
  have hBi : Integrable B := (integrable_mul_pdf (integrable_exp_mul_gaussianReal b)).const_mul _
  have hB0 : ∀ z, 0 ≤ B z := fun z => by
    have := gaussianPDFReal_nonneg 0 1 z
    positivity
  calc |∫ z in Ioi b, f z * φ z| ≤ ∫ z in Ioi b, |f z * φ z| := abs_integral_le_integral_abs
    _ ≤ ∫ z in Ioi b, B z := setIntegral_mono_on hf.abs.integrableOn hBi.integrableOn measurableSet_Ioi
        fun z hz => by
          have hz' : b < z := hz
          have hφ := gaussianPDFReal_nonneg 0 1 z
          rw [abs_mul, abs_of_nonneg hφ]
          have hfz := hfb z
          rw [abs_of_pos (by linarith : (0 : ℝ) < z)] at hfz
          have he : Real.exp (μ * z) ≤ Real.exp (-(b - μ) * b) * Real.exp (b * z) := by
            rw [← Real.exp_add]
            exact Real.exp_le_exp.mpr (by nlinarith)
          calc |f z| * φ z ≤ M * Real.exp (μ * z) * φ z := mul_le_mul_of_nonneg_right hfz hφ
            _ ≤ M * (Real.exp (-(b - μ) * b) * Real.exp (b * z)) * φ z :=
                mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left he hM) hφ
            _ = B z := by simp only [B]; ring
    _ ≤ ∫ z, B z := setIntegral_le_integral hBi (ae_of_all _ hB0)
    _ = M * Real.exp (μ * b - b ^ 2 / 2) := by
        simp only [B]
        rw [integral_const_mul, integral_exp_mul_pdf, mul_assoc, ← Real.exp_add]
        ring_nf

/-- The mirror: ∫_{−∞}^a |f| φ ≤ M e^{−μa − a²/2} when a ≤ −μ. -/
lemma tail_left {f : ℝ → ℝ} (hf : Integrable fun z => f z * φ z) {M μ a : ℝ} (hμ : 0 ≤ μ) (ha : μ ≤ -a)
    (hfb : ∀ z, |f z| ≤ M * Real.exp (μ * |z|)) :
    |∫ z in Iic a, f z * φ z| ≤ M * Real.exp (μ * -a - (-a) ^ 2 / 2) := by
  have h := tail_right (f := fun z => f (-z)) (by simpa only [pdf_neg] using hf.comp_neg) hμ ha
    fun z => by simpa only [abs_neg] using hfb (-z)
  rwa [show (∫ z in Ioi (-a), f (-z) * φ z) = ∫ z in Iic a, f z * φ z by
    simpa only [pdf_neg, neg_neg] using integral_comp_neg_Ioi (-a) fun z => f z * φ z] at h

lemma tailUp_sound {G M mu t : ℕ} {n : ℤ} (hG : G ≤ P) (h : tailUp G M mu n = some t) :
    (mu : ℝ) / 2 ^ P ≤ n / 2 ^ G ∧
      (M : ℝ) / 2 ^ P * Real.exp (mu / 2 ^ P * (n / 2 ^ G) - (n / 2 ^ G) ^ 2 / 2) ≤ t / 2 ^ P := by
  unfold tailUp at h
  split_ifs at h with hc
  obtain rfl := (Option.some_inj.mp h).symm
  have hp := Ival.two_pow_pos P
  have hq := Ival.two_pow_pos G
  refine ⟨?_, ?_⟩
  · rw [div_le_div_iff₀ hp hq]
    rw [Ival.pow2_eq, Ival.pow2_eq] at hc
    exact_mod_cast hc
  · have hB : Ival.Mem ⟨n * Ival.pow2 (P - G), n * Ival.pow2 (P - G)⟩ ((n : ℝ) / 2 ^ G) := by
      have e := grid_div hG n
      exact ⟨e.le, e.ge⟩
    have hE := Ival.mem_exp (Ival.memAt_sub (Ival.mem_mul (mem_point mu) hB)
      (Ival.mem_mul IJ.mem_half (Ival.mem_sq hB)))
    have h₁ := Ival.le_ceShiftN (M * (Ival.exp (Ival.sub (Ival.mul ⟨mu, mu⟩ ⟨n * Ival.pow2 (P - G),
      n * Ival.pow2 (P - G)⟩) (Ival.mul IJ.half (Ival.sq ⟨n * Ival.pow2 (P - G), n * Ival.pow2 (P - G)⟩)))).hi.toNat) P
    unfold mulUp
    refine le_trans ?_ (div_le_div_of_nonneg_right h₁ hp.le)
    rw [Nat.cast_mul, toNat_hi hE (Real.exp_pos _).le]
    calc (M : ℝ) / 2 ^ P * Real.exp (mu / 2 ^ P * (n / 2 ^ G) - (n / 2 ^ G) ^ 2 / 2)
        = (M : ℝ) / 2 ^ P * Real.exp (mu / 2 ^ P * (n / 2 ^ G) - 1 / 2 * (n / 2 ^ G) ^ 2) := by ring_nf
      _ ≤ (M : ℝ) / 2 ^ P * (_ / 2 ^ P) := mul_le_mul_of_nonneg_left hE.2 (by positivity)
      _ = _ := by ring

/-! ### The expectation -/

/-- **The Gaussian expectation checker is sound**: an `ok` enclosure holds E g(Z) of the program's slot for every
parameter in the box, and g is integrable. -/
theorem expect_sound {p : List Instr} {k : ℕ} {box : List Ival} {G : ℕ} {pts : List ℤ} {I : Ival}
    (h : expect p k box G pts = .ok I) {ρ : ℕ → ℝ} (hρ : InBox box ρ) :
    Integrable (denote p k ρ) (gaussianReal 0 1) ∧ I.Mem (∫ z, denote p k ρ z ∂(gaussianReal 0 1)) := by
  unfold expect at h
  split_ifs at h with hG
  obtain ⟨a, b, rest, rfl⟩ : ∃ a b rest, pts = a :: b :: rest := by
    rcases pts with _ | ⟨a, _ | ⟨b, rest⟩⟩ <;> simp_all
  simp only at h
  split_ifs at h with hz
  set z := rest.getLastD b
  have hG' : G < P := not_le.mp hG
  have hn : 0 < (min (-a) z).toNat := by omega
  split at h
  · rename_i M mu _ _ hgrow
    split at h
    · rename_i l r hl hr
      obtain ⟨St, hSt, hslot⟩ := outs_one hgrow
      obtain ⟨st, hst, hrel⟩ := Ops.slot_rel (grow_sound hρ (varGrow_bound hG'.le hn)) hSt
      have hb : ∀ x, |denote p k ρ x| ≤ (M : ℝ) / 2 ^ P * Real.exp (mu / 2 ^ P * |x|) := fun x => by
        rw [denote_eq_slot hst]
        exact (hrel k).2.1 M mu (by rw [← hslot]) x
      have hp := Ival.two_pow_pos P
      have hmu : (0 : ℝ) ≤ mu / 2 ^ P := by positivity
      -- integrability
      have hmeas := measurable_denote p k ρ
      have hint : Integrable (denote p k ρ) (gaussianReal 0 1) := by
        refine Integrable.mono' (((integrable_exp_mul_gaussianReal (mu / 2 ^ P)).add
          (integrable_exp_mul_gaussianReal (-(mu / 2 ^ P)))).const_mul ((M : ℝ) / 2 ^ P))
          hmeas.aestronglyMeasurable (ae_of_all _ fun x => ?_)
        rw [Real.norm_eq_abs, Pi.add_apply]
        refine (hb x).trans (mul_le_mul_of_nonneg_left ?_ (by positivity))
        rcases le_total 0 x with hx | hx
        · rw [abs_of_nonneg hx]
          linarith [Real.exp_pos (-(mu / 2 ^ P) * x)]
        · rw [abs_of_nonpos hx, show mu / 2 ^ P * -x = -(mu / 2 ^ P) * x by ring]
          linarith [Real.exp_pos (mu / 2 ^ P * x)]
      have hF := integrable_mul_pdf hint
      refine ⟨hint, ?_⟩
      -- the cells
      cases hS : cellsInt G box p k Ival.zero a (b :: rest) with
      | error e => simp [hS, Except.map] at h
      | ok S =>
        simp only [hS, Except.map, Except.ok.injEq] at h
        subst h
        obtain ⟨-, hi, hSm⟩ := cellsInt_mem hG' hρ (b :: rest) a Ival.zero hS Ival.mem_zero
        rw [List.getLastD_cons] at hi hSm
        rw [zero_add] at hSm
        obtain ⟨hlμ, hlt⟩ := tailUp_sound hG'.le hl
        obtain ⟨hrμ, hrt⟩ := tailUp_sound hG'.le hr
        push_cast at hlμ hlt
        have hL := tail_left hF hmu (a := (a : ℝ) / 2 ^ G) (by rw [← neg_div]; exact hlμ) hb
        have hR := tail_right hF hmu hrμ hb
        rw [neg_div] at hlt
        have hsplit : ∫ x, denote p k ρ x ∂(gaussianReal 0 1) = (∫ x in Iic ((a : ℝ) / 2 ^ G), denote p k ρ x * φ x) +
            (∫ x in (a : ℝ) / 2 ^ G..(z : ℝ) / 2 ^ G, denote p k ρ x * φ x) +
            ∫ x in Ioi ((z : ℝ) / 2 ^ G), denote p k ρ x * φ x := by
          rw [integral_eq_mul_pdf,
            ← intervalIntegral.integral_Iic_add_Ioi (b := (z : ℝ) / 2 ^ G) hF.integrableOn hF.integrableOn,
            ← intervalIntegral.integral_Iic_sub_Iic (a := (a : ℝ) / 2 ^ G) hF.integrableOn hF.integrableOn]
          ring
        rw [hsplit]
        obtain ⟨h1, h2⟩ := abs_le.mp (hL.trans hlt)
        obtain ⟨h3, h4⟩ := abs_le.mp (hR.trans hrt)
        obtain ⟨h5, h6⟩ := hSm
        constructor
        · simp only [Int.cast_sub, Int.cast_add, Int.cast_natCast, sub_div, add_div] at h5 ⊢
          linarith
        · simp only [Int.cast_add, Int.cast_natCast, add_div] at h6 ⊢
          linarith
    · exact absurd h (by simp)
  · exact absurd h (by simp)

end TensorEngine.Core.Interval
