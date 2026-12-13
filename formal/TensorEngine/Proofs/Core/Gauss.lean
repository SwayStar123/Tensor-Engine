import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import TensorEngine.Proofs.Core.Shift

/-! Soundness of the Gaussian expectation checker (`Core/Gauss.lean`): `expectMany_sound`. Measurability comes from the
program's structure, integrability and the tails from the growth bound (`growOps`, a Chernoff bound through the
Gaussian mgf), each cell from the midpoint rule (`midpoint_rule`) or the flat rule; with rational parameter ranges
(the `quad` protocol's) `expectRat_sound`. -/

open MeasureTheory ProbabilityTheory Set

noncomputable section

namespace TensorEngine.Core.Interval

/-! ### Measurability -/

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
  log1p ha _ := ⟨_, rfl, Real.measurable_log.comp (measurable_const.add ha)⟩
  tanh ha := continuous_tanh'.measurable.comp ha
  erf ha := continuous_erf.measurable.comp ha
  sin ha _ := ⟨_, rfl, Real.measurable_sin.comp ha⟩
  softplus ha _ := ⟨_, rfl, continuous_softplusR.measurable.comp ha⟩
  abs ha _ := ⟨_, rfl, continuous_abs.measurable.comp ha⟩
  sign ha _ := by
    have hs : Measurable Real.sign := Measurable.ite measurableSet_Iio measurable_const
      (Measurable.ite measurableSet_Ioi measurable_const measurable_const)
    exact ⟨_, rfl, hs.comp ha⟩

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

/-- Slot-wise data of a run: one entry per slot of ks, a function of the slot. -/
lemma zipWith_map_self {α β γ : Type} {f : α → β → γ} {A : ℕ → α} {B : ℕ → β} (ks : List ℕ) :
    List.zipWith f (ks.map A) (ks.map B) = ks.map fun k => f (A k) (B k) := by
  rw [List.zipWith_map, List.zipWith_self]

lemma densAt_mem {box : List Ival} {ρ : ℕ → ℝ} (hρ : InBox box ρ) {p : List Instr} {ks : List ℕ} {X : Ival}
    {Ds : List Ival} (h : densAt box p ks X = some Ds) :
    ∃ D : ℕ → Ival, Ds = ks.map D ∧ ∀ k ∈ ks, ∀ x, X.Mem x → (D k).Mem (denote p k ρ x * φ x) := by
  unfold densAt at h
  split at h
  · rename_i As B hA hB
    obtain rfl := Option.some_inj.mp h
    obtain ⟨F, rfl, hFm⟩ := ival_mem hρ hA
    obtain ⟨H, hH, hHm⟩ := ival_mem inBox_pdf hB
    simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at hH
    refine ⟨fun k => (F k).mul B, by simp, fun k hk x hx => ?_⟩
    rw [hH, ← denote_pdf x]
    exact Ival.mem_mul (hFm k hk x hx) (hHm 6 (by simp) x hx)
  · exact absurd h (by simp)

lemma jetRel_of_jetMem {p : List Instr} {ρ : ℕ → ℝ} {X : Ival} {k : ℕ} {A : IJ} (h : JetMem p ρ X k A) :
    JetRel X (realJet p k ρ) A := by
  have hv : (fun z => (realJet p k ρ z).v) = denote p k ρ := funext (realJet_v p k ρ)
  intro y hy
  obtain ⟨h0, h1, h2, h3, h4⟩ := h y hy
  refine ⟨⟨by rw [realJet_v]; exact h0, h1, h2⟩, by rw [hv]; exact h3, h4⟩

lemma densJet_mem {box : List Ival} {ρ : ℕ → ℝ} (hρ : InBox box ρ) {p : List Instr} {ks : List ℕ} {X : Ival}
    {Cs : List IJ} (h : densJet box p ks X = some Cs) :
    ∃ C : ℕ → IJ, Cs = ks.map C ∧ ∀ k ∈ ks, ∃ f1 f2 : ℝ → ℝ, ∀ x, X.Mem x →
      (C k).v.Mem (denote p k ρ x * φ x) ∧ (C k).d2.Mem (f2 x) ∧
        HasDerivAt (fun z => denote p k ρ z * φ z) (f1 x) x ∧ HasDerivAt f1 (2 * f2 x) x := by
  unfold densJet at h
  split at h
  · rename_i As B hA hB
    obtain rfl := Option.some_inj.mp h
    obtain ⟨F, rfl, hFm⟩ := jet_mem hρ hA
    obtain ⟨H, hH, hHm⟩ := jet_mem inBox_pdf hB
    simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at hH
    subst hH
    refine ⟨fun k => (jetIOps box X).mul (F k) (H 6), by simp, fun k hk => ?_⟩
    have hR := (jet_sound hρ).mul (jetRel_of_jetMem (hFm k hk)) (jetRel_of_jetMem (hHm 6 (by simp)))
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

theorem cellInt_mem {G : ℕ} (hG : G < P) {box : List Ival} {ρ : ℕ → ℝ} (hρ : InBox box ρ) {p : List Instr}
    {ks : List ℕ} {a b : ℤ} (hab : a < b) {Is : List Ival} (h : cellInt G box p ks a b = some Is) :
    ∃ I : ℕ → Ival, Is = ks.map I ∧ ∀ k ∈ ks,
      (I k).Mem (∫ x in (a : ℝ) / 2 ^ G..(b : ℝ) / 2 ^ G, denote p k ρ x * φ x) ∧
        IntervalIntegrable (fun x => denote p k ρ x * φ x) volume ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G) := by
  have hlr : (a : ℝ) / 2 ^ G ≤ (b : ℝ) / 2 ^ G :=
    div_le_div_of_nonneg_right (by exact_mod_cast hab.le) (Ival.two_pow_pos G).le
  have hX := fun x (hx : x ∈ Icc ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G)) => mem_grid hG.le hx
  set X : Ival := ⟨a * Ival.pow2 (P - G), b * Ival.pow2 (P - G)⟩
  set m := (a + b) * Ival.pow2 (P - G - 1)
  have hint : ∀ {k : ℕ} {J : Ival}, (∀ x, X.Mem x → J.Mem (denote p k ρ x * φ x)) →
      IntervalIntegrable (fun x => denote p k ρ x * φ x) volume ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G) :=
    fun {k} {_} hJ => intervalIntegrable_of_mem ((measurable_denote p k ρ).mul (measurable_gaussianPDFReal 0 1)) hlr
      fun x hx => hJ x (hX x hx)
  have hflat : ∀ {k : ℕ} {J : Ival}, (∀ x, X.Mem x → J.Mem (denote p k ρ x * φ x)) →
      (flatOf G (b - a) J).Mem (∫ x in (a : ℝ) / 2 ^ G..(b : ℝ) / 2 ^ G, denote p k ρ x * φ x) :=
    fun hJ => flatOf_mem hab.le (hint hJ) fun x hx => hJ x (hX x hx)
  simp only [cellInt] at h
  split at h
  · rename_i Cs hC
    obtain ⟨C, rfl, hCm⟩ := densJet_mem hρ hC
    split at h
    · rename_i Vs hV
      obtain ⟨V, rfl, hVm⟩ := densAt_mem hρ hV
      obtain rfl := Option.some_inj.mp h
      refine ⟨_, zipWith_map_self ks, fun k hk => ?_⟩
      obtain ⟨f1, f2, hc⟩ := hCm k hk
      have hv : ∀ x, X.Mem x → (C k).v.Mem (denote p k ρ x * φ x) := fun x hx => (hc x hx).1
      have hVk := hVm k hk _ ⟨by rw [mid_div hG], by rw [mid_div hG]⟩
      exact ⟨Ival.mem_meet (hflat hv)
        (midOf_mem midpoint_rule (f1 := f1) (f2 := f2) hab.le hVk fun x hx => (hc x (hX x hx)).2), hint hv⟩
    · obtain rfl := Option.some_inj.mp h
      refine ⟨_, List.map_map, fun k hk => ?_⟩
      obtain ⟨_, _, hc⟩ := hCm k hk
      have hv : ∀ x, X.Mem x → (C k).v.Mem (denote p k ρ x * φ x) := fun x hx => (hc x hx).1
      exact ⟨hflat hv, hint hv⟩
  · obtain ⟨Ds, hD, rfl⟩ := Option.map_eq_some_iff.mp h
    obtain ⟨D, rfl, hDm⟩ := densAt_mem hρ hD
    exact ⟨_, List.map_map, fun k hk => ⟨hflat (hDm k hk), hint (hDm k hk)⟩⟩

theorem cellsInt_mem {G : ℕ} (hG : G < P) {box : List Ival} {ρ : ℕ → ℝ} (hρ : InBox box ρ) {p : List Instr}
    {ks : List ℕ} : ∀ (pts : List ℤ) (a : ℤ) {A : ℕ → Ival} {Ss : List Ival} {v : ℕ → ℝ},
      cellsInt G box p ks (ks.map A) a pts = .ok Ss → (∀ k ∈ ks, (A k).Mem (v k)) →
        ∃ S : ℕ → Ival, Ss = ks.map S ∧ ∀ k ∈ ks,
          (S k).Mem (v k + ∫ x in (a : ℝ) / 2 ^ G..(pts.getLastD a : ℝ) / 2 ^ G, denote p k ρ x * φ x) ∧
            IntervalIntegrable (fun x => denote p k ρ x * φ x) volume ((a : ℝ) / 2 ^ G) ((pts.getLastD a : ℝ) / 2 ^ G)
  | [], a, A, Ss, v, h, hv => by
    obtain rfl : ks.map A = Ss := by simpa [cellsInt] using h
    exact ⟨A, rfl, fun k hk => by simpa using hv k hk⟩
  | b :: pts, a, A, Ss, v, h, hv => by
    simp only [cellsInt] at h
    split_ifs at h with hab
    split at h
    · rename_i Is hI
      obtain ⟨I, rfl, hIm⟩ := cellInt_mem hG hρ hab hI
      rw [zipWith_map_self] at h
      obtain ⟨S, rfl, hS⟩ := cellsInt_mem hG hρ pts b h fun k hk => Ival.memAt_add (hv k hk) (hIm k hk).1
      refine ⟨S, rfl, fun k hk => ?_⟩
      obtain ⟨hSm, hi⟩ := hS k hk
      rw [List.getLastD_cons]
      refine ⟨?_, (hIm k hk).2.trans hi⟩
      rwa [← intervalIntegral.integral_add_adjacent_intervals (hIm k hk).2 hi, ← add_assoc]
    · exact absurd h (by simp)

/-! ### Growth bounds -/

/-- M·2^−P·e^{μ·2^−P·|z|}. -/
def gb (m u : ℕ) (z : ℝ) : ℝ := m / 2 ^ P * Real.exp (u / 2 ^ P * |z|)

/-- c·2^−P + r·2^−P·|z|. -/
def ab (c r : ℕ) (z : ℝ) : ℝ := c / 2 ^ P + r / 2 ^ P * |z|

/-- Lower exponential envelope. -/
def lb (m u : ℕ) (z : ℝ) : ℝ := m / 2 ^ P * Real.exp (-(u / 2 ^ P * |z|))

def LowRel (F : ℝ → RJ) (l : Option (ℕ × ℕ)) : Prop :=
  ∀ m u, l = some (m, u) → 0 < m ∧ ∀ z, lb m u z ≤ (F z).v

structure Sides (F : ℝ → RJ) (lo up : Option ℤ) (low : Option (ℕ × ℕ)) : Prop where
  lo_le : ∀ t, lo = some t → ∀ z, (t : ℝ) / 2 ^ P ≤ (F z).v
  le_up : ∀ t, up = some t → ∀ z, (F z).v ≤ (t : ℝ) / 2 ^ P
  lower : LowRel F low

structure GrowRel (F : ℝ → RJ) (B : Grow) : Prop where
  cst : ∀ I, B.cst = some I → ∀ z, I.Mem (F z).v
  bound : ∀ m u, B.bound = some (m, u) → ∀ z, |(F z).v| ≤ gb m u z
  aff : ∀ c r, B.aff = some (c, r) → ∀ z, |(F z).v| ≤ ab c r z
  sides : Sides F B.lo B.up B.low

lemma lower_rel {F : ℝ → RJ} {I : Ival} {u : ℕ} {x : ℝ → ℝ} (hx : ∀ z, I.Mem (x z))
    (h : ∀ z, x z * Real.exp (-(u / 2 ^ P * |z|)) ≤ (F z).v) : LowRel F (Grow.lower I u) := by
  intro m r he
  unfold Grow.lower at he
  split at he
  · rename_i hp
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some_inj.mp he)
    refine ⟨by omega, fun z => le_trans ?_ (h z)⟩
    have e : (I.lo.toNat : ℝ) = I.lo := by exact_mod_cast Int.toNat_of_nonneg hp.le
    rw [lb, e]
    exact mul_le_mul_of_nonneg_right (hx z).1 (Real.exp_pos _).le
  · cases he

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
  refine ⟨fun J hJ => Option.some_inj.mp hJ ▸ h, fun m u hb z => ?_, fun c r hb z => ?_, ?_⟩
  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some_inj.mp hb)
    simpa [gb, hm] using Ival.abs_le_mag (h z)
  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some_inj.mp hb)
    simpa [ab, hm] using Ival.abs_le_mag (h z)
  · exact ⟨fun t e z => Option.some_inj.mp e ▸ (h z).1, fun t e z => Option.some_inj.mp e ▸ (h z).2,
      lower_rel h (by simp)⟩

lemma unit_rel {F : ℝ → RJ} (h : ∀ z, |(F z).v| ≤ 1) : GrowRel F Grow.unit := by
  apply ofIval_rel
  intro z
  simpa [Ival.Mem, Ival.MemAt, Ival.pow2_eq, neg_div, (Ival.two_pow_pos P).ne'] using abs_le.mp (h z)

lemma ofBound_rel {F : ℝ → RJ} {b : Option (ℕ × ℕ)} {lo up low}
    (h : ∀ m u, b = some (m, u) → ∀ z, |(F z).v| ≤ gb m u z) (hs : Sides F lo up low) :
    GrowRel F (Grow.ofBound b lo up low) := by
  refine ⟨by simp [Grow.ofBound], h, fun c r hc z => ?_, hs⟩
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
    {other : Grow} (hf : ∀ I x, I.Mem x → (f I).Mem (op x)) (hF : ∀ z, (F' z).v = op (F z).v)
    (h : GrowRel F' other) : GrowRel F' (A.lift1 f other) := by
  unfold Grow.lift1
  split
  · rename_i I hI
    exact ofIval_rel fun z => hF z ▸ hf I _ (hA.cst I hI z)
  · exact h

lemma lift2_rel {F₁ F₂ F' : ℝ → RJ} {A B : Grow} (hA : GrowRel F₁ A) (hB : GrowRel F₂ B) {op : ℝ → ℝ → ℝ}
    {f : Ival → Ival → Ival} {b : ℕ × ℕ → ℕ × ℕ → ℕ × ℕ} {a : ℕ × ℕ → ℕ × ℕ → Option (ℕ × ℕ)}
    (hf : ∀ I J x y, I.Mem x → J.Mem y → (f I J).Mem (op x y))
    (hb : ∀ m₁ u₁ m₂ u₂ z, |(F₁ z).v| ≤ gb m₁ u₁ z → |(F₂ z).v| ≤ gb m₂ u₂ z →
      |op (F₁ z).v (F₂ z).v| ≤ gb (b (m₁, u₁) (m₂, u₂)).1 (b (m₁, u₁) (m₂, u₂)).2 z)
    (ha : ∀ c₁ r₁ c₂ r₂ w z, a (c₁, r₁) (c₂, r₂) = some w → |(F₁ z).v| ≤ ab c₁ r₁ z → |(F₂ z).v| ≤ ab c₂ r₂ z →
      |op (F₁ z).v (F₂ z).v| ≤ ab w.1 w.2 z)
    (hF : ∀ z, (F' z).v = op (F₁ z).v (F₂ z).v) {lo up low} (hs : Sides F' lo up low) :
    GrowRel F' (A.lift2 f b a B lo up low) := by
  unfold Grow.lift2
  split
  · rename_i I J hI hJ
    exact ofIval_rel fun z => hF z ▸ hf I J _ _ (hA.cst I hI z) (hB.cst J hJ z)
  · refine ⟨by simp, fun m u h z => ?_, fun c r h z => ?_, hs⟩
    · obtain ⟨⟨m₁, u₁⟩, h₁, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨⟨m₂, u₂⟩, h₂, h⟩ := Option.map_eq_some_iff.mp h
      have hz := hb m₁ u₁ m₂ u₂ z (hA.bound m₁ u₁ h₁ z) (hB.bound m₂ u₂ h₂ z)
      rw [h] at hz
      rw [hF z]
      exact hz
    · obtain ⟨⟨c₁, r₁⟩, h₁, h⟩ := Option.bind_eq_some_iff.mp h
      obtain ⟨⟨c₂, r₂⟩, h₂, h⟩ := Option.bind_eq_some_iff.mp h
      rw [hF z]
      exact ha c₁ r₁ c₂ r₂ (c, r) z h (hA.aff c₁ r₁ h₁ z) (hB.aff c₂ r₂ h₂ z)

lemma lb_add (m u n v : ℕ) (z : ℝ) : lb (m + n) (max u v) z ≤ lb m u z + lb n v z := by
  have e (w : ℕ) (hw : w ≤ max u v) :
      Real.exp (-((max u v : ℕ) / 2 ^ P * |z|)) ≤ Real.exp (-(w / 2 ^ P * |z|)) :=
    Real.exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_right
      (div_le_div_of_nonneg_right (by exact_mod_cast hw) (Ival.two_pow_pos P).le) (abs_nonneg z)))
  rw [lb, Nat.cast_add, add_div, add_mul]
  exact add_le_add (mul_le_mul_of_nonneg_left (e u (le_max_left _ _)) (by positivity))
    (mul_le_mul_of_nonneg_left (e v (le_max_right _ _)) (by positivity))

lemma rate_half (u : ℕ) : (u : ℝ) / 2 ^ P / 2 ≤ ((u + 1) / 2 : ℕ) / 2 ^ P := by
  rw [div_right_comm]
  refine div_le_div_of_nonneg_right ?_ (Ival.two_pow_pos P).le
  rw [div_le_iff₀ two_pos]
  exact_mod_cast (by omega : u ≤ (u + 1) / 2 * 2)

lemma sqrt_lb (m u : ℕ) (z : ℝ) :
    Real.sqrt (m / 2 ^ P) * Real.exp (-(((u + 1) / 2 : ℕ) / 2 ^ P * |z|)) ≤ Real.sqrt (lb m u z) := by
  have e : Real.exp (-(u / 2 ^ P * |z|)) = Real.exp (-(u / 2 ^ P / 2 * |z|)) ^ 2 := by
    rw [← Real.exp_nat_mul]
    ring_nf
  rw [lb, e, Real.sqrt_mul (by positivity), Real.sqrt_sq (Real.exp_pos _).le]
  exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (neg_le_neg
    (mul_le_mul_of_nonneg_right (rate_half u) (abs_nonneg z)))) (Real.sqrt_nonneg _)

/-- Concavity on [1,2]: log(1+t) ≥ t log 2 for t = exp(−|x|). -/
lemma softplus_lower (x : ℝ) : Real.log 2 * Real.exp (-|x|) ≤ softplusR x := by
  let t := Real.exp (-|x|)
  have ht : t ≤ 1 := Real.exp_le_one_iff.mpr (neg_nonpos.mpr (abs_nonneg _))
  have h := strictConcaveOn_log_Ioi.concaveOn.2 (show (2 : ℝ) ∈ Ioi 0 from mem_Ioi.mpr two_pos)
    (show (1 : ℝ) ∈ Ioi 0 from mem_Ioi.mpr one_pos) (Real.exp_pos (-|x|)).le (sub_nonneg.mpr ht)
    (show t + (1 - t) = 1 by ring)
  change t * Real.log 2 + (1 - t) * Real.log 1 ≤ Real.log (t * 2 + (1 - t) * 1) at h
  rw [Real.log_one, mul_zero, add_zero, show t * 2 + (1 - t) * 1 = 1 + t by ring, mul_comm] at h
  exact h.trans (Ival.softplusR_mono (neg_abs_le x))

lemma expLow_rel {a F : ℝ → RJ} {A : Grow} {C : Ival} {k : ℝ} (ha : GrowRel a A)
    (hk : C.Mem k) (hp : 0 ≤ k) (h : ∀ z, k * Real.exp (-|(a z).v|) ≤ (F z).v) :
    LowRel F (A.expLow C) := by
  intro m u he
  obtain ⟨⟨c, r⟩, hc, he⟩ := Option.bind_eq_some_iff.mp he
  have hneg : Ival.Mem ⟨-(c : ℤ), -(c : ℤ)⟩ (-((c : ℝ) / 2 ^ P)) := by
    simpa [Ival.neg] using Ival.memAt_neg (mem_point c)
  refine lower_rel (fun _ => Ival.mem_mul hk (Ival.mem_exp hneg)) (fun z => ?_) m u he
  rw [mul_assoc, ← Real.exp_add, ← neg_add]
  exact (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (neg_le_neg (ha.aff c r hc z))) hp).trans (h z)

lemma inv_bound {x : ℝ} {m u : ℕ} (hm : 0 < m) (z : ℝ) (hx : lb m u z ≤ x) :
    |x⁻¹| ≤ gb (Ival.inv ⟨m, m⟩).hi.toNat u z := by
  have hp : 0 < lb m u z := by
    unfold lb
    positivity
  have hi := Ival.mem_inv (mem_point m) (Ival.invOk_of_pos (by simpa using hm))
  rw [abs_of_pos (inv_pos.mpr (hp.trans_le hx)), gb, toNat_hi hi (by positivity)]
  have h : x⁻¹ ≤ (lb m u z)⁻¹ := by simpa only [one_div] using one_div_le_one_div_of_le hp hx
  refine h.trans ?_
  rw [lb, mul_inv, Real.exp_neg, inv_inv]
  exact mul_le_mul_of_nonneg_right hi.2 (Real.exp_pos _).le

lemma grow_sound {box : List Ival} {ρ : ℕ → ℝ} (hρ : InBox box ρ) {v : ℕ × ℕ} (hv : ∀ z, |z| ≤ gb v.1 v.2 z) :
    Ops.Sound GrowRel (jetOps ρ) (growOps box v) where
  rat q := ofIval_rel fun _ => Ival.mem_rat q
  pi := ofIval_rel fun _ => Ival.mem_pi
  param i := ofIval_rel fun _ => hρ i
  var := ⟨fun _ h => absurd h (by simp [growOps]), fun m u h z => by
    obtain rfl := Option.some_inj.mp h
    exact hv z, fun c r h z => by
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some_inj.mp h)
    simp [ab, jetOps], by constructor <;> simp [growOps, LowRel]⟩
  add ha hb := lift2_rel ha hb (fun _ _ _ _ => Ival.memAt_add) (fun m₁ u₁ m₂ u₂ z h₁ h₂ =>
    (abs_add_le _ _).trans ((add_le_add h₁ h₂).trans (gb_add m₁ u₁ m₂ u₂ z))) (fun c₁ r₁ c₂ r₂ w z h h₁ h₂ => by
    obtain rfl := Option.some_inj.mp h
    exact (abs_add_le _ _).trans ((add_le_add h₁ h₂).trans (ab_add c₁ r₁ c₂ r₂ z).le)) (fun _ => rfl) (by
    refine ⟨fun t e z => ?_, fun t e z => ?_, fun m u e => ?_⟩
    · obtain ⟨i, hi, e⟩ := Option.bind_eq_some_iff.mp e
      obtain ⟨j, hj, rfl⟩ := Option.map_eq_some_iff.mp e
      rw [Int.cast_add, add_div]
      exact add_le_add (ha.sides.lo_le i hi z) (hb.sides.lo_le j hj z)
    · obtain ⟨i, hi, e⟩ := Option.bind_eq_some_iff.mp e
      obtain ⟨j, hj, rfl⟩ := Option.map_eq_some_iff.mp e
      rw [Int.cast_add, add_div]
      exact add_le_add (ha.sides.le_up i hi z) (hb.sides.le_up j hj z)
    · obtain ⟨⟨i, r⟩, hi, e⟩ := Option.bind_eq_some_iff.mp e
      obtain ⟨⟨j, s⟩, hj, he⟩ := Option.map_eq_some_iff.mp e
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
      obtain ⟨hp, h₁⟩ := ha.sides.lower i r hi
      obtain ⟨_, h₂⟩ := hb.sides.lower j s hj
      exact ⟨by omega, fun z => (lb_add i r j s z).trans (add_le_add (h₁ z) (h₂ z))⟩)
  sub ha hb := lift2_rel ha hb (fun _ _ _ _ => Ival.memAt_sub) (fun m₁ u₁ m₂ u₂ z h₁ h₂ =>
    (abs_sub _ _).trans ((add_le_add h₁ h₂).trans (gb_add m₁ u₁ m₂ u₂ z))) (fun c₁ r₁ c₂ r₂ w z h h₁ h₂ => by
    obtain rfl := Option.some_inj.mp h
    exact (abs_sub _ _).trans ((add_le_add h₁ h₂).trans (ab_add c₁ r₁ c₂ r₂ z).le)) (fun _ => rfl) (by
    constructor <;> simp [LowRel])
  mul ha hb := lift2_rel ha hb (fun _ _ _ _ => Ival.mem_mul) (fun m₁ u₁ m₂ u₂ z h₁ h₂ => by
    rw [abs_mul]
    exact (mul_le_mul h₁ h₂ (abs_nonneg _) (gb_nonneg _ _ _)).trans (gb_mul m₁ u₁ m₂ u₂ z))
    (fun c₁ r₁ c₂ r₂ w z h h₁ h₂ => by
      rw [abs_mul]
      exact (mul_le_mul h₁ h₂ (abs_nonneg _) ((abs_nonneg _).trans h₁)).trans (ab_mul h z)) (fun _ => rfl) (by
      refine ⟨by simp, by simp, fun m u e => ?_⟩
      obtain ⟨⟨i, r⟩, hi, e⟩ := Option.bind_eq_some_iff.mp e
      obtain ⟨⟨j, s⟩, hj, he⟩ := Option.bind_eq_some_iff.mp e
      refine lower_rel (fun _ => Ival.mem_mul (mem_point i) (mem_point j)) (fun z => ?_) m u he
      have h₁ := (ha.sides.lower i r hi).2 z
      have h₂ := (hb.sides.lower j s hj).2 z
      have hn (m u : ℕ) : 0 ≤ lb m u z := by
        unfold lb
        positivity
      refine le_trans ?_ (mul_le_mul h₁ h₂ (hn _ _) ((hn _ _).trans h₁))
      rw [Nat.cast_add, add_div, add_mul, neg_add, Real.exp_add, lb, lb]
      exact (mul_mul_mul_comm _ _ _ _).le)
  neg {a A} ha := lift1_rel ha (fun _ _ => Ival.memAt_neg) (fun _ => rfl) (by
    refine ⟨by simp, fun m u h z => ?_, fun c r h z => ?_, fun t e z => ?_, fun t e z => ?_, by simp [LowRel]⟩
    · simpa only [jetOps, abs_neg] using ha.bound m u h z
    · simpa only [jetOps, abs_neg] using ha.aff c r h z
    · obtain ⟨i, hi, rfl⟩ := Option.map_eq_some_iff.mp e
      rw [Int.cast_neg, neg_div]
      exact neg_le_neg (ha.sides.le_up i hi z)
    · obtain ⟨i, hi, rfl⟩ := Option.map_eq_some_iff.mp e
      rw [Int.cast_neg, neg_div]
      exact neg_le_neg (ha.sides.lo_le i hi z))
  sq ha := lift1_rel ha (fun _ _ => Ival.mem_sq) (fun _ => rfl) (ofBound_rel (fun m u h z => by
    obtain ⟨⟨m', u'⟩, h', he⟩ := Option.map_eq_some_iff.mp h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
    have h₁ := ha.bound m' u' h' z
    simp only [jetOps]
    rw [abs_pow, pow_two]
    refine (mul_le_mul h₁ h₁ (abs_nonneg _) (gb_nonneg _ _ _)).trans ?_
    simpa only [two_mul] using gb_mul m' u' m' u' z) (by
    constructor <;> simp [jetOps, LowRel, sq_nonneg]))
  inv {a A B} ha hB := by
    simp only [growOps] at hB
    split at hB
    · rename_i I hI
      cases hok : I.invOk <;> simp only [hok, Bool.cond_true, Bool.cond_false, reduceCtorEq,
        Option.some_inj] at hB
      exact ⟨_, rfl, hB ▸ ofIval_rel fun z => Ival.mem_inv (ha.cst I hI z) hok⟩
    · obtain ⟨⟨m, u⟩, he, rfl⟩ := Option.map_eq_some_iff.mp hB
      obtain ⟨hp, hl⟩ := ha.sides.lower m u he
      refine ⟨_, rfl, ofBound_rel (fun n r h z => ?_) (by constructor <;> simp [LowRel])⟩
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some_inj.mp h)
      exact inv_bound hp z (hl z)
  sqrt {a A B} ha hB := by
    simp only [growOps, Option.some_inj] at hB
    refine ⟨_, rfl, hB ▸ lift1_rel ha (fun _ _ => Ival.mem_sqrt) (fun _ => rfl)
      (ofBound_rel (fun m u h z => ?_) ⟨by simp [RJ.comp, Real.sqrt_nonneg], fun t e z => ?_, fun m u e => ?_⟩)⟩
    · obtain ⟨⟨m', u'⟩, h', he⟩ := Option.map_eq_some_iff.mp h
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
      have hp := Ival.two_pow_pos P
      have hs := Ival.mem_sqrt (mem_point m')
      have hm : 0 ≤ (m' : ℝ) / 2 ^ P := by positivity
      simp only [RJ.comp, abs_of_nonneg (Real.sqrt_nonneg _), gb, toNat_hi hs (Real.sqrt_nonneg _)]
      have hexp : Real.exp (u' / 2 ^ P * |z|) = Real.exp (u' / 2 ^ P / 2 * |z|) ^ 2 := by
        rw [← Real.exp_nat_mul]
        ring_nf
      calc Real.sqrt (a z).v ≤ Real.sqrt (gb m' u' z) :=
            Real.sqrt_le_sqrt ((le_abs_self _).trans (ha.bound m' u' h' z))
        _ = Real.sqrt ((m' : ℝ) / 2 ^ P) * Real.exp (u' / 2 ^ P / 2 * |z|) := by
            rw [gb, hexp, Real.sqrt_mul hm, Real.sqrt_sq (Real.exp_pos _).le]
        _ ≤ _ := mul_le_mul hs.2 (Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_right (rate_half u') (abs_nonneg z)))
            (Real.exp_pos _).le ((Real.sqrt_nonneg _).trans hs.2)
    · obtain ⟨i, hi, rfl⟩ := Option.map_eq_some_iff.mp e
      exact (Real.sqrt_le_sqrt (ha.sides.le_up i hi z)).trans (Ival.mem_sqrt
        (show Ival.Mem ⟨i, i⟩ (i / 2 ^ P) from ⟨le_rfl, le_rfl⟩)).2
    · obtain ⟨⟨n, r⟩, hn, he⟩ := Option.bind_eq_some_iff.mp e
      exact lower_rel (fun _ => Ival.mem_sqrt (mem_point n)) (fun z =>
        (sqrt_lb n r z).trans (Real.sqrt_le_sqrt ((ha.sides.lower n r hn).2 z))) m u he
  exp {a A} ha := by
    refine lift1_rel ha (fun _ _ => Ival.mem_exp) (fun _ => rfl)
      (ofBound_rel (fun m u h z => ?_) ⟨by simp [jetOps, RJ.comp, (Real.exp_pos _).le], by simp, ?_⟩)
    · simp only [jetOps, RJ.comp, abs_of_pos (Real.exp_pos _)]
      unfold Grow.expBound at h
      split at h
      · rename_i t ht
        obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some_inj.mp h)
        have hE := Ival.mem_exp (show Ival.Mem ⟨t, t⟩ (t / 2 ^ P) from ⟨le_rfl, le_rfl⟩)
        simp only [gb, toNat_hi hE (Real.exp_pos _).le, Nat.cast_zero, zero_div, zero_mul,
          Real.exp_zero, mul_one]
        exact (Real.exp_le_exp.mpr (ha.sides.le_up t ht z)).trans hE.2
      · obtain ⟨⟨c, r⟩, h', he⟩ := Option.map_eq_some_iff.mp h
        obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
        have hE := Ival.mem_exp (mem_point c)
        rw [gb, toNat_hi hE (Real.exp_pos _).le]
        calc Real.exp (a z).v ≤ Real.exp (c / 2 ^ P) * Real.exp (r / 2 ^ P * |z|) := by
              rw [← Real.exp_add]
              exact Real.exp_le_exp.mpr ((le_abs_self _).trans (ha.aff c r h' z))
          _ ≤ _ := mul_le_mul_of_nonneg_right hE.2 (Real.exp_pos _).le
    · exact expLow_rel ha Ival.mem_one zero_le_one fun z => by
        rw [one_mul]
        exact Real.exp_le_exp.mpr (neg_abs_le _)
  log1p {a A B} ha hB := by
    refine ⟨_, rfl, ?_⟩
    simp only [growOps] at hB
    split at hB
    · rename_i I hi
      obtain ⟨J, hj, rfl⟩ := Option.map_eq_some_iff.mp hB
      exact ofIval_rel fun z => (Ival.mem_log1p (ha.cst I hi z) hj).2
    · obtain ⟨l, hl, h⟩ := Option.bind_eq_some_iff.mp hB
      have hp : 0 ≤ l := by
        by_contra hn
        simp [guard, hn] at h
      obtain rfl : Grow.ofBound A.bound (some 0) = B := by simpa [guard, hp] using h
      have h0 (z) : 0 ≤ (a z).v := (show (0 : ℝ) ≤ l / 2 ^ P by positivity).trans (ha.sides.lo_le l hl z)
      have h1 (z) : 0 ≤ Real.log (1 + (a z).v) := Real.log_nonneg (by linarith [h0 z])
      refine ofBound_rel (fun m u he z => ?_) ⟨?_, by simp, by simp [LowRel]⟩
      · simp only [RJ.comp, abs_of_nonneg (h1 z)]
        refine le_trans ?_ (ha.bound m u he z)
        rw [abs_of_nonneg (h0 z)]
        exact (Real.log_le_sub_one_of_pos (by linarith [h0 z] : 0 < 1 + (a z).v)).trans (by linarith)
      · simpa [RJ.comp] using h1
  tanh ha := lift1_rel ha (fun _ _ => Ival.mem_tanh) (fun _ => rfl) (unit_rel fun _ => (Real.abs_tanh_lt_one _).le)
  erf ha := lift1_rel ha (fun _ _ => Ival.mem_erf) (fun _ => rfl) (unit_rel fun _ => abs_erf_le_one _)
  sin ha hB := ⟨_, rfl, Option.some_inj.mp hB ▸ lift1_rel ha (fun _ _ => Ival.mem_sin) (fun _ => rfl)
    (unit_rel fun _ => Real.abs_sin_le_one _)⟩
  softplus {a A B} ha hB := by
    have hc : Ival.zero.softplus.Mem (Real.log 2) := by
      simpa [softplusR, one_add_one_eq_two] using Ival.mem_softplus Ival.mem_zero
    refine ⟨_, rfl, Option.some_inj.mp hB ▸ lift1_rel ha (fun _ _ => Ival.mem_softplus) (fun _ => rfl)
      ⟨by simp, fun m u h z => ?_, fun c r h z => ?_, by simp, by simp,
        expLow_rel ha hc (Real.log_nonneg (by norm_num)) (fun _ => softplus_lower _)⟩⟩
    · obtain ⟨⟨m', u'⟩, h', he⟩ := Option.map_eq_some_iff.mp h
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
      have h1 : gb (Nat.pow 2 P) 0 z = 1 := by simp [gb, (Ival.two_pow_pos P).ne']
      have h2 := gb_add m' u' (Nat.pow 2 P) 0 z
      rw [h1, max_eq_left (Nat.zero_le u')] at h2
      exact (Ival.abs_softplusR_le (a z).v).trans (by linarith [ha.bound m' u' h' z])
    · obtain ⟨⟨c', r'⟩, h', he⟩ := Option.map_eq_some_iff.mp h
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
      have h2 : ab (c' + Nat.pow 2 P) r' z = ab c' r' z + 1 := by
        simp only [ab, Nat.pow_eq]
        push_cast
        rw [add_div, div_self (Ival.two_pow_pos P).ne']
        ring
      exact (Ival.abs_softplusR_le (a z).v).trans (by linarith [ha.aff c' r' h' z])
  abs ha hB := by
    refine ⟨_, rfl, Option.some_inj.mp hB ▸ lift1_rel ha (fun _ _ => Ival.mem_abs) (fun _ => rfl)
      ⟨by simp, fun m u h z => ?_, fun c r h z => ?_, by simp [RJ.comp], by simp, by simp [LowRel]⟩⟩
    · simpa only [RJ.comp, abs_abs] using ha.bound m u h z
    · simpa only [RJ.comp, abs_abs] using ha.aff c r h z
  sign ha hB := ⟨_, rfl, Option.some_inj.mp hB ▸ lift1_rel ha (fun _ _ => Ival.mem_sign) (fun _ => rfl)
    (unit_rel fun _ => abs_sign_le_one _)⟩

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

/-- One slot's expectation: integrable, and enclosed by its cells' enclosure widened by the two tails' bound. -/
lemma expect_slot {f : ℝ → ℝ} (hmeas : Measurable f) {G M mu l r t : ℕ} (hG : G < P) {a z : ℤ}
    (hb : ∀ x, |f x| ≤ (M : ℝ) / 2 ^ P * Real.exp (mu / 2 ^ P * |x|)) (hl : tailUp G M mu (-a) = some l)
    (hr : tailUp G M mu z = some r) (ht : t = l + r) {S : Ival}
    (hS : S.Mem (∫ x in (a : ℝ) / 2 ^ G..(z : ℝ) / 2 ^ G, f x * φ x)) :
    Integrable f (gaussianReal 0 1) ∧ Ival.Mem ⟨S.lo - t, S.hi + t⟩ (∫ x, f x ∂(gaussianReal 0 1)) := by
  subst ht
  have hp := Ival.two_pow_pos P
  have hmu : (0 : ℝ) ≤ mu / 2 ^ P := by positivity
  have hint : Integrable f (gaussianReal 0 1) := by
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
  obtain ⟨hlμ, hlt⟩ := tailUp_sound hG.le hl
  obtain ⟨hrμ, hrt⟩ := tailUp_sound hG.le hr
  push_cast at hlμ hlt
  have hL := tail_left hF hmu (a := (a : ℝ) / 2 ^ G) (by rw [← neg_div]; exact hlμ) hb
  have hR := tail_right hF hmu hrμ hb
  rw [neg_div] at hlt
  have hsplit : ∫ x, f x ∂(gaussianReal 0 1) = (∫ x in Iic ((a : ℝ) / 2 ^ G), f x * φ x) +
      (∫ x in (a : ℝ) / 2 ^ G..(z : ℝ) / 2 ^ G, f x * φ x) + ∫ x in Ioi ((z : ℝ) / 2 ^ G), f x * φ x := by
    rw [integral_eq_mul_pdf,
      ← intervalIntegral.integral_Iic_add_Ioi (b := (z : ℝ) / 2 ^ G) hF.integrableOn hF.integrableOn,
      ← intervalIntegral.integral_Iic_sub_Iic (a := (a : ℝ) / 2 ^ G) hF.integrableOn hF.integrableOn]
    ring
  rw [hsplit]
  obtain ⟨h1, h2⟩ := abs_le.mp (hL.trans hlt)
  obtain ⟨h3, h4⟩ := abs_le.mp (hR.trans hrt)
  obtain ⟨h5, h6⟩ := hS
  constructor
  · simp only [Int.cast_sub, Int.cast_add, Int.cast_natCast, Nat.cast_add, sub_div, add_div] at h5 ⊢
    linarith
  · simp only [Int.cast_add, Int.cast_natCast, Nat.cast_add, add_div] at h6 ⊢
    linarith

lemma mapM_map {β : Type} {f : β → Except String ℕ} {g : ℕ → β} :
    ∀ {l : List ℕ} {ts : List ℕ}, (l.map g).mapM f = .ok ts → ∃ T : ℕ → ℕ, ts = l.map T ∧ ∀ k ∈ l, f (g k) = .ok (T k)
  | [], ts, h => ⟨fun _ => 0, by simpa [pure, Except.pure] using h.symm, by simp⟩
  | x :: l, ts, h => by
    cases hx : f (g x) with
    | error e => simp [List.mapM_cons, hx, bind, Except.bind] at h
    | ok t =>
      cases hl : (l.map g).mapM f with
      | error e => simp [List.mapM_cons, hx, hl, bind, Except.bind] at h
      | ok us =>
        simp only [List.map_cons, List.mapM_cons, hx, hl, bind, Except.bind, pure, Except.pure,
          Except.ok.injEq] at h
        subst h
        obtain ⟨T, rfl, hT⟩ := mapM_map hl
        let T' : ℕ → ℕ := fun k => match f (g k) with
          | .ok t => t
          | .error _ => T k
        have hT' : ∀ k ∈ l, T' k = T k := fun k hk => by simp only [T', hT k hk]
        refine ⟨T', by simp [T', hx, List.map_congr_left hT'], fun k hk => ?_⟩
        rcases List.mem_cons.mp hk with rfl | hk
        · simp [T', hx]
        · rw [hT' k hk]
          exact hT k hk

lemma tailsOf_ok {G : ℕ} {a z : ℤ} {g : Grow} {t : ℕ} (h : tailsOf G a z g = .ok t) :
    ∃ M mu c e lo up low l r, g = ⟨some (M, mu), c, e, lo, up, low⟩ ∧ tailUp G M mu (-a) = some l ∧
      tailUp G M mu z = some r ∧ t = l + r := by
  unfold tailsOf at h
  split at h
  · rename_i M mu c e lo up low
    split at h
    · rename_i l r hl hr
      exact ⟨M, mu, c, e, lo, up, low, l, r, rfl, hl, hr, (Except.ok.inj h).symm⟩
    · exact absurd h (by simp)
  · exact absurd h (by simp)

/-- **The Gaussian expectation checker is sound**: each `ok` enclosure holds E g(Z) of its slot for every
parameter in the box, and that slot is integrable. -/
theorem expectMany_sound {p : List Instr} {ks : List ℕ} {box : List Ival} {G : ℕ} {pts : List ℤ} {Is : List Ival}
    (h : expectMany p ks box G pts = .ok Is) {ρ : ℕ → ℝ} (hρ : InBox box ρ) :
    Is.length = ks.length ∧ ∀ i (hi : i < ks.length) (hI : i < Is.length),
      Integrable (denote p ks[i] ρ) (gaussianReal 0 1) ∧ Is[i].Mem (∫ z, denote p ks[i] ρ z ∂(gaussianReal 0 1)) := by
  unfold expectMany at h
  split_ifs at h with hG
  obtain ⟨a, b, rest, rfl⟩ : ∃ a b rest, pts = a :: b :: rest := by
    rcases pts with _ | ⟨a, _ | ⟨b, rest⟩⟩ <;> simp_all
  simp only at h
  split_ifs at h with hz
  set z := rest.getLastD b
  have hG' : G < P := not_le.mp hG
  have hn : 0 < (min (-a) z).toNat := by omega
  split at h
  · rename_i Gs hGs
    obtain ⟨St, hSt, rfl⟩ := Option.map_eq_some_iff.mp hGs
    obtain ⟨st, hst, hrel⟩ := Ops.slot_rel (grow_sound hρ (varGrow_bound hG'.le hn)) hSt
    cases hts : (ks.map ((growOps box (varGrow G (min (-a) z).toNat)).slot St p.length)).mapM (tailsOf G a z) with
    | error e =>
      rw [hts] at h
      exact absurd h (by simp [bind, Except.bind])
    | ok ts =>
      obtain ⟨T, rfl, hT⟩ := mapM_map hts
      cases hSs : cellsInt G box p ks (ks.map fun _ => Ival.zero) a (b :: rest) with
      | error e =>
        rw [hts, hSs] at h
        exact absurd h (by simp [bind, Except.bind])
      | ok Ss =>
        obtain ⟨S, rfl, hS⟩ := cellsInt_mem hG' hρ (b :: rest) a hSs (v := fun _ => 0) fun _ _ => Ival.mem_zero
        rw [hts, hSs] at h
        simp only [bind, Except.bind, pure, Except.pure, Except.ok.injEq, zipWith_map_self] at h
        subst h
        refine ⟨by simp, fun i hi _ => ?_⟩
        simp only [List.getElem_map]
        have hk := List.getElem_mem hi
        obtain ⟨M, mu, c, e, lo, up, low, l, r, hg, hl, hr, ht⟩ := tailsOf_ok (hT _ hk)
        have hb : ∀ x, |denote p ks[i] ρ x| ≤ (M : ℝ) / 2 ^ P * Real.exp (mu / 2 ^ P * |x|) := fun x => by
          rw [denote_eq_slot hst]
          exact (hrel ks[i]).bound M mu (by rw [hg]) x
        obtain ⟨hSm, -⟩ := hS _ hk
        rw [List.getLastD_cons, zero_add] at hSm
        exact expect_slot (measurable_denote p ks[i] ρ) hG' hb hl hr ht hSm
  · exact absurd h (by simp)

/-- Parameters in their rational ranges lie in the outward box; past it `InBox` reads `nth`'s default `Ival.zero`, so
    they must be 0 there (the `quad` parser refuses `p i` past the box, so a request's program never reads them). -/
lemma inBox_ratBox {bs : List (ℚ × ℚ)} {θ : ℕ → ℝ}
    (hθ : ∀ i (hi : i < bs.length), (bs[i].1 : ℝ) ≤ θ i ∧ θ i ≤ bs[i].2) (h0 : ∀ i, bs.length ≤ i → θ i = 0) :
    InBox (ratBox bs) θ := by
  induction bs generalizing θ with
  | nil =>
    intro i
    simpa [ratBox, nth, h0 i (Nat.zero_le i)] using Ival.mem_zero
  | cons b bs ih =>
    intro i
    cases i with
    | zero =>
      obtain ⟨hl, hh⟩ := hθ 0 (by simp)
      exact Ival.mem_ofRat (by simpa using hl) (by simpa using hh)
    | succ i =>
      refine ih (θ := fun j => θ (j + 1)) (fun j hj => ?_) (fun j hj => h0 (j + 1) (by simpa using hj)) i
      exact hθ (j + 1) (by simpa using hj)

/-- **The `quad` op is sound over parameter ranges**: for every θ with each parameter θ i in its rational range
[bs[i].1, bs[i].2] (and 0 past them), each `ok` enclosure holds E g(Z) of its slot at θ, and that slot is
integrable. -/
theorem expectRat_sound {p : List Instr} {ks : List ℕ} {bs : List (ℚ × ℚ)} {G : ℕ} {pts : List ℤ} {Is : List Ival}
    (h : expectMany p ks (ratBox bs) G pts = .ok Is) {θ : ℕ → ℝ}
    (hθ : ∀ i (hi : i < bs.length), (bs[i].1 : ℝ) ≤ θ i ∧ θ i ≤ bs[i].2) (h0 : ∀ i, bs.length ≤ i → θ i = 0) :
    Is.length = ks.length ∧ ∀ i (hi : i < ks.length) (hI : i < Is.length),
      Integrable (denote p ks[i] θ) (gaussianReal 0 1) ∧ Is[i].Mem (∫ z, denote p ks[i] θ z ∂(gaussianReal 0 1)) :=
  expectMany_sound h (inBox_ratBox hθ h0)

namespace Nest

variable {V M : Ival} {m v : ℝ} {q : Request} {Z : ℕ}

variable {θ : ℕ → ℝ} {g : Inner} {G : ℕ} {box : List Ival}

lemma piece_sound (hG : G < P) (hθ : InBox box θ) (hm : V.Mem m) (hm' : M.Mem m) (hv : V.Mem v)
    (hi : Integrable (g.fn θ v) (gaussianReal 0 1)) {a b : ℤ} (hab : a < b) {A : Line}
    (h : piece g box V M G a b = some A) :
    Holds (v - m) (∫ z in (a : ℝ) / 2 ^ G..(b : ℝ) / 2 ^ G, g.fn θ v z * φ z) A := by
  obtain ⟨D, hD, h⟩ := Option.bind_eq_some_iff.mp h
  split at h
  · obtain ⟨Cs, hC, h⟩ := Option.bind_eq_some_iff.mp h
    match Cs with
    | [] | _ :: _ :: _ => contradiction
    | [C] =>
      obtain rfl := Option.some.inj h
      have hbox : InBox (V :: box) (push [v] θ) := by
        rintro (_|i)
        · exact hv
        · exact hθ i
      obtain ⟨F, hF, hc⟩ := cellInt_mem hG hbox hab hC
      obtain rfl : C = F g.k := by simpa using hF
      refine ⟨_, _, (hc g.k (by simp)).1, Ival.mem_zero, ?_⟩
      unfold Inner.fn
      ring
  · obtain ⟨Cs, hC, h⟩ := Option.bind_eq_some_iff.mp h
    match Cs with
    | [] | _ :: _ :: _ => contradiction
    | [C] =>
      obtain ⟨T, hT, h⟩ := Option.bind_eq_some_iff.mp h
      obtain rfl := Option.some.inj h
      have hbox : InBox (M :: box) (push [m] θ) := by
        rintro (_|i)
        · exact hm'
        · exact hθ i
      obtain ⟨F, hF, hc⟩ := cellInt_mem hG hbox hab hC
      obtain rfl : C = F g.k := by simpa using hF
      have hi' := integrable_mul_pdf hi
      have hc' := hc g.k (by simp)
      refine integrated hab.le hi'.intervalIntegrable hc'.2 hc'.1 ?_
      intro z hz
      have hZ : (grid G a b).Mem z := mem_grid hG.le hz
      have ht := value inBox_pdf hZ hT
      rw [denote_pdf] at ht
      let ρ := push [axis] (fun i _ => RJ.const (θ i))
      have hp : ∀ i, JetRel V (ρ i)
          (nth (IJ.const Ival.zero) (variableJet V :: box.map IJ.const) i) := by
        rintro (_|i)
        · exact axis_rel V
        · exact consts hθ V i
      obtain ⟨d, hde, he⟩ := slope (jetRel_const hZ) hp hD hm hv
      have eq (t : ℝ) : (fun i => (ρ i t).v) = push [t] θ := by
        funext i
        cases i <;> rfl
      simp only [eq, RJ.const] at he
      refine ⟨_, Ival.mem_mul hde ht, ?_⟩
      unfold Inner.fn
      rw [he]
      ring

lemma innerCells_sound (hG : G < P) (hθ : InBox box θ) (hm : V.Mem m) (hm' : M.Mem m) (hv : V.Mem v)
    (hi : Integrable (g.fn θ v) (gaussianReal 0 1)) :
    ∀ (ps : List ℤ) (a : ℤ) {A B : Line} {y : ℝ},
      innerCells g box V M G A a ps = some B → Holds (v - m) y A →
      Holds (v - m) (y + ∫ z in (a : ℝ) / 2 ^ G..((ps.getLastD a : ℤ) : ℝ) / 2 ^ G, g.fn θ v z * φ z) B
  | [], a, A, B, y, h, hA => by
    obtain rfl : A = B := by simpa [innerCells] using h
    simpa using hA
  | b :: ps, a, A, B, y, h, hA => by
    simp only [innerCells] at h
    have hab : a < b := by
      by_contra hn
      simp [guard, hn] at h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨L, hL, h⟩ := Option.bind_eq_some_iff.mp h
    have hd := piece_sound hG hθ hm hm' hv hi hab hL
    have hi' := integrable_mul_pdf hi
    rw [List.getLastD_cons, ← intervalIntegral.integral_add_adjacent_intervals
      (hi'.intervalIntegrable (a := (a : ℝ) / 2 ^ G) (b := (b : ℝ) / 2 ^ G)) hi'.intervalIntegrable, ← add_assoc]
    exact innerCells_sound hG hθ hm hm' hv hi ps b h (hA.add hd)

lemma inner_sound {bs : List (ℚ × ℚ)} (hb : Ranges bs θ) (hθ : InBox (ratBox bs) θ)
    (hG : G < P) (hm : V.Mem m) (hm' : M.Mem m) (hv : V.Mem v)
    {ps : List ℤ} {B : Line} (h : inner g bs V M G ps = some B) :
    Holds (v - m) (g.mean θ v) B := by
  obtain ⟨n, hn, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨_, hp, h⟩ := Option.bind_eq_some_iff.mp h
  obtain rfl := Option.some.inj hp
  cases ps with
  | nil => contradiction
  | cons a ps =>
    obtain ⟨l, hl, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨r, hr, h⟩ := Option.bind_eq_some_iff.mp h
    have hi : Integrable (g.fn θ v) (gaussianReal 0 1) :=
      (integrable_const (Real.exp n)).mono' (measurable_denote _ _ _).aestronglyMeasurable
        (ae_of_all _ fun z => by simpa using uniform_bound hb hn v z)
    have hF := integrable_mul_pdf hi
    have hbound : ∀ z, |g.fn θ v z| ≤ Real.exp n * Real.exp (0 * |z|) := fun z => by
      simpa using uniform_bound hb hn v z
    obtain ⟨h1, h2⟩ := gaussianTail_sound hl
    obtain ⟨h3, h4⟩ := gaussianTail_sound hr
    rw [Int.cast_neg, neg_div] at h1 h2
    let x := (a : ℝ) / 2 ^ G
    let y := (ps.getLastD a : ℝ) / 2 ^ G
    let L := ∫ z in Iic x, g.fn θ v z * φ z
    let R := ∫ z in Ioi y, g.fn θ v z * φ z
    have hL : |L| ≤ (l : ℝ) / 2 ^ P := (tail_left hF (by positivity) h1 hbound).trans h2
    have hR : |R| ≤ (r : ℝ) / 2 ^ P := (tail_right hF (by positivity) h3 hbound).trans h4
    have hLR : Ival.Mem ⟨-(l + r), l + r⟩ (L + R) := by
      simpa only [Ival.Mem, Ival.MemAt, Int.cast_add, Int.cast_natCast, Int.cast_neg, neg_div, add_div] using
        abs_le.mp ((abs_add_le L R).trans (add_le_add hL hR))
    have he : g.mean θ v = L + R + ∫ z in x..y, g.fn θ v z * φ z := by
      rw [Inner.mean, integral_eq_mul_pdf,
        ← intervalIntegral.integral_Iic_add_Ioi (b := y) hF.integrableOn hF.integrableOn,
        ← intervalIntegral.integral_Iic_sub_Iic (a := x) hF.integrableOn hF.integrableOn]
      unfold L R
      ring
    rw [he]
    exact innerCells_sound hG hθ hm hm' hv hi ps a h ⟨_, _, hLR, Ival.mem_zero, by ring⟩

/-- A constant slope integrates away on a symmetric cell. -/
lemma centered_int {f : ℝ → ℝ} (hf : Measurable f) {a b : ℤ} (hab : a ≤ b) (G : ℕ) {I : Ival} (d : ℝ)
    (h : ∀ v ∈ Icc ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G), I.Mem (f v - d * (v - ((a : ℝ) / 2 ^ G+b/2 ^ G) / 2))) :
    (flatOf G (b - a) I).Mem (∫ v in (a : ℝ) / 2 ^ G..(b : ℝ) / 2 ^ G, f v) ∧
    IntervalIntegrable f volume ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G) := by
  let m := ((a : ℝ) / 2 ^ G+b/2 ^ G) / 2
  let L := fun v => d * (v - m)
  have hlr : (a : ℝ) / 2 ^ G ≤ (b : ℝ) / 2 ^ G := div_le_div_of_nonneg_right (by exact_mod_cast hab) (by positivity)
  have hc : Continuous L := by
    unfold L
    fun_prop
  have hi := intervalIntegrable_of_mem (hf.sub hc.measurable) hlr h
  have hl := hc.intervalIntegrable (μ := volume) ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G)
  have hfi : IntervalIntegrable f volume ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G) := by
    simpa using hi.add hl
  have ht := flatOf_mem hab hi h
  have he : ∫ v in (a : ℝ) / 2 ^ G..(b : ℝ) / 2 ^ G, L v = 0 := by
    simp [L, intervalIntegral.integral_const_mul, integral_id, m]
    right
    ring
  simp only [Pi.sub_apply] at ht
  rw [intervalIntegral.integral_sub hfi hl, he, sub_zero] at ht
  exact ⟨ht, hfi⟩

lemma window_sound (hθ : InBox (ratBox q.box) θ)
    (hG : G < P) {a b : ℤ} (hab : a < b) {As : List Line}
    (hs : ∀ v, (grid G a b).Mem v →
      List.Forall₂ (Holds (v - ((a : ℝ) / 2 ^ G + b / 2 ^ G) / 2)) (q.ins.map (·.mean θ v)) As)
    {I : Ival} (h : window q G a b As = some I) :
    I.Mem (∫ v in (a : ℝ) / 2 ^ G..(b : ℝ) / 2 ^ G, integrand q θ v) ∧
    IntervalIntegrable (integrand q θ) volume ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G) := by
  obtain ⟨C, hC, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨D, hD, h⟩ := Option.bind_eq_some_iff.mp h
  obtain rfl := Option.some.inj h
  set V := grid G a b
  set M := mid G a b
  let m := ((a : ℝ) / 2 ^ G + b / 2 ^ G) / 2
  have hlr : (a : ℝ) / 2 ^ G ≤ (b : ℝ) / 2 ^ G := div_le_div_of_nonneg_right (by exact_mod_cast hab.le) (by positivity)
  have hm : V.Mem m := mem_grid hG.le (by constructor <;> unfold m <;> linarith)
  have hm' : M.Mem m := ⟨(mid_div hG a b).le, (mid_div hG a b).ge⟩
  apply centered_int (measurable_integrand q θ) hab.le G (center D.d1)
  intro v hv
  have hv' : V.Mem v := mem_grid hG.le hv
  have hAs := hs v hv'
  obtain ⟨ρ, he, hρ, hj⟩ := lines hm' hAs hθ V
  have hc := value hρ hm' hC
  obtain ⟨d, hd, hd'⟩ := slope (axis_rel V) hj hD hm hv'
  simp only [he, axis] at hd'
  unfold integrand
  rw [hd']
  exact centered_mem hc hd (Ival.memAt_sub hv' hm')

lemma cell_sound (hb : Ranges q.box θ) (hθ : InBox (ratBox q.box) θ)
    (hG : G < P) (hZ : Z < P) {a : ℤ} {b : Panel} (hab : a < b.stop)
    {I : Ival} (h : cell q G Z a b = some I) :
    I.Mem (∫ v in (a : ℝ) / 2 ^ G..(b.stop : ℝ) / 2 ^ G, integrand q θ v) ∧
    IntervalIntegrable (integrand q θ) volume ((a : ℝ) / 2 ^ G) ((b.stop : ℝ) / 2 ^ G) := by
  obtain ⟨As, hs, h⟩ := Option.bind_eq_some_iff.mp h
  refine window_sound hθ hG hab (fun v hv => ?_) h
  let m := ((a : ℝ) / 2 ^ G + b.stop / 2 ^ G) / 2
  have hlr : (a : ℝ) / 2 ^ G ≤ (b.stop : ℝ) / 2 ^ G := div_le_div_of_nonneg_right (by exact_mod_cast hab.le) (by positivity)
  have hm : (grid G a b.stop).Mem m := mem_grid hG.le (by constructor <;> unfold m <;> linarith)
  have hm' : (mid G a b.stop).Mem m := ⟨(mid_div hG a b.stop).le, (mid_div hG a b.stop).ge⟩
  exact map_ok (g := fun g : Inner => g.mean θ v) (R := Holds (v - m)) hs
    (fun _ _ h => inner_sound hb hθ hZ hm hm' hv h)

lemma cells_sound (hb : Ranges q.box θ) (hθ : InBox (ratBox q.box) θ) (hG : G < P) (hZ : Z < P) :
    ∀ (ps : List Panel) (a : ℤ) {A C : Ival} {y : ℝ}, cells q G Z A a ps = some C → A.Mem y →
    C.Mem (y + ∫ v in (a : ℝ) / 2 ^ G..((ps.map Panel.stop).getLastD a : ℝ) / 2 ^ G, integrand q θ v) ∧
    IntervalIntegrable (integrand q θ) volume ((a : ℝ) / 2 ^ G) (((ps.map Panel.stop).getLastD a : ℝ) / 2 ^ G)
  | [], a, A, C, y, h, ha => by
    obtain rfl : A = C := by simpa [cells] using h
    simpa using ha
  | b :: ps, a, A, C, y, h, ha => by
    simp only [cells] at h
    have hab : a < b.stop := by
      by_contra hn
      simp [guard, hn] at h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨B, hB, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨hm, hi⟩ := cell_sound hb hθ hG hZ hab hB
    obtain ⟨hc, hj⟩ := cells_sound hb hθ hG hZ ps b.stop h (Ival.memAt_add ha hm)
    simp only [List.map_cons, List.getLastD_cons]
    rw [← intervalIntegral.integral_add_adjacent_intervals hi hj, ← add_assoc]
    exact ⟨hc, hi.trans hj⟩

lemma assemble (hθ : Ranges q.box θ) (hu : q.ins.all (fun g => (g.uniform q.box).isSome))
    {a b : ℤ} {L R C : Ival} (hL : tail q false ((a : ℚ) / 2 ^ G) = some L)
    (hR : tail q true ((b : ℚ) / 2 ^ G) = some R)
    (hc : C.Mem (∫ v in (a : ℝ) / 2 ^ G..(b : ℝ) / 2 ^ G, integrand q θ v))
    (hi : IntervalIntegrable (integrand q θ) volume ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G)) :
    (∀ g ∈ q.ins, ∀ v, Integrable (g.fn θ v) (gaussianReal 0 1)) ∧
    Integrable (integrand q θ) ∧ ((L.add C).add R).Mem (∫ v, integrand q θ v) := by
  have hl := tail_sound hθ hL
  have hr := tail_sound hθ hR
  simp only [side, Bool.false_eq_true, ite_false, ite_true, Rat.cast_div, Rat.cast_intCast,
    Rat.cast_pow, Rat.cast_ofNat] at hl hr
  have hj := (hi.1.union hr.1).mono_set Ioi_subset_Ioc_union_Ioi
  have hf := hl.1.union hj
  rw [Iic_union_Ioi, integrableOn_univ] at hf
  refine ⟨?_, hf, ?_⟩
  · intro g hg v
    obtain ⟨n, hn⟩ := Option.isSome_iff_exists.mp (List.all_eq_true.mp hu g hg)
    exact (integrable_const (Real.exp n)).mono' (measurable_denote _ _ _).aestronglyMeasurable
      (ae_of_all _ fun z => by simpa using uniform_bound hθ hn v z)
  · have hsum := Ival.memAt_add (Ival.memAt_add hl.2 hc) hr.2
    rw [← intervalIntegral.integral_Iic_sub_Iic hl.1 hf.integrableOn, add_sub_cancel,
      intervalIntegral.integral_Iic_add_Ioi hf.integrableOn hr.1] at hsum
    exact hsum

/-- Every Gaussian slot is integrable at every v. The outer integrand is integrable
    and its integral belongs to the answer for every parameter vector in the box. -/
theorem integrate_sound {a : ℤ} {ps : List Panel} {I : Ival} (h : integrate q G Z a ps = some I)
    (hθ : Ranges q.box θ) (h0 : ∀ i, q.box.length ≤ i → θ i = 0) :
    (∀ g ∈ q.ins, ∀ v, Integrable (g.fn θ v) (gaussianReal 0 1)) ∧
    Integrable (integrand q θ) ∧ I.Mem (∫ v, integrand q θ v) := by
  unfold integrate at h
  split at h
  · rename_i hcond
    obtain ⟨hG, hZ, hu⟩ := hcond
    obtain ⟨L, hL, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨R, hR, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨C, hC, h⟩ := Option.bind_eq_some_iff.mp h
    obtain rfl := Option.some.inj h
    obtain ⟨hc, hi⟩ := cells_sound hθ (inBox_ratBox hθ h0) hG hZ ps a hC Ival.mem_zero
    rw [zero_add] at hc
    exact assemble hθ hu hL hR hc hi
  · contradiction

#print axioms TensorEngine.Core.Interval.Nest.integrate_sound

/-! ### Shared inner expansions by translating the standard Gaussian -/

open Series (Fits)

lemma point_mem (hG : G < P) (n : ℤ) : (grid G n n).Mem (point G n) :=
  mem_grid hG.le ⟨le_rfl, le_rfl⟩

lemma density_mem {Z : Series} {t z : ℝ} (ht : Series.unit.Mem t) (hz : Fits t Z z) :
    Fits t (Series.density Z) (φ z) := by
  have hc : pdfC.Mem (Real.sqrt (2 * Real.pi))⁻¹ := inBox_pdf 0
  have he : φ z = (Real.sqrt (2 * Real.pi))⁻¹ * Real.exp (-(1 / 2) * (z * z)) := by
    simp only [gaussianPDFReal, NNReal.coe_one, mul_one, sub_zero]
    ring_nf
  rw [he]
  exact (((hz.mul hz).scaled (Ival.memAt_neg IJ.mem_half)).exponential ht).scaled hc

lemma segment_sound {M : Ival} {a b : ℤ} {S : Series} {δ : ℝ}
    (hθ : InBox box θ) (hm : M.Mem m) (hG : G < P) (hab : a < b)
    (hr : ∀ z ∈ Icc (point G a) (point G b), |δ * z| ≤ 6)
    (h : segment g box M G a b = some S) :
    Fits δ S (∫ z in point G a..point G b, weighted (g.fn θ (m + δ)) δ z) := by
  obtain ⟨U, hU, h1⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨A, hA, h2⟩ := Option.bind_eq_some_iff.mp h1
  subst U
  obtain ⟨K, hK, h3⟩ := Option.bind_eq_some_iff.mp h2
  obtain rfl := Option.some.inj h3
  let w := point G (b - a)
  let z := fun t => point G a + w * t
  let f := g.fn θ (m + δ)
  let F := fun t => f (z t - δ) * φ (z t)
  let Z := [grid G a a, grid G (b - a) (b - a)]
  have hw : 0 ≤ w := sub_nonneg.mpr (point_mono hab.le) |>.trans_eq (point_sub G a b).symm
  have hz : Measurable z := by
    unfold z
    fun_prop
  have hf : Measurable f := measurable_denote _ _ _
  have hF : Measurable F := (hf.comp (hz.sub measurable_const)).mul ((measurable_gaussianPDFReal 0 1).comp hz)
  have hz' : ∀ t ∈ Icc (0 : ℝ) 1, Fits t Z (z t) :=
    fun t _ => ⟨_, _, point_mem hG a, Series.single (point_mem hG (b - a)), by
      unfold z w
      ring⟩
  have hr' : ∀ t ∈ Icc (0 : ℝ) 1, |δ * z t| ≤ 6 := by
    intro t ht
    apply hr
    refine ⟨le_add_of_nonneg_right (mul_nonneg hw ht.1), ?_⟩
    change point G a + w * t ≤ _
    have hw' : w = point G b - point G a := point_sub G a b
    linarith [mul_le_of_le_one_right hw ht.2]
  have hK' : ∀ t ∈ Icc (0 : ℝ) 1,
      Fits t (Series.cut Series.degree (Series.mul K (Series.density Z))) (F t) := by
    intro t ht
    have hu := Series.mem_unit ht
    exact ((moving_mem (g := g) hu hθ hm (hz' t ht) hU hK δ).mul
      (density_mem hu (hz' t ht))).trim hu _
  have H := (Series.moments_mem hF hz hK' hz' hr').scaled (point_mem hG (b - a))
  have eq := intervalIntegral.smul_integral_comp_add_mul (weighted f δ) (a := (0 : ℝ)) (b := 1) w (point G a)
  have e : point G a + w = point G b := by
    rw [show w = _ from point_sub G a b]
    ring
  simp only [smul_eq_mul, mul_zero, add_zero, mul_one, e] at eq
  rw [← eq]
  exact H

lemma cutoff_bound {f : ℝ → ℝ} {a b : ℝ} {c : ℚ} {l r : ℤ}
    (hi : Integrable fun z => f z * φ z) (hb : ∀ z, |f z| ≤ Real.exp c)
    (hl : 0 ≤ a ∧ Real.exp c * Real.exp (0 * a - a ^ 2 / 2) ≤ (l : ℝ) / 2 ^ P)
    (hr : 0 ≤ b ∧ Real.exp c * Real.exp (0 * b - b ^ 2 / 2) ≤ (r : ℝ) / 2 ^ P)
    {x y : ℝ} (hx : x ≤ -a) (hy : b ≤ y) :
    Ival.Mem ⟨-(l + r), l + r⟩ ((∫ z in Iic x, f z * φ z) + ∫ z in Ioi y, f z * φ z) := by
  have hf : ∀ z, |f z| ≤ Real.exp c * Real.exp (0*|z|) := fun z => by simpa using hb z
  have hmono (t u : ℝ) (ht : 0 ≤ t) (hu : t ≤ u) :
      Real.exp c * Real.exp (0 * u - u ^ 2 / 2) ≤ Real.exp c * Real.exp (0 * t - t ^ 2 / 2) :=
    mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (by nlinarith)) (Real.exp_pos _).le
  have hL := (tail_left hi le_rfl (a := x) (by linarith [hl.1]) hf).trans
    ((hmono _ _ hl.1 (by linarith)).trans hl.2)
  have hR := (tail_right hi le_rfl (hr.1.trans hy) hf).trans ((hmono _ _ hr.1 hy).trans hr.2)
  simpa only [Ival.Mem, Ival.MemAt, Int.cast_add, Int.cast_neg, neg_div, add_div] using
    abs_le.mp ((abs_add_le _ _).trans (add_le_add hL hR))

lemma expansion_sound {bs : List (ℚ × ℚ)} (hb : Ranges bs θ) (hθ : InBox (ratBox bs) θ)
    (hG : G < P) {start width : ℤ} {ps : List ℤ} {S : Series}
    (h : expansion g bs G start width ps = some S)
    {δ : ℝ} (hd : δ ∈ Icc 0 (point G width)) :
    Fits δ S (g.mean θ (point G start + δ)) := by
  obtain ⟨c, hc, h1⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨q, hq, h2⟩ := Option.bind_eq_some_iff.mp h1
  obtain rfl := Option.some.inj hq
  cases ps with
  | nil => contradiction
  | cons a ps =>
    let b := ps.getLastD a
    obtain ⟨_, hw, h3⟩ := Option.bind_eq_some_iff.mp h2
    have hcnd : 0 ≤ width ∧ width ≤ Ival.pow2 G ∧ max (-a) b * width ≤ 6 * Ival.pow2 (G + G) := by
      unfold b
      by_contra hn
      simp only [guard, hn, ite_false] at hw
      contradiction
    obtain ⟨l, hl, h4⟩ := Option.bind_eq_some_iff.mp h3
    obtain ⟨r, hr, h5⟩ := Option.bind_eq_some_iff.mp h4
    obtain ⟨s, hs, h6⟩ := Option.bind_eq_some_iff.mp h5
    obtain rfl := Option.some.inj h6
    let m := point G start
    let f := g.fn θ (m + δ)
    have hbound : ∀ z, |f z| ≤ Real.exp c := uniform_bound hb hc _
    have hi : Integrable f (gaussianReal 0 1) :=
      (integrable_const (Real.exp c)).mono' (measurable_denote _ _ _).aestronglyMeasurable
        (ae_of_all _ fun z => by simpa [f, Inner.fn] using hbound z)
    have hF := integrable_mul_pdf hi
    have hw1 : point G width ≤ 1 := by
      rw [point, div_le_one (by positivity)]
      have h := hcnd.2.1
      rw [Ival.pow2_eq] at h
      exact_mod_cast h
    have hrange : ∀ z ∈ Icc (point G a) (point G b), |δ * z| ≤ 6 := by
      intro z hz
      have hmag : |z| ≤ point G (max (-a) b) := by
        rw [abs_le]
        have e : point G (-a) = -point G a := by simp [point, neg_div]
        exact ⟨by linarith [point_mono (G := G) (le_max_left (-a) b), hz.1],
          hz.2.trans (point_mono (le_max_right _ _))⟩
      rw [abs_mul, abs_of_nonneg hd.1]
      refine (mul_le_mul hd.2 hmag (abs_nonneg _) (hd.1.trans hd.2)).trans ?_
      rw [mul_comm, point, point, div_mul_div_comm, ← pow_add, div_le_iff₀ (by positivity)]
      have he := hcnd.2.2
      rw [Ival.pow2_eq] at he
      exact_mod_cast he
    have hs' := (walk_sound (R := fun A y => Fits δ A y) (f := weighted f δ) (G := G)
      hs (y := 0) rfl (fun h₁ h₂ => h₁.add h₂)
      (fun hl hab hu h => ⟨segment_sound hθ (point_mem hG start) hG hab
        (fun z hz => hrange z ⟨(point_mono hl).trans hz.1, hz.2.trans (point_mono hu)⟩) h,
        weighted_int hF δ _ _⟩)).1
    rw [zero_add] at hs'
    obtain ⟨hl1, hl2⟩ := gaussianTail_sound hl
    obtain ⟨hr1, hr2⟩ := gaussianTail_sound hr
    let x := point G a - δ
    let y := point G b - δ
    have ht := cutoff_bound (x := x) (y := y) hF hbound (l := l) (r := r)
      (a := point G (-a)) (b := point G (b - width)) ⟨hl1, hl2⟩ ⟨hr1, hr2⟩ (by
        have he : point G (-a) = -point G a := by simp [point, neg_div]
        unfold x
        linarith [hd.1]) (by
        rw [point_sub]
        exact sub_le_sub_left hd.2 _)
    have hmul := (tilt_mem ⟨hd.1, hd.2.trans hw1⟩).mul hs'
    have hres := (Series.single ht).add hmul
    rw [← intervalIntegral.integral_const_mul] at hres
    simp_rw [← shift_eq] at hres
    rw [intervalIntegral.integral_comp_sub_right (fun z => f z * φ z)] at hres
    change Fits δ _ (∫ z, f z ∂(gaussianReal 0 1))
    rw [integral_eq_mul_pdf, ← intervalIntegral.integral_Iic_add_Ioi (b := y) hF.integrableOn hF.integrableOn]
    rw [← intervalIntegral.integral_Iic_sub_Iic (a := x) (b := y) hF.integrableOn hF.integrableOn] at hres
    convert hres using 1
    ring

lemma shiftCell_sound (hb : Ranges q.box θ) (hθ : InBox (ratBox q.box) θ)
    (hG : G < P) {start stop a b : ℤ} {Z : List ℤ} {Ps : List Series}
    (hp : q.ins.mapM (fun g => expansion g q.box G start (stop - start) Z) = some Ps)
    (hl : start ≤ a) (hab : a < b) (hu : b ≤ stop) {C : Ival}
    (h : shiftCell q G start Ps a b = some C) :
    C.Mem (∫ z in point G a..point G b, integrand q θ z) ∧
    IntervalIntegrable (integrand q θ) volume (point G a) (point G b) := by
  refine window_sound hθ hG hab ?_ h
  intro v hv
  let m := (point G a + point G b) / 2
  let δ := v - point G start
  let d := m - point G start
  have hd : δ ∈ Icc 0 (point G (stop - start)) := by
    have hv' : v ∈ Icc (point G a) (point G b) := by
      simpa only [grid, Ival.Mem, Ival.MemAt, grid_div hG.le, point, mem_Icc] using hv
    rw [point_sub]
    exact ⟨sub_nonneg.mpr ((point_mono hl).trans hv'.1),
      sub_le_sub_right (hv'.2.trans (point_mono hu)) _⟩
  have hm : (mid G a b).Mem m := ⟨(mid_div hG a b).le, (mid_div hG a b).ge⟩
  have he := map_ok (g := fun g : Inner => g.mean θ v)
    (R := fun y S => Fits δ S y) hp (fun g _ h => by
      have hh := expansion_sound hb hθ hG h hd
      rwa [show point G start + δ = v by simp [δ]] at hh)
  have heq : v - m = δ - d := by
    unfold δ d
    ring
  change List.Forall₂ (Holds (v - m)) _ _
  rw [heq]
  apply List.forall₂_map_right_iff.mpr
  exact he.imp (fun _ _ h => line_mem (Ival.memAt_sub hm (point_mem hG start))
    (Ival.memAt_sub hv (point_mem hG start)) h)

lemma polynomial_sound (hb : Ranges q.box θ) (hθ : InBox (ratBox q.box) θ)
    (hG : G < P) {a b : ℤ} {Z : List ℤ} {Ps : List Series}
    (hp : q.ins.mapM (fun g => expansion g q.box G a (b - a) Z) = some Ps)
    (hab : a < b) {C : Ival} (h : polynomial q G a b Ps = some C) :
    C.Mem (∫ v in point G a..point G b, integrand q θ v) ∧
    IntervalIntegrable (integrand q θ) volume (point G a) (point G b) := by
  obtain ⟨U, hU, h1⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨A, hA, h2⟩ := Option.bind_eq_some_iff.mp h1
  subst U
  obtain ⟨K, hK, h3⟩ := Option.bind_eq_some_iff.mp h2
  obtain rfl := Option.some.inj h3
  obtain ⟨St, hSt, hslot⟩ := Option.map_eq_some_iff.mp hU
  let w := point G (b - a)
  let W := grid G (b - a) (b - a)
  let z := fun t => point G a + w * t
  let X := [grid G a a, W]
  let box := ratBox q.box
  let B := Ps.map (Series.horner [W]) ++ box.map (fun x => [x])
  have hw : w = point G b - point G a := point_sub G a b
  have hw0 : 0 < w := by
    unfold w point
    have := sub_pos.mpr hab
    positivity
  have hf : ∀ t ∈ Icc (0 : ℝ) 1, Fits t K (integrand q θ (z t)) := by
    intro t ht
    have hu := Series.mem_unit ht
    have hx : Fits t X (z t) :=
      ⟨_, _, point_mem hG a, Series.single (point_mem hG (b - a)), by unfold z w; ring⟩
    have hd : t * w ∈ Icc 0 (point G (b - a)) :=
      ⟨mul_nonneg ht.1 hw0.le, mul_le_of_le_one_left hw0.le ht.2⟩
    have he := map_ok (g := fun g : Inner => g.mean θ (z t))
      (R := fun y S => Fits (t * w) S y) hp (fun g _ h => by
        simpa only [z, mul_comm t w] using expansion_sound hb hθ hG h hd)
    have hps : List.Forall₂ (fun y S => Fits t S y) (q.ins.map (·.mean θ (z t)))
        (Ps.map (Series.horner [W])) := by
      apply List.forall₂_map_right_iff.mpr
      exact he.imp fun _ _ h => (Series.single (point_mem hG (b - a))).compose h hu
    have hbox (i : ℕ) : Fits t (nth [Ival.zero] (box.map (fun x => [x])) i) (θ i) := by
      have e : nth [Ival.zero] (box.map (fun x => [x])) i = [nth Ival.zero box i] := by
        generalize box = xs
        induction xs generalizing i <;> cases i <;> simp [nth, *]
      rw [e]
      exact Series.single (hθ i)
    have hs := moving_slots (X := X) (M := .zero) (box := box)
      (B := fun i => Moving.fixed (nth [.zero] B i))
      (ρ := push (q.ins.map (·.mean θ (z t))) θ) hu (fixed_tracked hx)
      (fun i => fixed_tracked (push_rel hps hbox i))
    obtain ⟨st, hr, hrel⟩ := Ops.slot_rel hs hSt
    simpa only [integrand, denote, hr, Option.elim_some] using stationary (hrel q.k) hslot hK
  have hm := measurable_integrand q θ
  constructor
  · have H := Ival.mem_mul (point_mem hG (b - a))
      (Series.integral_mem (hm.comp (show Measurable z by unfold z; fun_prop)) hf)
    have eq := intervalIntegral.smul_integral_comp_add_mul (integrand q θ) (a := (0 : ℝ)) (b := 1) w (point G a)
    simp only [smul_eq_mul, mul_zero, add_zero, mul_one, show point G a + w = point G b by linarith] at eq
    rw [← eq]
    exact H
  · apply intervalIntegrable_of_mem hm (point_mono hab.le) (J := Series.eval Series.unit K)
    intro v hv
    let t := (v - point G a) / w
    have ht : t ∈ Icc (0 : ℝ) 1 :=
      ⟨div_nonneg (sub_nonneg.mpr hv.1) hw0.le, (div_le_one hw0).mpr (by linarith [hv.2])⟩
    have hh := (hf t ht).eval_mem (Series.mem_unit ht)
    rwa [show z t = v by unfold z t; rw [mul_div_cancel₀ _ hw0.ne']; ring] at hh

lemma blocks_sound (hb : Ranges q.box θ) (hθ : InBox (ratBox q.box) θ) (hG : G < P)
    {ps : List Block} {a b : ℤ} {A C : Ival} {y : ℝ}
    (h : blocks expansion q G A a ps = some (C, b)) (ha : A.Mem y) :
    C.Mem (y + ∫ v in point G a..point G b, integrand q θ v) ∧
    IntervalIntegrable (integrand q θ) volume (point G a) (point G b) := by
  induction ps generalizing a A y with
  | nil =>
    obtain ⟨rfl, rfl⟩ : A = C ∧ a = b := by simpa [blocks] using h
    simpa using ha
  | cons p ps ih =>
    simp only [blocks] at h
    obtain ⟨Ps, hp, h1⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨D, hD, h2⟩ := Option.bind_eq_some_iff.mp h1
    have aux : D.Mem (y + ∫ v in point G a..point G (p.stops.getLastD a), integrand q θ v) ∧
        IntervalIntegrable (integrand q θ) volume (point G a) (point G (p.stops.getLastD a)) := by
      unfold panel at hD
      split at hD
      · rename_i z hz
        rw [hz] at hp ⊢
        obtain ⟨_, hg, hD⟩ := Option.bind_eq_some_iff.mp hD
        obtain ⟨E, hE, hD⟩ := Option.bind_eq_some_iff.mp hD
        obtain rfl := Option.some.inj hD
        have hlt : a < z := by
          by_contra hn
          simp [guard, hn] at hg
        obtain ⟨hc, hi⟩ := polynomial_sound hb hθ hG hp hlt hE
        exact ⟨Ival.memAt_add ha hc, hi⟩
      · exact walk_sound (R := Ival.Mem) (f := integrand q θ) hD ha
          (fun hu hv => Ival.memAt_add hu hv) (fun hl hab hu => shiftCell_sound hb hθ hG hp hl hab hu)
    obtain ⟨hm, hi⟩ := aux
    obtain ⟨hc, hj⟩ := ih h2 hm
    rw [← intervalIntegral.integral_add_adjacent_intervals hi hj, ← add_assoc]
    exact ⟨hc, hi.trans hj⟩

/-- The translated rule certifies the same nested integral, including both levels of integrability. -/
theorem translated_sound {a : ℤ} {ps : List Block} {I : Ival} (h : translated q G a ps = some I)
    (hθ : Ranges q.box θ) (h0 : ∀ i, q.box.length ≤ i → θ i = 0) :
    (∀ g ∈ q.ins, ∀ v, Integrable (g.fn θ v) (gaussianReal 0 1)) ∧
    Integrable (integrand q θ) ∧ I.Mem (∫ v, integrand q θ v) := by
  obtain ⟨_, hg, h1⟩ := Option.bind_eq_some_iff.mp h
  have hc : G < P ∧ q.ins.all (fun g => (g.uniform q.box).isSome) := by
    by_contra hn
    simp only [guard, hn, ite_false] at hg
    contradiction
  obtain ⟨⟨C, b⟩, hC, h2⟩ := Option.bind_eq_some_iff.mp h1
  obtain ⟨L, hL, h3⟩ := Option.bind_eq_some_iff.mp h2
  obtain ⟨R, hR, h4⟩ := Option.bind_eq_some_iff.mp h3
  obtain rfl := Option.some.inj h4
  obtain ⟨hI, hi⟩ := blocks_sound hθ (inBox_ratBox hθ h0) hc.1 hC Ival.mem_zero
  rw [zero_add] at hI
  exact assemble hθ hc.2 hL hR hI hi

#print axioms TensorEngine.Core.Interval.Nest.translated_sound

end Nest
end TensorEngine.Core.Interval
