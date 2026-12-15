/- The population kernels of a Borel test down the steps of a family of profiles, as a slot chain of the fit. -/
import TensorEngine.Proofs.DyckTracking.Good

open MeasureTheory Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K j m p : ℕ}
  {U : Usage C M 0} {N : ι → PosProfile C} {ρ : ι → ℝ}
  {a : C} {R : WithTop ℝ}

/-- The population kernel of a step is measurable in the mean and bounded by the controlled channel constants. -/
lemma Population.growth_Qn (H : Population U N ρ K) (hj : j < K) :
    ∃ (d : ℕ) (V S : ι → ℝ), Ctl ρ V ∧ Ctl ρ S ∧ ∀ i, Measurable (meanAt U (N i) j) ∧
      ∀ {A : ℝ} {q : ℕ} {f : Row (j+1) → ℝ}, 0 ≤ A → (∀ u, |f u| ≤ A * (1 + ‖u‖) ^ q) →
        ∀ u, |Qn U (N i) j f u| ≤ A * kernelCost (V i) (S i) q * (1 + ‖u‖) ^ (d * q) := by
  obtain ⟨d, V, l, S, hV, hS, -, -, PT⟩ := H.steps j hj
  refine ⟨d, V, S, hV, hS, fun i => ?_⟩
  have hx := inside_zero (p := 0)
  exact ⟨(PT.osc_at hx i).meas, fun hA hf u => (PT.osc_at hx i).growth_kernel PT.degree
    (PT.scale_bounds hx i).1 (PT.scale_bounds hx i).2 hA hf u⟩

/-- A test of the prefix `m` extended below `m` by a chain of levels and equal to it at `m`. -/
def lift (m : ℕ) (f : Row m → ℝ) (g : ∀ j, Row j → ℝ) : ∀ j, Row j → ℝ :=
  fun j => if h : j = m then fun u => f (h ▸ u) else g j

lemma lift_self (f : Row m → ℝ) (g : ∀ j, Row j → ℝ) : lift m f g m = f := by
  simp [lift]

lemma lift_ne {f : Row m → ℝ} (g : ∀ j, Row j → ℝ) (h : j ≠ m) : lift m f g j = g j := by
  simp [lift, h]

/-- The population kernels of a Borel test of the prefix `m`, down every prefix: measurable, reading the class of the
test, and polynomially bounded with constants controlled by the size and independent of the test. -/
theorem exists_ladder {tt : ℕ → ℕ} (h : Admissible U K) (htt : ∀ j < K, Link U j (tt j)) (h1 : ∀ i, 1 ≤ ρ i)
    (H : Population U N ρ K) :
    ∀ m ≤ K, ∀ (B0 : ℝ) (c0 q : ℕ), 0 ≤ B0 →
      ∃ (Bg : ℝ) (cg : ℕ) (r : ℕ → ℕ), 0 ≤ Bg ∧ ∀ (f : ι → Row m → ℝ), (∀ i, Measurable (f i)) →
      (∀ i, Reads U a (f i)) → (∀ i u, |f i u| ≤ B0 * ρ i ^ c0 * (1 + ‖u‖) ^ q) →
      ∃ g : ι → ∀ j, Row j → ℝ, (∀ i, g i m = f i) ∧
        (∀ i, ∀ j < m, g i j = Qn U (N i) j (g i (j+1))) ∧
        ∀ i, ∀ j ≤ m, Measurable (g i j) ∧ Reads U a (g i j) ∧
          ∀ u, |g i j u| ≤ Bg * ρ i ^ cg * (1 + ‖u‖) ^ (r j) := by
  intro m
  induction m with
  | zero =>
    intro _ B0 c0 q hB0
    refine ⟨B0, c0, fun _ => q, hB0, fun f hm hr hg => ⟨fun i => lift 0 (f i) fun _ _ => 0, fun i => lift_self _ _,
      fun i j hj => absurd hj (Nat.not_lt_zero _), fun i j hj => ?_⟩⟩
    obtain rfl : j = 0 := Nat.le_zero.mp hj
    beta_reduce
    rw [lift_self]
    exact ⟨hm i, hr i, hg i⟩
  | succ m ih =>
    intro hm1 B0 c0 q hB0
    have hmK : m < K := hm1
    obtain ⟨d, V, S, hV, hS, hQ⟩ := H.growth_Qn hmK
    obtain ⟨Bk, ck, hBk, hk⟩ := ctl_kernelCost h1 hV hS q
    have hρ0 (i) : 0 ≤ ρ i := zero_le_one.trans (h1 i)
    obtain ⟨Bg', cg', r', hBg', hf'⟩ := ih (Nat.le_of_succ_le hm1) (B0 * Bk) (c0 + ck) (d * q) (mul_nonneg hB0 hBk)
    have hne (j) (hj : j ≤ m) : j ≠ m + 1 := by omega
    refine ⟨Bg' + B0, cg' + c0, fun j => if j = m + 1 then q else r' j, by positivity, fun f hmeas hreads hg => ?_⟩
    obtain ⟨g', htop, hdown, hprops⟩ := hf' (fun i => Qn U (N i) m (f i)) (fun i => kernel_meas (hQ i).1 _ (hmeas i))
      (fun i => (htt m hmK).Qn_reads h hmK (N i) (hreads i)) fun i u => by
        have hA : 0 ≤ B0 * ρ i ^ c0 := mul_nonneg hB0 (pow_nonneg (hρ0 i) _)
        refine ((hQ i).2 hA (hg i) u).trans ?_
        have hkc : kernelCost (V i) (S i) q ≤ Bk * ρ i ^ ck := (le_abs_self _).trans (hk i)
        calc _ ≤ B0 * ρ i ^ c0 * (Bk * ρ i ^ ck) * (1 + ‖u‖) ^ (d * q) :=
              mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hkc hA) (by positivity)
          _ = _ := by ring
    refine ⟨fun i => lift (m + 1) (f i) (g' i), fun i => lift_self _ _, fun i j hj => ?_, fun i j hj => ?_⟩
    · beta_reduce
      rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
      · rw [lift_ne _ (hne j hj.le), lift_ne _ (hne (j + 1) hj), hdown i j hj]
      · rw [lift_ne _ (hne j le_rfl), lift_self, htop]
    · beta_reduce
      by_cases hj' : j = m + 1
      · subst hj'
        rw [lift_self, if_pos rfl]
        refine ⟨hmeas i, hreads i, fun u => (hg i u).trans (mul_le_mul_of_nonneg_right ?_ (by positivity))⟩
        exact mono_pow (h1 i) hB0 (by linarith) (by omega)
      · obtain ⟨h1', h2', h3'⟩ := hprops i j (by omega)
        rw [lift_ne _ hj', if_neg hj']
        refine ⟨h1', h2', fun u => (h3' u).trans (mul_le_mul_of_nonneg_right ?_ (by positivity))⟩
        exact mono_pow (h1 i) hBg' (by linarith) (by omega)

/-- The population kernels of Borel tests of the prefix `m`, one per profile with a common growth bound, are the
levels of a slot chain of the step `m`, parameter free, whose top level is the test; its constants depend on the
bound alone. -/
theorem exists_slot {tt : ℕ → ℕ} (h : Admissible U K) (htt : ∀ j < K, Link U j (tt j)) (h1 : ∀ i, 1 ≤ ρ i)
    (H : Population U N ρ K) (hm : m ≤ K) {A : ℝ} (q : ℕ) (hA : 0 ≤ A) :
    ∃ b : FitData.SlotBounds, ∀ {f : ι → Row m → ℝ}, (∀ i, Measurable (f i)) → (∀ i, Reads U a (f i)) →
      (∀ i u, |f i u| ≤ A * (1 + ‖u‖) ^ q) →
      ∃ (S : FitData.Slot U p ρ a m) (g : ι → ∀ j, Row j → ℝ), S.toSlotBounds = b ∧ (∀ i, g i m = f i) ∧
        (∀ i, ∀ j < m, g i j = Qn U (N i) j (g i (j+1))) ∧ ∀ i j u, S.G i j u = constJ (g i j u) := by
  obtain ⟨Bg, cg, r, hBg, hf⟩ := exists_ladder (a := a) h htt h1 H m hm A 0 q hA
  have hρ0 (i) : 0 ≤ ρ i := zero_le_one.trans (h1 i)
  refine ⟨⟨Bg, cg, r, hBg⟩, fun {f} hf0 hr hg => ?_⟩
  obtain ⟨g, htop, hdown, hprops⟩ := hf f hf0 hr fun i u => by simpa using hg i u
  refine ⟨⟨⟨Bg, cg, r, hBg⟩, fun i j u => constJ (g i j u), fun i j hj => ?_, fun i j hj a' y _ => ?_⟩, g, rfl,
    htop, hdown,
    fun _ _ _ => rfl⟩
  · obtain ⟨hmeas, -, hb⟩ := hprops i j hj
    refine ⟨mul_nonneg hBg (pow_nonneg (hρ0 i) _), fun a => ?_, fun u => JReg.constJ _, fun u a x _ => ?_⟩
    · by_cases ha : a = base p
      · simp only [constJ, ha, if_true]
        exact hmeas.comp measurable_fst
      · simp only [constJ, ha, if_false]
        exact measurable_const
    · by_cases ha : a = base p
      · simpa [constJ, ha] using hb u
      · simp only [constJ, ha, ite_false, abs_zero]
        have := hρ0 i
        positivity
  · obtain ⟨-, hrd, -⟩ := hprops i j hj
    intro u v huv
    simp only [constJ, hrd u v huv]

/-- The slots of every step: the population ladder of the test at the end `K`, zero elsewhere. -/
def slotFamily (K : ℕ) (S : FitData.Slot U p ρ a K) (k : ℕ) : FitData.Slots U p ρ a k := fun x =>
  (if h : k = K then h ▸ S else FitData.Slot.zero U p ρ a k).cast
    (by rw [show x = Fin.last 0 from Fin.ext (by omega), slotClass_last])

lemma slotFamily_G (S : FitData.Slot U p ρ a K) (x) : (slotFamily K S K x).G = S.G := by
  simp [slotFamily, FitData.Slot.cast_G]

lemma slotFamily_bounds (S : FitData.Slot U p ρ a K) (k : ℕ) (x) :
    (slotFamily K S k x).toSlotBounds =
      if k = K then S.toSlotBounds else (FitData.Slot.zero U p ρ a k).toSlotBounds := by
  by_cases h : k = K
  · subst h
    simp [slotFamily, FitData.Slot.cast_bounds]
  · simp [slotFamily, h, FitData.Slot.cast_bounds]

/-- At no scalars, chains of every step whose last chain at the end is the population ladder of any Borel tests of the
prefix `K` under the polynomial envelope: the constants of the chains do not depend on the tests. -/
theorem exists_chains_test (D : FitData U N p) (hJ : D.Jets K) (h : Admissible U K) (htt : ∀ j < K, Link U j (D.tt j))
    (h1 : ∀ i, 1 ≤ D.ρ i) (hρ : ∀ i, size U K (N i) ≤ D.ρ i) (H : Population U N D.ρ K)
    (hκ : ∀ j < K, ∀ j' < K, D.κ j = D.κ j' → j = j') (hκ' : ∀ j < K, ∀ j' < K, D.κ' j = D.κ' j' → j = j')
    (hκκ' : ∀ j < K, ∀ j' < K, D.κ j ≠ D.κ' j') {A : ℝ} (q : ℕ) (hA : 0 ≤ A) :
    ∃ (B : ℕ → ℝ) (c : ℕ → ℕ) (σ : Fin (K + 1) → FitData.PkgBounds 0), (∀ j, 0 < B j) ∧
      ∀ {f : ι → Row K → ℝ}, (∀ i, Measurable (f i)) → (∀ i, Reads U D.cls (f i)) →
      (∀ i u, |f i u| ≤ A * (1 + ‖u‖) ^ q) →
      ∃ (ch : Chains (D.withB B c) K R) (g : ι → ∀ j, Row j → ℝ), ch.bounds = σ ∧
        (∀ i, g i K = f i) ∧ (∀ i, ∀ j < K, g i j = Qn U (N i) j (g i (j + 1))) ∧
        ∀ i, ∀ j ≤ K, (ch.pkg K (Nat.lt_succ_self K)).G (Fin.last 4) i j = fun u => constJ (g i j u) := by
  obtain ⟨b, hb⟩ := exists_slot (p := p) (a := D.cls) h htt h1 H (le_refl K) q hA
  obtain ⟨B, c, hB, σ, hch⟩ := exists_chains D (R := R) hJ h htt h1 hρ H (fun _ hj => branched_of_subsingleton h hj)
      hκ hκ' hκκ'
    (fun _ _ k _ => if k = K then b else (FitData.Slot.zero U p D.ρ D.cls k).toSlotBounds) fun _ _ _ _ _ _ => rfl
  refine ⟨B, c, σ, hB, fun {f} hf hr hg => ?_⟩
  obtain ⟨S, g, hSb, htop, hdown, hG⟩ := hb hf hr hg
  obtain ⟨ch, hσ, hchG⟩ := hch (slotFamily K S) fun k x => by
    rw [slotFamily_bounds]
    split_ifs with hk
    · exact hSb
    · rfl
  refine ⟨ch, g, hσ, htop, hdown, fun i j _ => ?_⟩
  rw [show Fin.last 4 = Fin.natAdd 4 (0 : Fin (0 + 1)) from rfl, hchG K (Nat.lt_succ_self K), slotFamily_G]
  funext u
  exact hG i j u

end TensorEngine.DyckTracking
