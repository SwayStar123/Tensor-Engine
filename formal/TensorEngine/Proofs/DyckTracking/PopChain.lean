/- The population kernels of a Borel test down the steps of a profile, as the chain of the extra test of the fit. -/
import TensorEngine.Proofs.DyckTracking.Good

open MeasureTheory Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K j m p : ℕ} {U : Usage C M} {ρ : PosProfile C → ℝ}
  {a : C} {R : WithTop ℝ}

/-- The population kernel of a step is measurable in the mean and bounded by the controlled channel constants. -/
lemma Population.growth_Qn (H : Population U id ρ K) (hj : j < K) :
    ∃ (d : ℕ) (V S : PosProfile C → ℝ), Ctl ρ V ∧ Ctl ρ S ∧ ∀ n, Measurable (meanAt U n j) ∧
      ∀ {A : ℝ} {q : ℕ} {f : Row (j+1) → ℝ}, 0 ≤ A → (∀ u, |f u| ≤ A * (1 + ‖u‖) ^ q) →
        ∀ u, |Qn U n j f u| ≤ A * kernelCost (V n) (S n) q * (1 + ‖u‖) ^ (d * q) := by
  obtain ⟨d, V, l, S, hV, hS, -, -, PT⟩ := H.steps j hj
  refine ⟨d, V, S, hV, hS, fun n => ?_⟩
  have hc := (PT.at (inside_zero (p := 0))).channel n
  exact ⟨hc.meas, fun hA hf u => hc.growth_kernel hA hf u⟩

/-- A test of the prefix `m` extended below `m` by a chain of levels and equal to it at `m`. -/
def lift (m : ℕ) (f : Row m → ℝ) (g : ∀ j, Row j → ℝ) : ∀ j, Row j → ℝ :=
  fun j => if h : j = m then fun u => f (h ▸ u) else g j

lemma lift_self (f : Row m → ℝ) (g : ∀ j, Row j → ℝ) : lift m f g m = f := by
  simp [lift]

lemma lift_ne {f : Row m → ℝ} (g : ∀ j, Row j → ℝ) (h : j ≠ m) : lift m f g j = g j := by
  simp [lift, h]

/-- The population kernels of a Borel test of the prefix `m`, down every prefix: measurable, reading the class of the
test, and polynomially bounded with constants controlled by the size. -/
theorem exists_ladder {tt : ℕ → ℕ} (h : Admissible U K) (htt : ∀ j < K, Link U j (tt j)) (h1 : ∀ n, 1 ≤ ρ n)
    (H : Population U id ρ K) :
    ∀ m ≤ K, ∀ (f : PosProfile C → Row m → ℝ) (B0 : ℝ) (c0 q : ℕ), 0 ≤ B0 → (∀ n, Measurable (f n)) →
      (∀ n, Reads U a (f n)) → (∀ n u, |f n u| ≤ B0 * ρ n ^ c0 * (1 + ‖u‖) ^ q) →
      ∃ (g : PosProfile C → ∀ j, Row j → ℝ) (Bg : ℝ) (cg : ℕ) (r : ℕ → ℕ), 0 ≤ Bg ∧ (∀ n, g n m = f n) ∧
        (∀ n, ∀ j < m, g n j = Qn U n j (g n (j+1))) ∧
        ∀ n, ∀ j ≤ m, Measurable (g n j) ∧ Reads U a (g n j) ∧
          ∀ u, |g n j u| ≤ Bg * ρ n ^ cg * (1 + ‖u‖) ^ (r j) := by
  intro m
  induction m with
  | zero =>
    intro _ f B0 c0 q hB0 hm hr hg
    refine ⟨fun n => lift 0 (f n) fun _ _ => 0, B0, c0, fun _ => q, hB0, fun n => lift_self _ _,
      fun n j hj => absurd hj (Nat.not_lt_zero _), fun n j hj => ?_⟩
    obtain rfl : j = 0 := Nat.le_zero.mp hj
    beta_reduce
    rw [lift_self]
    exact ⟨hm n, hr n, hg n⟩
  | succ m ih =>
    intro hm1 f B0 c0 q hB0 hmeas hreads hg
    have hmK : m < K := hm1
    obtain ⟨d, V, S, hV, hS, hQ⟩ := H.growth_Qn hmK
    obtain ⟨Bk, ck, hBk, hk⟩ := ctl_kernelCost h1 hV hS q
    have hρ0 (n) : 0 ≤ ρ n := zero_le_one.trans (h1 n)
    obtain ⟨g', Bg', cg', r', hBg', htop, hdown, hprops⟩ := ih (Nat.le_of_succ_le hm1) (fun n => Qn U n m (f n))
      (B0 * Bk) (c0 + ck) (d * q) (mul_nonneg hB0 hBk) (fun n => kernel_meas (hQ n).1 _ (hmeas n))
      (fun n => (htt m hmK).Qn_reads h hmK n (hreads n)) fun n u => by
        have hA : 0 ≤ B0 * ρ n ^ c0 := mul_nonneg hB0 (pow_nonneg (hρ0 n) _)
        refine ((hQ n).2 hA (hg n) u).trans ?_
        have hkc : kernelCost (V n) (S n) q ≤ Bk * ρ n ^ ck := (le_abs_self _).trans (hk n)
        calc _ ≤ B0 * ρ n ^ c0 * (Bk * ρ n ^ ck) * (1 + ‖u‖) ^ (d * q) :=
              mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hkc hA) (by positivity)
          _ = _ := by ring
    have hne (j) (hj : j ≤ m) : j ≠ m + 1 := by omega
    refine ⟨fun n => lift (m + 1) (f n) (g' n), Bg' + B0, cg' + c0, fun j => if j = m + 1 then q else r' j,
      by positivity, fun n => lift_self _ _, fun n j hj => ?_, fun n j hj => ?_⟩
    · beta_reduce
      rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
      · rw [lift_ne _ (hne j hj.le), lift_ne _ (hne (j + 1) hj), hdown n j hj]
      · rw [lift_ne _ (hne j le_rfl), lift_self, htop]
    · beta_reduce
      by_cases hj' : j = m + 1
      · subst hj'
        rw [lift_self, if_pos rfl]
        refine ⟨hmeas n, hreads n, fun u => (hg n u).trans (mul_le_mul_of_nonneg_right ?_ (by positivity))⟩
        exact mono_pow (h1 n) hB0 (by linarith) (by omega)
      · obtain ⟨h1', h2', h3'⟩ := hprops n j (by omega)
        rw [lift_ne _ hj', if_neg hj']
        refine ⟨h1', h2', fun u => (h3' u).trans (mul_le_mul_of_nonneg_right ?_ (by positivity))⟩
        exact mono_pow (h1 n) hBg' (by linarith) (by omega)

/-- The population kernels of Borel tests of the prefix `m`, one per profile with a common growth bound, are the levels
of a fifth chain of the step `m`, parameter free, whose top level is the test. -/
theorem exists_slot {tt : ℕ → ℕ} (h : Admissible U K) (htt : ∀ j < K, Link U j (tt j)) (h1 : ∀ n, 1 ≤ ρ n)
    (H : Population U id ρ K) (hm : m ≤ K) {f : PosProfile C → Row m → ℝ} (hf : ∀ n, Measurable (f n))
    (hr : ∀ n, Reads U a (f n)) {A : ℝ} {q : ℕ} (hA : 0 ≤ A) (hg : ∀ n u, |f n u| ≤ A * (1 + ‖u‖) ^ q) :
    ∃ (S : FitData.Slot U p ρ a m) (g : PosProfile C → ∀ j, Row j → ℝ), (∀ n, g n m = f n) ∧
      (∀ n, ∀ j < m, g n j = Qn U n j (g n (j+1))) ∧ ∀ n j u, S.G n j u = constJ (g n j u) := by
  obtain ⟨g, Bg, cg, r, hBg, htop, hdown, hprops⟩ := exists_ladder h htt h1 H m hm f A 0 q hA hf hr fun n u => by simpa using hg n u
  have hρ0 (n) : 0 ≤ ρ n := zero_le_one.trans (h1 n)
  refine ⟨⟨Bg, cg, r, fun n j u => constJ (g n j u), hBg, fun n j hj => ?_, fun n j hj a' y _ => ?_⟩, g, htop, hdown,
    fun _ _ _ => rfl⟩
  · obtain ⟨hmeas, -, hb⟩ := hprops n j hj
    refine ⟨mul_nonneg hBg (pow_nonneg (hρ0 n) _), fun a => ?_, fun u => JReg.constJ _, fun u a x _ => ?_⟩
    · by_cases ha : a = base p
      · simp only [constJ, ha, if_true]
        exact hmeas.comp measurable_fst
      · simp only [constJ, ha, if_false]
        exact measurable_const
    · by_cases ha : a = base p
      · simpa [constJ, ha] using hb u
      · simp only [constJ, ha, ite_false, abs_zero]
        have := hρ0 n
        positivity
  · obtain ⟨-, hrd, -⟩ := hprops n j hj
    intro u v huv
    simp only [constJ, hrd u v huv]

/-- The slots of every step: the population ladder of the test at the end `K`, zero elsewhere. -/
def slotFamily (K : ℕ) (S : FitData.Slot U p ρ a K) (k : ℕ) : FitData.Slot U p ρ a k :=
  if h : k = K then h ▸ S else FitData.Slot.zero U p ρ a k

lemma slotFamily_G (S : FitData.Slot U p ρ a K) : (slotFamily K S K).G = S.G := by
  simp [slotFamily]

/-- Chains of every step whose last chain at the end is the population ladder of the Borel tests of the prefix `K`. -/
theorem exists_chains_test (D : FitData U p) (h : Admissible U K) (htt : ∀ j < K, Link U j (D.tt j))
    (h1 : ∀ n, 1 ≤ D.ρ n) (hρ : ∀ n, size U K n ≤ D.ρ n) (H : Population U id D.ρ K)
    (hκ : ∀ j < K, ∀ j' < K, D.κ j = D.κ j' → j = j') (hκ' : ∀ j < K, ∀ j' < K, D.κ' j = D.κ' j' → j = j')
    (hκκ' : ∀ j < K, ∀ j' < K, D.κ j ≠ D.κ' j') {f : PosProfile C → Row K → ℝ} (hf : ∀ n, Measurable (f n))
    (hr : ∀ n, Reads U D.cls (f n)) {A : ℝ} {q : ℕ} (hA : 0 ≤ A) (hg : ∀ n u, |f n u| ≤ A * (1 + ‖u‖) ^ q) :
    ∃ (B : ℕ → ℝ) (c : ℕ → ℕ), (∀ j, 0 < B j) ∧ ∃ (ch : Chains (D.withB B c) K R) (g : PosProfile C → ∀ j, Row j → ℝ),
      (∀ n, g n K = f n) ∧ (∀ n, ∀ j < K, g n j = Qn U n j (g n (j + 1))) ∧
      ∀ n, ∀ j ≤ K, (ch.pkg K (Nat.lt_succ_self K)).G (Fin.last 4) n j = fun u => constJ (g n j u) := by
  obtain ⟨S, g, htop, hdown, hG⟩ := exists_slot (p := p) h htt h1 H le_rfl hf hr hA hg
  obtain ⟨B, c, hB, ch, hch⟩ := exists_chains D (R := R) h htt h1 hρ H hκ hκ' hκκ' (slotFamily K S)
  refine ⟨B, c, hB, ch, g, htop, hdown, fun n j _ => ?_⟩
  rw [hch K (Nat.lt_succ_self K), slotFamily_G]
  funext u
  exact hG n j u

end TensorEngine.DyckTracking
