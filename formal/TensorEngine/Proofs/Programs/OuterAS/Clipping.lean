import TensorEngine.Proofs.Programs.OuterAS.Program

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterAS

variable {M d : ℕ} (P : ScalarProgram M d)

/-- Deterministic width-dependent kernels can be passed to the existing clipping induction. -/
abbrev inputAtWidth {r : ℕ → ℕ} (ψ : ℕ → Outer.Kern r) (σ : ℕ → ℝ) : GenX.InMap :=
  fun {n} k G => Outer.xO r (ψ n) σ k G

variable {s : ℕ → Fin d → ℝ} {B : ℝ}
local notation "X" => inputAtWidth (fun n => P.kernel (s n)) P.scale
local notation "Xc" => fun t : ℝ => inputAtWidth (fun n => Outer.clipK t (P.kernel (s n))) P.scale

theorem momDom_rows_atWidth (hs : ∀ n, ‖s n‖ ≤ B) {a : ℕ} (b : ℕ) (hb : b ≤ a) (q : ℕ) :
    Outer.MomDom fun n (G : Fin n → Fin a → ℝ) =>
      Outer.momA q (Outer.row P.order (P.kernel (s n)) G b hb) := by
  sorry

theorem boundedLip_clipped_atWidth (hs : ∀ n, ‖s n‖ ≤ B) (K : ℕ) :
    ∃ (Λ : ℝ) (p : ℕ), ∀ t : ℝ, 1 ≤ t →
      ClipMom.BLip (Xc t) K (Λ * t ^ p) (Λ * t ^ p) := by
  classical
  have hB : 0 ≤ B := (norm_nonneg (s 0)).trans (hs 0)
  choose A L p _hL hk using fun a => kernel_bounds_on_cube P a hB
  -- Sum the cube bounds over the finite program prefix before selecting a width.
  let D := ∑ b ∈ Finset.range K, (|A b| + |L b|)
  let q := (∑ b ∈ Finset.range K, p b) + 1
  let ρ := ∑ b ∈ Finset.range K, P.order b
  let S := ∑ b ∈ Finset.range K, |P.scale b|
  have hD : 0 ≤ D := Finset.sum_nonneg fun _ _ => by positivity
  have hS : 0 ≤ S := Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hcoef (b : ℕ) (hb : b < K) : |A b| + |L b| ≤ D :=
    Finset.single_le_sum (f := fun j => |A j| + |L j|) (fun _ _ => by positivity) (Finset.mem_range.2 hb)
  have hq (b : ℕ) (hb : b < K) : p b + 1 ≤ q :=
    Nat.succ_le_succ (Finset.single_le_sum (f := p) (fun _ _ => Nat.zero_le _) (Finset.mem_range.2 hb))
  have hρ (b : ℕ) (hb : b < K) : P.order b ≤ ρ :=
    Finset.single_le_sum (f := P.order) (fun _ _ => Nat.zero_le _) (Finset.mem_range.2 hb)
  have hscale (b : ℕ) (hb : b < K) : |P.scale b| ≤ S :=
    Finset.single_le_sum (f := fun j => |P.scale j|) (fun _ _ => abs_nonneg _) (Finset.mem_range.2 hb)
  let F := 1 + D * (3 : ℝ) ^ q * (1 + (ρ : ℝ))
  have hF : 0 ≤ F := by
    dsimp only [F]
    positivity
  refine ⟨S * F ^ (K + 1), q * (K + 1), ?_⟩
  intro t ht
  have ht0 : 0 ≤ t := zero_le_one.trans ht
  -- The same polynomial bounds both clipped kernel estimates in P71 (4.1).
  let ℓ := D * (3 * t) ^ q
  have hℓ : 0 ≤ ℓ := mul_nonneg hD (pow_nonneg (by positivity) q)
  have hpow {u : ℝ} {j : ℕ} (hu : 0 ≤ u) (hut : u ≤ 3 * t) (hj : j ≤ q) :
      u ^ j ≤ (3 * t) ^ q :=
    (pow_le_pow_left₀ hu hut j).trans (pow_le_pow_right₀ (by linarith only [ht]) hj)
  let w := ℓ * (1 + (ρ : ℝ))
  have hw : 0 ≤ w := mul_nonneg hℓ (by positivity)
  let cap := F ^ (K + 1) * t ^ (q * (K + 1))
  -- Each register propagation contributes at most one factor of F * t^q.
  have hstep : 1 + w ≤ F * t ^ q := calc
    1 + w ≤ t ^ q + w := add_le_add (one_le_pow₀ ht) le_rfl
    _ = F * t ^ q := by
      dsimp only [w, ℓ, F]
      rw [mul_pow]
      ring
  have hcap (j : ℕ) (hj : j ≤ K + 1) : (1 + w) ^ j ≤ cap := calc
    (1 + w) ^ j ≤ (1 + w) ^ (K + 1) := pow_le_pow_right₀ (by linarith only [hw]) hj
    _ ≤ (F * t ^ q) ^ (K + 1) := pow_le_pow_left₀ (by positivity) hstep _
    _ = cap := by rw [mul_pow, ← pow_mul]
  rw [mul_assoc S]
  have hScap : 0 ≤ S * cap := mul_nonneg hS (mul_nonneg (pow_nonneg hF _) (pow_nonneg ht0 _))
  refine ⟨hScap, hScap, ?_, ?_, fun n => Outer.xO_equiv (Outer.clipK t (P.kernel (s n))) P.scale n,
    fun n a => Outer.meas_xO P.scale ((kernPL_at P (s n)).meas_clip t) n a⟩
  · intro n a ha G G'
    let ψ := Outer.clipK t (P.kernel (s n))
    have hlip (b : ℕ) (hb : b ≤ a) (x y : Slots b (P.order b)) :
        |ψ b x.1 x.2 - ψ b y.1 y.2| ≤ ℓ * ‖x - y‖ := by
      have hbK := lt_of_le_of_lt hb ha
      have hL : |L b| ≤ D := (le_add_of_nonneg_left (abs_nonneg (A b))).trans (hcoef b hbK)
      have hp := (Nat.le_succ (p b)).trans (hq b hbK)
      exact (Outer.clipK_lip (hk b (s n) (hs n)).2 ht0 x y).trans
        (mul_le_mul_of_nonneg_right (mul_le_mul hL (hpow (by positivity) (by linarith only [ht]) hp)
          (by positivity) hD) (norm_nonneg _))
    -- Comparing executions of the same clipped kernel cancels every kernel defect.
    have hreg := Outer.vn_reg_sub_le (ψ := ψ) (ψ' := ψ) hℓ
      (fun b hb => hρ b (lt_of_le_of_lt hb ha)) hlip G G'
    simp only [Outer.kgap_self, ClipMom.vn_zero, Finset.sum_const_zero, add_zero] at hreg
    let V := ∑ b, ClipMom.vn fun i => G i b - G' i b
    have hV : 0 ≤ V := Finset.sum_nonneg fun _ _ => ClipMom.vn_nonneg _
    have hgap : ClipMom.vn (Outer.reg P.order ψ G a - Outer.reg P.order ψ G' a) ≤ cap * V := calc
      _ ≤ w * V * (1 + w) ^ a := hreg
      _ ≤ (1 + w) * V * (1 + w) ^ a :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (le_add_of_nonneg_left zero_le_one) hV)
          (pow_nonneg (by positivity) a)
      _ = (1 + w) ^ (a + 1) * V := by
        rw [pow_succ]
        ring
      _ ≤ cap * V := mul_le_mul_of_nonneg_right (hcap _ (Nat.succ_le_succ ha.le)) hV
    -- Extract the instruction's scalar multiplier from the column norm.
    have heq : Xc t a G - Xc t a G' = P.scale a • (Outer.reg P.order ψ G a - Outer.reg P.order ψ G' a) := by
      funext i
      simp only [inputAtWidth, ψ, Outer.xO, Pi.sub_apply, Pi.smul_apply, smul_eq_mul, mul_sub]
    rw [heq, ClipMom.vn_smul]
    calc
      _ ≤ S * (cap * V) := mul_le_mul (hscale a ha) hgap (ClipMom.vn_nonneg _) hS
      _ = S * cap * V := (mul_assoc _ _ _).symm
  · intro n a ha G j
    have hk' := hk a (s n) (hs n)
    have habs (x : Slots a (P.order a)) : |Outer.clipK t (P.kernel (s n)) a x.1 x.2| ≤ ℓ := by
      have hcoeff : |P.kernel (s n) a 0 0| + |L a| ≤ D :=
        (add_le_add (hk'.1.trans (le_abs_self _)) le_rfl).trans (hcoef a ha)
      exact (Outer.clipK_abs_le hk'.2 ht0 x).trans
        (mul_le_mul hcoeff (hpow (by positivity) (by linarith only [ht]) (hq a ha)) (by positivity) hD)
    -- Averaging preserves the absolute bound, which fits in one propagation factor.
    have hℓcap : ℓ ≤ cap := calc
      ℓ ≤ w := le_mul_of_one_le_right hℓ (le_add_of_nonneg_right (Nat.cast_nonneg ρ))
      _ ≤ 1 + w := le_add_of_nonneg_left zero_le_one
      _ = (1 + w) ^ 1 := (pow_one _).symm
      _ ≤ cap := hcap 1 (Nat.succ_le_succ (Nat.zero_le K))
    change |P.scale a * Outer.reg P.order (Outer.clipK t (P.kernel (s n))) G a j| ≤ S * cap
    rw [abs_mul]
    exact mul_le_mul (hscale a ha) ((Outer.abs_reg_le le_rfl habs G j).trans hℓcap) (abs_nonneg _) hS

theorem clipping_defect_stage (hs : ∀ n, ‖s n‖ ≤ B) (a e : ℕ) :
    ∃ (C : ℝ) (m : ℕ), 0 ≤ C ∧ ∀ t : ℝ, 1 ≤ t → ∀ n, 1 ≤ n → ∀ G : Fin n → Fin a → ℝ,
      (Stab.ms (X a G - Xc t a G)) ^ 2 ≤ C / t ^ e * Outer.momA m G := by
  sorry

theorem clipping_defect_atWidth (hs : ∀ n, ‖s n‖ ≤ B) (K e : ℕ) :
    ∃ (C : ℝ) (m : ℕ), 0 ≤ C ∧ ∀ t : ℝ, 1 ≤ t → ∀ n a, a < K → ∀ G : Fin n → Fin a → ℝ,
      (Stab.ms (X a G - Xc t a G)) ^ 2 ≤ C / t ^ e * (1 + ∑ b, (∑ i, |G i b| ^ m) / n) := by
  classical
  choose C m hC hstage using fun a => clipping_defect_stage P hs a e
  -- These finite sums dominate every stage constant and moment order before K.
  let D := ∑ a ∈ Finset.range K, C a
  let q := ∑ a ∈ Finset.range K, m a
  have hD : 0 ≤ D := Finset.sum_nonneg fun a _ => hC a
  have hDq : 0 ≤ D * 2 ^ (q + 1) := mul_nonneg hD (by positivity)
  refine ⟨D * 2 ^ (q + 1), 2 * (q + 1), hDq, ?_⟩
  intro t ht n a ha G
  have htpow : 0 ≤ t ^ e := pow_nonneg (zero_le_one.trans ht) e
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · -- At width zero the mean square vanishes by real division by zero.
    have hz : Stab.ms (X a G - Xc t a G) = 0 := by simp only [Stab.ms, Nat.cast_zero, div_zero]
    rw [hz, sq, zero_mul]
    exact mul_nonneg (div_nonneg hDq htpow) (by positivity)
  have hCa : C a ≤ D := Finset.single_le_sum (f := C) (fun b _ => hC b) (Finset.mem_range.2 ha)
  have hma : m a ≤ q := Finset.single_le_sum (f := m) (fun _ _ => Nat.zero_le _) (Finset.mem_range.2 ha)
  -- Raise the row moment order first, then convert it to column moments at positive width.
  calc
    _ ≤ C a / t ^ e * Outer.momA (m a) G := hstage a t ht n hn G
    _ ≤ D / t ^ e * Outer.momA q G :=
      mul_le_mul (div_le_div_of_nonneg_right hCa htpow) (Outer.momA_mono hma G)
        (Outer.momA_nonneg _ G) (div_nonneg hD htpow)
    _ ≤ D / t ^ e * (2 ^ (q + 1) * (1 + ∑ b, (∑ i, |G i b| ^ (2 * (q + 1))) / n)) :=
      mul_le_mul_of_nonneg_left (Outer.momA_le_cols hn q G) (div_nonneg hD htpow)
    _ = _ := by ring

theorem clippable_atWidth (hs : ∀ n, ‖s n‖ ≤ B) (K : ℕ) :
    ∃ (Λ : ℝ) (p : ℕ), ClipMom.Clippable X Xc K Λ p := by
  obtain ⟨Λ, p, h⟩ := boundedLip_clipped_atWidth P hs K
  exact ⟨Λ, p, h, fun n a => Outer.meas_xO P.scale (kernPL_at P (s n)).meas n a,
    clipping_defect_atWidth P hs K⟩

/-- This diagonal uses a deterministic parameter at each width, so P71 applies directly. -/
theorem tight_rowMoment_atWidth (hs : ∀ n, ‖s n‖ ≤ B) (K q : ℕ) :
    Tight (fun n => matsLaw M n) (fun n W => Outer.momA q (P.rows K (s n) n W)) := by
  sorry

/-- The probability bound at one deterministic parameter is uniform in that parameter. -/
theorem rowMoment_tight_uniform (K q : ℕ) (hB : 0 ≤ B) (η : ℝ≥0∞) (hη : 0 < η) :
    ∃ t : ℝ, ∀ᶠ n in atTop, ∀ c : Fin d → ℝ, ‖c‖ ≤ B →
      matsLaw M n {W | t < Outer.momA q (P.rows K c n W)} ≤ η := by
  sorry

end TensorEngine.Programs.OuterAS
