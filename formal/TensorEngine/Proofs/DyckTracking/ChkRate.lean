/- P483 §13-§14: the numerical facts of `ChkSetup` at `ε = ν^(-3/8)` and the failure rate `K_s ν^(-s)` of the good event. -/
import TensorEngine.Proofs.DyckTracking.Failure
import TensorEngine.Proofs.DyckTracking.Gap

open MeasureTheory Finset Real
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking

section Numerics

variable {ρ ν C₀ : ℝ} {c₀ : ℕ}

/-- The size hypothesis of the rate theorem gives `ρ^(2 c₀) ≤ ν` and `C₀² ≤ ν`. -/
lemma rho_sq_le (hρ : 1 ≤ ρ) (hC : 1 ≤ C₀) (h : ρ ^ c₀ ≤ √ν / C₀) : ρ ^ (2 * c₀) ≤ ν ∧ C₀ ^ 2 ≤ ν := by
  have hρ0 : 0 < ρ := by linarith
  have hC0 : 0 < C₀ := by linarith
  have h2 : C₀ ≤ √ν := by
    have := (one_le_pow₀ hρ).trans h
    rwa [le_div_iff₀ hC0, one_mul] at this
  have hν : 0 ≤ ν := by
    by_contra hneg
    rw [Real.sqrt_eq_zero_of_nonpos (not_le.mp hneg).le] at h2
    linarith
  refine ⟨?_, (pow_le_pow_left₀ hC0.le h2 2).trans_eq (Real.sq_sqrt hν)⟩
  have h4 : ρ ^ c₀ * C₀ ≤ √ν := by rwa [le_div_iff₀ hC0] at h
  calc ρ ^ (2 * c₀) = (ρ ^ c₀) ^ 2 := by ring
    _ ≤ (ρ ^ c₀ * C₀) ^ 2 := pow_le_pow_left₀ (by positivity) (le_mul_of_one_le_right (by positivity) hC) 2
    _ ≤ √ν ^ 2 := pow_le_pow_left₀ (by positivity) h4 2
    _ = ν := Real.sq_sqrt hν

/-- Under the size hypothesis, a power of the size is a fractional power of `ν`. -/
lemma rho_pow_le (hc : 0 < c₀) (hρ : 1 ≤ ρ) (hC : 1 ≤ C₀) (h : ρ ^ c₀ ≤ √ν / C₀) (e : ℕ) :
    ρ ^ e ≤ ν ^ ((e : ℝ) / (2 * c₀)) := by
  obtain ⟨h2, h3⟩ := rho_sq_le hρ hC h
  have hρ0 : 0 ≤ ρ := by linarith
  have hc' : (0 : ℝ) < 2 * c₀ := by positivity
  calc ρ ^ e = ρ ^ (e : ℝ) := (Real.rpow_natCast ρ e).symm
    _ = (ρ ^ ((2 * c₀ : ℕ) : ℝ)) ^ ((e : ℝ) / (2 * c₀)) := by
        rw [← Real.rpow_mul hρ0]
        congr 1
        push_cast
        field_simp
    _ ≤ ν ^ ((e : ℝ) / (2 * c₀)) := by
        rw [Real.rpow_natCast]
        exact Real.rpow_le_rpow (by positivity) h2 (by positivity)

lemma one_le_of_size (hρ : 1 ≤ ρ) (hC : 1 ≤ C₀) (h : ρ ^ c₀ ≤ √ν / C₀) : 1 ≤ ν :=
  hC.trans (by nlinarith [(rho_sq_le hρ hC h).2])

/-- A constant times a power of the size is at most `ν^(1/16)`, when the exponent and the constant are small. -/
lemma poly_le (hc : 0 < c₀) (hρ : 1 ≤ ρ) (hC : 1 ≤ C₀) (h : ρ ^ c₀ ≤ √ν / C₀) {Z : ℝ} {e : ℕ} (hZ0 : 0 ≤ Z)
    (hZ : Z ^ 32 ≤ C₀) (he : 32 * e ≤ c₀) : Z * ρ ^ e ≤ ν ^ (1 / 16 : ℝ) := by
  have hν := one_le_of_size hρ hC h
  have h1 : ρ ^ e ≤ ν ^ (1 / 64 : ℝ) := by
    refine (rho_pow_le hc hρ hC h e).trans (Real.rpow_le_rpow_of_exponent_le hν ?_)
    rw [div_le_iff₀ (by positivity)]
    have : (32 * e : ℝ) ≤ c₀ := by exact_mod_cast he
    linarith
  have h2 : Z ≤ ν ^ (1 / 64 : ℝ) := by
    have h64 : Z ^ 64 ≤ ν := by
      calc Z ^ 64 = (Z ^ 32) ^ 2 := by ring
        _ ≤ C₀ ^ 2 := pow_le_pow_left₀ (by positivity) hZ 2
        _ ≤ ν := (rho_sq_le hρ hC h).2
    have := Real.rpow_le_rpow (by positivity) h64 (by norm_num : (0 : ℝ) ≤ 1 / 64)
    rw [one_div, ← Nat.cast_ofNat (R := ℝ) (n := 64), Real.pow_rpow_inv_natCast hZ0 (by norm_num)] at this
    simpa [one_div] using this
  calc Z * ρ ^ e ≤ ν ^ (1 / 64 : ℝ) * ν ^ (1 / 64 : ℝ) := mul_le_mul h2 h1 (by positivity) (by positivity)
    _ = ν ^ (1 / 32 : ℝ) := by
        rw [← Real.rpow_add (by linarith)]
        norm_num
    _ ≤ ν ^ (1 / 16 : ℝ) := Real.rpow_le_rpow_of_exponent_le hν (by norm_num)

/-- A power of the size with exponent `E N` is at most `ν^(N/1024)`, when `E` is small. -/
lemma slope_le (hc : 0 < c₀) (hρ : 1 ≤ ρ) (hC : 1 ≤ C₀) (h : ρ ^ c₀ ≤ √ν / C₀) {E : ℕ} (hE : 512 * E ≤ c₀)
    (N : ℕ) : ρ ^ (E * N) ≤ ν ^ ((N : ℝ) / 1024) := by
  refine (rho_pow_le hc hρ hC h _).trans (Real.rpow_le_rpow_of_exponent_le (one_le_of_size hρ hC h) ?_)
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  have : (512 * E : ℝ) ≤ c₀ := by exact_mod_cast hE
  push_cast
  nlinarith [Nat.cast_nonneg (α := ℝ) N]

/-- The slope bound at the exponent `64 s₁ + 4`: a power of the size is at most `ν^s₁`. -/
lemma slope_le' (hc : 0 < c₀) (hρ : 1 ≤ ρ) (hC : 1 ≤ C₀) (h : ρ ^ c₀ ≤ √ν / C₀) {E : ℕ} (hE : 512 * E ≤ c₀) {s₁ : ℕ}
    (hs : 1 ≤ s₁) : ρ ^ (E * (64 * s₁ + 4)) ≤ ν ^ s₁ := by
  refine (slope_le hc hρ hC h hE _).trans ?_
  rw [← Real.rpow_natCast]
  refine Real.rpow_le_rpow_of_exponent_le (one_le_of_size hρ hC h) ?_
  have : (1 : ℝ) ≤ s₁ := by exact_mod_cast hs
  push_cast
  linarith

/-- The floor of `ν^(1/4)` is a positive integer within a factor two of it. -/
lemma exists_mL (hν : 1 ≤ ν) : ∃ mL : ℕ, 0 < mL ∧ (mL : ℝ) ≤ ν ^ (1 / 4 : ℝ) ∧ ν ^ (1 / 4 : ℝ) ≤ 2 * mL := by
  have h1 : 1 ≤ ν ^ (1 / 4 : ℝ) := Real.one_le_rpow hν (by norm_num)
  refine ⟨⌊ν ^ (1 / 4 : ℝ)⌋₊, Nat.floor_pos.mpr h1, Nat.floor_le (by linarith), ?_⟩
  have h2 : (1 : ℝ) ≤ ⌊ν ^ (1 / 4 : ℝ)⌋₊ := by exact_mod_cast Nat.floor_pos.mpr h1
  linarith [Nat.lt_floor_add_one (ν ^ (1 / 4 : ℝ))]

lemma sqrt_rpow : √ν = ν ^ (1 / 2 : ℝ) := Real.sqrt_eq_rpow ν

/-- `ν^(1/8) / √ν = ν^(-3/8)`. -/
lemma eight_div_sqrt (hν : 0 < ν) : ν ^ (1 / 8 : ℝ) / √ν = ν ^ (-(3 / 8) : ℝ) := by
  rw [sqrt_rpow, ← Real.rpow_sub hν]
  norm_num

/-- The floor coefficient plus the gap coefficient at `T = ν^(1/16)` is at most `ν^(1/8) / K`. -/
lemma coef_bound {K : ℕ} (hK : 0 < K) {ν η mL X : ℝ} (hν : 0 < ν) (hη : η ≤ 1 / (2 * K))
    (hmL : mL ≤ ν ^ (1 / 4 : ℝ)) (hX : 2 * K * X ≤ ν ^ (1 / 16 : ℝ)) :
    η * √mL + X * ν ^ (1 / 16 : ℝ) ≤ ν ^ (1 / 8 : ℝ) / K := by
  have hK' : (0 : ℝ) < K := by exact_mod_cast hK
  have hs : √mL ≤ ν ^ (1 / 8 : ℝ) := by
    refine (Real.sqrt_le_sqrt hmL).trans ?_
    rw [sqrt_rpow, ← Real.rpow_mul hν.le]
    norm_num
  have h1 : η * √mL ≤ ν ^ (1 / 8 : ℝ) / (2 * K) := by
    calc η * √mL ≤ 1 / (2 * K) * ν ^ (1 / 8 : ℝ) := mul_le_mul hη hs (Real.sqrt_nonneg _) (by positivity)
      _ = _ := by ring
  have hX' : X ≤ ν ^ (1 / 16 : ℝ) / (2 * K) := by
    rw [le_div_iff₀ (by positivity)]
    linarith
  have h2 : X * ν ^ (1 / 16 : ℝ) ≤ ν ^ (1 / 8 : ℝ) / (2 * K) := by
    calc X * ν ^ (1 / 16 : ℝ) ≤ ν ^ (1 / 16 : ℝ) / (2 * K) * ν ^ (1 / 16 : ℝ) :=
          mul_le_mul_of_nonneg_right hX' (Real.rpow_nonneg hν.le _)
      _ = (ν ^ (1 / 16 : ℝ) * ν ^ (1 / 16 : ℝ)) / (2 * K) := by ring
      _ = _ := by
        rw [← Real.rpow_add hν]
        norm_num
  calc η * √mL + X * ν ^ (1 / 16 : ℝ) ≤ ν ^ (1 / 8 : ℝ) / (2 * K) + ν ^ (1 / 8 : ℝ) / (2 * K) := add_le_add h1 h2
    _ = _ := by ring

/-- A coefficient `c ≤ ν^(1/8) / K` over `√w ≥ √ν` is at most `ν^(-3/8) / K`. -/
lemma coef_div_le {K : ℕ} (hK : 0 < K) {ν w c : ℝ} (hν : 0 < ν) (hw : ν ≤ w) (hc0 : 0 ≤ c)
    (hc : c ≤ ν ^ (1 / 8 : ℝ) / K) : c / √w ≤ ν ^ (-(3 / 8) : ℝ) / K := by
  have hK' : (0 : ℝ) < K := by exact_mod_cast hK
  have hl : 0 < √ν := Real.sqrt_pos.mpr hν
  calc c / √w ≤ c / √ν := div_le_div_of_nonneg_left hc0 hl (Real.sqrt_le_sqrt hw)
    _ ≤ ν ^ (1 / 8 : ℝ) / K / √ν := div_le_div_of_nonneg_right hc hl.le
    _ = ν ^ (1 / 8 : ℝ) / √ν / K := by ring
    _ = _ := by rw [eight_div_sqrt hν]

end Numerics

section Checks

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k p : ℕ} {R : WithTop ℝ} {U : Usage C M}

/-- Jensen: the `m`-th power of an empirical energy is at most the empirical energy of `m` times the degree. -/
lemma emp_energy_pow_le (y : Sample U K R k) (c : C) (h m : ℕ) :
    emp y c (energy (k := k) U c h) ^ m ≤ emp y c (energy (k := k) U c (h * m)) := by
  have hr := width_pos y.i c
  have hle : width y.i c ≤ Width y.i.val := le_outerWidth y.i.val.1 c
  simp only [emp, winAvg_eq hle]
  have hw : ∑ _i : Fin (width y.i c), ((width y.i c : ℝ)⁻¹) = 1 := by
    simp [Finset.sum_const, hr.ne']
  have hJ := Real.pow_arith_mean_le_arith_mean_pow Finset.univ (fun _ : Fin (width y.i c) => ((width y.i c : ℝ)⁻¹))
    (fun i => energy (k := k) U c h (rows y (Fin.castLE hle i))) (fun _ _ => by positivity) hw
    (fun i _ => energy_nonneg c h _) m
  simp only [← Finset.mul_sum] at hJ
  refine hJ.trans_eq ?_
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [DyckTracking.energy, ← pow_mul]

/-- The Stein factor carries the input floor to the output floor. -/
lemma edgeRatio_mul_floorScale (i : Region U K R) (m : ℕ) :
    U.edgeRatio m i.val * floorScale i (U.skeleton.inputClass m) = floorScale i (U.skeleton.outputClass m) :=
  edgeRatio_mul_profFloor i.val m

omit [Fintype C] [Nonempty C] in
/-- Polynomial growth constants of the features of the first `K` steps, total in the step. -/
lemma exists_growth (h : Admissible U K) {tt : ℕ → ℕ} (htt : ∀ j < K, Link U j (tt j)) :
    ∃ (V : ℕ → ℝ) (d : ℕ → ℕ), (∀ j, 0 ≤ V j) ∧ (∀ j, 1 ≤ d j) ∧
      ∀ j < K, ∀ u, |feature U j (tt j) u| ≤ V j * (1 + ‖u‖) ^ d j := by
  have H : ∀ j, ∃ (V : ℝ) (d : ℕ), 0 ≤ V ∧ 1 ≤ d ∧ (j < K → ∀ u, |feature U j (tt j) u| ≤ V * (1 + ‖u‖) ^ d) := by
    intro j
    by_cases hj : j < K
    · obtain ⟨V, d, hd, ho⟩ := (htt j hj).feature_osc h hj
      exact ⟨V, d, ho.nonneg, hd, fun _ => ho.growth⟩
    · exact ⟨0, 1, le_rfl, le_rfl, fun h' => absurd h' hj⟩
  choose V d hV hd hg using H
  exact ⟨V, d, hV, hd, hg⟩

end Checks

section Setup

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K p : ℕ} {R : WithTop ℝ} {U : Usage C M} {E : FitData U p}

/-- The local-sampling floor `η √(mL / width)` of test `a` of step `m` at a step `j` whose class it reads, zero off it. -/
def floorThr (c : C) (i : Region U K R) (η : ℝ) (mL : ℕ) (m : ℕ) (a : Fin 5) (j : ℕ) : ℝ :=
  if j < m ∧ testClass U c m a = U.skeleton.outputClass j then
    η * √((mL : ℝ) / width i (U.skeleton.outputClass j)) else 0

/-- The leverage-gap bound of `gap_of_record` for test `a` of step `m` at step `j` at the energy bound `T`, zero off the
class read. -/
def gapErr (ch : Chains E K R) (i : Region U K R) (V : ℕ → ℝ) (T : ℝ) (m : ℕ) (a : Fin 5) (j : ℕ) : ℝ :=
  if hm : m < K + 1 ∧ j < m ∧ testClass U E.cls m a = U.skeleton.outputClass j then
    lipRaw ((ch.pkg m hm.1).Bg a * E.ρ i.val ^ (ch.pkg m hm.1).cg a) (E.B j * E.ρ i.val ^ E.c j) (V j)
      (E.B j * E.ρ i.val ^ E.c j) ((E.B j * E.ρ i.val ^ E.c j)⁻¹ / 2) ((ch.pkg m hm.1).r a (j + 1)) *
      (E.B j * E.ρ i.val ^ E.c j) * T *
      (2 * E.ρ i.val * √(E.B j * E.ρ i.val ^ E.c j) / √(width i (U.skeleton.outputClass j)))
  else 0

/-- The energy checks of step `k`: the degrees of the local floors at `T`, and the gap degrees times `m₁` at `T`. -/
def energyChecks (ch : Chains E K R) (d : ℕ → ℕ) (s' m₁ : ℕ) (T : ℝ) (k : ℕ) : Finset (ℕ × ℝ) :=
  (univ : Finset (Fin (K + 1) × Fin 5)).image (fun ma : Fin (K + 1) × Fin 5 => ((4 * s' + 4) * d k * (ch.pkg ma.1 ma.1.2).r ma.2 (k + 1), T)) ∪
    univ.image (fun ma : Fin (K + 1) × Fin 5 => (d k * ((ch.pkg ma.1 ma.1.2).r ma.2 (k + 1) + 1) * m₁, T))

/-- Finitely many controlled constants have a controlled sum. -/
lemma Ctl.sum {ι κ : Type} {ρ : ι → ℝ} (h1 : ∀ i, 1 ≤ ρ i) (s : Finset κ) {f : κ → ι → ℝ}
    (hf : ∀ j ∈ s, Ctl ρ (f j)) : Ctl ρ fun i => ∑ j ∈ s, f j i := by
  induction s using Finset.induction_on with
  | empty => simpa using Ctl.const ρ 0
  | insert a s ha ih =>
    simp only [Finset.sum_insert ha]
    exact (hf a (mem_insert_self _ _)).add h1 (ih fun j hj => hf j (mem_insert_of_mem hj))

lemma lipRaw_inv {a : ℝ} (ha : a ≠ 0) (A V S : ℝ) (q : ℕ) :
    lipRaw A a V S (a⁻¹ / 2) q = A * (1 + a * V + S) ^ q * (V + 1) * gaussAbsMoment (q + 2) * (2 * a) := by
  unfold lipRaw
  field_simp

/-- The polynomial in the size bounding the smallness and leverage constants of a step. -/
def stepPoly (ch : Chains E K R) (k : Fin K) (n : PosProfile C) : ℝ :=
  (ch.pkg k (Nat.lt_succ_of_lt k.2)).Bsm * E.ρ n ^ (ch.pkg k (Nat.lt_succ_of_lt k.2)).csm + 2 * E.ρ n * (E.B k * E.ρ n ^ E.c k) +
    4 * E.ρ n * √(E.B k * E.ρ n ^ E.c k)

/-- The polynomial in the size bounding `2 K` times the leverage-gap coefficient of test `a` of step `m` at step `j`. -/
def gapPoly (ch : Chains E K R) (V : ℕ → ℝ) (m : Fin (K + 1)) (a : Fin 5) (j : ℕ) (n : PosProfile C) : ℝ :=
  2 * K * (lipRaw ((ch.pkg m m.2).Bg a * E.ρ n ^ (ch.pkg m m.2).cg a) (E.B j * E.ρ n ^ E.c j) (V j)
    (E.B j * E.ρ n ^ E.c j) ((E.B j * E.ρ n ^ E.c j)⁻¹ / 2) ((ch.pkg m m.2).r a (j + 1)) * (E.B j * E.ρ n ^ E.c j) *
    (2 * E.ρ n * √(E.B j * E.ρ n ^ E.c j)))

/-- The sum of the step and gap polynomials. -/
def polyBound (ch : Chains E K R) (V : ℕ → ℝ) (n : PosProfile C) : ℝ :=
  ∑ k : Fin K, stepPoly ch k n + ∑ m : Fin (K + 1), ∑ a : Fin 5, ∑ j ∈ range m, gapPoly ch V m a j n

variable (h1 : ∀ n, 1 ≤ E.ρ n) (hB : ∀ j, 0 < E.B j)
include h1 hB

lemma stepPoly_nonneg (ch : Chains E K R) (k : Fin K) (n : PosProfile C) : 0 ≤ stepPoly ch k n := by
  have := h1 n
  have := hB k
  have := (ch.pkg k (Nat.lt_succ_of_lt k.2)).sm_nonneg
  unfold stepPoly
  positivity

lemma gapPoly_nonneg {V : ℕ → ℝ} (hV : ∀ j, 0 ≤ V j) (ch : Chains E K R) (m : Fin (K + 1)) (a : Fin 5) (j : ℕ)
    (n : PosProfile C) : 0 ≤ gapPoly ch V m a j n := by
  have hρ := h1 n
  have hBj := hB j
  have hA := (ch.pkg m m.2).g_nonneg a
  have ha : 0 < E.B j * E.ρ n ^ E.c j := by positivity
  have hl : 0 < (E.B j * E.ρ n ^ E.c j)⁻¹ / 2 := by positivity
  unfold gapPoly
  have := lipRaw_nonneg (A := (ch.pkg m m.2).Bg a * E.ρ n ^ (ch.pkg m m.2).cg a) (by positivity) (hV j) ha.le ha.le hl
    ((ch.pkg m m.2).r a (j + 1))
  positivity

lemma polyBound_nonneg {V : ℕ → ℝ} (hV : ∀ j, 0 ≤ V j) (ch : Chains E K R) (n : PosProfile C) : 0 ≤ polyBound ch V n :=
  add_nonneg (sum_nonneg fun k _ => stepPoly_nonneg h1 hB ch k n)
    (sum_nonneg fun m _ => sum_nonneg fun a _ => sum_nonneg fun j _ => gapPoly_nonneg h1 hB hV ch m a j n)

lemma stepPoly_le {V : ℕ → ℝ} (hV : ∀ j, 0 ≤ V j) (ch : Chains E K R) (k : Fin K) (n : PosProfile C) :
    stepPoly ch k n ≤ polyBound ch V n := by
  refine le_trans ?_ (le_add_of_nonneg_right (sum_nonneg fun m _ => sum_nonneg fun a _ => sum_nonneg fun j _ =>
    gapPoly_nonneg h1 hB hV ch m a j n))
  exact single_le_sum (f := fun k : Fin K => stepPoly ch k n) (fun k _ => stepPoly_nonneg h1 hB ch k n) (mem_univ k)

lemma gapPoly_le {V : ℕ → ℝ} (hV : ∀ j, 0 ≤ V j) (ch : Chains E K R) (m : Fin (K + 1)) (a : Fin 5) {j : ℕ} (hj : j < m)
    (n : PosProfile C) : gapPoly ch V m a j n ≤ polyBound ch V n := by
  refine le_trans ?_ (le_add_of_nonneg_left (sum_nonneg fun k _ => stepPoly_nonneg h1 hB ch k n))
  have h3 := single_le_sum (f := fun j => gapPoly ch V m a j n) (fun j _ => gapPoly_nonneg h1 hB hV ch m a j n)
    (mem_range.mpr hj)
  have h2 := single_le_sum (f := fun a => ∑ j ∈ range m, gapPoly ch V m a j n)
    (fun a _ => sum_nonneg fun j _ => gapPoly_nonneg h1 hB hV ch m a j n) (mem_univ a)
  have h1' := single_le_sum (f := fun m : Fin (K + 1) => ∑ a : Fin 5, ∑ j ∈ range m, gapPoly ch V m a j n)
    (fun m _ => sum_nonneg fun a _ => sum_nonneg fun j _ => gapPoly_nonneg h1 hB hV ch m a j n) (mem_univ m)
  exact h3.trans (h2.trans h1')

lemma ctl_polyBound {V : ℕ → ℝ} (ch : Chains E K R) : Ctl E.ρ (polyBound ch V) := by
  have hρ : Ctl E.ρ E.ρ := Ctl.size _ fun n => zero_le_one.trans (h1 n)
  have hc (j : ℕ) : Ctl E.ρ fun n => E.B j * E.ρ n ^ E.c j := (Ctl.const E.ρ (E.B j)).mul h1 (hρ.pow h1 _)
  have hs (j : ℕ) : Ctl E.ρ fun n => √(E.B j * E.ρ n ^ E.c j) :=
    Ctl.sqrt h1 (hc j) fun n => by
      have := h1 n
      have := hB j
      positivity
  refine (Ctl.sum h1 _ fun k _ => ?_).add h1 (Ctl.sum h1 _ fun m _ => Ctl.sum h1 _ fun a _ => Ctl.sum h1 _ fun j _ => ?_)
  · exact (((Ctl.const E.ρ _).mul h1 (hρ.pow h1 _)).add h1 (((Ctl.const E.ρ 2).mul h1 hρ).mul h1 (hc k))).add h1
      (((Ctl.const E.ρ 4).mul h1 hρ).mul h1 (hs k))
  · have e : gapPoly ch V m a j = fun n => 2 * K * ((((ch.pkg m m.2).Bg a * E.ρ n ^ (ch.pkg m m.2).cg a) *
        (1 + (E.B j * E.ρ n ^ E.c j) * V j + E.B j * E.ρ n ^ E.c j) ^ (ch.pkg m m.2).r a (j + 1) * (V j + 1) *
        gaussAbsMoment ((ch.pkg m m.2).r a (j + 1) + 2) * (2 * (E.B j * E.ρ n ^ E.c j))) * (E.B j * E.ρ n ^ E.c j) *
        (2 * E.ρ n * √(E.B j * E.ρ n ^ E.c j))) := by
      funext n
      have := h1 n
      have := hB j
      rw [gapPoly, lipRaw_inv (by positivity)]
    rw [e]
    have hX : Ctl E.ρ fun n => (1 + (E.B j * E.ρ n ^ E.c j) * V j + E.B j * E.ρ n ^ E.c j) ^
        (ch.pkg m m.2).r a (j + 1) :=
      (((Ctl.const E.ρ 1).add h1 ((hc j).mul h1 (Ctl.const E.ρ (V j)))).add h1 (hc j)).pow h1 _
    have hL := ((((((Ctl.const E.ρ ((ch.pkg m m.2).Bg a)).mul h1 (hρ.pow h1 ((ch.pkg m m.2).cg a))).mul h1 hX).mul h1
      (Ctl.const E.ρ (V j + 1))).mul h1 (Ctl.const E.ρ (gaussAbsMoment ((ch.pkg m m.2).r a (j + 1) + 2)))).mul h1
      ((Ctl.const E.ρ 2).mul h1 (hc j)))
    exact (Ctl.const E.ρ _).mul h1 ((hL.mul h1 (hc j)).mul h1 (((Ctl.const E.ρ 2).mul h1 hρ).mul h1 (hs j)))

end Setup

section Fields

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K p : ℕ} {R : WithTop ℝ} {U : Usage C M} {E : FitData U p}

lemma sum_le_of_term {m K : ℕ} (hmK : m ≤ K) {x : ℕ → ℝ} {b : ℝ} (hb : 0 ≤ b)
    (h : ∀ j ∈ range m, x j ≤ b / K) : ∑ j ∈ range m, x j ≤ b := by
  rcases Nat.eq_zero_or_pos m with rfl | hm0
  · simpa using hb
  have hK : 0 < K := hm0.trans_le hmK
  refine (sum_le_sum h).trans ?_
  rw [sum_const, card_range, nsmul_eq_mul]
  have hK' : (0 : ℝ) < K := by exact_mod_cast hK
  calc (m : ℝ) * (b / K) ≤ K * (b / K) := mul_le_mul_of_nonneg_right (by exact_mod_cast hmK) (by positivity)
    _ = b := by field_simp

lemma gapErr_nonneg (h1 : ∀ n, 1 ≤ E.ρ n) (hB : ∀ j, 0 < E.B j) {V : ℕ → ℝ} (hV : ∀ j, 0 ≤ V j) (ch : Chains E K R)
    (i : Region U K R) {T : ℝ} (hT : 0 ≤ T) (m : ℕ) (a : Fin 5) (j : ℕ) : 0 ≤ gapErr ch i V T m a j := by
  unfold gapErr
  split_ifs with hm
  · have hρ := h1 i.val
    have hA := (ch.pkg m hm.1).g_nonneg a
    have ha : 0 < E.B j * E.ρ i.val ^ E.c j := by
      have := hB j
      positivity
    have hl : 0 < (E.B j * E.ρ i.val ^ E.c j)⁻¹ / 2 := by positivity
    have := lipRaw_nonneg (A := (ch.pkg m hm.1).Bg a * E.ρ i.val ^ (ch.pkg m hm.1).cg a) (by positivity) (hV j) ha.le
      ha.le hl ((ch.pkg m hm.1).r a (j + 1))
    positivity
  · exact le_rfl

/-- On the class read, the floor and the gap bound sum to a coefficient over `√width`. -/
lemma floorThr_add_gapErr {ch : Chains E K R} {i : Region U K R} {η T : ℝ} {mL m j : ℕ} {a : Fin 5} {V : ℕ → ℝ}
    (hm : m < K + 1) (hj : j < m) (hcl : testClass U E.cls m a = U.skeleton.outputClass j) :
    floorThr E.cls i η mL m a j + gapErr ch i V T m a j =
      (η * √(mL : ℝ) + lipRaw ((ch.pkg m hm).Bg a * E.ρ i.val ^ (ch.pkg m hm).cg a) (E.B j * E.ρ i.val ^ E.c j) (V j)
        (E.B j * E.ρ i.val ^ E.c j) ((E.B j * E.ρ i.val ^ E.c j)⁻¹ / 2) ((ch.pkg m hm).r a (j + 1)) *
        (E.B j * E.ρ i.val ^ E.c j) * T * (2 * E.ρ i.val * √(E.B j * E.ρ i.val ^ E.c j))) /
        √(width i (U.skeleton.outputClass j)) := by
  rw [floorThr, gapErr, if_pos ⟨hj, hcl⟩, dif_pos ⟨hm, hj, hcl⟩, Real.sqrt_div (Nat.cast_nonneg _)]
  ring

/-- The Stein factor of step `m` carries `1 / √width` of its input class to `floorScale / √ν` of its output class. -/
lemma edgeRatio_mul_div_sqrt (i : Region U K R) (m : ℕ) (c : ℝ) :
    U.edgeRatio m i.val * (c / √(width i (U.skeleton.inputClass m))) =
      c * floorScale i (U.skeleton.outputClass m) / √(least i : ℝ) := by
  have hl : 0 < √(least i : ℝ) := Real.sqrt_pos.mpr (Nat.cast_pos.mpr (least_pos i))
  have hw : 0 < √(width i (U.skeleton.inputClass m) : ℝ) := Real.sqrt_pos.mpr (width_pos i _)
  rw [← edgeRatio_mul_floorScale i m, floorScale, Real.sqrt_div (Nat.cast_nonneg _)]
  field_simp

/-- On the class read, the floor and gap bound at `ν^(1/16)` sum to a coefficient at most `ν^(1/8) / K` over `√width`. -/
lemma floor_gap_coef (h1 : ∀ n, 1 ≤ E.ρ n) (hB : ∀ j, 0 < E.B j) {V : ℕ → ℝ} (hV : ∀ j, 0 ≤ V j) (ch : Chains E K R)
    (i : Region U K R) {mL : ℕ} (hν : 1 ≤ (least i : ℝ)) (hP : polyBound ch V i.val ≤ (least i : ℝ) ^ (1 / 16 : ℝ))
    (hm1 : (mL : ℝ) ≤ (least i : ℝ) ^ (1 / 4 : ℝ)) {m j : ℕ} (hm : m < K + 1) (hj : j < m) {a : Fin 5}
    (hcl : testClass U E.cls m a = U.skeleton.outputClass j) :
    ∃ c : ℝ, 0 ≤ c ∧ c ≤ (least i : ℝ) ^ (1 / 8 : ℝ) / K ∧
      floorThr E.cls i (1 / (2 * K + 2)) mL m a j + gapErr ch i V ((least i : ℝ) ^ (1 / 16 : ℝ)) m a j =
        c / √(width i (U.skeleton.outputClass j)) := by
  have hK : 0 < K := (Nat.zero_le j).trans_lt (hj.trans_le (Nat.lt_succ_iff.mp hm))
  have hK' : (0 : ℝ) < K := by exact_mod_cast hK
  have hρ := h1 i.val
  have hBj := hB j
  have ha : 0 < E.B j * E.ρ i.val ^ E.c j := by positivity
  have hl : 0 < (E.B j * E.ρ i.val ^ E.c j)⁻¹ / 2 := by positivity
  have hA := (ch.pkg m hm).g_nonneg a
  have hL := lipRaw_nonneg (A := (ch.pkg m hm).Bg a * E.ρ i.val ^ (ch.pkg m hm).cg a) (by positivity) (hV j) ha.le ha.le hl
    ((ch.pkg m hm).r a (j + 1))
  set X := lipRaw ((ch.pkg m hm).Bg a * E.ρ i.val ^ (ch.pkg m hm).cg a) (E.B j * E.ρ i.val ^ E.c j) (V j)
    (E.B j * E.ρ i.val ^ E.c j) ((E.B j * E.ρ i.val ^ E.c j)⁻¹ / 2) ((ch.pkg m hm).r a (j + 1)) *
    (E.B j * E.ρ i.val ^ E.c j) * (2 * E.ρ i.val * √(E.B j * E.ρ i.val ^ E.c j)) with hXd
  have hX0 : 0 ≤ X := by positivity
  have hX : 2 * K * X ≤ (least i : ℝ) ^ (1 / 16 : ℝ) := (gapPoly_le h1 hB hV ch ⟨m, hm⟩ a hj i.val).trans hP
  refine ⟨1 / (2 * K + 2) * √(mL : ℝ) + X * (least i : ℝ) ^ (1 / 16 : ℝ), by positivity, coef_bound hK
    (by linarith) ?_ hm1 hX, ?_⟩
  · exact one_div_le_one_div_of_le (by positivity) (by linarith)
  · rw [floorThr_add_gapErr hm hj hcl]
    congr 1
    rw [hXd]
    ring

end Fields

section Assembly

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K p : ℕ} {R : WithTop ℝ} {U : Usage C M} {E : FitData U p}

/-- The energy checks of a prefix bound the energy of the degree the chain of any test needs by `ν^(1/16)`. -/
lemma energy_cap {ch : Chains E K R} {i : Region U K R} {d : ℕ → ℕ} {s₁ : ℕ} (hs : 1 ≤ s₁) (hν : 1 ≤ (least i : ℝ)) {m : ℕ}
    (hm : m < K + 1) (a : Fin 5) (n' : ℕ) (e : StageSeed i n')
    (hEn : EnergyOk (energyChecks ch d (16 * s₁) (32 * s₁) ((least i : ℝ) ^ (2 * s₁))) n' (⟨i, e⟩ : Sample U K R n')) :
    emp (⟨i, e⟩ : Sample U K R n') (U.skeleton.outputClass n')
      (energy U (U.skeleton.outputClass n') (d n' * ((ch.pkg m hm).r a (n' + 1) + 1))) ≤ (least i : ℝ) ^ (1 / 16 : ℝ) := by
  have hν0 : 0 < (least i : ℝ) := by linarith
  have hT0 : 0 ≤ (least i : ℝ) ^ (1 / 16 : ℝ) := Real.rpow_nonneg hν0.le _
  have hmem : (d n' * ((ch.pkg m hm).r a (n' + 1) + 1) * (32 * s₁), (least i : ℝ) ^ (2 * s₁)) ∈
      energyChecks ch d (16 * s₁) (32 * s₁) ((least i : ℝ) ^ (2 * s₁)) n' :=
    mem_union_right _ (mem_image.mpr ⟨(⟨m, hm⟩, a), mem_univ _, rfl⟩)
  have hJ := emp_energy_pow_le (⟨i, e⟩ : Sample U K R n') (U.skeleton.outputClass n')
    (d n' * ((ch.pkg m hm).r a (n' + 1) + 1)) (32 * s₁)
  refine le_of_pow_le_pow_left₀ (n := 32 * s₁) (by omega) hT0 (hJ.trans ((hEn _ hmem).trans_eq ?_))
  rw [← Real.rpow_natCast ((least i : ℝ) ^ (1 / 16 : ℝ)) (32 * s₁), ← Real.rpow_mul hν0.le,
    ← Real.rpow_natCast (least i : ℝ) (2 * s₁)]
  congr 1
  push_cast
  ring

/-- The checks `Ens` of a prefix bound the energy at the degree every chain needs by `ν^(1/16)`. -/
def EnergyCap (ch : Chains E K R) (d : ℕ → ℕ) (i : Region U K R) (Ens : ℕ → Finset (ℕ × ℝ)) : Prop :=
  ∀ m (hm : m < K + 1) (a : Fin 5) (k : ℕ) (e : StageSeed i k), EnergyOk Ens k (⟨i, e⟩ : Sample U K R k) →
    emp (⟨i, e⟩ : Sample U K R k) (U.skeleton.outputClass k)
      (energy U (U.skeleton.outputClass k) (d k * ((ch.pkg m hm).r a (k + 1) + 1))) ≤ (least i : ℝ) ^ (1 / 16 : ℝ)

/-- The facts of `ChkSetup` at `ε = ν^(-3/8)` follow from the polynomial bound `ν^(1/16)` on the step and gap constants. -/
theorem chkSetup_of_poly (h : Admissible U K) (htt : ∀ j < K, Link U j (E.tt j)) (h1 : ∀ n, 1 ≤ E.ρ n)
    (hB : ∀ j, 0 < E.B j) {V : ℕ → ℝ} {d : ℕ → ℕ} (hd : ∀ j, 1 ≤ d j) (hV : ∀ j, 0 ≤ V j)
    (hv : ∀ j < K, ∀ u, |feature U j (E.tt j) u| ≤ V j * (1 + ‖u‖)^(d j)) (ch : Chains E K R) (i : Region U K R)
    (hρ : size U K i.val ≤ E.ρ i.val) {s₁ mL : ℕ} (hs : 1 ≤ s₁) (hν : 1 ≤ (least i : ℝ))
    (hP : polyBound ch V i.val ≤ (least i : ℝ) ^ (1 / 16 : ℝ)) (hm1 : (mL : ℝ) ≤ (least i : ℝ) ^ (1 / 4 : ℝ)) :
    ChkSetup ch i ((least i : ℝ) ^ (-(3 / 8) : ℝ)) (floorThr E.cls i (1 / (2 * K + 2)) mL)
      (gapErr ch i V ((least i : ℝ) ^ (1 / 16 : ℝ)))
      (EnergyOk (energyChecks ch d (16 * s₁) (32 * s₁) ((least i : ℝ) ^ (2 * s₁)))) := by
  set ν : ℝ := (least i : ℝ) with hνd
  have hν0 : 0 < ν := by linarith
  have hρ1 := h1 i.val
  have hρ0 : 0 < E.ρ i.val := by linarith
  have hε0 : 0 ≤ ν ^ (-(3 / 8) : ℝ) := Real.rpow_nonneg hν0.le _
  have hη : 0 ≤ 1 / (2 * (K : ℝ) + 2) := by positivity
  have hT0 : 0 ≤ ν ^ (1 / 16 : ℝ) := Real.rpow_nonneg hν0.le _
  have hstep (k : ℕ) (hk : k < K) : stepPoly ch ⟨k, hk⟩ i.val ≤ ν ^ (1 / 16 : ℝ) :=
    (stepPoly_le h1 hB hV ch ⟨k, hk⟩ i.val).trans hP
  have hgap (m : ℕ) (hm : m < K + 1) (a : Fin 5) (j : ℕ) (hj : j < m) : gapPoly ch V ⟨m, hm⟩ a j i.val ≤ ν ^ (1 / 16 : ℝ) :=
    (gapPoly_le h1 hB hV ch ⟨m, hm⟩ a hj i.val).trans hP
  have hεν : ν ^ (1 / 16 : ℝ) * ν ^ (-(3 / 8) : ℝ) ≤ 1 := by
    rw [← Real.rpow_add hν0]
    exact Real.rpow_le_one_of_one_le_of_nonpos hν (by norm_num)
  have hlev (k : ℕ) (hk : k < K) : E.B k * E.ρ i.val ^ E.c k * ν ^ (-(3 / 8) : ℝ) ≤ 1 / (2 * E.ρ i.val) ∧
      2 * E.ρ i.val * √(E.B k * E.ρ i.val ^ E.c k) / √(width i (U.skeleton.outputClass k)) ≤ 1 / 2 := by
    have hs := hstep k hk
    have hBk := hB k
    have hsm := (ch.pkg k (Nat.lt_succ_of_lt hk)).sm_nonneg
    have ha : 0 ≤ E.B k * E.ρ i.val ^ E.c k := by positivity
    have e1 : 2 * E.ρ i.val * (E.B k * E.ρ i.val ^ E.c k) ≤ ν ^ (1 / 16 : ℝ) := by
      refine le_trans ?_ hs
      unfold stepPoly
      have : 0 ≤ (ch.pkg k (Nat.lt_succ_of_lt hk)).Bsm * E.ρ i.val ^ (ch.pkg k (Nat.lt_succ_of_lt hk)).csm := by positivity
      have : 0 ≤ 4 * E.ρ i.val * √(E.B k * E.ρ i.val ^ E.c k) := by positivity
      linarith
    have e2 : 4 * E.ρ i.val * √(E.B k * E.ρ i.val ^ E.c k) ≤ ν ^ (1 / 16 : ℝ) := by
      refine le_trans ?_ hs
      unfold stepPoly
      have : 0 ≤ (ch.pkg k (Nat.lt_succ_of_lt hk)).Bsm * E.ρ i.val ^ (ch.pkg k (Nat.lt_succ_of_lt hk)).csm := by positivity
      have : 0 ≤ 2 * E.ρ i.val * (E.B k * E.ρ i.val ^ E.c k) := by positivity
      linarith
    constructor
    · rw [le_div_iff₀ (by positivity)]
      calc E.B k * E.ρ i.val ^ E.c k * ν ^ (-(3 / 8) : ℝ) * (2 * E.ρ i.val)
          = 2 * E.ρ i.val * (E.B k * E.ρ i.val ^ E.c k) * ν ^ (-(3 / 8) : ℝ) := by ring
        _ ≤ ν ^ (1 / 16 : ℝ) * ν ^ (-(3 / 8) : ℝ) := mul_le_mul_of_nonneg_right e1 hε0
        _ ≤ 1 := hεν
    · have hw : √ν ≤ √(width i (U.skeleton.outputClass k) : ℝ) :=
        Real.sqrt_le_sqrt (Nat.cast_le.mpr (minDim_le _ _))
      have hsq : ν ^ (1 / 16 : ℝ) ≤ √ν := by
        rw [sqrt_rpow]
        exact Real.rpow_le_rpow_of_exponent_le hν (by norm_num)
      rw [div_le_iff₀ (Real.sqrt_pos.mpr (width_pos i _))]
      nlinarith
  have hKpos (m j : ℕ) (hm : m < K + 1) (hj : j < m) : 0 < K :=
    (Nat.zero_le j).trans_lt (hj.trans_le (Nat.lt_succ_iff.mp hm))
  have hterm (m : ℕ) (hm : m < K + 1) (a : Fin 5) (j : ℕ) (hj : j < m) :
      floorThr E.cls i (1 / (2 * K + 2)) mL m a j + gapErr ch i V (ν ^ (1 / 16 : ℝ)) m a j ≤ ν ^ (-(3 / 8) : ℝ) / K := by
    by_cases hcl : testClass U E.cls m a = U.skeleton.outputClass j
    · obtain ⟨c, hc0, hc, e⟩ := floor_gap_coef h1 hB hV ch i hν hP hm1 hm hj hcl
      rw [e]
      exact coef_div_le (hKpos m j hm hj) hν0 (Nat.cast_le.mpr (minDim_le _ _)) hc0 hc
    · simp only [floorThr, gapErr, hcl, and_false, ite_false, dite_false, add_zero]
      exact div_nonneg hε0 (Nat.cast_nonneg _)
  refine ⟨hε0, fun k hk => ?_, fun m a j => ?_, fun m hm => ⟨fun a _ => ?_, ?_⟩, ⟨hρ1, hρ⟩, hlev, ?_⟩
  · have hs := hstep k hk
    have hsm := (ch.pkg k (Nat.lt_succ_of_lt hk)).sm_nonneg
    have e1 : (ch.pkg k (Nat.lt_succ_of_lt hk)).Bsm * E.ρ i.val ^ (ch.pkg k (Nat.lt_succ_of_lt hk)).csm ≤ ν ^ (1 / 16 : ℝ) := by
      refine le_trans ?_ hs
      unfold stepPoly
      have := hB k
      have : 0 ≤ 2 * E.ρ i.val * (E.B k * E.ρ i.val ^ E.c k) := by positivity
      have : 0 ≤ 4 * E.ρ i.val * √(E.B k * E.ρ i.val ^ E.c k) := by positivity
      linarith
    calc ν ^ (-(3 / 8) : ℝ) * ((ch.pkg k (Nat.lt_succ_of_lt hk)).Bsm * E.ρ i.val ^ (ch.pkg k (Nat.lt_succ_of_lt hk)).csm)
        ≤ ν ^ (-(3 / 8) : ℝ) * ν ^ (1 / 16 : ℝ) := mul_le_mul_of_nonneg_left e1 hε0
      _ ≤ 1 := by
        rw [mul_comm]
        exact hεν
  · exact add_nonneg (by unfold floorThr; split_ifs <;> positivity) (gapErr_nonneg h1 hB hV ch i hT0 m a j)
  · exact sum_le_of_term hm hε0 fun j hj => hterm m (Nat.lt_succ_of_le hm) a j (mem_range.mp hj)
  · rw [mul_sum]
    refine sum_le_of_term hm (mul_nonneg hε0 (floor_pos _ _).le) fun j hj => ?_
    have hj' := mem_range.mp hj
    by_cases hcl : testClass U E.cls m 3 = U.skeleton.outputClass j
    · obtain ⟨c, hc0, hc, e⟩ := floor_gap_coef h1 hB hV ch i hν hP hm1 (Nat.lt_succ_of_le hm) hj' hcl
      have hw : width i (U.skeleton.outputClass j) = width i (U.skeleton.inputClass m) := by
        rw [← hcl]
        rfl
      rw [e, hw, edgeRatio_mul_div_sqrt]
      have hl : 0 < √ν := Real.sqrt_pos.mpr hν0
      have hfs := (floor_pos i (U.skeleton.outputClass m)).le
      calc c * floorScale i (U.skeleton.outputClass m) / √ν
          ≤ ν ^ (1 / 8 : ℝ) / K * floorScale i (U.skeleton.outputClass m) / √ν :=
            div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right hc hfs) hl.le
        _ = ν ^ (1 / 8 : ℝ) / √ν * floorScale i (U.skeleton.outputClass m) / K := by ring
        _ = _ := by rw [eight_div_sqrt hν0]
    · simp only [floorThr, gapErr, hcl, and_false, ite_false, dite_false, add_zero, mul_zero]
      exact div_nonneg (mul_nonneg hε0 (floor_pos _ _).le) (Nat.cast_nonneg _)
  · intro m hm a n' hn' hcl e hEn hdd hr z hz
    have hD := energy_cap hs hν hm a n' e hEn
    have := gap_of_energy h htt hd hV hv hB hρ hρ1 (fun j hj => (hlev j hj).1) (fun j hj => (hlev j hj).2)
      (fun _ _ _ => ν ^ (1 / 16 : ℝ)) hm a hn' hcl hD hdd hr hz
    rw [gapErr, dif_pos ⟨hm, hn', hcl⟩]
    exact this

end Assembly

section Rates

open Programs.Measurable


/-- The constant of the stopped moment of degrees up to `H`, after `K` steps. -/
def momCap (α : ℝ) (δ K H : ℕ) : ℝ := ((1 + α + α ^ 2) ^ (δ ^ K * H) * gaussCap (δ ^ K * H)) ^ K

/-- The constant of the raw moment of order `R` of a test of degree up to `rm`. -/
def rawCap (α : ℝ) (R rm : ℕ) : ℝ := (1 + α + α ^ 2) ^ (R * (rm + 1)) * gaussCap (R * rm)

lemma boundedCost_nonneg (p r : ℕ) : 0 ≤ boundedCost p r := by
  unfold boundedCost
  positivity

lemma tailCost_nonneg (p : ℕ) : 0 ≤ tailCost p := by
  unfold tailCost
  positivity

lemma momCap_nonneg {α : ℝ} (hα : 0 ≤ α) (δ K H : ℕ) : 0 ≤ momCap α δ K H := by
  unfold momCap
  have := gaussCap_one_le (δ ^ K * H)
  positivity

lemma rawCap_nonneg {α : ℝ} (hα : 0 ≤ α) (R rm : ℕ) : 0 ≤ rawCap α R rm := by
  unfold rawCap
  have := gaussCap_one_le (R * rm)
  positivity

/-- The stopped moment of degree `h ≤ H` after `k ≤ K` steps is at most `momCap` times a power of the size. -/
lemma momConst_rate {a V S : ℕ → ℝ} {d : ℕ → ℕ} {ρ α : ℝ} {c δ K k h H : ℕ} (hρ : 1 ≤ ρ) (hα : 0 ≤ α)
    (hδ : 1 ≤ δ) (hj : ∀ j < K, (0 ≤ a j ∧ a j ≤ α * ρ ^ c) ∧ (0 ≤ V j ∧ V j ≤ α * ρ ^ c) ∧
      (0 ≤ S j ∧ S j ≤ α * ρ ^ c) ∧ 1 ≤ d j ∧ d j ≤ δ) (hk : k ≤ K) (hh : h ≤ H) :
    momConst a V S d k h ≤ momCap α δ K H * ρ ^ (2 * c * δ ^ K * K * H) := by
  refine (momConst_pow_le hρ hα k (fun j hj' => hj j (hj'.trans_le hk)) h).trans ?_
  have hX : 1 ≤ 1 + α + α ^ 2 := by nlinarith [sq_nonneg α]
  have e1 : δ ^ k * h ≤ δ ^ K * H := Nat.mul_le_mul (Nat.pow_le_pow_right hδ hk) hh
  have hA : ((1 + α + α ^ 2) ^ (δ ^ k * h) * gaussCap (δ ^ k * h)) ^ k ≤ momCap α δ K H :=
    (pow_le_pow_left₀ (by
        have := gaussCap_one_le (δ ^ k * h)
        positivity)
      (mul_le_mul (pow_le_pow_right₀ hX e1) (gaussCap_mono e1) (by linarith [gaussCap_one_le (δ ^ k * h)])
        (by positivity)) k).trans
      (pow_le_pow_right₀ (one_le_mul_of_one_le_of_one_le (one_le_pow₀ hX) (gaussCap_one_le _)) hk)
  exact mul_le_mul hA (pow_le_pow_right₀ hρ (Nat.mul_le_mul (Nat.mul_le_mul (Nat.mul_le_mul le_rfl
    (Nat.pow_le_pow_right hδ hk)) hk) hh)) (by positivity) (momCap_nonneg hα δ K H)

/-- A raw moment of controlled constants is at most `rawCap` times a power of the size. -/
lemma rawMoment_rate {A a V S ρ α : ℝ} {c q R rm : ℕ} (hρ : 1 ≤ ρ) (hα : 0 ≤ α) (hA : 0 ≤ A ∧ A ≤ α * ρ ^ c)
    (ha : 0 ≤ a ∧ a ≤ α * ρ ^ c) (hV : 0 ≤ V ∧ V ≤ α * ρ ^ c) (hS : 0 ≤ S ∧ S ≤ α * ρ ^ c) (hq : q ≤ rm) :
    rawMoment A a V S q R ≤ rawCap α R rm * ρ ^ (2 * c * (R * (rm + 1))) := by
  have hρ0 : 0 ≤ ρ := by linarith
  have h1 : 1 ≤ ρ ^ c := one_le_pow₀ hρ
  have h2 : ρ ^ c ≤ ρ ^ (2 * c) := pow_le_pow_right₀ hρ (by omega)
  have h3 : ρ ^ c * ρ ^ c = ρ ^ (2 * c) := by
    rw [← pow_add]
    ring_nf
  have hX : 1 ≤ 1 + α + α ^ 2 := by nlinarith [sq_nonneg α]
  have hY1 : 1 ≤ (1 + α + α ^ 2) * ρ ^ (2 * c) := one_le_mul_of_one_le_of_one_le hX (h1.trans h2)
  have hAY : A ≤ (1 + α + α ^ 2) * ρ ^ (2 * c) := by
    nlinarith [mul_le_mul_of_nonneg_left h2 hα, h1.trans h2, hA.2, sq_nonneg α, mul_nonneg hα (sq_nonneg α)]
  have hbY : 1 + a * V + S ≤ (1 + α + α ^ 2) * ρ ^ (2 * c) := by
    have hp : a * V ≤ α ^ 2 * ρ ^ (2 * c) := by
      calc a * V ≤ (α * ρ ^ c) * (α * ρ ^ c) := mul_le_mul ha.2 hV.2 hV.1 (by positivity)
        _ = α ^ 2 * ρ ^ (2 * c) := by
          rw [← h3]
          ring
    nlinarith [mul_le_mul_of_nonneg_left h2 hα, h1.trans h2, hS.2]
  have hb0 : 0 ≤ 1 + a * V + S := by
    have := ha.1
    have := hV.1
    have := hS.1
    positivity
  have hg := gaussCap_ge (h := R * q) (N := R * rm) (Nat.mul_le_mul le_rfl hq)
  have hg0 := gauss_moment_nonneg (R * q)
  unfold rawMoment rawCap
  calc A ^ R * (1 + a * V + S) ^ (R * q) * gaussAbsMoment (R * q)
      ≤ ((1 + α + α ^ 2) * ρ ^ (2 * c)) ^ R * ((1 + α + α ^ 2) * ρ ^ (2 * c)) ^ (R * rm) * gaussCap (R * rm) := by
        refine mul_le_mul (mul_le_mul (pow_le_pow_left₀ hA.1 hAY R) ((pow_le_pow_left₀ hb0 hbY _).trans
          (pow_le_pow_right₀ hY1 (Nat.mul_le_mul le_rfl hq))) (by positivity) (by positivity)) (by linarith)
          hg0 (by positivity)
    _ = _ := by
        rw [← pow_add, mul_pow, ← pow_mul, show R + R * rm = R * (rm + 1) by ring]
        ring

/-- The Markov rate: a quantity at most `Cm y` with `y ≤ ν^s₁`, over `ν^(2 s₁)`. -/
lemma markov_arith {ν x Cm y : ℝ} {s₁ : ℕ} (hν : 1 ≤ ν) (hCm : 0 ≤ Cm) (hx : x ≤ Cm * y) (hy : y ≤ ν ^ s₁) :
    x / ν ^ (2 * s₁) ≤ Cm / ν ^ s₁ := by
  have hp : 0 < ν ^ s₁ := by positivity
  rw [div_le_div_iff₀ (by positivity) hp]
  calc x * ν ^ s₁ ≤ Cm * ν ^ s₁ * ν ^ s₁ := mul_le_mul_of_nonneg_right (hx.trans (mul_le_mul_of_nonneg_left hy hCm)) hp.le
    _ = Cm * ν ^ (2 * s₁) := by
        rw [two_mul, pow_add]
        ring

/-- The floor-bound rate: the bounded cost and the tail cost over `mL^(16 s₁)`, with `mL ≥ ν^(1/4) / 2`. -/
lemma floor_arith {ν D₁ D₂ y : ℝ} {s₁ mL : ℕ} (hν : 1 ≤ ν) (hmL : ν ^ (1 / 4 : ℝ) ≤ 2 * mL) (hD₁ : 0 ≤ D₁)
    (hD₂ : 0 ≤ D₂) (hy : y ≤ ν ^ s₁) :
    (D₁ + D₂ * y * ν ^ (2 * s₁)) / (mL : ℝ) ^ (16 * s₁) ≤ 2 ^ (16 * s₁) * (D₁ + D₂) / ν ^ s₁ := by
  have hν0 : 0 < ν := by linarith
  have hm : ν ^ (4 * s₁) ≤ 2 ^ (16 * s₁) * (mL : ℝ) ^ (16 * s₁) := by
    have h1 := pow_le_pow_left₀ (Real.rpow_nonneg hν0.le _) hmL (16 * s₁)
    have e : (ν ^ (1 / 4 : ℝ)) ^ (16 * s₁) = ν ^ (4 * s₁) := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hν0.le, ← Real.rpow_natCast ν (4 * s₁)]
      congr 1
      push_cast
      ring
    rw [e, mul_pow] at h1
    exact h1
  have hmL1 : 1 ≤ mL := by
    have h1 : (1 : ℝ) ≤ ν ^ (1 / 4 : ℝ) := Real.one_le_rpow hν (by norm_num)
    have : (1 : ℝ) ≤ 2 * mL := h1.trans hmL
    by_contra hc
    have : mL = 0 := by omega
    simp [this] at *
    linarith
  have hmp : 0 < (mL : ℝ) ^ (16 * s₁) := by positivity
  rw [div_le_div_iff₀ hmp (by positivity)]
  have h4 : ν ^ s₁ ≤ ν ^ (4 * s₁) := pow_le_pow_right₀ hν (by omega)
  have e4 : ν ^ s₁ * ν ^ (2 * s₁) * ν ^ s₁ = ν ^ (4 * s₁) := by
    rw [← pow_add, ← pow_add]
    ring_nf
  calc (D₁ + D₂ * y * ν ^ (2 * s₁)) * ν ^ s₁ = D₁ * ν ^ s₁ + D₂ * y * ν ^ (2 * s₁) * ν ^ s₁ := by ring
    _ ≤ D₁ * ν ^ (4 * s₁) + D₂ * ν ^ (4 * s₁) := by
        refine add_le_add (mul_le_mul_of_nonneg_left h4 hD₁) ?_
        rw [← e4]
        calc D₂ * y * ν ^ (2 * s₁) * ν ^ s₁ ≤ D₂ * ν ^ s₁ * ν ^ (2 * s₁) * ν ^ s₁ := by gcongr
          _ = _ := by ring
    _ = (D₁ + D₂) * ν ^ (4 * s₁) := by ring
    _ ≤ (D₁ + D₂) * (2 ^ (16 * s₁) * (mL : ℝ) ^ (16 * s₁)) := mul_le_mul_of_nonneg_left hm (by linarith)
    _ = _ := by ring

/-- The bound of the local-floor probabilities at moment order `16 s₁` and floor `η = 1 / (2 K + 2)`, over `ν^s₁`. -/
def floorCap (p K s₁ : ℕ) (α : ℝ) (rm : ℕ) : ℝ :=
  2 ^ (16 * s₁) * (boundedCost p (2 * (16 * s₁)) / (1 / (2 * (K : ℝ) + 2)) ^ (4 * (16 * s₁)) +
    tailCost p * rawCap α (4 * (16 * s₁) + 4) rm / (1 / (2 * (K : ℝ) + 2)) ^ 2)

/-- The constant of the failure rate `failConst / ν^s₁` of the good event. -/
def failConst (p K s₁ : ℕ) (α : ℝ) (δ rm : ℕ) : ℝ :=
  recConst K * (((K + 1) * 10 : ℕ) * momCap α δ K ((64 * s₁ + 4) * (δ * (rm + 1))) +
    ((K + 1) * 5 : ℕ) * floorCap p K s₁ α rm)

end Rates

section Probability

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K p : ℕ} {R : WithTop ℝ} {U : Usage C M} {E : FitData U p}

/-- The good event fails with probability at most `failConst / ν^s₁`, given uniform constants and size powers below `ν^s₁`. -/
theorem chk_prob_rate (h : Admissible U K) (htt : ∀ j < K, Link U j (E.tt j)) (h1 : ∀ n, 1 ≤ E.ρ n)
    (hB : ∀ j, 0 < E.B j) {V : ℕ → ℝ} {d : ℕ → ℕ} (hd : ∀ j, 1 ≤ d j) (hV : ∀ j, 0 ≤ V j)
    (hv : ∀ j < K, ∀ u, |feature U j (E.tt j) u| ≤ V j * (1 + ‖u‖)^(d j)) (ch : Chains E K R) (i : Region U K R)
    (hρ : size U K i.val ≤ E.ρ i.val) (hpoly : ∀ k < K, PolyMoments (laws U K R k i)) {s₁ mL : ℕ} (hs : 1 ≤ s₁)
    (hν : 1 ≤ (least i : ℝ)) (hP : polyBound ch V i.val ≤ (least i : ℝ) ^ (1 / 16 : ℝ))
    (hm1 : (mL : ℝ) ≤ (least i : ℝ) ^ (1 / 4 : ℝ)) (hm2 : (least i : ℝ) ^ (1 / 4 : ℝ) ≤ 2 * mL) {α : ℝ} {c δ rm : ℕ}
    (hα : 0 ≤ α) (hδ : 1 ≤ δ)
    (hu : ∀ j < K, E.B j * E.ρ i.val ^ E.c j ≤ α * E.ρ i.val ^ c ∧ V j ≤ α * E.ρ i.val ^ c ∧ d j ≤ δ)
    (hg : ∀ m : Fin (K + 1), ∀ a, (ch.pkg m m.2).Bg a * E.ρ i.val ^ (ch.pkg m m.2).cg a ≤ α * E.ρ i.val ^ c)
    (hr : ∀ m : Fin (K + 1), ∀ a, ∀ j ≤ K, (ch.pkg m m.2).r a j ≤ rm)
    (hsl₁ : E.ρ i.val ^ (2 * c * δ ^ K * K * ((64 * s₁ + 4) * (δ * (rm + 1)))) ≤ (least i : ℝ) ^ s₁)
    (hsl₂ : E.ρ i.val ^ (2 * c * ((4 * (16 * s₁) + 4) * (rm + 1))) ≤ (least i : ℝ) ^ s₁) :
    seedLaw i K (ChkSet i ch (floorThr E.cls i (1 / (2 * K + 2)) mL)
      (EnergyOk (energyChecks ch d (16 * s₁) (32 * s₁) ((least i : ℝ) ^ (2 * s₁)))) K)ᶜ ≤
      ENNReal.ofReal (failConst p K s₁ α δ rm / (least i : ℝ) ^ s₁) := by
  set ν : ℝ := (least i : ℝ) with hνd
  have hν0 : 0 < ν := by linarith
  have hρ1 := h1 i.val
  have hρ0 : 0 < E.ρ i.val := by linarith
  have hη : 0 < 1 / (2 * (K : ℝ) + 2) := by positivity
  have hmL : 0 < mL := by
    have h14 : (1 : ℝ) ≤ ν ^ (1 / 4 : ℝ) := Real.one_le_rpow hν (by norm_num)
    have : (1 : ℝ) ≤ 2 * mL := h14.trans hm2
    by_contra hc
    have h0 : mL = 0 := by omega
    rw [h0] at this
    norm_num at this
  have S := chkSetup_of_poly h htt h1 hB hd hV hv ch i hρ hs hν hP hm1
  have hbc := boundedCost_nonneg p (2 * (16 * s₁))
  have htc := tailCost_nonneg p
  have hrc := rawCap_nonneg hα (4 * (16 * s₁) + 4) rm
  have hmc := momCap_nonneg hα δ K ((64 * s₁ + 4) * (δ * (rm + 1)))
  have hcE : ∀ k < K, ∀ pr ∈ energyChecks ch d (16 * s₁) (32 * s₁) (ν ^ (2 * s₁)) k,
      ENNReal.ofReal (momConst (fun j => E.B j * E.ρ i.val ^ E.c j) V (fun j => E.B j * E.ρ i.val ^ E.c j) d k pr.1 /
        pr.2) ≤ ENNReal.ofReal (momCap α δ K ((64 * s₁ + 4) * (δ * (rm + 1))) / ν ^ s₁) := by
    intro k hk pr hpr
    have hdk : d k ≤ δ := (hu k hk).2.2
    obtain ⟨h2, hle⟩ : pr.2 = ν ^ (2 * s₁) ∧ pr.1 ≤ (64 * s₁ + 4) * (δ * (rm + 1)) := by
      rcases mem_union.mp hpr with hpr | hpr
      · obtain ⟨ma, -, rfl⟩ := mem_image.mp hpr
        refine ⟨rfl, ?_⟩
        have := hr ma.1 ma.2 (k + 1) hk
        calc (4 * (16 * s₁) + 4) * d k * (ch.pkg ma.1 ma.1.2).r ma.2 (k + 1) ≤ (64 * s₁ + 4) * δ * (rm + 1) :=
              Nat.mul_le_mul (Nat.mul_le_mul (by omega) hdk) (by omega)
          _ = _ := by ring
      · obtain ⟨ma, -, rfl⟩ := mem_image.mp hpr
        refine ⟨rfl, ?_⟩
        have := hr ma.1 ma.2 (k + 1) hk
        calc d k * ((ch.pkg ma.1 ma.1.2).r ma.2 (k + 1) + 1) * (32 * s₁) ≤ δ * (rm + 1) * (64 * s₁ + 4) :=
              Nat.mul_le_mul (Nat.mul_le_mul hdk (by omega)) (by omega)
          _ = _ := by ring
    rw [h2]
    refine ENNReal.ofReal_le_ofReal (markov_arith hν hmc ?_ hsl₁)
    exact momConst_rate hρ1 hα hδ (fun j hj => ⟨⟨mul_nonneg (hB j).le (pow_nonneg hρ0.le _), (hu j hj).1⟩,
      ⟨hV j, (hu j hj).2.1⟩, ⟨mul_nonneg (hB j).le (pow_nonneg hρ0.le _), (hu j hj).1⟩, hd j, (hu j hj).2.2⟩)
      hk.le hle
  have hcB : ∀ k < K, ∀ (m : Fin (K + 1)) (a : Fin 5), floorBound p (16 * s₁) mL (1 / (2 * K + 2))
      ((ch.pkg m m.2).Bg a * E.ρ i.val ^ (ch.pkg m m.2).cg a) (E.B k * E.ρ i.val ^ E.c k) (V k)
      (E.B k * E.ρ i.val ^ E.c k) (ν ^ (2 * s₁)) ((ch.pkg m m.2).r a (k + 1)) ≤
      ENNReal.ofReal (floorCap p K s₁ α rm / ν ^ s₁) := by
    intro k hk m a
    unfold floorBound
    refine ENNReal.ofReal_le_ofReal ?_
    have hak : 0 ≤ E.B k * E.ρ i.val ^ E.c k := mul_nonneg (hB k).le (pow_nonneg hρ0.le _)
    have hraw := rawMoment_rate (c := c) (R := 4 * (16 * s₁) + 4) hρ1 hα
      ⟨mul_nonneg ((ch.pkg m m.2).g_nonneg a) (pow_nonneg hρ0.le _), hg m a⟩ ⟨hak, (hu k hk).1⟩
      ⟨hV k, (hu k hk).2.1⟩ ⟨hak, (hu k hk).1⟩ (hr m a (k + 1) hk)
    set y := E.ρ i.val ^ (2 * c * ((4 * (16 * s₁) + 4) * (rm + 1))) with hy
    have hy0 : 0 ≤ y := by positivity
    have hT0 : 0 ≤ ν ^ (2 * s₁) := by positivity
    have hη2 : 0 < (1 / (2 * (K : ℝ) + 2)) ^ 2 := by positivity
    have hD1 : 0 ≤ boundedCost p (2 * (16 * s₁)) / (1 / (2 * (K : ℝ) + 2)) ^ (4 * (16 * s₁)) := by positivity
    have hD2 : 0 ≤ tailCost p * rawCap α (4 * (16 * s₁) + 4) rm / (1 / (2 * (K : ℝ) + 2)) ^ 2 := by positivity
    have hnum : tailCost p * (rawMoment ((ch.pkg m m.2).Bg a * E.ρ i.val ^ (ch.pkg m m.2).cg a)
        (E.B k * E.ρ i.val ^ E.c k) (V k) (E.B k * E.ρ i.val ^ E.c k) ((ch.pkg m m.2).r a (k + 1)) (4 * (16 * s₁) + 4) *
        ν ^ (2 * s₁)) / (1 / (2 * (K : ℝ) + 2)) ^ 2 ≤
        tailCost p * rawCap α (4 * (16 * s₁) + 4) rm / (1 / (2 * (K : ℝ) + 2)) ^ 2 * y * ν ^ (2 * s₁) := by
      calc _ ≤ tailCost p * (rawCap α (4 * (16 * s₁) + 4) rm * y * ν ^ (2 * s₁)) / (1 / (2 * (K : ℝ) + 2)) ^ 2 := by
            gcongr
        _ = _ := by ring
    calc _ ≤ (boundedCost p (2 * (16 * s₁)) / (1 / (2 * (K : ℝ) + 2)) ^ (4 * (16 * s₁)) +
          tailCost p * rawCap α (4 * (16 * s₁) + 4) rm / (1 / (2 * (K : ℝ) + 2)) ^ 2 * y * ν ^ (2 * s₁)) /
          (mL : ℝ) ^ (16 * s₁) := by
          gcongr
      _ ≤ 2 ^ (16 * s₁) * (boundedCost p (2 * (16 * s₁)) / (1 / (2 * (K : ℝ) + 2)) ^ (4 * (16 * s₁)) +
          tailCost p * rawCap α (4 * (16 * s₁) + 4) rm / (1 / (2 * (K : ℝ) + 2)) ^ 2) / ν ^ s₁ :=
          floor_arith hν hm2 hD1 hD2 hsl₂
      _ = _ := by
          unfold floorCap
          ring
  have hbN : ∀ k < K, ∀ e ∈ ChkSet i ch (floorThr E.cls i (1 / (2 * K + 2)) mL)
      (EnergyOk (energyChecks ch d (16 * s₁) (32 * s₁) (ν ^ (2 * s₁)))) k ∩
      PreSet i (EnergyOk (energyChecks ch d (16 * s₁) (32 * s₁) (ν ^ (2 * s₁)))) E k,
      stdPi (Width i.val) {z | snocCol (e, z) ∈ {e : StageSeed i (k + 1) | NoBad ch
        (floorThr E.cls i (1 / (2 * K + 2)) mL) (⟨i, e⟩ : Sample U K R (k + 1))}ᶜ} ≤
      ((K + 1 : ℕ) : ℝ≥0∞) * (5 * ENNReal.ofReal (floorCap p K s₁ α rm / ν ^ s₁)) := by
    intro k hk e he
    obtain ⟨hc, hEn, hdd⟩ := he
    obtain ⟨hr', hl'⟩ := chk_record h htt S k hk.le e hc
    refine (noBad_prob h htt S hk hc hdd (hd k) (hV k) (hv k hk) (fun _ _ => 16 * s₁) hmL
      (fun _ _ => 1 / (2 * (K : ℝ) + 2)) (fun _ _ => hη) (fun m a hkm hcl => by
        simp only [floorThr, if_pos (And.intro hkm hcl)]) (fun _ _ => ν ^ (2 * s₁))
      (fun m a _ _ => hEn _ (mem_union_left _ (mem_image.mpr ⟨(m, a), mem_univ _, rfl⟩))) hr' hl').trans ?_
    calc _ ≤ ∑ _m : Fin (K + 1), ∑ _a : Fin 5, ENNReal.ofReal (floorCap p K s₁ α rm / ν ^ s₁) :=
          sum_le_sum fun m _ => sum_le_sum fun a _ => by
            split_ifs
            · exact hcB k hk m a
            · exact bot_le
      _ = _ := by
          simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
          push_cast
          ring
  have hβ : ∀ k < K, ∑ pr ∈ energyChecks ch d (16 * s₁) (32 * s₁) (ν ^ (2 * s₁)) k, ENNReal.ofReal (momConst
      (fun j => E.B j * E.ρ i.val ^ E.c j) V (fun j => E.B j * E.ρ i.val ^ E.c j) d k pr.1 / pr.2) +
      ((K + 1 : ℕ) : ℝ≥0∞) * (5 * ENNReal.ofReal (floorCap p K s₁ α rm / ν ^ s₁)) ≤
      (((K + 1) * 10 : ℕ) : ℝ≥0∞) * ENNReal.ofReal (momCap α δ K ((64 * s₁ + 4) * (δ * (rm + 1))) / ν ^ s₁) +
        ((K + 1 : ℕ) : ℝ≥0∞) * (5 * ENNReal.ofReal (floorCap p K s₁ α rm / ν ^ s₁)) := by
    intro k hk
    refine add_le_add ?_ le_rfl
    have hcard : (energyChecks ch d (16 * s₁) (32 * s₁) (ν ^ (2 * s₁)) k).card ≤ (K + 1) * 10 := by
      refine (card_union_le _ _).trans ?_
      have h4 : ∀ f : Fin (K + 1) × Fin 5 → ℕ × ℝ, ((univ : Finset (Fin (K + 1) × Fin 5)).image f).card ≤ (K + 1) * 5 := fun f =>
        card_image_le.trans (by simp)
      have := add_le_add (h4 fun ma : Fin (K + 1) × Fin 5 => ((4 * (16 * s₁) + 4) * d k *
        (ch.pkg ma.1 ma.1.2).r ma.2 (k + 1), ν ^ (2 * s₁)))
        (h4 fun ma : Fin (K + 1) × Fin 5 => (d k * ((ch.pkg ma.1 ma.1.2).r ma.2 (k + 1) + 1) * (32 * s₁), ν ^ (2 * s₁)))
      omega
    calc _ ≤ ∑ _pr ∈ energyChecks ch d (16 * s₁) (32 * s₁) (ν ^ (2 * s₁)) k,
          ENNReal.ofReal (momCap α δ K ((64 * s₁ + 4) * (δ * (rm + 1))) / ν ^ s₁) := sum_le_sum (hcE k hk)
      _ = _ := by rw [sum_const, nsmul_eq_mul]
      _ ≤ _ := mul_le_mul' (Nat.cast_le.mpr hcard) le_rfl
  have hT : ∀ k, ∀ pr ∈ energyChecks ch d (16 * s₁) (32 * s₁) (ν ^ (2 * s₁)) k, 0 < pr.2 := by
    intro k pr hpr
    rcases mem_union.mp hpr with hpr | hpr
    · obtain ⟨ma, -, rfl⟩ := mem_image.mp hpr
      exact pow_pos hν0 _
    · obtain ⟨ma, -, rfl⟩ := mem_image.mp hpr
      exact pow_pos hν0 _
  refine (chk_fail h htt _ hT S hd hV hv (fun j => (hB j).le) hpoly hbN hβ).trans (le_of_eq ?_)
  have hx : 0 ≤ momCap α δ K ((64 * s₁ + 4) * (δ * (rm + 1))) / ν ^ s₁ := by positivity
  have hy : 0 ≤ floorCap p K s₁ α rm / ν ^ s₁ := by
    unfold floorCap
    positivity
  have e : failConst p K s₁ α δ rm / ν ^ s₁ = recConst K * ((((K + 1) * 10 : ℕ) : ℝ) * (momCap α δ K ((64 * s₁ + 4) *
      (δ * (rm + 1))) / ν ^ s₁) + ((K + 1 : ℕ) : ℝ) * (5 * (floorCap p K s₁ α rm / ν ^ s₁))) := by
    unfold failConst
    push_cast
    ring
  rw [e, ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_add (by positivity) (by positivity),
    ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_mul (Nat.cast_nonneg _),
    ENNReal.ofReal_mul (by norm_num), ENNReal.ofReal_natCast, ENNReal.ofReal_natCast, ENNReal.ofReal_natCast,
    ENNReal.ofReal_ofNat]

end Probability

section Theorem

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K p : ℕ} {R : WithTop ℝ} {U : Usage C M} {E : FitData U p}

lemma failConst_nonneg {α : ℝ} (hα : 0 ≤ α) (p K s₁ δ rm : ℕ) : 0 ≤ failConst p K s₁ α δ rm := by
  have h1 := momCap_nonneg hα δ K ((64 * s₁ + 4) * (δ * (rm + 1)))
  have h2 := rawCap_nonneg hα (4 * (16 * s₁) + 4) rm
  have h3 := boundedCost_nonneg p (2 * (16 * s₁))
  have h4 := tailCost_nonneg p
  unfold failConst floorCap
  positivity

/-- The constants of the steps, features and chains, the step degrees and the chain degrees are uniformly bounded. -/
lemma exists_uniform_consts (h1 : ∀ n, 1 ≤ E.ρ n) (hB : ∀ j, 0 < E.B j) {V : ℕ → ℝ} (hV : ∀ j, 0 ≤ V j)
    {d : ℕ → ℕ} (ch : Chains E K R) :
    ∃ (α : ℝ) (c δ rm : ℕ), 0 ≤ α ∧ 1 ≤ δ ∧
      (∀ n, (∀ j < K, E.B j * E.ρ n ^ E.c j ≤ α * E.ρ n ^ c ∧ V j ≤ α * E.ρ n ^ c) ∧
        ∀ m : Fin (K + 1), ∀ a, (ch.pkg m m.2).Bg a * E.ρ n ^ (ch.pkg m m.2).cg a ≤ α * E.ρ n ^ c) ∧
      (∀ j < K, d j ≤ δ) ∧ ∀ m : Fin (K + 1), ∀ a, ∀ j ≤ K, (ch.pkg m m.2).r a j ≤ rm := by
  have hρ : Ctl E.ρ E.ρ := Ctl.size _ fun n => zero_le_one.trans (h1 n)
  have hc (j : ℕ) : Ctl E.ρ fun n => E.B j * E.ρ n ^ E.c j := (Ctl.const E.ρ (E.B j)).mul h1 (hρ.pow h1 _)
  have hQ : Ctl E.ρ fun n => ∑ j ∈ range K, (E.B j * E.ρ n ^ E.c j + V j) +
      ∑ m : Fin (K + 1), ∑ a : Fin 5, (ch.pkg m m.2).Bg a * E.ρ n ^ (ch.pkg m m.2).cg a :=
    (Ctl.sum h1 _ fun j _ => (hc j).add h1 (Ctl.const E.ρ (V j))).add h1 (Ctl.sum h1 _ fun m _ => Ctl.sum h1 _ fun a _ =>
      (Ctl.const E.ρ _).mul h1 (hρ.pow h1 _))
  obtain ⟨α, c, hα, hb⟩ := hQ
  have hg (m : Fin (K + 1)) (a : Fin 5) (n : PosProfile C) : 0 ≤ (ch.pkg m m.2).Bg a * E.ρ n ^ (ch.pkg m m.2).cg a :=
    mul_nonneg ((ch.pkg m m.2).g_nonneg a) (pow_nonneg (zero_le_one.trans (h1 n)) _)
  have hj (j : ℕ) (n : PosProfile C) : 0 ≤ E.B j * E.ρ n ^ E.c j + V j :=
    add_nonneg (mul_nonneg (hB j).le (pow_nonneg (zero_le_one.trans (h1 n)) _)) (hV j)
  have hS1 (n : PosProfile C) : 0 ≤ ∑ j ∈ range K, (E.B j * E.ρ n ^ E.c j + V j) := sum_nonneg fun j _ => hj j n
  have hS2 (n : PosProfile C) :
      0 ≤ ∑ m : Fin (K + 1), ∑ a : Fin 5, (ch.pkg m m.2).Bg a * E.ρ n ^ (ch.pkg m m.2).cg a :=
    sum_nonneg fun m _ => sum_nonneg fun a _ => hg m a n
  refine ⟨α, c, 1 + ∑ j ∈ range K, d j, ∑ m : Fin (K + 1), ∑ a : Fin 5, ∑ j ∈ range (K + 1), (ch.pkg m m.2).r a j, hα,
    le_add_of_nonneg_right (Nat.zero_le _), fun n => ⟨fun j hjK => ?_, fun m a => ?_⟩, fun j hjK => ?_, fun m a j hjK => ?_⟩
  · have := single_le_sum (f := fun j => E.B j * E.ρ n ^ E.c j + V j) (fun j _ => hj j n) (mem_range.mpr hjK)
    have h2 := (this.trans (le_add_of_nonneg_right (hS2 n))).trans ((le_abs_self _).trans (hb n))
    exact ⟨by linarith [hV j], by linarith [mul_nonneg (hB j).le (pow_nonneg (zero_le_one.trans (h1 n)) (E.c j))]⟩
  · have h3 := single_le_sum (f := fun a : Fin 5 => (ch.pkg m m.2).Bg a * E.ρ n ^ (ch.pkg m m.2).cg a)
      (fun a _ => hg m a n) (mem_univ a)
    have h4 := single_le_sum (f := fun m : Fin (K + 1) => ∑ a : Fin 5, (ch.pkg m m.2).Bg a * E.ρ n ^ (ch.pkg m m.2).cg a)
      (fun m _ => sum_nonneg fun a _ => hg m a n) (mem_univ m)
    exact (h3.trans h4).trans ((le_add_of_nonneg_left (hS1 n)).trans ((le_abs_self _).trans (hb n)))
  · exact le_add_left (single_le_sum (f := d) (fun j _ => Nat.zero_le _) (mem_range.mpr hjK))
  · have h3 := single_le_sum (f := fun j => (ch.pkg m m.2).r a j) (fun j _ => Nat.zero_le _)
      (mem_range.mpr (Nat.lt_succ_of_le hjK))
    have h4 := single_le_sum (f := fun a : Fin 5 => ∑ j ∈ range (K + 1), (ch.pkg m m.2).r a j)
      (fun a _ => Nat.zero_le _) (mem_univ a)
    have h5 := single_le_sum (f := fun m : Fin (K + 1) => ∑ a : Fin 5, ∑ j ∈ range (K + 1), (ch.pkg m m.2).r a j)
      (fun m _ => Nat.zero_le _) (mem_univ m)
    exact h3.trans (h4.trans h5)

/-- With `c₀`, `C₀` independent of `s`: at every profile with `ν ≥ 2` and `ρ^c₀ ≤ √ν / C₀` the `ChkSetup` facts hold at
`ε = ν^(-3/8)`, the energy cap `ν^(1/16)` holds on the checks, and the good event fails with probability at most
`K_s / ν^s`; the feature growth constants `V`, `d` are those of the energy cap. -/
theorem chk_rate (h : Admissible U K) (htt : ∀ j < K, Link U j (E.tt j)) (h1 : ∀ n, 1 ≤ E.ρ n) (hB : ∀ j, 0 < E.B j)
    (hρ : ∀ n, size U K n ≤ E.ρ n) (ch : Chains E K R) :
    ∃ (c₀ : ℕ) (C₀ : ℝ) (V : ℕ → ℝ) (d : ℕ → ℕ), 0 < c₀ ∧ 1 ≤ C₀ ∧ (∀ j, 0 ≤ V j) ∧ (∀ j, 1 ≤ d j) ∧
      (∀ j < K, ∀ u, |feature U j (E.tt j) u| ≤ V j * (1 + ‖u‖) ^ d j) ∧
      ∀ s : ℕ, ∃ Ks : ℝ, ∀ i : Region U K R, 2 ≤ (least i : ℝ) → E.ρ i.val ^ c₀ ≤ √(least i : ℝ) / C₀ →
        ∃ (thr ε' : ℕ → Fin 5 → ℕ → ℝ) (Ens : ℕ → Finset (ℕ × ℝ)),
          ChkSetup ch i ((least i : ℝ) ^ (-(3 / 8) : ℝ)) thr ε' (EnergyOk Ens) ∧
          seedLaw i K (ChkSet i ch thr (EnergyOk Ens) K)ᶜ ≤ ENNReal.ofReal (Ks / (least i : ℝ) ^ s) ∧
          EnergyCap ch d i Ens := by
  obtain ⟨V, d, hV, hd, hv⟩ := exists_growth h htt
  obtain ⟨Zc, Ze, hZ0, hZ⟩ := ctl_polyBound h1 hB ch
  obtain ⟨α, c, δ, rm, hα, hδ, hu, hdδ, hr⟩ := exists_uniform_consts h1 hB hV (d := d) ch
  obtain ⟨E₂, hE₂⟩ : ∃ E₂ : ℕ, E₂ = 2 * c * δ ^ K * K * (δ * (rm + 1)) := ⟨_, rfl⟩
  obtain ⟨E₃, hE₃⟩ : ∃ E₃ : ℕ, E₃ = 2 * c * (rm + 1) := ⟨_, rfl⟩
  have hc0 : 0 < 512 * (E₂ + E₃ + Ze + 1) := Nat.mul_pos (by norm_num) (Nat.succ_pos _)
  refine ⟨512 * (E₂ + E₃ + Ze + 1), max 1 (Zc ^ 32), V, d, hc0, le_max_left _ _, hV, hd, hv, fun s => ⟨failConst p K (s + 1) α δ rm,
    fun i hν2 hsize => ?_⟩⟩
  have hν : 1 ≤ (least i : ℝ) := by linarith
  have hν0 : 0 < (least i : ℝ) := by linarith
  have hρi := h1 i.val
  have hC : 1 ≤ max 1 (Zc ^ 32) := le_max_left _ _
  have hP : polyBound ch V i.val ≤ (least i : ℝ) ^ (1 / 16 : ℝ) :=
    (le_abs_self _).trans ((hZ i.val).trans (poly_le hc0 hρi hC hsize hZ0 (le_max_right _ _) (by omega)))
  have hsl₁ : E.ρ i.val ^ (2 * c * δ ^ K * K * ((64 * (s + 1) + 4) * (δ * (rm + 1)))) ≤ (least i : ℝ) ^ (s + 1) := by
    have := slope_le' hc0 hρi hC hsize (E := E₂) (by omega) (s₁ := s + 1) (by omega)
    rwa [hE₂, show 2 * c * δ ^ K * K * (δ * (rm + 1)) * (64 * (s + 1) + 4) =
      2 * c * δ ^ K * K * ((64 * (s + 1) + 4) * (δ * (rm + 1))) by ring] at this
  have hsl₂ : E.ρ i.val ^ (2 * c * ((4 * (16 * (s + 1)) + 4) * (rm + 1))) ≤ (least i : ℝ) ^ (s + 1) := by
    have := slope_le' hc0 hρi hC hsize (E := E₃) (by omega) (s₁ := s + 1) (by omega)
    rwa [hE₃, show 2 * c * (rm + 1) * (64 * (s + 1) + 4) = 2 * c * ((4 * (16 * (s + 1)) + 4) * (rm + 1)) by ring] at this
  obtain ⟨mL, -, hm1, hm2⟩ := exists_mL hν
  have hpoly : ∀ k < K, PolyMoments (laws U K R k i) := fun k hk =>
    (dyck_population (N := fun i : Region U K R => i.val) (ρ := fun i => E.ρ i.val) h hk.le
      (fun i => (size_mono hk.le).trans (hρ i.val))).regular.poly i
  refine ⟨floorThr E.cls i (1 / (2 * K + 2)) mL, gapErr ch i V ((least i : ℝ) ^ (1 / 16 : ℝ)),
    energyChecks ch d (16 * (s + 1)) (32 * (s + 1)) ((least i : ℝ) ^ (2 * (s + 1))),
    chkSetup_of_poly h htt h1 hB hd hV hv ch i (hρ i.val) (by omega) hν hP hm1, ?_,
    fun m hm a k e hEn => energy_cap (by omega) hν hm a k e hEn⟩
  refine (chk_prob_rate h htt h1 hB hd hV hv ch i (hρ i.val) hpoly (s₁ := s + 1) (by omega) hν hP hm1 hm2 hα hδ
    (fun j hj => ⟨((hu i.val).1 j hj).1, ((hu i.val).1 j hj).2, hdδ j hj⟩) (hu i.val).2 hr hsl₁ hsl₂).trans
    (ENNReal.ofReal_le_ofReal ?_)
  exact div_le_div_of_nonneg_left (failConst_nonneg hα p K (s + 1) δ rm) (pow_pos hν0 s)
    (pow_le_pow_right₀ hν (Nat.le_succ s))

end Theorem

end TensorEngine.DyckTracking
