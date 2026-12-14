/- P483 §13-§14: the numerical facts of `ChkSetup` at `ε = ν^(-3/8)` for polynomially bounded constants. -/
import TensorEngine.Proofs.DyckTracking.ChkCaps
import TensorEngine.Proofs.DyckTracking.ChkNumerics
import TensorEngine.Proofs.DyckTracking.Gap

open MeasureTheory Finset Real
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k p : ℕ} {R : WithTop ℝ} {U : Usage C M}
  {E : FitData U p}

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

/-- The local-sampling floor `η √(mL / width)` of test `a` of step `m` at a step `j` whose class it reads, zero off
it. -/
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
  (univ : Finset (Fin (K + 1) × Fin 5)).image
    (fun ma : Fin (K + 1) × Fin 5 => ((4 * s' + 4) * d k * (ch.pkg ma.1 ma.1.2).r ma.2 (k + 1), T)) ∪
    univ.image (fun ma : Fin (K + 1) × Fin 5 => (d k * ((ch.pkg ma.1 ma.1.2).r ma.2 (k + 1) + 1) * m₁, T))

lemma lipRaw_inv {a : ℝ} (ha : a ≠ 0) (A V S : ℝ) (q : ℕ) :
    lipRaw A a V S (a⁻¹ / 2) q = A * (1 + a * V + S) ^ q * (V + 1) * gaussAbsMoment (q + 2) * (2 * a) := by
  unfold lipRaw
  field_simp

/-- The polynomial in the size bounding the smallness and leverage constants of a step. -/
def stepPoly (E : FitData U p) (σ : Fin (K + 1) → FitData.PkgBounds) (k : Fin K) (n : PosProfile C) : ℝ :=
  (σ k.castSucc).Bsm * E.ρ n ^ (σ k.castSucc).csm + 2 * E.ρ n * (E.B k * E.ρ n ^ E.c k) +
    4 * E.ρ n * √(E.B k * E.ρ n ^ E.c k)

/-- The polynomial in the size bounding `2 K` times the leverage-gap coefficient of test `a` of step `m` at step `j`. -/
def gapPoly (E : FitData U p) (σ : Fin (K + 1) → FitData.PkgBounds) (V : ℕ → ℝ) (m : Fin (K + 1)) (a : Fin 5) (j : ℕ)
    (n : PosProfile C) : ℝ :=
  2 * K * (lipRaw ((σ m).Bg a * E.ρ n ^ (σ m).cg a) (E.B j * E.ρ n ^ E.c j) (V j)
    (E.B j * E.ρ n ^ E.c j) ((E.B j * E.ρ n ^ E.c j)⁻¹ / 2) ((σ m).r a (j + 1)) * (E.B j * E.ρ n ^ E.c j) *
    (2 * E.ρ n * √(E.B j * E.ρ n ^ E.c j)))

/-- The sum of the step and gap polynomials. -/
def polyBound (E : FitData U p) (σ : Fin (K + 1) → FitData.PkgBounds) (V : ℕ → ℝ) (n : PosProfile C) : ℝ :=
  ∑ k : Fin K, stepPoly E σ k n + ∑ m : Fin (K + 1), ∑ a : Fin 5, ∑ j ∈ range m, gapPoly E σ V m a j n

section Poly

variable (h1 : ∀ n, 1 ≤ E.ρ n) (hB : ∀ j, 0 < E.B j)
include h1 hB

lemma stepPoly_nonneg (σ : Fin (K + 1) → FitData.PkgBounds) (k : Fin K) (n : PosProfile C) : 0 ≤ stepPoly E σ k n := by
  have := h1 n
  have := hB k
  have := (σ k.castSucc).sm_nonneg
  unfold stepPoly
  positivity

lemma gapPoly_nonneg {V : ℕ → ℝ} (hV : ∀ j, 0 ≤ V j) (σ : Fin (K + 1) → FitData.PkgBounds) (m : Fin (K + 1))
    (a : Fin 5) (j : ℕ)
    (n : PosProfile C) : 0 ≤ gapPoly E σ V m a j n := by
  have hρ := h1 n
  have hBj := hB j
  have hA := (σ m).g_nonneg a
  have ha : 0 < E.B j * E.ρ n ^ E.c j := by positivity
  have hl : 0 < (E.B j * E.ρ n ^ E.c j)⁻¹ / 2 := by positivity
  unfold gapPoly
  have := lipRaw_nonneg (A := (σ m).Bg a * E.ρ n ^ (σ m).cg a) (by positivity) (hV j) ha.le ha.le hl
    ((σ m).r a (j + 1))
  positivity

lemma stepPoly_le {V : ℕ → ℝ} (hV : ∀ j, 0 ≤ V j) (σ : Fin (K + 1) → FitData.PkgBounds) (k : Fin K) (n : PosProfile C) :
    stepPoly E σ k n ≤ polyBound E σ V n := by
  refine le_trans ?_ (le_add_of_nonneg_right (sum_nonneg fun m _ => sum_nonneg fun a _ => sum_nonneg fun j _ =>
    gapPoly_nonneg h1 hB hV σ m a j n))
  exact single_le_sum (f := fun k : Fin K => stepPoly E σ k n) (fun k _ => stepPoly_nonneg h1 hB σ k n) (mem_univ k)

lemma gapPoly_le {V : ℕ → ℝ} (hV : ∀ j, 0 ≤ V j) (σ : Fin (K + 1) → FitData.PkgBounds) (m : Fin (K + 1)) (a : Fin 5)
    {j : ℕ} (hj : j < m)
    (n : PosProfile C) : gapPoly E σ V m a j n ≤ polyBound E σ V n := by
  refine le_trans ?_ (le_add_of_nonneg_left (sum_nonneg fun k _ => stepPoly_nonneg h1 hB σ k n))
  have h3 := single_le_sum (f := fun j => gapPoly E σ V m a j n) (fun j _ => gapPoly_nonneg h1 hB hV σ m a j n)
    (mem_range.mpr hj)
  have h2 := single_le_sum (f := fun a => ∑ j ∈ range m, gapPoly E σ V m a j n)
    (fun a _ => sum_nonneg fun j _ => gapPoly_nonneg h1 hB hV σ m a j n) (mem_univ a)
  have h1' := single_le_sum (f := fun m : Fin (K + 1) => ∑ a : Fin 5, ∑ j ∈ range m, gapPoly E σ V m a j n)
    (fun m _ => sum_nonneg fun a _ => sum_nonneg fun j _ => gapPoly_nonneg h1 hB hV σ m a j n) (mem_univ m)
  exact h3.trans (h2.trans h1')

lemma ctl_polyBound {V : ℕ → ℝ} (σ : Fin (K + 1) → FitData.PkgBounds) : Ctl E.ρ (polyBound E σ V) := by
  have hρ : Ctl E.ρ E.ρ := Ctl.size _ fun n => zero_le_one.trans (h1 n)
  have hc (j : ℕ) : Ctl E.ρ fun n => E.B j * E.ρ n ^ E.c j := (Ctl.const E.ρ (E.B j)).mul h1 (hρ.pow h1 _)
  have hs (j : ℕ) : Ctl E.ρ fun n => √(E.B j * E.ρ n ^ E.c j) :=
    Ctl.sqrt h1 (hc j) fun n => by
      have := h1 n
      have := hB j
      positivity
  refine (Ctl.sum h1 _ fun k _ => ?_).add h1
    (Ctl.sum h1 _ fun m _ => Ctl.sum h1 _ fun a _ => Ctl.sum h1 _ fun j _ => ?_)
  · exact (((Ctl.const E.ρ _).mul h1 (hρ.pow h1 _)).add h1 (((Ctl.const E.ρ 2).mul h1 hρ).mul h1 (hc k))).add h1
      (((Ctl.const E.ρ 4).mul h1 hρ).mul h1 (hs k))
  · have e : gapPoly E σ V m a j = fun n => 2 * K * ((((σ m).Bg a * E.ρ n ^ (σ m).cg a) *
        (1 + (E.B j * E.ρ n ^ E.c j) * V j + E.B j * E.ρ n ^ E.c j) ^ (σ m).r a (j + 1) * (V j + 1) *
        gaussAbsMoment ((σ m).r a (j + 1) + 2) * (2 * (E.B j * E.ρ n ^ E.c j))) * (E.B j * E.ρ n ^ E.c j) *
        (2 * E.ρ n * √(E.B j * E.ρ n ^ E.c j))) := by
      funext n
      have := h1 n
      have := hB j
      rw [gapPoly, lipRaw_inv (by positivity)]
    rw [e]
    have hX : Ctl E.ρ fun n => (1 + (E.B j * E.ρ n ^ E.c j) * V j + E.B j * E.ρ n ^ E.c j) ^
        (σ m).r a (j + 1) :=
      (((Ctl.const E.ρ 1).add h1 ((hc j).mul h1 (Ctl.const E.ρ (V j)))).add h1 (hc j)).pow h1 _
    have hL := ((((((Ctl.const E.ρ ((σ m).Bg a)).mul h1 (hρ.pow h1 ((σ m).cg a))).mul h1 hX).mul h1
      (Ctl.const E.ρ (V j + 1))).mul h1 (Ctl.const E.ρ (gaussAbsMoment ((σ m).r a (j + 1) + 2)))).mul h1
      ((Ctl.const E.ρ 2).mul h1 (hc j)))
    exact (Ctl.const E.ρ _).mul h1 ((hL.mul h1 (hc j)).mul h1 (((Ctl.const E.ρ 2).mul h1 hρ).mul h1 (hs j)))

end Poly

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
  have e : U.edgeRatio m i.val * floorScale i (U.skeleton.inputClass m) = floorScale i (U.skeleton.outputClass m) :=
    edgeRatio_mul_profFloor i.val m
  rw [← e, floorScale, Real.sqrt_div (Nat.cast_nonneg _)]
  field_simp

/-- On the class read, the floor and gap bound at `ν^(1/16)` sum to a coefficient at most `ν^(1/8) / K` over
`√width`. -/
lemma floor_gap_coef (h1 : ∀ n, 1 ≤ E.ρ n) (hB : ∀ j, 0 < E.B j) {V : ℕ → ℝ} (hV : ∀ j, 0 ≤ V j) (ch : Chains E K R)
    (i : Region U K R) {mL : ℕ} (hν : 1 ≤ (least i : ℝ))
      (hP : polyBound E ch.bounds V i.val ≤ (least i : ℝ) ^ (1 / 16 : ℝ))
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
  have hL :=
    lipRaw_nonneg (A := (ch.pkg m hm).Bg a * E.ρ i.val ^ (ch.pkg m hm).cg a) (by positivity) (hV j) ha.le ha.le hl
    ((ch.pkg m hm).r a (j + 1))
  set X := lipRaw ((ch.pkg m hm).Bg a * E.ρ i.val ^ (ch.pkg m hm).cg a) (E.B j * E.ρ i.val ^ E.c j) (V j)
    (E.B j * E.ρ i.val ^ E.c j) ((E.B j * E.ρ i.val ^ E.c j)⁻¹ / 2) ((ch.pkg m hm).r a (j + 1)) *
    (E.B j * E.ρ i.val ^ E.c j) * (2 * E.ρ i.val * √(E.B j * E.ρ i.val ^ E.c j)) with hXd
  have hX0 : 0 ≤ X := by positivity
  have hX : 2 * K * X ≤ (least i : ℝ) ^ (1 / 16 : ℝ) := (gapPoly_le h1 hB hV ch.bounds ⟨m, hm⟩ a hj i.val).trans hP
  refine ⟨1 / (2 * K + 2) * √(mL : ℝ) + X * (least i : ℝ) ^ (1 / 16 : ℝ), by positivity, coef_bound hK
    (by linarith) ?_ hm1 hX, ?_⟩
  · exact one_div_le_one_div_of_le (by positivity) (by linarith)
  · rw [floorThr_add_gapErr hm hj hcl]
    congr 1
    rw [hXd]
    ring

/-- The energy checks of a prefix bound the energy of the degree the chain of any test needs by `ν^(1/16)`. -/
lemma energy_cap {ch : Chains E K R} {i : Region U K R} {d : ℕ → ℕ} {s₁ : ℕ} (hs : 1 ≤ s₁)
    (hν : 1 ≤ (least i : ℝ)) {m : ℕ}
    (hm : m < K + 1) (a : Fin 5) (n' : ℕ) (e : StageSeed i n')
    (hEn : EnergyOk (energyChecks ch d (16 * s₁) (32 * s₁) ((least i : ℝ) ^ (2 * s₁))) n' (⟨i, e⟩ : Sample U K R n')) :
    emp (⟨i, e⟩ : Sample U K R n') (U.skeleton.outputClass n')
      (energy U (U.skeleton.outputClass n') (d n' * ((ch.pkg m hm).r a (n' + 1) + 1))) ≤
        (least i : ℝ) ^ (1 / 16 : ℝ) := by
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

/-- The facts of `ChkSetup` at `ε = ν^(-3/8)` follow from the polynomial bound `ν^(1/16)` on the step and gap
constants. -/
theorem chkSetup_of_poly (h : Admissible U K) (htt : ∀ j < K, Link U j (E.tt j)) (h1 : ∀ n, 1 ≤ E.ρ n)
    (hB : ∀ j, 0 < E.B j) {V : ℕ → ℝ} {d : ℕ → ℕ} (hd : ∀ j, 1 ≤ d j) (hV : ∀ j, 0 ≤ V j)
    (hv : ∀ j < K, ∀ u, |feature U j (E.tt j) u| ≤ V j * (1 + ‖u‖)^(d j)) (ch : Chains E K R) (i : Region U K R)
    (hρ : size U K i.val ≤ E.ρ i.val) {s₁ mL : ℕ} (hs : 1 ≤ s₁) (hν : 1 ≤ (least i : ℝ))
    (hP : polyBound E ch.bounds V i.val ≤ (least i : ℝ) ^ (1 / 16 : ℝ)) (hm1 : (mL : ℝ) ≤ (least i : ℝ) ^ (1 / 4 : ℝ)) :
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
  have hstep (k : ℕ) (hk : k < K) : stepPoly E ch.bounds ⟨k, hk⟩ i.val ≤ ν ^ (1 / 16 : ℝ) :=
    (stepPoly_le h1 hB hV ch.bounds ⟨k, hk⟩ i.val).trans hP
  have hgap (m : ℕ) (hm : m < K + 1) (a : Fin 5) (j : ℕ) (hj : j < m) : gapPoly E ch.bounds V ⟨m, hm⟩ a j i.val ≤
    ν ^ (1 / 16 : ℝ) :=
    (gapPoly_le h1 hB hV ch.bounds ⟨m, hm⟩ a hj i.val).trans hP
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
      have : 0 ≤ (ch.bounds (Fin.castSucc ⟨k, hk⟩)).Bsm * E.ρ i.val ^ (ch.bounds (Fin.castSucc ⟨k, hk⟩)).csm :=
        by positivity
      have : 0 ≤ 4 * E.ρ i.val * √(E.B k * E.ρ i.val ^ E.c k) := by positivity
      linarith
    have e2 : 4 * E.ρ i.val * √(E.B k * E.ρ i.val ^ E.c k) ≤ ν ^ (1 / 16 : ℝ) := by
      refine le_trans ?_ hs
      unfold stepPoly
      have : 0 ≤ (ch.bounds (Fin.castSucc ⟨k, hk⟩)).Bsm * E.ρ i.val ^ (ch.bounds (Fin.castSucc ⟨k, hk⟩)).csm :=
        by positivity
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
        rw [Real.sqrt_eq_rpow]
        exact Real.rpow_le_rpow_of_exponent_le hν (by norm_num)
      rw [div_le_iff₀ (Real.sqrt_pos.mpr (width_pos i _))]
      nlinarith
  have hKpos (m j : ℕ) (hm : m < K + 1) (hj : j < m) : 0 < K :=
    (Nat.zero_le j).trans_lt (hj.trans_le (Nat.lt_succ_iff.mp hm))
  have hterm (m : ℕ) (hm : m < K + 1) (a : Fin 5) (j : ℕ) (hj : j < m) :
      floorThr E.cls i (1 / (2 * K + 2)) mL m a j + gapErr ch i V (ν ^ (1 / 16 : ℝ)) m a j ≤
        ν ^ (-(3 / 8) : ℝ) / K := by
    by_cases hcl : testClass U E.cls m a = U.skeleton.outputClass j
    · obtain ⟨c, hc0, hc, e⟩ := floor_gap_coef h1 hB hV ch i hν hP hm1 hm hj hcl
      rw [e]
      exact coef_div_le (hKpos m j hm hj) hν0 (Nat.cast_le.mpr (minDim_le _ _)) hc0 hc
    · simp only [floorThr, gapErr, hcl, and_false, ite_false, dite_false, add_zero]
      exact div_nonneg hε0 (Nat.cast_nonneg _)
  refine ⟨hε0, fun k hk => ?_, fun m a j => ?_, fun m hm => ⟨fun a _ => ?_, ?_⟩, ⟨hρ1, hρ⟩, hlev, ?_⟩
  · have hs := hstep k hk
    have hsm := (ch.pkg k (Nat.lt_succ_of_lt hk)).sm_nonneg
    have e1 : (ch.bounds (Fin.castSucc ⟨k, hk⟩)).Bsm * E.ρ i.val ^ (ch.bounds (Fin.castSucc ⟨k, hk⟩)).csm ≤
      ν ^ (1 / 16 : ℝ) := by
      refine le_trans ?_ hs
      unfold stepPoly
      have := hB k
      have : 0 ≤ 2 * E.ρ i.val * (E.B k * E.ρ i.val ^ E.c k) := by positivity
      have : 0 ≤ 4 * E.ρ i.val * √(E.B k * E.ρ i.val ^ E.c k) := by positivity
      linarith
    calc ν ^ (-(3 / 8) : ℝ) *
      ((ch.pkg k (Nat.lt_succ_of_lt hk)).Bsm * E.ρ i.val ^ (ch.pkg k (Nat.lt_succ_of_lt hk)).csm)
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

end TensorEngine.DyckTracking
