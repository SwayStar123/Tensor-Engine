/- P483 §13-§14: the numerical facts of `ChkSetup` at `ε = ν^(-3/8)` for polynomially bounded constants. -/
import TensorEngine.Proofs.DyckTracking.ChkNumerics
import TensorEngine.Proofs.DyckTracking.Gap

open MeasureTheory Finset Real
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k p : ℕ} {R : WithTop ℝ} {U : Usage C M L}
  {N : ι → PosProfile C} {E : FitData U N p}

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

/-- The local-sampling floor `η √(mL / width)` of test `a` of step `m` at a step `j` whose class it reads, zero off
it. -/
def floorThr (c : C) (i : Region U K R) (η : ℝ) (mL : ℕ) (m : ℕ) (a : TestIdx L) (j : ℕ) : ℝ :=
  if j < m ∧ testClass U c m a = U.skeleton.outputClass j then
    η * √((mL : ℝ) / width i (U.skeleton.outputClass j)) else 0

/-- The leverage-gap bound of `gap_of_record` for test `a` of step `m` at step `j` at the energy bound `T`, zero off the
class read. -/
def gapErr (ch : Chains E K R) (i : Region U K R) (ix : ι) (V : ℕ → ℝ) (T : ℝ) (m : ℕ) (a : TestIdx L) (j : ℕ) : ℝ :=
  if hm : m < K + 1 ∧ j < m ∧ testClass U E.cls m a = U.skeleton.outputClass j then
    gapCoef ((ch.pkg m hm.1).gcoef a (E.ρ ix)) ((ch.pkg m hm.1).r a (j + 1)) (V j)
      (E.coef ix j) (E.ρ ix) * T / √(width i (U.skeleton.outputClass j))
  else 0

/-- The energy checks of step `k`: the degrees of the local floors at `T`, and the gap degrees times `m₁` at `T`. -/
def energyChecks (ch : Chains E K R) (d : ℕ → ℕ) (s' m₁ : ℕ) (T : ℝ) (k : ℕ) : Finset (ℕ × ℝ) :=
  (univ : Finset (Fin (K + 1) × TestIdx L)).image
    (fun ma : Fin (K + 1) × TestIdx L => ((4 * s' + 4) * d k * (ch.pkg ma.1 ma.1.2).r ma.2 (k + 1), T)) ∪
    univ.image (fun ma : Fin (K + 1) × TestIdx L => (d k * ((ch.pkg ma.1 ma.1.2).r ma.2 (k + 1) + 1) * m₁, T))

lemma lipRaw_inv {a : ℝ} (ha : a ≠ 0) (A V S : ℝ) (q : ℕ) :
    lipRaw A a V S (a⁻¹ / 2) q = A * (1 + a * V + S) ^ q * (V + 1) * gaussAbsMoment (q + 2) * (2 * a) := by
  unfold lipRaw
  field_simp

/-- The polynomial in the size bounding the smallness and leverage constants of a step. -/
def stepPoly (E : FitData U N p) (σ : Fin (K + 1) → FitData.PkgBounds L) (k : Fin K) (ix : ι) : ℝ :=
  (σ k.castSucc).Bsm * E.ρ ix ^ (σ k.castSucc).csm + 2 * E.ρ ix * E.coef ix k +
    4 * E.ρ ix * √(E.coef ix k)

/-- The polynomial in the size bounding `2 K` times the leverage-gap coefficient of test `a` of step `m` at step `j`. -/
def gapPoly (E : FitData U N p) (σ : Fin (K + 1) → FitData.PkgBounds L) (V : ℕ → ℝ) (m : Fin (K + 1)) (a : TestIdx L)
    (j : ℕ)
    (ix : ι) : ℝ :=
  2 * K * gapCoef ((σ m).gcoef a (E.ρ ix)) ((σ m).r a (j + 1)) (V j) (E.coef ix j) (E.ρ ix)

/-- The sum of the step and gap polynomials. -/
def polyBound (E : FitData U N p) (σ : Fin (K + 1) → FitData.PkgBounds L) (V : ℕ → ℝ) (ix : ι) : ℝ :=
  ∑ k : Fin K, stepPoly E σ k ix + ∑ m : Fin (K + 1), ∑ a : TestIdx L, ∑ j ∈ range m, gapPoly E σ V m a j ix

section Poly

variable (h1 : ∀ ix, 1 ≤ E.ρ ix) (hB : ∀ j, 0 < E.B j)
include h1 hB

lemma stepPoly_nonneg (σ : Fin (K + 1) → FitData.PkgBounds L) (k : Fin K) (ix : ι) : 0 ≤ stepPoly E σ k ix := by
  have := h1 ix
  have := hB k
  have := (σ k.castSucc).sm_nonneg
  unfold stepPoly
  positivity

lemma gapPoly_nonneg {V : ℕ → ℝ} (hV : ∀ j, 0 ≤ V j) (σ : Fin (K + 1) → FitData.PkgBounds L) (m : Fin (K + 1))
    (a : TestIdx L) (j : ℕ) (ix : ι) : 0 ≤ gapPoly E σ V m a j ix := by
  have hρ := h1 ix
  have hBj := hB j
  unfold gapPoly
  exact mul_nonneg (by positivity) (gapCoef_nonneg _ ((σ m).gcoef_nonneg a (by positivity)) (hV j) (by positivity) (by positivity))

lemma stepPoly_le {V : ℕ → ℝ} (hV : ∀ j, 0 ≤ V j) (σ : Fin (K + 1) → FitData.PkgBounds L) (k : Fin K) (ix : ι) :
    stepPoly E σ k ix ≤ polyBound E σ V ix := by
  refine le_trans ?_ (le_add_of_nonneg_right (sum_nonneg fun m _ => sum_nonneg fun a _ => sum_nonneg fun j _ =>
    gapPoly_nonneg h1 hB hV σ m a j ix))
  exact single_le_sum (f := fun k : Fin K => stepPoly E σ k ix) (fun k _ => stepPoly_nonneg h1 hB σ k ix) (mem_univ k)

lemma gapPoly_le {V : ℕ → ℝ} (hV : ∀ j, 0 ≤ V j) (σ : Fin (K + 1) → FitData.PkgBounds L) (m : Fin (K + 1)) (a : TestIdx L)
    {j : ℕ} (hj : j < m) (ix : ι) : gapPoly E σ V m a j ix ≤ polyBound E σ V ix := by
  refine le_trans ?_ (le_add_of_nonneg_left (sum_nonneg fun k _ => stepPoly_nonneg h1 hB σ k ix))
  have h3 := single_le_sum (f := fun j => gapPoly E σ V m a j ix) (fun j _ => gapPoly_nonneg h1 hB hV σ m a j ix)
    (mem_range.mpr hj)
  have h2 := single_le_sum (f := fun a => ∑ j ∈ range m, gapPoly E σ V m a j ix)
    (fun a _ => sum_nonneg fun j _ => gapPoly_nonneg h1 hB hV σ m a j ix) (mem_univ a)
  have h1' := single_le_sum (f := fun m : Fin (K + 1) => ∑ a : TestIdx L, ∑ j ∈ range m, gapPoly E σ V m a j ix)
    (fun m _ => sum_nonneg fun a _ => sum_nonneg fun j _ => gapPoly_nonneg h1 hB hV σ m a j ix) (mem_univ m)
  exact h3.trans (h2.trans h1')

lemma ctl_polyBound {V : ι → ℕ → ℝ} (hVc : ∀ j, Ctl E.ρ fun ix => V ix j) (σ : Fin (K + 1) → FitData.PkgBounds L) :
    Ctl E.ρ fun ix => polyBound E σ (V ix) ix := by
  have hρ : Ctl E.ρ E.ρ := Ctl.size _ fun ix => zero_le_one.trans (h1 ix)
  have hc (j : ℕ) : Ctl E.ρ fun ix => E.coef ix j := (Ctl.const E.ρ (E.B j)).mul h1 (hρ.pow h1 _)
  have hs (j : ℕ) : Ctl E.ρ fun ix => √(E.coef ix j) :=
    Ctl.sqrt h1 (hc j) fun ix => by
      have := h1 ix
      have := hB j
      positivity
  refine (Ctl.sum h1 _ fun k _ => ?_).add h1
    (Ctl.sum h1 _ fun m _ => Ctl.sum h1 _ fun a _ => Ctl.sum h1 _ fun j _ => ?_)
  · exact (((Ctl.const E.ρ _).mul h1 (hρ.pow h1 _)).add h1 (((Ctl.const E.ρ 2).mul h1 hρ).mul h1 (hc k))).add h1
      (((Ctl.const E.ρ 4).mul h1 hρ).mul h1 (hs k))
  · have e : (fun ix => gapPoly E σ (V ix) m a j ix) = fun ix => 2 * K * (((σ m).gcoef a (E.ρ ix) *
        (1 + E.coef ix j * V ix j + E.coef ix j) ^ (σ m).r a (j + 1) * (V ix j + 1) *
        gaussAbsMoment ((σ m).r a (j + 1) + 2) * (2 * E.coef ix j)) * E.coef ix j *
        (2 * E.ρ ix * √(E.coef ix j))) := by
      funext ix
      have := h1 ix
      have := hB j
      rw [gapPoly, gapCoef, lipRaw_inv (by positivity)]
    rw [e]
    have hX : Ctl E.ρ fun ix => (1 + E.coef ix j * V ix j + E.coef ix j) ^ (σ m).r a (j + 1) :=
      (((Ctl.const E.ρ 1).add h1 ((hc j).mul h1 (hVc j))).add h1 (hc j)).pow h1 _
    have hL := ((((((Ctl.const E.ρ ((σ m).Bg a)).mul h1 (hρ.pow h1 ((σ m).cg a))).mul h1 hX).mul h1
      ((hVc j).add h1 (Ctl.const E.ρ 1))).mul h1 (Ctl.const E.ρ (gaussAbsMoment ((σ m).r a (j + 1) + 2)))).mul h1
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

lemma gapErr_nonneg (h1 : ∀ m, 1 ≤ E.ρ m) (hB : ∀ j, 0 < E.B j) {V : ℕ → ℝ} (hV : ∀ j, 0 ≤ V j) (ch : Chains E K R)
    (i : Region U K R) (ix : ι) {T : ℝ} (hT : 0 ≤ T) (m : ℕ) (a : TestIdx L) (j : ℕ) : 0 ≤ gapErr ch i ix V T m a j
        := by
  unfold gapErr
  split_ifs with hm
  · have hρ := h1 ix
    have := hB j
    exact div_nonneg (mul_nonneg (gapCoef_nonneg _ ((ch.pkg m hm.1).gcoef_nonneg a (by positivity)) (hV j) (by positivity) (by positivity)) hT)
      (Real.sqrt_nonneg _)
  · exact le_rfl

/-- On the class read, the floor and the gap bound sum to a coefficient over `√width`. -/
lemma floorThr_add_gapErr {ch : Chains E K R} {i : Region U K R} {ix : ι} {η T : ℝ} {mL m j : ℕ} {a : TestIdx L} {V :
    ℕ → ℝ}
    (hm : m < K + 1) (hj : j < m) (hcl : testClass U E.cls m a = U.skeleton.outputClass j) :
    floorThr E.cls i η mL m a j + gapErr ch i ix V T m a j =
      (η * √(mL : ℝ) + gapCoef ((ch.pkg m hm).gcoef a (E.ρ ix)) ((ch.pkg m hm).r a (j + 1)) (V j)
        (E.coef ix j) (E.ρ ix) * T) / √(width i (U.skeleton.outputClass j)) := by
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
lemma floor_gap_coef (h1 : ∀ m, 1 ≤ E.ρ m) (hB : ∀ j, 0 < E.B j) {V : ℕ → ℝ} (hV : ∀ j, 0 ≤ V j) (ch : Chains E K R)
    (i : Region U K R) (ix : ι) {mL : ℕ} (hν : 1 ≤ (least i : ℝ))
    (hP : polyBound E ch.bounds V ix ≤ (least i : ℝ) ^ (1 / 16 : ℝ))
    (hm1 : (mL : ℝ) ≤ (least i : ℝ) ^ (1 / 4 : ℝ)) {m j : ℕ} (hm : m < K + 1) (hj : j < m) {a : TestIdx L}
    (hcl : testClass U E.cls m a = U.skeleton.outputClass j) :
    ∃ c : ℝ, 0 ≤ c ∧ c ≤ (least i : ℝ) ^ (1 / 8 : ℝ) / K ∧
      floorThr E.cls i (1 / (2 * K + 2)) mL m a j + gapErr ch i ix V ((least i : ℝ) ^ (1 / 16 : ℝ)) m a j =
        c / √(width i (U.skeleton.outputClass j)) := by
  have hK : 0 < K := (Nat.zero_le j).trans_lt (hj.trans_le (Nat.lt_succ_iff.mp hm))
  have hK' : (0 : ℝ) < K := by exact_mod_cast hK
  have hρ := h1 ix
  have hBj := hB j
  have hA0 := (ch.pkg m hm).gcoef_nonneg a (by positivity : 0 ≤ E.ρ ix)
  have hX0 := gapCoef_nonneg ((ch.pkg m hm).r a (j + 1)) hA0 (hV j) (by positivity : 0 < E.coef ix j)
    (by positivity : 0 ≤ E.ρ ix)
  have hX : 2 * K * gapCoef ((ch.pkg m hm).gcoef a (E.ρ ix)) ((ch.pkg m hm).r a (j + 1)) (V j)
      (E.coef ix j) (E.ρ ix) ≤ (least i : ℝ) ^ (1 / 16 : ℝ) :=
    (gapPoly_le h1 hB hV ch.bounds ⟨m, hm⟩ a hj ix).trans hP
  refine ⟨1 / (2 * K + 2) * √(mL : ℝ) + _ * (least i : ℝ) ^ (1 / 16 : ℝ), by positivity, coef_bound hK
    (by linarith) ?_ hm1 hX, floorThr_add_gapErr hm hj hcl⟩
  exact one_div_le_one_div_of_le (by positivity) (by linarith)

/-- The energy checks of a prefix bound the energy of the degree the chain of any test needs by `ν^(1/16)`. -/
lemma energy_cap {ch : Chains E K R} {i : Region U K R} {d : ℕ → ℕ} {s₁ : ℕ} (hs : 1 ≤ s₁)
    (hν : 1 ≤ (least i : ℝ)) {m : ℕ} (hm : m < K + 1) (a : TestIdx L) (n' : ℕ) (e : StageSeed i n')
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
  ∀ m (hm : m < K + 1) (a : TestIdx L) (k : ℕ) (e : StageSeed i k), EnergyOk Ens k (⟨i, e⟩ : Sample U K R k) →
    emp (⟨i, e⟩ : Sample U K R k) (U.skeleton.outputClass k)
      (energy U (U.skeleton.outputClass k) (d k * ((ch.pkg m hm).r a (k + 1) + 1))) ≤ (least i : ℝ) ^ (1 / 16 : ℝ)

omit [Fintype C] [Nonempty C] in
/-- Polynomial growth constants of the features of the first `K` steps within unit distance of any scalar vector `c`,
total in the step. -/
lemma exists_growth (h : Admissible U K) {tt : ℕ → ℕ} (htt : ∀ j < K, Link U j (tt j)) :
    ∃ (A : ℕ → ℝ) (d e : ℕ → ℕ), (∀ j, 0 ≤ A j) ∧ (∀ j, 1 ≤ d j) ∧ ∀ j < K, ∀ c θ : Row L, ‖θ - c‖ ≤ 1 → ∀ u,
      |feature U j (tt j) θ u| ≤ A j * (2 + ‖c‖) ^ e j * (1 + ‖u‖) ^ d j := by
  have H : ∀ j, ∃ (A : ℝ) (d e : ℕ), 0 ≤ A ∧ 1 ≤ d ∧ (j < K → ∀ c θ : Row L, ‖θ - c‖ ≤ 1 → ∀ u,
      |feature U j (tt j) θ u| ≤ A * (2 + ‖c‖) ^ e * (1 + ‖u‖) ^ d) := by
    intro j
    by_cases hj : j < K
    · obtain ⟨Γ, A, d, e, hA, hd, hT, -, -⟩ := (htt j hj).tjet h hj
      refine ⟨A, d, e, hA, hd, fun _ c θ hθ u => ?_⟩
      have hJ := hT c 1 one_pos le_rfl
      have := hJ.growth u (base L) θ hθ
      rwa [congrFun (hJ.at_base u) θ] at this
    · exact ⟨0, 1, 0, le_rfl, le_rfl, fun h' => absurd h' hj⟩
  choose A d e hA hd hg using H
  exact ⟨A, d, e, hA, hd, hg⟩

/-- The features of a profile are bounded by the global growth at the population scalars of the last step, at every
seed whose scalars are within `1`. -/
lemma featBound_of_growth {tt : ℕ → ℕ} (htt : ∀ j < K, Link U j (tt j)) {A : ℕ → ℝ} {d e : ℕ → ℕ}
    (hg : ∀ j < K, ∀ c θ : Row L, ‖θ - c‖ ≤ 1 → ∀ u, |feature U j (tt j) θ u| ≤ A j * (2 + ‖c‖) ^ e j * (1 + ‖u‖) ^ d j)
    (hA : ∀ j, 0 ≤ A j) (i : Region U K R) {εc : ℝ} (hε : εc ≤ 1) :
    FeatBound i tt (fun j => A j * (2 + ‖thetaStar U i.val K‖) ^ e j) d εc := by
  intro j hj x hθ u
  set c := thetaStar U i.val j with hc
  set θ' : Row L := fun ℓ => if U.skeleton.time ℓ ≤ j then thetaHat (⟨i, x⟩ : Sample U K R j) ℓ else c ℓ with hθ'
  have hvis : feature U j (tt j) (thetaHat (⟨i, x⟩ : Sample U K R j)) = feature U j (tt j) θ' :=
    feature_visible (htt j hj).le fun ℓ hℓ => by simp [hθ', hℓ]
  have hball : ‖θ' - c‖ ≤ 1 := by
    refine (pi_norm_le_iff_of_nonneg zero_le_one).mpr fun ℓ => ?_
    by_cases hℓ : U.skeleton.time ℓ ≤ j
    · have := hθ ℓ hℓ
      simp only [Pi.sub_apply, hθ', hℓ, if_true, Real.norm_eq_abs]
      exact this.trans hε
    · simp [hθ', hℓ]
  have hcK : ‖c‖ ≤ ‖thetaStar U i.val K‖ := norm_thetaStar_le (U := U) i.val hj.le
  rw [hvis]
  refine (hg j hj c θ' hball u).trans ?_
  exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (by positivity) (by linarith) _) (hA j)) (by positivity)

/-- Each step polynomial is at most `ν^(1/16)` under the polynomial bound. -/
lemma stepPoly_le_of_poly (h1 : ∀ m, 1 ≤ E.ρ m) (hB : ∀ j, 0 < E.B j) {V : ℕ → ℝ} (hV : ∀ j, 0 ≤ V j)
    (ch : Chains E K R) (i : Region U K R) (ix : ι) (hP : polyBound E ch.bounds V ix ≤ (least i : ℝ) ^ (1 / 16 : ℝ))
    (k : ℕ) (hk : k < K) : stepPoly E ch.bounds ⟨k, hk⟩ ix ≤ (least i : ℝ) ^ (1 / 16 : ℝ) :=
  (stepPoly_le h1 hB hV ch.bounds ⟨k, hk⟩ ix).trans hP

/-- The step polynomial at the tolerance `ν^(-3/8)` is at most one under the polynomial bound `ν^(1/16)`. -/
lemma stepCap_of_poly (h1 : ∀ m, 1 ≤ E.ρ m) (hB : ∀ j, 0 < E.B j) {V : ℕ → ℝ} (hV : ∀ j, 0 ≤ V j)
    (ch : Chains E K R) (i : Region U K R) (ix : ι) (hν : 1 ≤ (least i : ℝ))
    (hP : polyBound E ch.bounds V ix ≤ (least i : ℝ) ^ (1 / 16 : ℝ)) (k : ℕ) (hk : k < K) :
    (least i : ℝ) ^ (-(3 / 8) : ℝ) * stepPoly E ch.bounds ⟨k, hk⟩ ix ≤ 1 := by
  have hν0 : 0 < (least i : ℝ) := by linarith
  refine (mul_le_mul_of_nonneg_left (stepPoly_le_of_poly h1 hB hV ch i ix hP k hk)
    (Real.rpow_nonneg hν0.le _)).trans ?_
  rw [← Real.rpow_add hν0]
  exact Real.rpow_le_one_of_one_le_of_nonpos hν (by norm_num)

/-- The facts of `ChkSetup` at tolerances `ν^(-3/8) ≤ εc` follow from the polynomial bound and `εc * stepPoly ≤ 1`. -/
theorem chkSetup_of_poly (h : Admissible U K) (htt : ∀ j < K, Link U j (E.tt j)) (h1 : ∀ m, 1 ≤ E.ρ m)
    (hB : ∀ j, 0 < E.B j) {V : ℕ → ℝ} {d : ℕ → ℕ} (hd : ∀ j, 1 ≤ d j) (hV : ∀ j, 0 ≤ V j)
    (ch : Chains E K R) (i : Region U K R)
    (ix : ι) (hix : i.val = N ix) (hρ : size U K i.val ≤ E.ρ ix) {s₁ mL : ℕ} (hs : 1 ≤ s₁) (hν : 1 ≤ (least i : ℝ))
    (hP : polyBound E ch.bounds V ix ≤ (least i : ℝ) ^ (1 / 16 : ℝ)) (hm1 : (mL : ℝ) ≤ (least i : ℝ) ^ (1 / 4 : ℝ))
    {εc : ℝ} (h0 : (least i : ℝ) ^ (-(3 / 8) : ℝ) ≤ εc)
    (hcap : ∀ k (hk : k < K), εc * stepPoly E ch.bounds ⟨k, hk⟩ ix ≤ 1) (hv : FeatBound i E.tt V d εc) :
    ChkSetup ch i ix ((least i : ℝ) ^ (-(3 / 8) : ℝ)) εc (floorThr E.cls i (1 / (2 * K + 2)) mL)
      (gapErr ch i ix V ((least i : ℝ) ^ (1 / 16 : ℝ)))
      (EnergyOk (energyChecks ch d (16 * s₁) (32 * s₁) ((least i : ℝ) ^ (2 * s₁)))) := by
  set ν : ℝ := (least i : ℝ) with hνd
  have hν0 : 0 < ν := by linarith
  have hρ1 := h1 ix
  have hρ0 : 0 < E.ρ ix := by linarith
  have hε0 : 0 ≤ ν ^ (-(3 / 8) : ℝ) := Real.rpow_nonneg hν0.le _
  have hη : 0 ≤ 1 / (2 * (K : ℝ) + 2) := by positivity
  have hT0 : 0 ≤ ν ^ (1 / 16 : ℝ) := Real.rpow_nonneg hν0.le _
  have hstep (k : ℕ) (hk : k < K) : stepPoly E ch.bounds ⟨k, hk⟩ ix ≤ ν ^ (1 / 16 : ℝ) :=
    stepPoly_le_of_poly h1 hB hV ch i ix hP k hk
  have hεc : 0 ≤ εc := hε0.trans h0
  have hlev (k : ℕ) (hk : k < K) : E.coef ix k * εc ≤ 1 / (2 * E.ρ ix) ∧
      2 * E.ρ ix * √(E.coef ix k) / √(width i (U.skeleton.outputClass k)) ≤ 1 / 2 := by
    have hs := hstep k hk
    have hBk := hB k
    have hsm := (ch.pkg k (Nat.lt_succ_of_lt hk)).sm_nonneg
    have ha : 0 ≤ E.coef ix k := by positivity
    have e1 : 2 * E.ρ ix * E.coef ix k ≤ stepPoly E ch.bounds ⟨k, hk⟩ ix := by
      unfold stepPoly
      have : 0 ≤ (ch.bounds (Fin.castSucc ⟨k, hk⟩)).Bsm * E.ρ ix ^ (ch.bounds (Fin.castSucc ⟨k, hk⟩)).csm :=
        by positivity
      have : 0 ≤ 4 * E.ρ ix * √(E.coef ix k) := by positivity
      linarith
    have e2 : 4 * E.ρ ix * √(E.coef ix k) ≤ ν ^ (1 / 16 : ℝ) := by
      refine le_trans ?_ hs
      unfold stepPoly
      have : 0 ≤ (ch.bounds (Fin.castSucc ⟨k, hk⟩)).Bsm * E.ρ ix ^ (ch.bounds (Fin.castSucc ⟨k, hk⟩)).csm :=
        by positivity
      have : 0 ≤ 2 * E.ρ ix * E.coef ix k := by positivity
      linarith
    constructor
    · rw [le_div_iff₀ (by positivity)]
      calc E.coef ix k * εc * (2 * E.ρ ix)
        _ = εc * (2 * E.ρ ix * E.coef ix k) := by ring
        _ ≤ εc * stepPoly E ch.bounds ⟨k, hk⟩ ix := mul_le_mul_of_nonneg_left e1 hεc
        _ ≤ 1 := hcap k hk
    · have hw : √ν ≤ √(width i (U.skeleton.outputClass k) : ℝ) :=
        Real.sqrt_le_sqrt (Nat.cast_le.mpr (minDim_le _ _))
      have hsq : ν ^ (1 / 16 : ℝ) ≤ √ν := by
        rw [Real.sqrt_eq_rpow]
        exact Real.rpow_le_rpow_of_exponent_le hν (by norm_num)
      rw [div_le_iff₀ (Real.sqrt_pos.mpr (width_pos i _))]
      nlinarith
  have hKpos (m j : ℕ) (hm : m < K + 1) (hj : j < m) : 0 < K :=
    (Nat.zero_le j).trans_lt (hj.trans_le (Nat.lt_succ_iff.mp hm))
  have hterm (m : ℕ) (hm : m < K + 1) (a : TestIdx L) (j : ℕ) (hj : j < m) :
      floorThr E.cls i (1 / (2 * K + 2)) mL m a j + gapErr ch i ix V (ν ^ (1 / 16 : ℝ)) m a j ≤
        ν ^ (-(3 / 8) : ℝ) / K := by
    by_cases hcl : testClass U E.cls m a = U.skeleton.outputClass j
    · obtain ⟨c, hc0, hc, e⟩ := floor_gap_coef h1 hB hV ch i ix hν hP hm1 hm hj hcl
      rw [e]
      exact coef_div_le (hKpos m j hm hj) hν0 (Nat.cast_le.mpr (minDim_le _ _)) hc0 hc
    · simp only [floorThr, gapErr, hcl, and_false, ite_false, dite_false, add_zero]
      exact div_nonneg hε0 (Nat.cast_nonneg _)
  refine ⟨hix, hε0, fun k hk => ?_, fun m a j => ?_, fun m hm => ⟨fun a _ => ?_, ?_⟩, ⟨hρ1, hρ⟩, hlev, ?_⟩
  · have hsm := (ch.pkg k (Nat.lt_succ_of_lt hk)).sm_nonneg
    have e1 : (ch.bounds (Fin.castSucc ⟨k, hk⟩)).Bsm * E.ρ ix ^ (ch.bounds (Fin.castSucc ⟨k, hk⟩)).csm ≤
      stepPoly E ch.bounds ⟨k, hk⟩ ix := by
      unfold stepPoly
      have := hB k
      have : 0 ≤ 2 * E.ρ ix * E.coef ix k := by positivity
      have : 0 ≤ 4 * E.ρ ix * √(E.coef ix k) := by positivity
      linarith
    exact (mul_le_mul_of_nonneg_left e1 hεc).trans (hcap k hk)
  · refine add_nonneg ?_ (gapErr_nonneg h1 hB hV ch i ix hT0 m a j)
    unfold floorThr
    split_ifs <;> positivity
  · exact sum_le_of_term hm hε0 fun j hj => hterm m (Nat.lt_succ_of_le hm) a j (mem_range.mp hj)
  · rw [mul_sum]
    refine sum_le_of_term hm (mul_nonneg hε0 (floor_pos _ _).le) fun j hj => ?_
    have hj' := mem_range.mp hj
    by_cases hcl : testClass U E.cls m (tagged L) = U.skeleton.outputClass j
    · obtain ⟨c, hc0, hc, e⟩ := floor_gap_coef h1 hB hV ch i ix hν hP hm1 (Nat.lt_succ_of_le hm) hj' hcl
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
  · intro m hm a n' hn' hcl e hEn hdd hr hθ z hz
    have hD := energy_cap hs hν hm a n' e hEn
    have := gap_of_energy h htt hd hV hB hρ hρ1 (fun j hj => (hlev j hj).1) (fun j hj => (hlev j hj).2)
      (fun _ _ _ => ν ^ (1 / 16 : ℝ)) hm a hn' hcl hD hdd hr
      (hv n' (hn'.trans_le (Nat.lt_succ_iff.mp hm)) e hθ) hz
    rw [gapErr, dif_pos ⟨hm, hn', hcl⟩]
    exact this

end TensorEngine.DyckTracking
