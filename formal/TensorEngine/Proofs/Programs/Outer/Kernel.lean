/- Outer kernels (pseudo-Lipschitz on (outer row, summed rows), `Limits.PLn`): the integrated kernel
   u ↦ ∫ f(u, W) dμ (P73 §2.1) is pseudo-Lipschitz of the same degree with constant |L| ∫ (1 + 2‖W‖)^p dμ. The order-r
   integrated kernel `vlim Φ r q` integrates the r summed rows against iid copies of a limit row Φ(ξ), ξ ~ N(0, I_j),
   one row at a time; it stays pseudo-Lipschitz in the parameters, of the same degree (`vlim_pl`). -/
import TensorEngine.Proofs.Limits.PLn
import TensorEngine.Proofs.Programs.Stein
import TensorEngine.Proofs.StableDegree.Upgrade

open MeasureTheory ProbabilityTheory Filter

noncomputable section

namespace TensorEngine.Programs.Outer

open Limits (PLn PseudoLipschitz)

variable {E : Type*} [SeminormedAddCommGroup E] {L : ℝ} {p : ℕ}

/-! ### The integrated kernel -/

variable {V : Type*} [SeminormedAddCommGroup V] {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
  {g : E × V → ℝ} {W : Ω → V}

/-- An integrated kernel's integrand is integrable when W has a finite moment of order p + 1. -/
lemma _root_.TensorEngine.Limits.PLn.integrable_kernel (hg : PLn g L p) (hW : AEStronglyMeasurable W μ)
    (hm : Integrable (fun ω => (1 + ‖W ω‖) ^ (p + 1)) μ) (u : E) : Integrable (fun ω => g (u, W ω)) μ := by
  refine (hm.const_mul ((|g 0| + |L|) * (1 + ‖u‖) ^ (p + 1))).mono'
    (hg.continuous.comp_aestronglyMeasurable (aestronglyMeasurable_const.prodMk hW))
    (Eventually.of_forall fun ω => ?_)
  rw [Real.norm_eq_abs]
  refine (hg.growth _).trans ?_
  have hn : 1 + ‖(u, W ω)‖ ≤ (1 + ‖u‖) * (1 + ‖W ω‖) := by
    rw [Prod.norm_def]
    have := norm_nonneg u
    have := norm_nonneg (W ω)
    nlinarith [le_max_left ‖u‖ ‖W ω‖, max_le_iff.2 ⟨show ‖u‖ ≤ ‖u‖ + ‖W ω‖ by linarith,
      show ‖W ω‖ ≤ ‖u‖ + ‖W ω‖ by linarith⟩]
  calc (|g 0| + |L|) * (1 + ‖(u, W ω)‖) ^ (p + 1)
      ≤ (|g 0| + |L|) * ((1 + ‖u‖) * (1 + ‖W ω‖)) ^ (p + 1) := by gcongr
    _ = (|g 0| + |L|) * (1 + ‖u‖) ^ (p + 1) * (1 + ‖W ω‖) ^ (p + 1) := by
        rw [mul_pow]
        ring

/-- **The integrated kernel is pseudo-Lipschitz** (P73 §2.1 (2)): with F(u) = ∫ g(u, W) dμ,
    |F u − F u'| ≤ |L| ∫ (1 + 2‖W‖)^p dμ · (1 + ‖u‖ + ‖u'‖)^p ‖u − u'‖. -/
lemma _root_.TensorEngine.Limits.PLn.integral (hg : PLn g L p) (hW : AEStronglyMeasurable W μ)
    (hm : Integrable (fun ω => (1 + ‖W ω‖) ^ (p + 1)) μ) :
    PLn (fun u => ∫ ω, g (u, W ω) ∂μ) (|L| * ∫ ω, (1 + 2 * ‖W ω‖) ^ p ∂μ) p := by
  have hm2 : Integrable (fun ω => (1 + 2 * ‖W ω‖) ^ p) μ := by
    refine (hm.const_mul (2 ^ p)).mono' (by fun_prop) (Eventually.of_forall fun ω => ?_)
    have h0 := norm_nonneg (W ω)
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    calc (1 + 2 * ‖W ω‖) ^ p ≤ (2 * (1 + ‖W ω‖)) ^ p := pow_le_pow_left₀ (by positivity) (by linarith) p
      _ = 2 ^ p * (1 + ‖W ω‖) ^ p := mul_pow _ _ _
      _ ≤ 2 ^ p * (1 + ‖W ω‖) ^ (p + 1) := by
          gcongr
          · linarith
          · exact Nat.le_succ p
  intro u u'
  have e : |L| * (∫ ω, (1 + 2 * ‖W ω‖) ^ p ∂μ) * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖
      = ∫ ω, |L| * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖ * (1 + 2 * ‖W ω‖) ^ p ∂μ := by
    rw [integral_const_mul]
    ring
  rw [← integral_sub (hg.integrable_kernel hW hm u) (hg.integrable_kernel hW hm u'), e]
  refine (abs_integral_le_integral_abs).trans (integral_mono_of_nonneg (Eventually.of_forall fun _ => abs_nonneg _)
    (hm2.const_mul _) (Eventually.of_forall fun ω => ?_))
  have h := hg.abs (u, W ω) (u', W ω)
  have hd : ‖(u, W ω) - (u', W ω)‖ = ‖u - u'‖ := by simp [Prod.norm_def]
  have hb : 1 + ‖(u, W ω)‖ + ‖(u', W ω)‖ ≤ (1 + ‖u‖ + ‖u'‖) * (1 + 2 * ‖W ω‖) := by
    simp only [Prod.norm_def]
    have := norm_nonneg u
    have := norm_nonneg u'
    have := norm_nonneg (W ω)
    have h1 : max ‖u‖ ‖W ω‖ ≤ ‖u‖ + ‖W ω‖ := max_le (by linarith) (by linarith)
    have h2 : max ‖u'‖ ‖W ω‖ ≤ ‖u'‖ + ‖W ω‖ := max_le (by linarith) (by linarith)
    nlinarith
  rw [hd] at h
  calc |g (u, W ω) - g (u', W ω)| ≤ |L| * (1 + ‖(u, W ω)‖ + ‖(u', W ω)‖) ^ p * ‖u - u'‖ := h
    _ ≤ |L| * ((1 + ‖u‖ + ‖u'‖) * (1 + 2 * ‖W ω‖)) ^ p * ‖u - u'‖ := by gcongr
    _ = |L| * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖ * (1 + 2 * ‖W ω‖) ^ p := by
        rw [mul_pow]
        ring

/-! ### Row maps -/

/-- The coordinates of a vector map are pseudo-Lipschitz. -/
def CoordPL {j k : ℕ} (Φ : (Fin j → ℝ) → Fin k → ℝ) : Prop :=
  ∀ c, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => Φ ξ c) L p

lemma pl_coord {k : ℕ} (c : Fin k) : PseudoLipschitz (fun u : Fin k → ℝ => u c) 1 0 := fun u u' => by
  simpa using norm_le_pi_norm (u - u') c

variable {j k : ℕ} {Φ : (Fin j → ℝ) → Fin k → ℝ}

/-- A row map with pseudo-Lipschitz coordinates is polynomially bounded. -/
lemma CoordPL.growth (hΦ : CoordPL Φ) : ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ ξ, ‖Φ ξ‖ ≤ C * (1 + ‖ξ‖) ^ q := by
  choose L p hpl using hΦ
  refine ⟨∑ c, (|Φ 0 c| + |L c|), ∑ c, (p c + 1), by positivity, fun ξ => ?_⟩
  have h1 : 1 ≤ 1 + ‖ξ‖ := by linarith [norm_nonneg ξ]
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun c => ?_
  rw [Real.norm_eq_abs]
  refine ((hpl c).growth ξ).trans ?_
  gcongr
  · exact Finset.single_le_sum (f := fun c => |Φ 0 c| + |L c|) (fun _ _ => by positivity) (Finset.mem_univ c)
  · exact Finset.single_le_sum (f := fun c => p c + 1) (fun _ _ => Nat.zero_le _) (Finset.mem_univ c)

lemma CoordPL.comp {i : ℕ} {Ψ : (Fin i → ℝ) → Fin j → ℝ} (hΦ : CoordPL Φ) (hΨ : CoordPL Ψ) :
    CoordPL (fun ξ => Φ (Ψ ξ)) := fun c => by
  obtain ⟨L, p, h⟩ := hΦ c
  exact StableDeg.pl_comp_Z hΨ h

lemma CoordPL.continuous (hΦ : CoordPL Φ) : Continuous Φ := StableDeg.continuous_Z hΦ

/-- A row map with pseudo-Lipschitz coordinates has every polynomial moment under N(0, I_j). -/
lemma CoordPL.integrable_pow (hΦ : CoordPL Φ) (q : ℕ) : Integrable (fun ξ => (1 + ‖Φ ξ‖) ^ q) (stdPi j) := by
  obtain ⟨C, s, hC, hg⟩ := hΦ.growth
  refine integrable_stdPi_of_growth (hΦ.continuous.norm.const_add 1 |>.pow q).aestronglyMeasurable
    (C := (1 + C) ^ q) (r := s * q) fun ξ => ?_
  have h1 : 1 ≤ (1 + ‖ξ‖) ^ s := one_le_pow₀ (by linarith [norm_nonneg ξ])
  rw [abs_of_nonneg (by positivity), pow_mul, ← mul_pow]
  refine pow_le_pow_left₀ (by positivity) ?_ q
  nlinarith [hg ξ]

/-! ### The order-r integrated kernel -/

/-- ∫ q(Φ(ξ₁), …, Φ(ξ_r)) dξ over r iid N(0, I_j) rows, integrated one row at a time. -/
def vlim (Φ : (Fin j → ℝ) → Fin k → ℝ) : (r : ℕ) → ((Fin r → Fin k → ℝ) → ℝ) → ℝ
  | 0, q => q Fin.elim0
  | r + 1, q => ∫ ξ, vlim Φ r (fun w => q (Fin.cons (Φ ξ) w)) ∂(stdPi j)

/-- Prepending a row: ((v, z), w) ↦ (v, (z, w)). -/
def consHom (E X : Type*) [AddCommGroup E] [AddCommGroup X] (r : ℕ) :
    (E × X) × (Fin r → X) →+ E × (Fin (r + 1) → X) where
  toFun x := (x.1.1, Fin.cons x.1.2 x.2)
  map_zero' := by
    ext i
    · rfl
    · exact Fin.cases rfl (fun _ => rfl) i
  map_add' x y := by
    ext i
    · rfl
    · exact Fin.cases rfl (fun _ => rfl) i

lemma norm_consHom {X : Type*} [SeminormedAddCommGroup X] {r : ℕ} (x : (E × X) × (Fin r → X)) :
    ‖consHom E X r x‖ ≤ ‖x‖ := by
  simp only [consHom, AddMonoidHom.coe_mk, ZeroHom.coe_mk, Prod.norm_def]
  refine max_le (le_max_of_le_left (le_max_left _ _)) ((pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_)
  refine Fin.cases ?_ (fun l => ?_) i
  · simp only [Fin.cons_zero]
    exact le_max_of_le_left (le_max_right ‖x.1.1‖ ‖x.1.2‖)
  · simp only [Fin.cons_succ]
    exact le_max_of_le_right (norm_le_pi_norm x.2 l)

/-- **The order-r integrated kernel is pseudo-Lipschitz in the parameters**, of the same degree. -/
theorem vlim_pl (hΦ : CoordPL Φ) : ∀ (r : ℕ) {E : Type*} [SeminormedAddCommGroup E]
    {q : E × (Fin r → Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}, PLn q L p →
      ∃ L' : ℝ, PLn (fun v => vlim Φ r (fun w => q (v, w))) L' p
  | 0, E, _, q, L, p, hq => ⟨L, fun v v' => by
      have h := hq (v, Fin.elim0) (v', Fin.elim0)
      simp only [Prod.norm_def, Prod.fst_sub, Prod.snd_sub] at h
      have e : ∀ w : Fin 0 → Fin k → ℝ, ‖w‖ = 0 := fun w => by simp [Subsingleton.elim w 0]
      simpa [vlim, e] using h⟩
  | r + 1, E, _, q, L, p, hq => by
      obtain ⟨L', h⟩ := vlim_pl hΦ r (hq.comp_hom (consHom E (Fin k → ℝ) r) norm_consHom)
      exact ⟨_, h.integral hΦ.continuous.aestronglyMeasurable (hΦ.integrable_pow (p + 1))⟩

/-- **A positive bounded kernel has a positive bounded integrated kernel**: 0 < q ≤ B gives 0 < vlim ≤ B. -/
theorem vlim_pos (hΦ : CoordPL Φ) : ∀ (r : ℕ) {E : Type*} [SeminormedAddCommGroup E]
    {q : E × (Fin r → Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} {B : ℝ}, PLn q L p → (∀ x, 0 < q x ∧ q x ≤ B) →
      ∀ v, 0 < vlim Φ r (fun w => q (v, w)) ∧ vlim Φ r (fun w => q (v, w)) ≤ B
  | 0, E, _, q, L, p, B, _, hb, v => hb (v, Fin.elim0)
  | r + 1, E, _, q, L, p, B, hq, hb, v => by
      have hq' := hq.comp_hom (consHom E (Fin k → ℝ) r) norm_consHom
      have ih := vlim_pos hΦ r hq' fun x => hb _
      obtain ⟨L', hF⟩ := vlim_pl hΦ r hq'
      set g := fun ξ => vlim Φ r (fun w => q (consHom E (Fin k → ℝ) r ((v, Φ ξ), w)))
      have hg : Continuous g := hF.continuous.comp (continuous_const.prodMk hΦ.continuous)
      have hgi : Integrable g (stdPi j) :=
        Integrable.of_bound hg.aestronglyMeasurable B (Eventually.of_forall fun ξ => by
          rw [Real.norm_eq_abs, abs_of_pos (ih _).1]
          exact (ih _).2)
      have hsupp : Function.support g = Set.univ := Set.eq_univ_of_forall fun ξ => (ih _).1.ne'
      refine ⟨(integral_pos_iff_support_of_nonneg (fun ξ => (ih _).1.le) hgi).2 ?_, ?_⟩
      · rw [hsupp, measure_univ]
        exact one_pos
      · refine (integral_mono hgi (integrable_const B) fun ξ => (ih _).2).trans ?_
        simp

end TensorEngine.Programs.Outer
