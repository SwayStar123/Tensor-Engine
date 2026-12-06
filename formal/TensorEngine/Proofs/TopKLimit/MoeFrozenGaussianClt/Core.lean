import TensorEngine.Proofs.Limits.PLn
import TensorEngine.Proofs.Programs.Degenerate.FrozenDefs
import TensorEngine.Proofs.TopKLimit.Defs

/-! Shared tape representation and measurability for the frozen MoE logit CLT. -/

open MeasureTheory Filter Topology
noncomputable section

namespace TensorEngine.TopKLimit.FrozenClt
open Programs

abbrev Vec (k : ℕ) := Fin k → ℝ
abbrev Key (T B N : ℕ) := Hist (T+1) B N × Fin (T+1) × Fin B × Fin N
abbrev Slot := (k : ℕ) → Vec k → Vec k → ℝ

/-- Local scalar regularity with polynomial bounds in the row radius. -/
def Regular (f : Slot) : Prop :=
  ∀ k (s : Vec k), ∃ δ > 0, ∃ C : ℝ, ∃ p : ℕ,
    ∀ x y : Vec k × Vec k, ‖x.1 - s‖ < δ → ‖y.1 - s‖ < δ →
    DifferentiableAt ℝ (Function.uncurry (f k)) x ∧
    ‖fderiv ℝ (Function.uncurry (f k)) x - fderiv ℝ (Function.uncurry (f k)) y‖ ≤
      C * (1 + ‖x.2‖ + ‖y.2‖)^p * ‖x-y‖

/-- Coordinate selection is contractive in the row and scalar sup norms. -/
def selectCLM {k a : ℕ} (e : Fin a → Fin k) : Vec k →L[ℝ] Vec a :=
  ContinuousLinearMap.pi fun i => ContinuousLinearMap.proj (e i)

lemma norm_selectCLM {k a : ℕ} (e : Fin a → Fin k) (v : Vec k) :
    ‖selectCLM e v‖ ≤ ‖v‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg v)).2 fun i => norm_le_pi_norm v (e i)

/-- A derivative bound along a segment controls the remainder after subtracting the base derivative. -/
lemma norm_taylor_le {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup F] [NormedSpace ℝ F] {f : E → F} {D : E → E →L[ℝ] F} {x y : E} {C : ℝ}
    (hd : ∀ z ∈ segment ℝ x y, HasFDerivAt f (D z) z)
    (hC : ∀ z ∈ segment ℝ x y, ‖D z - D x‖ ≤ C * ‖y - x‖) :
    ‖f y - f x - D x (y - x)‖ ≤ C * ‖y - x‖ ^ 2 := by
  have h := (convex_segment x y).norm_image_sub_le_of_norm_hasFDerivWithin_le
    (fun z hz => ((hd z hz).sub (D x).hasFDerivAt).hasFDerivWithinAt)
    hC (left_mem_segment ℝ x y) (right_mem_segment ℝ x y)
  have he : f y - f x - D x (y - x) = (f y - D x y) - (f x - D x x) := by
    rw [map_sub]
    abel
  rw [he, pow_two, ← mul_assoc]
  exact h

/-- Polynomial bounds for values and derivatives on a fixed scalar neighborhood. -/
lemma Regular.row_envelope {f : Slot} (hf : Regular f) (k : ℕ) (s : Vec k) :
    ∃ δ > 0, ∃ C ≥ (0 : ℝ), ∃ p : ℕ,
      ∀ (R : ℝ), 0 ≤ R → ∀ x y : Vec k × Vec k,
        ‖x.1 - s‖ < δ → ‖y.1 - s‖ < δ → ‖x.2‖ ≤ R → ‖y.2‖ ≤ R →
        DifferentiableAt ℝ (Function.uncurry (f k)) x ∧
        ‖Function.uncurry (f k) x‖ ≤ C * (1 + R)^p ∧
        ‖fderiv ℝ (Function.uncurry (f k)) x‖ ≤ C * (1 + R)^p ∧
        ‖Function.uncurry (f k) x - Function.uncurry (f k) y‖ ≤ C * (1 + R)^p * ‖x - y‖ ∧
        ‖fderiv ℝ (Function.uncurry (f k)) x - fderiv ℝ (Function.uncurry (f k)) y‖ ≤
          C * (1 + R)^p * ‖x - y‖ := by
  obtain ⟨δ, hδ, C, p, h⟩ := hf k s
  let a : Vec k × Vec k := (s, 0)
  let F := Function.uncurry (f k)
  let D := fderiv ℝ F
  let A := |C| * (2 : ℝ)^p
  let K := ‖D a‖ + A
  have hA : 0 ≤ A := by
    dsimp [A]
    positivity
  have hK : 0 ≤ K := add_nonneg (norm_nonneg _) hA
  refine ⟨min δ 1, lt_min hδ zero_lt_one, ‖F a‖ + K, add_nonneg (norm_nonneg _) hK,
    p + 2, ?_⟩
  intro R hR x y hx hy hxR hyR
  let S := Metric.ball s (min δ 1) ×ˢ Metric.closedBall (0 : Vec k) R
  have hmem (z : Vec k × Vec k) : z ∈ S ↔ ‖z.1 - s‖ < min δ 1 ∧ ‖z.2‖ ≤ R := by
    simp [S, Set.mem_prod, Metric.mem_ball, Metric.mem_closedBall, dist_eq_norm]
  have ha : a ∈ S := (hmem a).2 (by simpa [a] using And.intro (lt_min hδ zero_lt_one) hR)
  have hxs : x ∈ S := (hmem x).2 ⟨hx, hxR⟩
  have hys : y ∈ S := (hmem y).2 ⟨hy, hyR⟩
  have hbase : 1 ≤ 1 + R := by linarith
  have hdist (z : Vec k × Vec k) (hz : z ∈ S) : ‖z - a‖ ≤ 1 + R := by
    obtain ⟨hzs, hzR⟩ := (hmem z).1 hz
    change max ‖z.1 - s‖ ‖z.2 - 0‖ ≤ 1 + R
    rw [sub_zero]
    exact max_le ((lt_of_lt_of_le hzs (min_le_right _ _)).le.trans hbase) (by linarith)
  have hscalar (z : Vec k × Vec k) (hz : z ∈ S) : ‖z.1 - s‖ < δ :=
    lt_of_lt_of_le ((hmem z).1 hz).1 (min_le_left _ _)
  have hd (z : Vec k × Vec k) (hz : z ∈ S) : DifferentiableAt ℝ F z :=
    (h z z (hscalar z hz) (hscalar z hz)).1
  have hdiff (u v : Vec k × Vec k) (hu : u ∈ S) (hv : v ∈ S) :
      ‖D u - D v‖ ≤ A * (1 + R)^p * ‖u - v‖ := by
    obtain ⟨_, huR⟩ := (hmem u).1 hu
    obtain ⟨_, hvR⟩ := (hmem v).1 hv
    have hb : 1 + ‖u.2‖ + ‖v.2‖ ≤ 2 * (1 + R) := by linarith
    calc
      _ ≤ C * (1 + ‖u.2‖ + ‖v.2‖)^p * ‖u - v‖ :=
        (h u v (hscalar u hu) (hscalar v hv)).2
      _ ≤ |C| * (2 * (1 + R))^p * ‖u - v‖ := by
        gcongr
        exact le_abs_self C
      _ = _ := by
        dsimp only [A]
        rw [mul_pow]
        ac_rfl
  have hD (z : Vec k × Vec k) (hz : z ∈ S) : ‖D z‖ ≤ K * (1 + R)^(p + 1) := by
    have hpow : 1 ≤ (1 + R)^(p + 1) := one_le_pow₀ hbase
    calc
      ‖D z‖ ≤ ‖D a‖ + ‖D z - D a‖ := norm_le_norm_add_norm_sub' _ _
      _ ≤ ‖D a‖ + A * (1 + R)^p * (1 + R) := by
        gcongr
        exact (hdiff z a hz ha).trans
          (mul_le_mul_of_nonneg_left (hdist z hz) (by positivity))
      _ = ‖D a‖ + A * (1 + R)^(p + 1) := by rw [pow_succ, mul_assoc]
      _ ≤ K * (1 + R)^(p + 1) := by
        change _ ≤ (‖D a‖ + A) * _
        rw [add_mul]
        exact add_le_add_left (le_mul_of_one_le_right (norm_nonneg _) hpow) _
  have hS : Convex ℝ S := (convex_ball _ _).prod (convex_closedBall _ _)
  have hF (u v : Vec k × Vec k) (hu : u ∈ S) (hv : v ∈ S) :
      ‖F u - F v‖ ≤ K * (1 + R)^(p + 1) * ‖u - v‖ :=
    hS.norm_image_sub_le_of_norm_fderiv_le hd hD hv hu
  have hvalue : ‖F x‖ ≤ (‖F a‖ + K) * (1 + R)^(p + 2) := calc
    ‖F x‖ ≤ ‖F a‖ + ‖F x - F a‖ := norm_le_norm_add_norm_sub' _ _
    _ ≤ ‖F a‖ + K * (1 + R)^(p + 1) * (1 + R) :=
      add_le_add_right ((hF x a hxs ha).trans
        (mul_le_mul_of_nonneg_left (hdist x hxs) (by positivity))) _
    _ = ‖F a‖ + K * (1 + R)^(p + 2) := by rw [mul_assoc, ← pow_succ]
    _ ≤ (‖F a‖ + K) * (1 + R)^(p + 2) := by
      rw [add_mul (‖F a‖) K]
      exact add_le_add_left (le_mul_of_one_le_right (norm_nonneg _) (one_le_pow₀ hbase)) _
  have hmajor : K * (1 + R)^(p + 1) ≤ (‖F a‖ + K) * (1 + R)^(p + 2) := by
    gcongr
    · exact le_add_of_nonneg_left (norm_nonneg _)
    · omega
  refine ⟨hd x hxs, hvalue, (hD x hxs).trans hmajor,
    (hF x y hxs hys).trans (mul_le_mul_of_nonneg_right hmajor (norm_nonneg _)), ?_⟩
  refine (hdiff x y hxs hys).trans (mul_le_mul_of_nonneg_right ?_ (norm_nonneg _))
  refine le_trans ?_ hmajor
  gcongr
  · exact le_add_of_nonneg_left (norm_nonneg _)
  · omega

/-- Polynomial derivative growth at a fixed scalar prefix. -/
lemma Regular.slot_growth {f : Slot} (hf : Regular f) (k : ℕ) (u : Vec k) :
    ∃ B ≥ 0, ∃ b : ℕ, ∀ z : Vec k,
      ‖fderiv ℝ (Function.uncurry (f k)) (u, z)‖ ≤ B * (1 + ‖z‖) ^ b := by
  obtain ⟨δ, hδ, B, hB, b, h⟩ := hf.row_envelope k u
  have hu : ‖u - u‖ < δ := by simpa using hδ
  exact ⟨B, hB, b, fun z => (h ‖z‖ (norm_nonneg z) (u, z) (u, z) hu hu le_rfl le_rfl).2.2.1⟩

/-- Fixed scalar parameters leave a pseudo-Lipschitz row function. -/
lemma Regular.row_pl {f : Slot} (hf : Regular f) (k : ℕ) (s : Vec k) :
    ∃ C q, Limits.PLn (f k s) C q := by
  obtain ⟨δ, hδ, C, _, q, h⟩ := hf.row_envelope k s
  refine ⟨C, q, fun x y => ?_⟩
  have hs : ‖s - s‖ < δ := by simpa using hδ
  simpa [Real.norm_eq_abs, Prod.norm_mk, add_assoc] using
    (h (‖x‖ + ‖y‖) (by positivity) (s, x) (s, y) hs hs (le_add_of_nonneg_right (norm_nonneg y))
      (le_add_of_nonneg_left (norm_nonneg x))).2.2.2.1

/-- One moment and matrix instruction per slot, all on the original Gaussian draw. -/
structure Tape where
  M : ℕ
  K : ℕ
  mat : ℕ → Fin M
  tr : ℕ → Bool
  φ : Slot
  ψ : Slot
  regφ : Regular φ
  regψ : Regular ψ

namespace Tape
variable (p : Tape)
abbrev Draw (n : ℕ) := Idx p.M n → ℝ
def law (n : ℕ) := matsLaw p.M n
def star : Vec p.K := fun j => GenX.momStar p.mat p.tr (fun _ => 1) p.φ p.ψ p.K j
def clamp (f : Slot) (s : Vec p.K) : Slot := fun k _ z =>
  f k (fun i => if h : i.val < p.K then s ⟨i.val,h⟩ else 0) z
def atParam (n : ℕ) (W : p.Draw n) (s : Vec p.K) : Vec p.K := fun j =>
  GenX.momF (p.clamp p.ψ s)
    (GenX.gvarsT p.mat p.tr (GenX.xM (fun _ => 1) (p.clamp p.φ s) (p.clamp p.ψ s)) n p.K W) j
def live (n : ℕ) (W : p.Draw n) : Vec p.K := fun j =>
  GenX.momF p.ψ (GenX.gvarsT p.mat p.tr (GenX.xM (fun _ => 1) p.φ p.ψ) n p.K W) j
def fine (v : ∀ n, p.Draw n → Vec p.K) (n : ℕ) (W : p.Draw n) : Vec p.K :=
  fun j => Real.sqrt n * (v n W j - p.star j)
def fixed (n : ℕ) (W : p.Draw n) := p.atParam n W p.star
end Tape

section Measurability

variable {N B n : ℕ} {act dact φ dφ : ℝ → ℝ} {dl : Fin B → ℝ → ℝ}

private lemma measurable_moeH1 (x : Fin 2 → ℝ) (i : Fin n) :
    Measurable (fun θ : MoeW N n => moeH1 θ x i) := by
  simp only [moeH1, Ops.linear_apply, wU]
  fun_prop

lemma measurable_moeH (ha : Measurable act) (x : Fin 2 → ℝ)
    (i : Fin n) : Measurable (fun θ : MoeW N n => moeH act θ x i) :=
  ha.comp (measurable_moeH1 x i)

lemma measurable_moeLogit (ha : Measurable act) (cR : ℝ) (x : Fin 2 → ℝ)
    (e : Fin N) : Measurable (fun θ : MoeW N n => moeLogit act cR θ x e) := by
  have hh (i : Fin n) := measurable_moeH (N := N) ha x i
  simp only [moeLogit, wQ]
  fun_prop

/-- A held-selection SGD step is Borel coordinatewise. -/
lemma measurable_moeSgdStep (ha : Measurable act) (hda : Measurable dact)
    (hφ : Measurable φ) (hdφ : Measurable dφ) (hdl : ∀ b, Measurable (dl b))
    (cR η : ℝ) (xs : Fin B → Fin 2 → ℝ) (S : Fin B → Finset (Fin N)) :
    Measurable (moeSgdStep act dact φ dφ cR η dl xs S : MoeW N n → MoeW N n) := by
  have hlogit (b : Fin B) (e : Fin N) :=
    measurable_moeLogit (n := n) ha cR (xs b) e
  have hh1 (b : Fin B) (i : Fin n) := measurable_moeH1 (N := N) (xs b) i
  have hh (b : Fin B) (i : Fin n) := measurable_moeH (N := N) ha (xs b) i
  have hh2 (b : Fin B) (e : Fin N) (i : Fin n) :
      Measurable (fun θ : MoeW N n => moeH2 act θ (xs b) e i) := by
    simp only [moeH2, Ops.linear_apply, wW]
    fun_prop
  have hu (b : Fin B) (e : Fin N) (i : Fin n) :
      Measurable (fun θ : MoeW N n => moeU act θ (xs b) e i) := by
    simp only [moeU, Ops.linear_apply, wW2]
    fun_prop
  have hgate (b : Fin B) (e : Fin N) :
      Measurable (fun θ : MoeW N n => moeGate act φ cR (S b) θ (xs b) e) := by
    by_cases he : e ∈ S b
    · simp only [moeGate, ite_eq_left he]
      fun_prop
    · simp only [moeGate, ite_eq_right he]
      exact measurable_const
  have hy (b : Fin B) (i : Fin n) :
      Measurable (fun θ : MoeW N n => moeY act φ cR (S b) θ (xs b) i) := by
    simp only [moeY]
    fun_prop
  have hout (b : Fin B) :
      Measurable (fun θ : MoeW N n => moeOut act φ cR (S b) θ (xs b)) := by
    simp only [moeOut, Ops.linear_apply, wv]
    fun_prop
  have hdlogit (b : Fin B) (e : Fin N) :
      Measurable (fun θ : MoeW N n => moeDLogit act φ dφ cR (S b) θ (xs b) e) := by
    by_cases he : e ∈ S b
    · simp only [moeDLogit, ite_eq_left he, wv]
      fun_prop
    · simp only [moeDLogit, ite_eq_right he]
      exact measurable_const
  have hδ2 (b : Fin B) (e : Fin N) (i : Fin n) :
      Measurable (fun θ : MoeW N n => moeDelta2 act dact φ cR (S b) θ (xs b)
        (dl b (moeOut act φ cR (S b) θ (xs b))) e i) := by
    simp only [moeDelta2, Ops.linearT_apply, wW2, wv]
    fun_prop
  have hδh (b : Fin B) (i : Fin n) :
      Measurable (fun θ : MoeW N n => moeDeltaH act dact φ dφ cR (S b) θ (xs b)
        (dl b (moeOut act φ cR (S b) θ (xs b))) i) := by
    simp only [moeDeltaH, Ops.linearT_apply, wQ, wW]
    fun_prop
  change Measurable (fun θ : MoeW N n => moeSgdStep act dact φ dφ cR η dl xs S θ)
  simp only [moeSgdStep, moeBatchGrad, moeGrad, wU, wQ, wW, wW2, wv]
  repeat' apply Measurable.prodMk
  all_goals
    simp only [measurable_pi_iff]
    intros
    fun_prop

end Measurability

end TensorEngine.TopKLimit.FrozenClt
