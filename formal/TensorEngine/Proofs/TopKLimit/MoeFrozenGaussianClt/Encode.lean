import TensorEngine.Proofs.TopKLimit.MoeFrozenGaussianClt.Core
import TensorEngine.Proofs.Programs.Initial.Law

open MeasureTheory Filter Topology
noncomputable section
namespace TensorEngine.TopKLimit.B6
open Programs

abbrev Key (T B N : ℕ) := Hist (T+1) B N × Fin (T+1) × Fin B × Fin N
abbrev Col (N : ℕ) := ∀ n, MoeW N n → Vec n

def mean {N} (x : Col N) (n) (w : MoeW N n) := (∑ i, x n w i) / n

/-- Scalar-only primitives: e.g. a gate evaluated on a vector of *logits*, not 1/D on a
free denominator (the latter would be singular at zero). -/
def ScalarSmooth {k} (f : Vec k → ℝ) : Prop :=
  Differentiable ℝ f ∧ ∀ s, ∃ δ > 0, ∃ L : ℝ, ∀ x ∈ Metric.ball s δ, ∀ y ∈ Metric.ball s δ, ‖fderiv ℝ f x - fderiv ℝ f y‖ ≤ L * ‖x-y‖

/-- On a fixed scalar neighborhood, values, derivatives, and their Lipschitz bounds
grow at most polynomially in the row radius. -/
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

/-- P420 Astra §2, regularity of tape expressions [M]. Composition uses polynomial
growth of the inner row and its derivative, obtained by anchoring at row zero on the scalar ball. -/
lemma regular_map {f : Slot} (hf : Regular f) {g dg : ℝ → ℝ} (hg : C11W g dg) :
    Regular (fun k s z => g (f k s z)) := by
  sorry

private lemma norm_smul_sub_smul_le {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {a b : ℝ} {u v : E} {A B d : ℝ}
    (hb : ‖b‖ ≤ A) (hu : ‖u‖ ≤ B) (hab : ‖a - b‖ ≤ A * d)
    (huv : ‖u - v‖ ≤ B * d) (hd : 0 ≤ d) :
    ‖a • u - b • v‖ ≤ 2 * (A * B) * d := by
  have heq : a • u - b • v = (a - b) • u + b • (u - v) := by
    rw [sub_smul, smul_sub]
    abel
  have hA := (norm_nonneg b).trans hb
  have hB := (norm_nonneg u).trans hu
  calc
    _ ≤ ‖(a - b) • u‖ + ‖b • (u - v)‖ := by
      rw [heq]
      exact norm_add_le _ _
    _ ≤ (A * d) * B + A * (B * d) := by
      simp only [norm_smul]
      gcongr
    _ = _ := by ring

/-- P420 Astra §2, product and sum rule [S]. Polynomial envelopes absorb the two values
and derivatives on the same local scalar ball; this is also the backward-product rule. -/
lemma regular_arithmetic {f g : Slot} (hf : Regular f) (hg : Regular g) :
    Regular (fun k s z => f k s z * g k s z) ∧ Regular (fun k s z => f k s z + g k s z) := by
  constructor
  · intro k s
    obtain ⟨δf, hδf, Cf, _, p, hf⟩ := hf.row_envelope k s
    obtain ⟨δg, hδg, Cg, _, q, hg⟩ := hg.row_envelope k s
    refine ⟨min δf δg, lt_min hδf hδg, 4 * (Cf * Cg), p + q, ?_⟩
    intro x y hx hy
    let R := ‖x.2‖ + ‖y.2‖
    have hR : 0 ≤ R := by positivity
    have hxR : ‖x.2‖ ≤ R := le_add_of_nonneg_right (norm_nonneg _)
    have hyR : ‖y.2‖ ≤ R := le_add_of_nonneg_left (norm_nonneg _)
    obtain ⟨hfx, _, hDx, hFxy, hDxy⟩ :=
      hf R hR x y (lt_min_iff.mp hx).1 (lt_min_iff.mp hy).1 hxR hyR
    obtain ⟨hfy, hFy, _, _, _⟩ :=
      hf R hR y x (lt_min_iff.mp hy).1 (lt_min_iff.mp hx).1 hyR hxR
    obtain ⟨hgx, _, hEx, hGxy, hExy⟩ :=
      hg R hR x y (lt_min_iff.mp hx).2 (lt_min_iff.mp hy).2 hxR hyR
    obtain ⟨hgy, hGy, _, _, _⟩ :=
      hg R hR y x (lt_min_iff.mp hy).2 (lt_min_iff.mp hx).2 hyR hxR
    change DifferentiableAt ℝ (fun z => Function.uncurry (f k) z * Function.uncurry (g k) z) x ∧ _
    refine ⟨hfx.mul hgx, ?_⟩
    change ‖fderiv ℝ (fun z => Function.uncurry (f k) z * Function.uncurry (g k) z) x -
      fderiv ℝ (fun z => Function.uncurry (f k) z * Function.uncurry (g k) z) y‖ ≤ _
    rw [fderiv_fun_mul hfx hgx, fderiv_fun_mul hfy hgy, add_sub_add_comm]
    refine (norm_add_le _ _).trans (le_trans (add_le_add
      (norm_smul_sub_smul_le hFy hEx hFxy hExy (norm_nonneg _))
      (norm_smul_sub_smul_le hGy hDx hGxy hDxy (norm_nonneg _))) ?_)
    rw [add_assoc 1 ‖x.2‖ ‖y.2‖]
    change _ ≤ 4 * (Cf * Cg) * (1 + R)^(p + q) * ‖x - y‖
    rw [pow_add]
    apply le_of_eq
    ring
  · intro k s
    obtain ⟨δf, hδf, Cf, p, hf⟩ := hf k s
    obtain ⟨δg, hδg, Cg, q, hg⟩ := hg k s
    refine ⟨min δf δg, lt_min hδf hδg, |Cf| + |Cg|, p + q, ?_⟩
    intro x y hx hy
    obtain ⟨hfx, hFxy⟩ := hf x y (lt_min_iff.mp hx).1 (lt_min_iff.mp hy).1
    obtain ⟨hgx, hGxy⟩ := hg x y (lt_min_iff.mp hx).2 (lt_min_iff.mp hy).2
    have hfy := (hf y x (lt_min_iff.mp hy).1 (lt_min_iff.mp hx).1).1
    have hgy := (hg y x (lt_min_iff.mp hy).2 (lt_min_iff.mp hx).2).1
    refine ⟨hfx.add hgx, ?_⟩
    change ‖fderiv ℝ (fun z => Function.uncurry (f k) z + Function.uncurry (g k) z) x -
      fderiv ℝ (fun z => Function.uncurry (f k) z + Function.uncurry (g k) z) y‖ ≤ _
    rw [fderiv_fun_add hfx hgx, fderiv_fun_add hfy hgy, add_sub_add_comm, add_mul, add_mul]
    have hb : 1 ≤ 1 + ‖x.2‖ + ‖y.2‖ := by
      linarith [norm_nonneg x.2, norm_nonneg y.2]
    refine (norm_add_le _ _).trans (add_le_add (hFxy.trans ?_) (hGxy.trans ?_))
    · gcongr
      · exact le_abs_self Cf
      · exact Nat.le_add_right p q
    · gcongr
      · exact le_abs_self Cg
      · exact Nat.le_add_left q p

/-- P420 Astra §2, scalar localization [S]. A scalar function of stored moments,
broadcast to every row, needs *no* global polynomial growth in those moments. -/
lemma regular_scalar (f : (k : ℕ) → Vec k → ℝ) (hf : ∀ k, ScalarSmooth (f k)) :
    Regular (fun k s _ => f k s) := by
  intro k s
  obtain ⟨hd, h⟩ := hf k
  obtain ⟨δ, hδ, L, hL⟩ := h s
  let P := ContinuousLinearMap.fst ℝ (Vec k) (Vec k)
  have hP : ‖P‖ ≤ 1 :=
    P.opNorm_le_bound zero_le_one fun z => by
      rw [one_mul]
      exact norm_fst_le z
  have hcomp (x : Vec k × Vec k) :
      HasFDerivAt (Function.uncurry (fun s _ => f k s)) ((fderiv ℝ (f k) x.1).comp P) x :=
    (hd x.1).hasFDerivAt.comp x P.hasFDerivAt
  refine ⟨δ, hδ, max L 0, 0, ?_⟩
  intro x y hx hy
  refine ⟨(hcomp x).differentiableAt, ?_⟩
  simp only [(hcomp x).fderiv, (hcomp y).fderiv, pow_zero, mul_one]
  rw [← ContinuousLinearMap.sub_comp]
  have hxy := hL x.1 (by simpa [dist_eq_norm] using hx) y.1 (by simpa [dist_eq_norm] using hy)
  calc
    _ ≤ ‖fderiv ℝ (f k) x.1 - fderiv ℝ (f k) y.1‖ * ‖P‖ := ContinuousLinearMap.opNorm_comp_le _ _
    _ ≤ ‖fderiv ℝ (f k) x.1 - fderiv ℝ (f k) y.1‖ :=
      mul_le_of_le_one_right (norm_nonneg _) hP
    _ ≤ L * ‖x.1 - y.1‖ := hxy
    _ ≤ max L 0 * ‖x - y‖ := by
      calc
        _ ≤ max L 0 * ‖x.1 - y.1‖ :=
          mul_le_mul_of_nonneg_right (le_max_left _ _) (norm_nonneg _)
        _ ≤ _ := mul_le_mul_of_nonneg_left (norm_fst_le (x - y)) (le_max_right _ _)

/-- Syntax by denotation; in particular a statistic instruction can only use *averages*
as scalar arguments. Each matrix constructor refers to a named matrix of the common draw. -/
inductive Writable (N : ℕ) : Col N → Prop where
  | const (a : ℝ) : Writable N (fun _ _ _ => a)
  | input (l : Fin 2) : Writable N (fun _ w i => wU w i l)
  | router (e : Fin N) : Writable N (fun _ w => wQ w e)
  | readout : Writable N (fun _ w => wv w)
  | scaleMap {g dg : ℝ → ℝ} (hg : C11W g dg) {x} (hx : Writable N x) :
      Writable N (fun n w i => g (x n w i))
  | add {x y} (hx : Writable N x) (hy : Writable N y) :
      Writable N (fun n w i => x n w i + y n w i)
  | mul {x y} (hx : Writable N x) (hy : Writable N y) :
      Writable N (fun n w i => x n w i * y n w i)
  | stat {k} (f : Vec k → ℝ) (hf : ScalarSmooth f) {x : Fin k → Col N}
      (hx : ∀ a, Writable N (x a)) :
      Writable N (fun n w _ => f (fun a => mean (x a) n w))
  | query (second tr : Bool) (e : Fin N) {x} (hx : Writable N x) :
      Writable N (fun n w =>
        let A := if second then wW2 w e else wW w e
        (if tr then Ops.linearT else Ops.linear) (1 / Real.sqrt n) A (x n w))

/-- Compilability of a trained state. Square weights only occur by their action in
either orientation; demanding writable *entries* would not justify a NETSOR encoding. -/
def Represents {N} (θ : ∀ n, MoeW N n → MoeW N n) : Prop :=
  (∀ l, Writable N (fun n w i => wU (θ n w) i l)) ∧
  (∀ e, Writable N (fun n w => wQ (θ n w) e)) ∧
  Writable N (fun n w => wv (θ n w)) ∧
  ∀ (second tr : Bool) (e : Fin N) (x : Col N), Writable N x →
      Writable N (fun n w =>
        let A := if second then wW2 (θ n w) e else wW (θ n w) e
        (if tr then Ops.linearT else Ops.linear) (1 / Real.sqrt n) A (x n w))

/-- Astra §2, common initialization [S]. The untrained state has writable seed
columns and Gaussian matrix actions directly by the constructors. -/
lemma init_represents (N) : Represents (N := N) (fun _ w => w) := by
  sorry

/-- Astra §2, scalar regularity [M]. Both gate and gate-gradient prefactors are locally
C¹,¹ as functions of logits; outside S (including S empty) no reciprocal is needed. -/
lemma gate_regular {N} {φ dφ ddφ : ℝ → ℝ} (h : C11W φ dφ) (h' : C11W dφ ddφ)
    (hp : ∀ z, 0 < φ z) (S : Finset (Fin N)) (e : Fin N) (grad : Bool) :
    ScalarSmooth (fun x : Vec N => if e ∈ S then
      (if grad then dφ (x e) else φ (x e)) / ∑ j ∈ S, φ (x j) else 0) := by
  sorry

/-- Astra §2 last display [S]. Acting with a sum of normalized outer products uses
only row columns and empirical inner products. Transposition exchanges d and h. -/
lemma outer_action {n B : ℕ} (d h : Fin B → Vec n) (x : Vec n) (c : Fin B → ℝ) (tr : Bool) :
    (if tr then Ops.linearT else Ops.linear) 1
        (fun i j => (∑ b, c b * d b i * h b j) / n) x =
      fun i => ∑ b, c b * (if tr then h b i else d b i) *
        ((∑ j, (if tr then d b j else h b j) * x j) / n) := by
  funext i
  cases tr <;>
    simp only [Bool.false_eq_true, ite_false, ite_true, Ops.linear_apply, Ops.linearT_apply, mul_one] <;>
    simp_rw [div_eq_mul_inv, Finset.sum_mul, Finset.mul_sum] <;>
    rw [Finset.sum_comm] <;>
    exact Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun j _ => by ring

variable {N B T : ℕ} {act dact ddact φ dφ ddφ : ℝ → ℝ} {dl ddl : Fin B → ℝ → ℝ}

/-- The factor vectors in the two normalized SGD updates, prior to summing over tokens.
The loss derivative is already included in δ2 and in the W2 output-side factor. -/
def gradFactors {N n} (act dact φ : ℝ → ℝ) (S : Finset (Fin N)) (x : Fin 2 → ℝ)
    (dl : ℝ → ℝ) (w : MoeW N n) (second : Bool) (e : Fin N) : Vec n × Vec n :=
  let c := 1 / (n:ℝ)
  let χ := dl (moeOut act φ c S w x)
  if second then
    (fun i => χ * moeGate act φ c S w x e * wv w i, fun j => act (moeH2 act w x e j))
  else
    (moeDelta2 act dact φ c S w x χ e, moeH act w x)

/-- Astra §2, forward/backward columns [M]. Both gradient factors are writable:
gate_regular on averages only, pointwise forward activation and derivative, same W2 transpose. -/
lemma factors_writable (hs : MoeSmooth act dact ddact φ dφ ddφ) {l l' : ℝ → ℝ}
    (hl : C11W l l') {θ : ∀ n, MoeW N n → MoeW N n} (hw : Represents θ)
    (S : Finset (Fin N)) (x : Fin 2 → ℝ) (second : Bool) (e : Fin N) :
    Writable N (fun n w => (gradFactors act dact φ S x l (θ n w) second e).1) ∧
    Writable N (fun n w => (gradFactors act dact φ S x l (θ n w) second e).2) := by
  sorry

private lemma writable_sum {I : Type*} (s : Finset I) {x : I → Col N}
    (hx : ∀ a ∈ s, Writable N (x a)) :
    Writable N (fun n w i => ∑ a ∈ s, x a n w i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa only [Finset.sum_empty] using Writable.const (N := N) 0
  | @insert a s ha ih =>
    simp only [Finset.sum_insert ha]
    exact (hx a (Finset.mem_insert_self _ _)).add
      (ih fun b hb => hx b (Finset.mem_insert_of_mem hb))

private lemma writable_sub {x y : Col N} (hx : Writable N x) (hy : Writable N y) :
    Writable N (fun n w i => x n w i - y n w i) := by
  simpa only [neg_one_mul, sub_eq_add_neg] using hx.add ((Writable.const (-1)).mul hy)

private lemma writable_mean {x : Col N} (hx : Writable N x) :
    Writable N (fun n w _ => mean x n w) := by
  let P : Vec 1 →L[ℝ] ℝ := ContinuousLinearMap.proj 0
  exact Writable.stat P ⟨P.differentiable, fun s =>
    ⟨1, zero_lt_one, 0, by
      intro x _ y _
      simp only [P.fderiv, sub_self, norm_zero, zero_mul, le_refl]⟩⟩
    (fun _ => hx)

private lemma c11_derivative_locallyLipschitz {g dg : ℝ → ℝ} (h : C11W g dg) :
    LocallyLipschitz dg := by
  obtain ⟨L, p, hL⟩ := h.2
  intro s
  refine ⟨⟨|L| * (1 + (|s| + 1) + (|s| + 1))^p, by positivity⟩,
    Metric.ball s 1, Metric.ball_mem_nhds s zero_lt_one,
    LipschitzOnWith.of_dist_le_mul fun x hx y hy => ?_⟩
  have bound (z : ℝ) (hz : z ∈ Metric.ball s 1) : |z| ≤ |s| + 1 := by
    have hz' : |z - s| < 1 := by simpa [Metric.mem_ball, Real.dist_eq] using hz
    calc
      |z| = |s + (z - s)| := by ring_nf
      _ ≤ |s| + |z - s| := abs_add_le _ _
      _ ≤ _ := by linarith
  simp only [Real.dist_eq]
  refine (hL x y).trans (mul_le_mul_of_nonneg_right ?_ (abs_nonneg _))
  change L * (1 + |x| + |y|)^p ≤ |L| * (1 + (|s| + 1) + (|s| + 1))^p
  gcongr
  · exact le_abs_self L
  · exact bound x hx
  · exact bound y hy

private lemma scalarSmooth_of_derivative {f : Vec N → ℝ} {D : Vec N → Vec N →L[ℝ] ℝ}
    (hd : ∀ z, HasFDerivAt f (D z) z) (hD : LocallyLipschitz D) : ScalarSmooth f := by
  have heq : fderiv ℝ f = D := funext fun z => (hd z).fderiv
  refine ⟨fun z => (hd z).differentiableAt, fun s => ?_⟩
  obtain ⟨K, u, hu, hK⟩ := hD s
  obtain ⟨r, hr, hru⟩ := Metric.mem_nhds_iff.mp hu
  rw [heq]
  refine ⟨r, hr, K, fun x hx y hy => ?_⟩
  simpa only [dist_eq_norm] using hK.dist_le_mul x (hru hx) y (hru hy)

private lemma scalarSmooth_inv {f : Vec N → ℝ} {D : Vec N → Vec N →L[ℝ] ℝ}
    (hd : ∀ z, HasFDerivAt f (D z) z) (hD : LocallyLipschitz D) (hnz : ∀ z, f z ≠ 0) :
    ScalarSmooth (fun z => (f z)⁻¹) := by
  have hc : LocallyLipschitz (fun z => -(f z ^ 2)⁻¹) := by as_aux_lemma =>
    have hC : ContDiff ℝ 1 f :=
      contDiff_one_iff_hasFDerivAt.mpr ⟨D, hD.continuous, hd⟩
    have hpow : ContDiff ℝ 1 (fun z => f z ^ 2) := hC.pow 2
    have hcip : ContDiff ℝ 1 (fun z => (f z ^ 2)⁻¹) :=
      hpow.inv (fun z => pow_ne_zero 2 (hnz z))
    exact hcip.neg.locallyLipschitz
  have hdf (z : Vec N) : HasFDerivAt (fun z => (f z)⁻¹) ((-(f z ^ 2)⁻¹) • D z) z := by as_aux_lemma =>
    exact (hasDerivAt_inv (hnz z)).comp_hasFDerivAt z (hd z)
  have hlip : LocallyLipschitz (fun z => (-(f z ^ 2)⁻¹) • D z) := by as_aux_lemma =>
    have hsmul : LocallyLipschitz (fun q : ℝ × (Vec N →L[ℝ] ℝ) => q.1 • q.2) :=
      (contDiff_fst.smul (𝕜 := ℝ) (𝕜' := ℝ) (n := 1) contDiff_snd).locallyLipschitz
    simpa only [Function.comp_def] using hsmul.comp (hc.prodMk hD)
  exact scalarSmooth_of_derivative (f := fun z => (f z)⁻¹)
    (D := fun z => (-(f z ^ 2)⁻¹) • D z) hdf hlip

/-- The gate denominator is inverted only on the scalar logits, where it is positive. -/
private lemma reciprocal_score_sum {φ dφ : ℝ → ℝ} (h : C11W φ dφ) (hp : ∀ z, 0 < φ z)
    (S : Finset (Fin N)) (hS : S.Nonempty) :
    ScalarSmooth (fun z : Vec N => (∑ e ∈ S, φ (z e))⁻¹) := by
  let D (z : Vec N) := ∑ e ∈ S, φ (z e)
  let P (e : Fin N) : Vec N →L[ℝ] ℝ := ContinuousLinearMap.proj e
  have hD (z : Vec N) :
      HasFDerivAt D (∑ e ∈ S, dφ (z e) • P e) z :=
    HasFDerivAt.fun_sum fun e _ => (h.1 (z e)).comp_hasFDerivAt z (P e).hasFDerivAt
  have hder : LocallyLipschitz (fun z : Vec N => ∑ e ∈ S, dφ (z e) • P e) := by
    have he (e : Fin N) : LocallyLipschitz (fun z : Vec N => dφ (z e) • P e) := by
      exact ((ContinuousLinearMap.smulRight (ContinuousLinearMap.id ℝ ℝ) (P e)).lipschitzWith.locallyLipschitz).comp
        ((c11_derivative_locallyLipschitz h).comp (P e).lipschitzWith.locallyLipschitz)
    classical
    clear hS hD D
    induction S using Finset.induction_on with
    | empty => simpa only [Finset.sum_empty] using LocallyLipschitz.const (α := Vec N) (0 : Vec N →L[ℝ] ℝ)
    | @insert e s he' ih =>
      simp only [Finset.sum_insert he']
      exact (he e).add ih
  exact scalarSmooth_inv hD hder fun z => (Finset.sum_pos (fun e _ => hp (z e)) hS).ne'

/-- Astra §2, vector SGD update [M]. The rescaled U, Q and v increments are finite sums
of products of writable columns. In δh use the *trained* transpose action from Represents. -/
lemma vector_step (hs : MoeSmooth act dact ddact φ dφ ddφ) (hl : ∀ b, C11W (dl b) (ddl b))
    (η : ℝ) (xs : Fin B → Fin 2 → ℝ) (S : Fin B → Finset (Fin N))
    {θ : ∀ n, MoeW N n → MoeW N n} (hw : Represents θ) :
    let θnew := fun (n : ℕ) w => moeSgdStep act dact φ dφ (1/(n:ℝ)) η dl xs S (θ n w)
    (∀ l, Writable N (fun n w i => wU (θnew n w) i l)) ∧
    (∀ e, Writable N (fun n w => wQ (θnew n w) e)) ∧ Writable N (fun n w => wv (θnew n w)) := by
  classical
  have hU (l : Fin 2) := hw.1 l
  have hQ (e : Fin N) := hw.2.1 e
  have hv := hw.2.2.1
  let G (b : Fin B) (n : ℕ) (w : MoeW N n) :=
    moeGrad act dact φ dφ (1 / (n : ℝ)) (S b) (θ n w) (xs b)
      (dl b (moeOut act φ (1 / (n : ℝ)) (S b) (θ n w) (xs b)))
  have hgrad (b : Fin B) :
      (∀ l, Writable N (fun n w i => n * wU (G b n w) i l)) ∧
      (∀ e, Writable N (fun n w i => n * wQ (G b n w) e i)) ∧
      Writable N (fun n w i => n * wv (G b n w) i) := by
    let x := xs b
    let s := S b
    have hh1 : Writable N (fun n w => moeH1 (θ n w) x) := by
      convert writable_sum Finset.univ (fun l _ => (hU l).mul (Writable.const (x l))) using 1
      funext n w i
      rw [moeH1, Ops.linear_apply, mul_one]
    have hh : Writable N (fun n w => moeH act (θ n w) x) := hh1.scaleMap hs.act_c11
    have hu (e : Fin N) : Writable N (fun n w => moeU act (θ n w) x e) :=
      hw.2.2.2 true false e _ ((hw.2.2.2 false false e _ hh).scaleMap hs.act_c11)
    let L (e : Fin N) : Col N := fun n w i => wQ (θ n w) e i * moeH act (θ n w) x i
    have hL (e : Fin N) : Writable N (L e) := (hQ e).mul hh
    have hlogit (n : ℕ) (w : MoeW N n) (e : Fin N) :
        mean (L e) n w = moeLogit act (1 / (n : ℝ)) (θ n w) x e := by
      simp only [mean, L, moeLogit, one_div_mul_eq_div]
    have hden (hs' : s.Nonempty) :
        Writable N (fun n w _ => (∑ e ∈ s, φ (moeLogit act (1 / (n : ℝ)) (θ n w) x e))⁻¹) := by
      simpa only [hlogit] using
        Writable.stat _ (reciprocal_score_sum hs.φ_c11 hs.φ_pos s hs') hL
    have hgate (e : Fin N) :
        Writable N (fun n w _ => moeGate act φ (1 / (n : ℝ)) s (θ n w) x e) := by
      by_cases he : e ∈ s
      · simpa only [moeGate, he, ite_true, div_eq_mul_inv, hlogit] using
          ((writable_mean (hL e)).scaleMap hs.φ_c11).mul (hden ⟨e, he⟩)
      · simpa only [moeGate, he, ite_false] using Writable.const (N := N) 0
    have hy : Writable N (fun n w => moeY act φ (1 / (n : ℝ)) s (θ n w) x) :=
      writable_sum s fun e _ => (hgate e).mul (hu e)
    let χ (n : ℕ) (w : MoeW N n) :=
      dl b (moeOut act φ (1 / (n : ℝ)) s (θ n w) x)
    have hχ : Writable N (fun n w _ => χ n w) := by
      simpa only [χ, moeOut, Ops.linear_apply, mean, one_div, div_eq_mul_inv, one_mul] using
        (writable_mean (hv.mul hy)).scaleMap (hl b)
    let r (n : ℕ) (w : MoeW N n) (e : Fin N) := (1 / (n : ℝ)) *
      ∑ i, wv (θ n w) i * moeU act (θ n w) x e i
    have hr (e : Fin N) : Writable N (fun n w _ => r n w e) := by
      simpa only [mean, r, one_div_mul_eq_div] using
        writable_mean (hv.mul (hu e))
    have hdlogit (e : Fin N) :
        Writable N (fun n w _ => moeDLogit act φ dφ (1 / (n : ℝ)) s (θ n w) x e) := by
      by_cases he : e ∈ s
      · simpa only [moeDLogit, he, ite_true, div_eq_mul_inv, hlogit, r] using
          (((writable_mean (hL e)).scaleMap hs.dφ_c11).mul (hden ⟨e, he⟩)).mul
            (writable_sub (hr e) (writable_sum s fun j _ => (hgate j).mul (hr j)))
      · simpa only [moeDLogit, he, ite_false] using Writable.const (N := N) 0
    have hδ2 (e : Fin N) : Writable N (fun n w =>
        moeDelta2 act dact φ (1 / (n : ℝ)) s (θ n w) x (χ n w) e) :=
      (factors_writable hs (hl b) hw s x false e).1
    have hδh : Writable N (fun n w =>
        moeDeltaH act dact φ dφ (1 / (n : ℝ)) s (θ n w) x (χ n w)) := by
      have hsum := writable_sum Finset.univ fun e _ =>
        ((hχ.mul (hdlogit e)).mul (hQ e)).add (hw.2.2.2 false true e _ (hδ2 e))
      convert hsum using 1
      funext n w i
      have hn : (n : ℝ) ≠ 0 := by exact_mod_cast (Fin.pos i).ne'
      simp only [moeDeltaH, mul_div_cancel₀ 1 hn, one_mul, Bool.false_eq_true, ite_false, ite_true]
    refine ⟨fun l => ?_, fun e => ?_, ?_⟩
    · convert (hδh.mul (hh1.scaleMap hs.dact_c11)).mul (Writable.const (x l)) using 1
      funext n w i
      have hn : (n : ℝ) ≠ 0 := by exact_mod_cast (Fin.pos i).ne'
      change (n : ℝ) * (_ / n) = _
      rw [mul_div_cancel₀ _ hn]
    · convert (hχ.mul (hdlogit e)).mul hh using 1
      funext n w i
      have hn : (n : ℝ) ≠ 0 := by exact_mod_cast (Fin.pos i).ne'
      change (n : ℝ) * (χ n w * _ * (1 / (n : ℝ)) * moeH act (θ n w) x i) = _
      rw [← mul_assoc, mul_left_comm (↑n : ℝ), mul_div_cancel₀ 1 hn, mul_one]
    · convert hχ.mul hy using 1
      funext n w i
      have hn : (n : ℝ) ≠ 0 := by exact_mod_cast (Fin.pos i).ne'
      change (n : ℝ) * (_ / n) = _
      rw [mul_div_cancel₀ _ hn]
  refine ⟨fun l => ?_, fun e => ?_, ?_⟩
  · convert writable_sub (hU l) ((Writable.const η).mul
      (writable_sum Finset.univ fun b _ => (hgrad b).1 l)) using 1
    funext n w i
    change _ - η * n * (∑ b, wU (G b n w) i l) = _
    rw [mul_assoc, Finset.mul_sum]
  · convert writable_sub (hQ e) ((Writable.const η).mul
      (writable_sum Finset.univ fun b _ => (hgrad b).2.1 e)) using 1
    funext n w i
    change _ - η * n * (∑ b, wQ (G b n w) e i) = _
    rw [mul_assoc, Finset.mul_sum]
  · convert writable_sub hv ((Writable.const η).mul
      (writable_sum Finset.univ fun b _ => (hgrad b).2.2)) using 1
    funext n w i
    change _ - η * n * (∑ b, wv (G b n w) i) = _
    rw [mul_assoc, Finset.mul_sum]

private lemma normalized_outer_step {n B : ℕ} (A : Fin n → Vec n) (x : Vec n)
    (d h : Fin B → Vec n) (η : ℝ) (tr : Bool) :
    (if tr then Ops.linearT else Ops.linear) (1 / Real.sqrt n)
        (fun i j => A i j - η * n * ∑ b, d b i * h b j / (n * Real.sqrt n)) x =
      fun i => (if tr then Ops.linearT else Ops.linear) (1 / Real.sqrt n) A x i -
        η * ∑ b, (if tr then h b i else d b i) *
          ((∑ j, (if tr then d b j else h b j) * x j) / n) := by
  let M (i j : Fin n) : ℝ := (∑ b, d b i * h b j) / n
  have hout := congrFun (outer_action d h x (fun _ => 1) tr)
  funext i
  have hn : (n : ℝ) ≠ 0 := by exact_mod_cast (Fin.pos i).ne'
  have hsqrt : Real.sqrt n ≠ 0 := Real.sqrt_ne_zero (by positivity) |>.2 hn
  have hsquare : Real.sqrt n * Real.sqrt n = n := Real.mul_self_sqrt (by positivity)
  have heq (j k : Fin n) :
      η * n * (∑ b, d b j * h b k / (n * Real.sqrt n)) * (1 / Real.sqrt n) =
        η * M j k := by
    simp only [M, ← Finset.sum_div]
    field_simp
    rw [sq, hsquare]
    ring
  have hpoint (j k : Fin n) :
      (A j k - η * n * ∑ b, d b j * h b k / (n * Real.sqrt n)) * (1 / Real.sqrt n) =
        A j k * (1 / Real.sqrt n) - η * M j k := by
    rw [sub_mul, heq]
  rw [← show (if tr then Ops.linearT else Ops.linear) 1 M x i =
      ∑ b, (if tr then h b i else d b i) *
        ((∑ j, (if tr then d b j else h b j) * x j) / n) by simpa only [M, one_mul] using hout i]
  cases tr
  · simp only [Bool.false_eq_true, ite_false, Ops.linear_apply, mul_one, Finset.sum_mul]
    simp_rw [mul_right_comm _ (x _) (1 / Real.sqrt n), hpoint, sub_mul, Finset.sum_sub_distrib,
      mul_assoc η]
    rw [Finset.mul_sum]
  · simp only [ite_true, Ops.linearT_apply, mul_one, Finset.sum_mul]
    simp_rw [mul_assoc (x _), hpoint, mul_sub, Finset.sum_sub_distrib, mul_left_comm (x _) η]
    rw [Finset.mul_sum]

/-- Astra §2, trained-network bridge [M]. Substitute the held-gate forward/backward
columns into moeBatchGrad; outer_action absorbs η n/(n√n) and the query's 1/√n. -/
lemma step_represents (hs : MoeSmooth act dact ddact φ dφ ddφ) (hl : ∀ b, C11W (dl b) (ddl b))
    (η : ℝ) (xs : Fin B → Fin 2 → ℝ) (S : Fin B → Finset (Fin N))
    {θ : ∀ n, MoeW N n → MoeW N n} (hw : Represents θ) :
    Represents (fun n w => moeSgdStep act dact φ dφ (1/(n:ℝ)) η dl xs S (θ n w)) := by
  obtain ⟨hU, hQ, hv⟩ := vector_step hs hl η xs S hw
  refine ⟨hU, hQ, hv, fun second tr e x hx => ?_⟩
  let f (b : Fin B) (n : ℕ) (w : MoeW N n) :=
    gradFactors act dact φ (S b) (xs b) (dl b) (θ n w) second e
  have hf (b : Fin B) := factors_writable hs (hl b) hw (S b) (xs b) second e
  have hleft (b : Fin B) : Writable N (fun n w =>
      if tr then (f b n w).2 else (f b n w).1) := by
    cases tr
    · exact (hf b).1
    · exact (hf b).2
  have hright (b : Fin B) : Writable N (fun n w =>
      if tr then (f b n w).1 else (f b n w).2) := by
    cases tr
    · exact (hf b).2
    · exact (hf b).1
  have hcorr := writable_sum Finset.univ fun b _ =>
    (hleft b).mul (writable_mean ((hright b).mul hx))
  convert writable_sub (hw.2.2.2 second tr e x hx) ((Writable.const η).mul hcorr) using 1
  funext n w
  let A := if second then wW2 (θ n w) e else wW (θ n w) e
  have hmatrix :
      (let w' := moeSgdStep act dact φ dφ (1 / (n : ℝ)) η dl xs S (θ n w)
       if second then wW2 w' e else wW w' e) =
      fun i j => A i j - η * n * ∑ b, (f b n w).1 i * (f b n w).2 j / (n * Real.sqrt n) := by
    cases second <;> rfl
  change (if tr then Ops.linearT else Ops.linear) (1 / Real.sqrt n)
    (let w' := moeSgdStep act dact φ dφ (1 / (n : ℝ)) η dl xs S (θ n w)
     if second then wW2 w' e else wW w' e) (x n w) = _
  rw [hmatrix]
  cases tr
  · exact normalized_outer_step A (x n w) (fun b => (f b n w).1) (fun b => (f b n w).2) η false
  · exact normalized_outer_step A (x n w) (fun b => (f b n w).1) (fun b => (f b n w).2) η true

/-- Astra §2, output test [S]. The logit is a single empirical product (no routing
test). Induct separately with step_represents, retaining the common free variable w. -/
lemma logit_columns (hs : MoeSmooth act dact ddact φ dφ ddφ) (hl : ∀ b, C11W (dl b) (ddl b))
    (η : ℝ) (xs : Fin B → Fin 2 → ℝ) :
    ∃ x : Key T B N → Col N, (∀ a, Writable N (x a)) ∧ ∀ i n w,
      mean (x i) n w = frozenLogit act dact φ dφ η dl xs w i := by
  sorry

/-- Fixed ordering for physical labels: W_e,W2_e then the dummy matrices for U,Q,v. -/
abbrev MatCount (N : ℕ) := (N+N) + (2+N+1)

def unpack {N n} (w : Idx (MatCount N) n → ℝ) : MoeW N n :=
  let v := IV.xiOf (M := N+N) (d := 2+N+1) w
  let A := IV.restr (M := N+N) (d := 2+N+1) w
  (fun i l => v i ⟨l, by omega⟩,
   fun e i => v i ⟨2 + (e : ℕ), by omega⟩,
   fun e => blk A (Fin.castAdd N e),
   fun e => blk A (Fin.natAdd N e),
   fun i => v i (Fin.last (2+N)))

/-- Scalar coordinates of the five parameter blocks in `MoeW` order. -/
private abbrev MoeIdx (N n : ℕ) :=
  (Fin n × Fin 2) ⊕ (Fin N × Fin n) ⊕ Idx N n ⊕ Idx N n ⊕ Fin n

/-- U, Q and v read disjoint seed columns; W and W2 read disjoint matrix labels. -/
private def unpackIndex {N n : ℕ} : MoeIdx N n → (Fin n × Fin (2+N+1)) ⊕ Idx (N+N) n
  | .inl (i, l) => .inl (i, ⟨l, by omega⟩)
  | .inr (.inl (e, i)) => .inl (i, ⟨2 + (e : ℕ), by omega⟩)
  | .inr (.inr (.inl (e, i, j))) => .inr (Fin.castAdd N e, i, j)
  | .inr (.inr (.inr (.inl (e, i, j)))) => .inr (Fin.natAdd N e, i, j)
  | .inr (.inr (.inr (.inr i))) => .inl (i, Fin.last (2+N))

private lemma unpackIndex_injective {N n : ℕ} :
    Function.Injective (unpackIndex (N := N) (n := n)) := by
  rintro (⟨i, l⟩ | ⟨e, i⟩ | ⟨e, i, j⟩ | ⟨e, i, j⟩ | i)
    (⟨i', l'⟩ | ⟨e', i'⟩ | ⟨e', i', j'⟩ | ⟨e', i', j'⟩ | i') h <;>
    simp only [unpackIndex, Sum.inl.injEq, Sum.inr.injEq, reduceCtorEq, Prod.mk.injEq,
      Fin.ext_iff, Fin.val_castAdd, Fin.val_natAdd, Fin.val_last] at h ⊢ <;>
    omega

/-- Currying a flat iid Gaussian array preserves the product law. -/
private lemma stdG_curry (I J : Type) [Fintype I] [Fintype J] :
    MeasurePreserving (MeasurableEquiv.curry I J ℝ) (stdG (I × J))
      (Measure.pi fun _ : I => stdG J) := by
  refine ⟨(MeasurableEquiv.curry I J ℝ).measurable, ?_⟩
  simpa only [stdG, Measure.infinitePi_eq_pi] using
    Measure.infinitePi_map_curry (fun (_ : I) (_ : J) => ProbabilityTheory.gaussianReal 0 1)

/-- Split an iid family into two independent blocks and reshape each block. -/
private lemma stdG_prod {I J X Y : Type} [Fintype I] [Fintype J]
    [MeasurableSpace X] [MeasurableSpace Y]
    {f : (I → ℝ) → X} {g : (J → ℝ) → Y} {μ : Measure X} {ν : Measure Y}
    (hf : MeasurePreserving f (stdG I) μ) (hg : MeasurePreserving g (stdG J) ν) :
    MeasurePreserving (fun x => (f (fun i => x (.inl i)), g (fun j => x (.inr j))))
      (stdG (I ⊕ J)) (μ.prod ν) :=
  (hf.prod hg).comp (measurePreserving_sumPiEquivProdPi (fun _ : I ⊕ J => ProbabilityTheory.gaussianReal 0 1))

/-- Astra §2, law of the concatenation [M]. Reindex IV.map_encSplit with identity
row covariance into U,Q,W,W2,v; at n=0 all the columns and matrices are empty. -/
lemma unpack_law (N n : ℕ) : (matsLaw (MatCount N) n).map unpack = moeLaw N n := by
  have hsplit : MeasurePreserving (IV.splitLin (M := N+N) (d := 2+N+1) (n := n))
      (matsLaw (MatCount N) n) (stdG ((Fin n × Fin (2+N+1)) ⊕ Idx (N+N) n)) :=
    ⟨(LinearMap.continuous_of_finiteDimensional _).measurable,
      map_linear_orthonormal _ IV.splitLin_orthonormal⟩
  have hindex : MeasurePreserving (fun x (a : MoeIdx N n) => x (unpackIndex a))
      (stdG ((Fin n × Fin (2+N+1)) ⊕ Idx (N+N) n)) (stdG (MoeIdx N n)) :=
    ⟨measurable_pi_iff.2 fun _ => measurable_pi_apply _, stdG_map_comp unpackIndex_injective⟩
  have hmat := (measurePreserving_pi _ _ fun _ : Fin N => stdG_curry (Fin n) (Fin n)).comp
    (stdG_curry (Fin N) (Fin n × Fin n))
  have hshape := stdG_prod (stdG_curry (Fin n) (Fin 2)) (stdG_prod (stdG_curry (Fin N) (Fin n))
    (stdG_prod hmat (stdG_prod hmat (MeasurePreserving.id (stdG (Fin n))))))
  exact (hshape.comp (hindex.comp hsplit)).map_eq

/-- Transfer a draw by relabeling its matrix count; no independent copy is introduced. -/
def packDraw (p : Tape) {N} (h : p.M = MatCount N) (n) (w : p.Draw n) : MoeW N n :=
  unpack (fun a => w (Fin.cast h.symm a.1, a.2))

/-- Use a common physical indexing even when two compiled tapes have different lengths. -/
structure Physical (N : ℕ) extends Tape where
  labels : M = MatCount N

def Physical.draw (p : Physical N) {n : ℕ} (w : Idx (MatCount N) n → ℝ) : p.toTape.Draw n :=
  fun a => w (Fin.cast p.labels a.1, a.2)

def Physical.row (p : Physical N) (n : ℕ) (w : Idx (MatCount N) n → ℝ) (i : Fin n) : Vec p.K :=
  GenX.gvarsT p.mat p.tr (GenX.xM (fun _ => 1) p.φ p.ψ) n p.K (p.draw w) i

/-- Embedding the useful slots preserves both kinds of register. No equality in law in
this invariant: the two computations read precisely the same unreindexed physical draw. -/
def Preserves (p q : Physical N) (ι : Fin p.K → Fin q.K) : Prop :=
  ∀ n w j, q.toTape.live n (q.draw w) (ι j) = p.toTape.live n (p.draw w) j ∧
    ∀ i, q.row n w i (ι j) = p.row n w i j

/-- Coordinate selection is contractive in the row and scalar sup norms. -/
private def selectCLM {k a : ℕ} (e : Fin a → Fin k) : Vec k →L[ℝ] Vec a :=
  ContinuousLinearMap.pi fun i => ContinuousLinearMap.proj (e i)

private lemma norm_selectCLM {k a : ℕ} (e : Fin a → Fin k) (v : Vec k) :
    ‖selectCLM e v‖ ≤ ‖v‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg v)).2 fun i => norm_le_pi_norm v (e i)

/-- Pulling a primitive back by separate scalar and row selections preserves its bounds. -/
private lemma regular_select {f : Slot} (hf : Regular f) {k a : ℕ}
    (e : Fin a → Fin k) (s : Vec k) :
    let F := fun x : Vec k × Vec k => f a (fun c => x.1 (e c)) (fun c => x.2 (e c))
    ∃ δ > 0, ∃ C : ℝ, ∃ p : ℕ,
      ∀ x y : Vec k × Vec k, ‖x.1 - s‖ < δ → ‖y.1 - s‖ < δ →
      DifferentiableAt ℝ F x ∧
      ‖fderiv ℝ F x - fderiv ℝ F y‖ ≤ C * (1 + ‖x.2‖ + ‖y.2‖)^p * ‖x - y‖ := by
  let L := selectCLM e
  let P := L.prodMap L
  let g := Function.uncurry (f a)
  change ∃ δ > 0, ∃ C : ℝ, ∃ p : ℕ,
    ∀ x y : Vec k × Vec k, ‖x.1 - s‖ < δ → ‖y.1 - s‖ < δ →
    DifferentiableAt ℝ (g ∘ P) x ∧
    ‖fderiv ℝ (g ∘ P) x - fderiv ℝ (g ∘ P) y‖ ≤ C * (1 + ‖x.2‖ + ‖y.2‖)^p * ‖x-y‖
  have hP (v : Vec k × Vec k) : ‖P v‖ ≤ ‖v‖ :=
    max_le_max (norm_selectCLM e v.1) (norm_selectCLM e v.2)
  have hPn : ‖P‖ ≤ 1 :=
    ContinuousLinearMap.opNorm_le_bound _ zero_le_one fun v => by simpa using hP v
  obtain ⟨δ, hδ, C, d, h⟩ := hf a (L s)
  refine ⟨δ, hδ, max C 0, d, fun x y hx hy => ?_⟩
  have hs (v : Vec k × Vec k) (hv : ‖v.1 - s‖ < δ) : ‖(P v).1 - L s‖ < δ := by
    change ‖L v.1 - L s‖ < δ
    rw [← map_sub]
    exact (norm_selectCLM e _).trans_lt hv
  obtain ⟨hdx, hxy⟩ := h (P x) (P y) (hs x hx) (hs y hy)
  have hdy := (h (P y) (P y) (hs y hy) (hs y hy)).1
  refine ⟨hdx.comp x P.differentiableAt, ?_⟩
  rw [fderiv_comp x hdx P.differentiableAt, fderiv_comp y hdy P.differentiableAt,
    P.fderiv, P.fderiv, ← ContinuousLinearMap.sub_comp]
  calc
    _ ≤ ‖fderiv ℝ g (P x) - fderiv ℝ g (P y)‖ * ‖P‖ :=
      ContinuousLinearMap.opNorm_comp_le _ _
    _ ≤ ‖fderiv ℝ g (P x) - fderiv ℝ g (P y)‖ := by
      simpa using mul_le_mul_of_nonneg_left hPn (norm_nonneg _)
    _ ≤ C * (1 + ‖(P x).2‖ + ‖(P y).2‖)^d * ‖P x - P y‖ := hxy
    _ ≤ max C 0 * (1 + ‖x.2‖ + ‖y.2‖)^d * ‖x-y‖ := by
      rw [← map_sub]
      gcongr
      · exact le_max_left _ _
      · exact norm_selectCLM e x.2
      · exact norm_selectCLM e y.2
      · exact hP (x-y)

section Join
variable {m : ℕ} (p : Fin m → Physical N)

private abbrev joinArity := ∑ a, (p a).K

private abbrev joinIndex (a : Fin m) (j : Fin (p a).K) : Fin (joinArity p) :=
  finSigmaFinEquiv ⟨a, j⟩

private lemma joinIndex_lt (a : Fin m) {b j : Fin (p a).K} (h : b < j) :
    joinIndex p a b < joinIndex p a j := by
  change (joinIndex p a b : ℕ) < (joinIndex p a j : ℕ)
  change (b : ℕ) < (j : ℕ) at h
  simpa only [finSigmaFinEquiv_apply, Nat.add_lt_add_iff_left] using h

/-- Select the earlier registers of this block from the global prefix. -/
private def joinPrefix (a : Fin m) (j : Fin (p a).K) (c : Fin (j : ℕ)) :
    Fin (joinIndex p a j : ℕ) :=
  ⟨joinIndex p a ⟨c, c.isLt.trans j.isLt⟩, joinIndex_lt p a c.isLt⟩

private abbrev joinBlock := (a : Fin m) × Fin (p a).K

private def joinLookup (k : Fin (joinArity p)) : joinBlock p :=
  finSigmaFinEquiv.symm k

private lemma joinLookup_at (a : Fin m) (j : Fin (p a).K) :
    joinLookup p ⟨joinIndex p a j, (joinIndex p a j).isLt⟩ = ⟨a, j⟩ :=
  finSigmaFinEquiv.symm_apply_apply _

private def joinSlotEval (f : Fin m → Slot) {k : ℕ} (aj : joinBlock p)
    (h : (joinIndex p aj.1 aj.2 : ℕ) = k) (s z : Vec k) : ℝ :=
  let e (c : Fin (aj.2 : ℕ)) := Fin.cast h (joinPrefix p aj.1 aj.2 c)
  f aj.1 aj.2 (fun c => s (e c)) (fun c => z (e c))

private def joinSlot (f : Fin m → Slot) : Slot := fun k s z =>
  if h : k < joinArity p then
    joinSlotEval p f (joinLookup p ⟨k, h⟩)
      (congrArg Fin.val (finSigmaFinEquiv.apply_symm_apply ⟨k, h⟩)) s z
  else 0

private lemma regular_joinSlot (f : Fin m → Slot) (hf : ∀ a, Regular (f a)) :
    Regular (joinSlot p f) := by
  intro k s
  by_cases hk : k < joinArity p
  · simp only [joinSlot, dite_eq_left hk, joinSlotEval, Function.uncurry_def]
    exact regular_select (hf _) _ s
  · simp only [joinSlot, dite_eq_right hk, Function.uncurry_def]
    refine ⟨1, zero_lt_one, 0, 0, fun x y _ _ => ?_⟩
    simp

private lemma joinSlot_at (f : Fin m → Slot) (a : Fin m) (j : Fin (p a).K)
    (s z : Vec (joinIndex p a j : ℕ)) :
    joinSlot p f (joinIndex p a j) s z =
      f a j (fun c => s (joinPrefix p a j c)) (fun c => z (joinPrefix p a j c)) := by
  rw [joinSlot, dite_eq_left (joinIndex p a j).isLt]
  have eval (aj : joinBlock p) (h : (joinIndex p aj.1 aj.2 : ℕ) = (joinIndex p a j : ℕ))
      (ha : aj = ⟨a, j⟩) :
      joinSlotEval p f aj h s z =
        f a j (fun c => s (joinPrefix p a j c)) (fun c => z (joinPrefix p a j c)) := by
    subst aj
    rfl
  exact eval _ _ (joinLookup_at p a j)

/-- Concatenate the blocks, with zero instructions past the last block. -/
private def joined : Physical N where
  M := MatCount N
  K := joinArity p
  labels := rfl
  mat k := if h : k < joinArity p then
      let aj := joinLookup p ⟨k, h⟩
      Fin.cast (p aj.1).labels ((p aj.1).mat aj.2)
    else ⟨0, by
      change 0 < (N+N) + (2+N+1)
      omega⟩
  tr k := if h : k < joinArity p then
      let aj := joinLookup p ⟨k, h⟩
      (p aj.1).tr aj.2
    else false
  φ := joinSlot p fun a => (p a).φ
  ψ := joinSlot p fun a => (p a).ψ
  regφ := regular_joinSlot p _ fun a => (p a).regφ
  regψ := regular_joinSlot p _ fun a => (p a).regψ

private lemma joined_mat (a : Fin m) (j : Fin (p a).K) :
    (joined p).mat (joinIndex p a j) = Fin.cast (p a).labels ((p a).mat j) := by
  simp only [joined, dite_eq_left (joinIndex p a j).isLt]
  exact congrArg (fun aj : joinBlock p => Fin.cast (p aj.1).labels ((p aj.1).mat aj.2))
    (joinLookup_at p a j)

private lemma joined_tr (a : Fin m) (j : Fin (p a).K) :
    (joined p).tr (joinIndex p a j) = (p a).tr j := by
  simp only [joined, dite_eq_left (joinIndex p a j).isLt]
  exact congrArg (fun aj : joinBlock p => (p aj.1).tr aj.2) (joinLookup_at p a j)

/-- A row register is the matrix action at its own stage, read at the final horizon. -/
private lemma physical_row_eq (q : Physical N) (n : ℕ) (w : Idx (MatCount N) n → ℝ)
    (j : Fin q.K) (i : Fin n) :
    let x := GenX.xin (GenX.xM (fun _ => 1) q.φ q.ψ) (q.row n w) j
    let W := blk (q.draw w) (q.mat j)
    q.row n w i j =
      (if q.tr j then Ops.linearT (1 / Real.sqrt n) W x else Ops.linear (1 / Real.sqrt n) W x) i := by
  let X : GenX.InMap := GenX.xM (fun _ => 1) q.φ q.ψ
  have hj : (j : ℕ) + 1 ≤ q.K := j.isLt
  have hrow := congrFun (congrFun (GenX.gvarsT_restrictD q.mat q.tr X hj (q.draw w)) i)
    (Fin.last (j : ℕ))
  change q.row n w i j = _ at hrow
  rw [hrow]
  simp only [GenX.gvarsT, Fin.snoc_last]
  rw [← GenX.xin_gvarsT_stage q.mat q.tr X le_rfl j.isLt.le (q.draw w)]
  rfl

private lemma joined_preserves (a : Fin m) : Preserves (p a) (joined p) (joinIndex p a) := by
  intro n w
  have wf : WellFounded (fun b j : Fin (p a).K => b < j) :=
    (measure (fun j : Fin (p a).K => j.val)).wf
  intro j
  induction j using wf.induction with
  | h j ih =>
    let q := joined p
    let r := p a
    let t : Fin q.K := joinIndex p a j
    have ht : (t : ℕ) ≤ q.K := t.isLt.le
    have hj : (j : ℕ) ≤ r.K := j.isLt.le
    have hm : (fun c : Fin (j : ℕ) =>
        GenX.momF q.ψ (q.row n w) (joinPrefix p a j c)) =
        fun c : Fin (j : ℕ) => GenX.momF r.ψ (r.row n w) c := by
      funext c
      exact (ih ⟨c, c.isLt.trans j.isLt⟩ c.isLt).1
    have hg (i : Fin n) :
        (fun c : Fin (j : ℕ) => q.row n w i (Fin.castLE t.isLt.le (joinPrefix p a j c))) =
          fun c : Fin (j : ℕ) => r.row n w i (Fin.castLE j.isLt.le c) := by
      funext c
      exact (ih ⟨c, c.isLt.trans j.isLt⟩ c.isLt).2 i
    constructor
    · change GenX.momF q.ψ (q.row n w) t = GenX.momF r.ψ (r.row n w) j
      rw [GenX.momF_eq q.ψ (q.row n w) t, GenX.momF_eq r.ψ (r.row n w) j,
        dite_eq_left ht, dite_eq_left hj]
      congr 1
      refine Finset.sum_congr rfl fun i _ => ?_
      change joinSlot p (fun a => (p a).ψ) t _ _ = _
      rw [joinSlot_at, hm, hg i]
    · have hx : GenX.xin (GenX.xM (fun _ => 1) q.φ q.ψ) (q.row n w) t =
          GenX.xin (GenX.xM (fun _ => 1) r.φ r.ψ) (r.row n w) j := by
        funext i
        rw [GenX.xin_xM (fun _ => 1) q.φ q.ψ (q.row n w) ht i,
          GenX.xin_xM (fun _ => 1) r.φ r.ψ (r.row n w) hj i]
        change 1 * joinSlot p (fun a => (p a).φ) t _ _ = _
        rw [joinSlot_at, hm, hg i]
      intro i
      change q.row n w i t = r.row n w i j
      rw [physical_row_eq q n w t i, physical_row_eq r n w j i]
      have htr : q.tr t = r.tr j := joined_tr p a j
      have hW : blk (q.draw w) (q.mat t) = blk (r.draw w) (r.mat j) := by
        have hmat : q.mat t = Fin.cast r.labels (r.mat j) := joined_mat p a j
        rw [hmat]
        rfl
      rw [htr, hW, hx]

end Join

/-- Astra §2, concatenate queries [M]. Reindex each subprogram to read just its earlier
local slots, never shifting a matrix label. gvarsT and momF induction gives Preserves. -/
lemma join_tapes {I : Type} [Fintype I] (p : I → Physical N) :
    ∃ (q : Physical N) (ι : (a : I) → Fin (p a).K → Fin q.K), ∀ a, Preserves (p a) q (ι a) := by
  let e := Fintype.equivFin I
  let r : Fin (Fintype.card I) → Physical N := fun a => p (e.symm a)
  have transport (u v q : Physical N) (h : u = v) (ι : Fin u.K → Fin q.K)
      (hp : Preserves u q ι) :
      Preserves v q (fun j => ι (Fin.cast (congrArg (fun t => t.K) h.symm) j)) := by
    subst v
    exact hp
  have h (a : I) : r (e a) = p a := congrArg p (e.symm_apply_apply a)
  exact ⟨joined r, fun a j => joinIndex r (e a) (Fin.cast (congrArg (fun t => t.K) (h a).symm) j),
    fun a => transport _ _ _ (h a) _ (joined_preserves r (e a))⟩

/-- Astra §2, compile one expression [M]. The strengthened induction returns a regular
row decoder as well as a mean slot: combine child tapes by join_tapes, then append the node. -/
lemma lower_one (x : Col N) (hx : Writable N x) :
    ∃ (p : Physical N) (j : Fin p.K) (decode : Slot), Regular decode ∧
      (∀ n w i, decode p.K (p.toTape.live n (p.draw w)) (p.row n w i) = x n (unpack w) i) ∧
      ∀ n w, p.toTape.live n (p.draw w) j = mean x n (unpack w) := by
  sorry

/-- Astra §2, postorder lowering [S]. Apply lower_one to each logit column, then join_tapes.
Read the recorded mean slots; the base slots in lower_one are IV.gvarsT_enc_init. -/
lemma lower_columns {I : Type} [Fintype I] (x : I → Col N) (hx : ∀ i, Writable N (x i)) :
    ∃ (p : Tape) (out : I → Fin p.K) (h : p.M = MatCount N),
      ∀ n w i, p.live n w (out i) = mean (x i) n (packDraw p h n w) := by
  sorry

/-- Astra §2, finite transcript compiler [S]. Postorder all expression trees, reserving
moment slots for averages and the same physical labels for every query on every branch. -/
lemma compile_columns {I : Type} [Fintype I] (x : I → Col N) (hx : ∀ i, Writable N (x i)) :
    ∃ (p : Tape) (out : I → Fin p.K) (pack : ∀ n, p.Draw n → MoeW N n),
      (∀ n, Measurable (pack n)) ∧ (∀ n, (p.law n).map (pack n) = moeLaw N n) ∧
      ∀ n w i, p.live n w (out i) = mean (x i) n (pack n w) := by
  sorry

/-- Astra §2 eq. (7), output projection [M]. Select the named moments, push through
the init-law equality, and take a square PSD factor on I even if the readout is rectangular. -/
lemma project_field {I : Type} [Fintype I] (p : Tape) (out : I → Fin p.K)
    (pack : ∀ n, p.Draw n → MoeW N n) (hm : ∀ n, Measurable (pack n))
    (hp : ∀ n, (p.law n).map (pack n) = moeLaw N n)
    (F : ∀ n, MoeW N n → I → ℝ) (hF : ∀ n, Measurable (F n))
    (he : ∀ n w i, p.live n w (out i) = F n (pack n w) i)
    {R} (hc : InLawTo p.law (p.fine p.live) (gaussLaw R)) :
    ∃ S : I → I → ℝ, InLawTo (fun n => moeLaw N n)
      (fun n w i => Real.sqrt n * (F n w i - p.star (out i))) (gaussLaw S) := by
  sorry

/-- Astra §2, measurability [S]. Frozen selections are constants; all primitives are
Borel, including Lean's totalized division on an empty set. -/
lemma measurable_field (hs : MoeSmooth act dact ddact φ dφ ddφ) (hl : ∀ b, C11W (dl b) (ddl b))
    (η : ℝ) (xs : Fin B → Fin 2 → ℝ) (n : ℕ) :
    Measurable (fun (w : MoeW N n) (i : Key T B N) => frozenLogit act dact φ dφ η dl xs w i) := by
  sorry
end TensorEngine.TopKLimit.B6
