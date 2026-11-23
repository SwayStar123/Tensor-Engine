/- A fresh Gaussian coordinate behind frozen rows (`lawConv_fresh`). Frozen rows b_i with limit row Φ(ξ) are extended
   by the coordinate m_i + β (ζ_i − dir_i ⟨dir, ζ⟩), ζ a fresh N(0, I_n) vector: the conditional law of a Gaussian
   matrix response. The extended rows have limit row (Φ(ξ), M(Φ(ξ)) + β₀ s), s an independent standard normal.

   Route: the ideal rows (b_i, ζ_i) obey the row law by Chebyshev given the frozen rows (`lawConv_snoc`), a row map
   with pseudo-Lipschitz coordinates carries the law along (`LawConv.comp`), and rows at vanishing even-moment
   distance share their limits (`LawConv.transfer`). -/
import TensorEngine.Proofs.Blocks.PLx
import TensorEngine.Proofs.Limits.Netsor
import TensorEngine.Proofs.Programs.Outer.Vstat
import TensorEngine.Proofs.Programs.Stability.Tail

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.Outer

open Limits (PLn PseudoLipschitz)

/-! ### Deterministic bounds -/

private lemma add_pow_le {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (q : ℕ) : (a + b) ^ q ≤ 2 ^ q * (a ^ q + b ^ q) := by
  rcases le_total a b with h | h
  · calc (a + b) ^ q ≤ (2 * b) ^ q := pow_le_pow_left₀ (by positivity) (by linarith) q
      _ = 2 ^ q * b ^ q := mul_pow _ _ _
      _ ≤ 2 ^ q * (a ^ q + b ^ q) :=
          mul_le_mul_of_nonneg_left (le_add_of_nonneg_left (pow_nonneg ha q)) (by positivity)
  · calc (a + b) ^ q ≤ (2 * a) ^ q := pow_le_pow_left₀ (by positivity) (by linarith) q
      _ = 2 ^ q * a ^ q := mul_pow _ _ _
      _ ≤ 2 ^ q * (a ^ q + b ^ q) :=
          mul_le_mul_of_nonneg_left (le_add_of_nonneg_right (pow_nonneg hb q)) (by positivity)

private lemma two_pow_mul_self (q : ℕ) : (2 : ℝ) ^ q * 2 ^ q = 4 ^ q := by
  rw [← mul_pow]
  norm_num

private lemma two_pow_le_four_pow (q : ℕ) : (2 : ℝ) ^ q ≤ 4 ^ q := pow_le_pow_left₀ (by norm_num) (by norm_num) q

private lemma add3_pow_le {a b c : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) (q : ℕ) :
    (a + (b + c)) ^ q ≤ 4 ^ q * (a ^ q + (b ^ q + c ^ q)) := by
  have h1 := add_pow_le ha (add_nonneg hb hc) q
  have h2 := mul_le_mul_of_nonneg_left (add_pow_le hb hc q) (by positivity : (0 : ℝ) ≤ 2 ^ q)
  rw [← mul_assoc, two_pow_mul_self] at h2
  have h3 := mul_le_mul_of_nonneg_right (two_pow_le_four_pow q) (pow_nonneg ha q)
  linarith

/-- Cauchy–Schwarz for averages. -/
private lemma avg_mul_le_sqrt {n : ℕ} (w d : Fin n → ℝ) :
    (∑ i, w i * d i) / n ≤ Real.sqrt ((∑ i, w i ^ 2) / n) * Real.sqrt ((∑ i, d i ^ 2) / n) := by
  rw [Real.sqrt_div' _ (Nat.cast_nonneg n), Real.sqrt_div' _ (Nat.cast_nonneg n), div_mul_div_comm,
    Real.mul_self_sqrt (Nat.cast_nonneg n)]
  exact div_le_div_of_nonneg_right (Real.sum_mul_le_sqrt_mul_sqrt _ _ _) (Nat.cast_nonneg n)

/-- The squared pseudo-Lipschitz weight of two rows, by the moments of one row and of their distance. -/
private lemma weight_sq_le {K : ℕ} (a a' : Fin K → ℝ) (p : ℕ) :
    ((1 + ‖a‖ + ‖a'‖) ^ p) ^ 2
      ≤ 4 ^ (2 * p + 2) * ((1 + ‖a'‖) ^ (2 * p + 2) + ‖a - a'‖ ^ (2 * p + 2)) := by
  have h0 := norm_nonneg a
  have h1 := norm_nonneg a'
  have hd := norm_nonneg (a - a')
  have ha : ‖a‖ ≤ ‖a'‖ + ‖a - a'‖ := norm_le_norm_add_norm_sub' a a'
  have h3 := mul_le_mul_of_nonneg_right (two_pow_le_four_pow (2 * p + 2)) (pow_nonneg hd (2 * p + 2))
  calc ((1 + ‖a‖ + ‖a'‖) ^ p) ^ 2 = (1 + ‖a‖ + ‖a'‖) ^ (p * 2) := (pow_mul _ _ _).symm
    _ ≤ (1 + ‖a‖ + ‖a'‖) ^ (2 * p + 2) := pow_le_pow_right₀ (by linarith) (by omega)
    _ ≤ (2 * (1 + ‖a'‖) + ‖a - a'‖) ^ (2 * p + 2) := pow_le_pow_left₀ (by positivity) (by linarith) _
    _ ≤ 2 ^ (2 * p + 2) * ((2 * (1 + ‖a'‖)) ^ (2 * p + 2) + ‖a - a'‖ ^ (2 * p + 2)) :=
        add_pow_le (by positivity) hd _
    _ = 4 ^ (2 * p + 2) * (1 + ‖a'‖) ^ (2 * p + 2) + 2 ^ (2 * p + 2) * ‖a - a'‖ ^ (2 * p + 2) := by
        rw [mul_pow, ← two_pow_mul_self]
        ring
    _ ≤ _ := by linarith

/-- An even power of the deviation of the fresh coordinate from its ideal value, by its three parts. -/
private lemma dev_pow_le (δ γ ζ β e s : ℝ) (he : |e| ≤ 1) (r : ℕ) :
    |δ + (γ * ζ + -(β * (e * s)))| ^ (2 * r + 2) ≤ 4 ^ (2 * r + 2) * (δ ^ (2 * r + 2)
      + (γ ^ (2 * r + 2) * (1 + |ζ|) ^ (2 * r + 2) + β ^ (2 * r + 2) * s ^ (2 * r + 2) * e ^ 2)) := by
  have hq : Even (2 * r + 2) := ⟨r + 1, by ring⟩
  have h1 : |δ + (γ * ζ + -(β * (e * s)))| ≤ |δ| + (|γ * ζ| + |β * (e * s)|) :=
    (abs_add_le _ _).trans (add_le_add le_rfl ((abs_add_le _ _).trans_eq (by rw [abs_neg])))
  have h2 : |γ * ζ| ^ (2 * r + 2) ≤ γ ^ (2 * r + 2) * (1 + |ζ|) ^ (2 * r + 2) := by
    rw [abs_mul, mul_pow, hq.pow_abs]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (abs_nonneg ζ) (by linarith) _) (hq.pow_nonneg γ)
  have h3 : |β * (e * s)| ^ (2 * r + 2) ≤ β ^ (2 * r + 2) * s ^ (2 * r + 2) * e ^ 2 := by
    rw [abs_mul, abs_mul, mul_pow, mul_pow, hq.pow_abs β, hq.pow_abs s, mul_comm (|e| ^ (2 * r + 2)), ← mul_assoc]
    refine mul_le_mul_of_nonneg_left ?_ (mul_nonneg (hq.pow_nonneg β) (hq.pow_nonneg s))
    exact (pow_le_pow_of_le_one (abs_nonneg e) he (by omega)).trans_eq (sq_abs e)
  refine (pow_le_pow_left₀ (abs_nonneg _) h1 _).trans
    ((add3_pow_le (abs_nonneg _) (abs_nonneg _) (abs_nonneg _) _).trans ?_)
  rw [hq.pow_abs δ]
  exact mul_le_mul_of_nonneg_left (add_le_add le_rfl (add_le_add h2 h3)) (by positivity)

/-! ### Row maps that keep a prefix -/

/-- Dropping the last coordinate. -/
private def initHom (j : ℕ) : (Fin (j + 1) → ℝ) →+ (Fin j → ℝ) where
  toFun := Fin.init
  map_zero' := rfl
  map_add' _ _ := rfl

private lemma pl_init {j : ℕ} {g : (Fin j → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hg : PseudoLipschitz g L p) :
    PseudoLipschitz (fun w : Fin (j + 1) → ℝ => g (Fin.init w)) |L| p :=
  PLn.comp_hom (show PLn g L p from hg) (initHom j) fun x =>
    (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2 fun i : Fin j => norm_le_pi_norm x i.castSucc

/-- Mapping the prefix by G and appending a pseudo-Lipschitz coordinate gives pseudo-Lipschitz coordinates. -/
private lemma coordPL_snoc {j k : ℕ} {G : (Fin j → ℝ) → Fin k → ℝ} (hG : CoordPL G)
    {h : (Fin (j + 1) → ℝ) → ℝ} (hh : Blocks.PLx h) :
    CoordPL fun w : Fin (j + 1) → ℝ => (Fin.snoc (α := fun _ => ℝ) (G (Fin.init w)) (h w) : Fin (k + 1) → ℝ) := by
  intro c
  refine Fin.lastCases ?_ (fun c' => ?_) c
  · simp only [Fin.snoc_last]
    exact hh
  · obtain ⟨L, p, hc⟩ := hG c'
    simpa only [Fin.snoc_castSucc] using ⟨|L|, p, pl_init hc⟩

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]

/-! ### The row law under row maps and small perturbations -/

section Transfer

variable {μ : ∀ n, Measure (Ω n)} {j k : ℕ}

/-- A row map with pseudo-Lipschitz coordinates carries the row law along. -/
theorem LawConv.comp {k' : ℕ} {R : ∀ n, Ω n → Fin n → Fin k → ℝ} {Φ : (Fin j → ℝ) → Fin k → ℝ}
    (hR : LawConv μ R Φ) {Ψ : (Fin k → ℝ) → Fin k' → ℝ} (hΨ : CoordPL Ψ) :
    LawConv μ (fun n ω i => Ψ (R n ω i)) (fun ξ => Ψ (Φ ξ)) := by
  intro f L p hf
  obtain ⟨L', p', h⟩ := StableDeg.pl_comp_Z hΨ hf
  exact hR (fun u => f (Ψ u)) L' p' h

/-- Rows whose distance to rows obeying a row law vanishes in every even moment obey the same law. -/
theorem LawConv.transfer {A A' : ∀ n, Ω n → Fin n → Fin k → ℝ} {Φ : (Fin j → ℝ) → Fin k → ℝ}
    (hA : LawConv μ A' Φ)
    (hD : ∀ r : ℕ, CvP μ (fun n ω => (∑ i, ‖A n ω i - A' n ω i‖ ^ (2 * r + 2)) / n) 0) : LawConv μ A Φ :=
  fun f L p hf => by
    have hZ : CvP μ (fun n ω => |L| * (Real.sqrt (4 ^ (2 * p + 2) * (Outer.momA (2 * p + 1 + 1) (A' n ω)
        + (∑ i, ‖A n ω i - A' n ω i‖ ^ (2 * p + 2)) / n))
        * Real.sqrt ((∑ i, ‖A n ω i - A' n ω i‖ ^ (2 * 0 + 2)) / n))) 0 :=
      ((CvP.const (μ := μ) |L|).mul ((((CvP.const (μ := μ) ((4 : ℝ) ^ (2 * p + 2))).mul
        ((hA.momA (2 * p + 1)).add (hD p))).sqrt).mul (hD 0).sqrt)).congr_lim (by simp)
    have hdiff : CvP μ (fun n ω => (∑ i, f (A n ω i)) / n - (∑ i, f (A' n ω i)) / n) 0 := by
      refine Rate.CvI.zero_of_abs_le Rate.rateIdeal_probRate hZ fun n ω => ?_
      refine (avg_sub_le_mul _ _ (fun i => (1 + ‖A n ω i‖ + ‖A' n ω i‖) ^ p * ‖A n ω i - A' n ω i‖)
        fun i => (hf.abs_const _ _).trans_eq (mul_assoc _ _ _)).trans ?_
      refine mul_le_mul_of_nonneg_left ((avg_mul_le_sqrt _ _).trans ?_) (abs_nonneg L)
      refine mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt ?_) (Real.sqrt_nonneg _)
      rw [Outer.momA, ← add_div, ← sum_add_distrib, mul_div_assoc', mul_sum]
      exact div_le_div_of_nonneg_right (sum_le_sum fun i _ => weight_sq_le _ _ p) (Nat.cast_nonneg n)
    exact ((hdiff.add (hA f L p hf)).congr fun n ω => by ring).congr_lim (zero_add _)

/-- A vanishing mean square with every moment bounded in probability vanishes in every even moment. -/
private lemma cvp_even_moment {d : ∀ n, Ω n → Fin n → ℝ} (h2 : CvP μ (fun n ω => (∑ i, d n ω i ^ 2) / n) 0)
    (hm : ∀ q : ℕ, ∃ C : ℝ, Vanish μ fun n => {ω | C ≤ (∑ i, |d n ω i| ^ q) / n}) (r : ℕ) :
    CvP μ (fun n ω => (∑ i, d n ω i ^ (2 * r + 2)) / n) 0 := by
  obtain ⟨C, hC⟩ := hm (4 * r + 2)
  have hZ : CvP μ (fun n ω => Real.sqrt C * Real.sqrt ((∑ i, d n ω i ^ 2) / n)) 0 :=
    ((CvP.const (μ := μ) (Real.sqrt C)).mul h2.sqrt).congr_lim (by simp)
  refine cvp_zero_of_le_on (G := fun n => {ω | (∑ i, |d n ω i| ^ (4 * r + 2)) / n < C}) hZ
    (Tendsto.congr (fun n => congrArg (μ n) (by simp only [Set.compl_setOf, not_lt])) hC)
    (Eventually.of_forall fun n ω hω => ?_)
  have hq : Even (2 * r + 2) := ⟨r + 1, by ring⟩
  rw [abs_of_nonneg (div_nonneg (sum_nonneg fun i _ => hq.pow_nonneg _) (Nat.cast_nonneg n))]
  have hcs := avg_mul_le_sqrt (fun i => |d n ω i| ^ (2 * r + 1)) fun i => |d n ω i|
  simp only [← pow_succ, ← pow_mul, sq_abs, hq.pow_abs] at hcs
  refine hcs.trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt ?_) (Real.sqrt_nonneg _))
  rw [show (2 * r + 1) * 2 = 4 * r + 2 by ring]
  exact hω.le

end Transfer

/-! ### Fresh standard normals -/

section Fresh

variable (P : ∀ n, Measure (Ω n))

private lemma cvp_fst {X : ∀ n, Ω n → ℝ} {c : ℝ} (h : CvP P X c) :
    CvP (fun n => (P n).prod (stdG (Fin n))) (fun n q => X n q.1) c :=
  h.transport (fun _ => measurable_fst) fun n => (measurePreserving_fst (μ := P n) (ν := stdG (Fin n))).map_eq

variable [∀ n, IsProbabilityMeasure (P n)]

private lemma cvp_snd {Y : ∀ n, (Fin n → ℝ) → ℝ} {c : ℝ} (h : CvP (fun n => stdG (Fin n)) Y c) :
    CvP (fun n => (P n).prod (stdG (Fin n))) (fun n q => Y n q.2) c :=
  h.transport (fun _ => measurable_snd) fun n => (measurePreserving_snd (μ := P n) (ν := stdG (Fin n))).map_eq

/-- A unit-bounded linear form of standard normals is of smaller order than any root of n. -/
private lemma proj_tail {n : ℕ} {c : Fin n → ℝ} (hc : ∑ i, c i ^ 2 ≤ 1) (hn : 0 < n) {ε : ℝ} (hε : 0 < ε)
    (r : ℕ) :
    stdG (Fin n) {ζ | ε ≤ |(∑ l, c l * ζ l) ^ (2 * r + 2) / n - 0|}
      ≤ ENNReal.ofReal ((∫ z, (1 + |z|) ^ (2 * r + 2) ∂gaussianReal 0 1) / ε / n) := by
  set v := (∑ k, c k ^ 2).toNNReal
  have hv : (NNReal.sqrt v : ℝ) ≤ 1 := by
    have h : NNReal.sqrt v ≤ 1 := NNReal.sqrt_le_one.2 (Real.toNNReal_le_one.2 hc)
    exact_mod_cast h
  have hlaw : (stdG (Fin n)).map (fun ζ => ∑ l, c l * ζ l) = gaussianReal 0 v := by
    rw [show (fun ζ : Fin n → ℝ => ∑ l, c l * ζ l) = fun ζ => ∑ l, ζ l * c l from
      funext fun ζ => sum_congr rfl fun l _ => mul_comm _ _]
    exact Stab.map_sum_gaussian c
  have hB : MeasurableSet {x : ℝ | ε ≤ |x ^ (2 * r + 2) / n - 0|} :=
    measurableSet_le measurable_const (by fun_prop)
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  calc stdG (Fin n) {ζ | ε ≤ |(∑ l, c l * ζ l) ^ (2 * r + 2) / n - 0|}
      = gaussianReal 0 v {x | ε ≤ |x ^ (2 * r + 2) / n - 0|} := by
        rw [← hlaw, Measure.map_apply (by fun_prop) hB]
        rfl
    _ = gaussianReal 0 1 {z | ε ≤ |((NNReal.sqrt v : ℝ) * z) ^ (2 * r + 2) / n - 0|} := by
        rw [Limits.gaussianReal_eq_map_sqrt v, Measure.map_apply (by fun_prop) hB]
        rfl
    _ ≤ gaussianReal 0 1 {z | ε * n ≤ (1 + |z|) ^ (2 * r + 2)} := measure_mono fun z hz => by
        simp only [Set.mem_setOf_eq, sub_zero, abs_div, Nat.abs_cast, abs_pow, abs_mul,
          abs_of_nonneg (NNReal.coe_nonneg _)] at hz
        have hle : ((NNReal.sqrt v : ℝ) * |z|) ^ (2 * r + 2) ≤ (1 + |z|) ^ (2 * r + 2) :=
          pow_le_pow_left₀ (by positivity)
            ((mul_le_of_le_one_left (abs_nonneg z) hv).trans (by linarith)) _
        exact (le_div_iff₀ hn').1 (hz.trans (div_le_div_of_nonneg_right hle hn'.le))
    _ ≤ ENNReal.ofReal ((∫ z, (1 + |z|) ^ (2 * r + 2) ∂gaussianReal 0 1) / ε / n) := by
        rw [← ofReal_measureReal, div_div]
        refine ENNReal.ofReal_le_ofReal ((le_div_iff₀' (by positivity)).2 ?_)
        exact mul_meas_ge_le_integral_of_nonneg (Eventually.of_forall fun z => by positivity)
          (Limits.integrable_one_add_abs_pow _ 1) _

/-- The projection ⟨dir, ζ⟩ of fresh normals on a direction in the unit ball: its even powers are o(n). -/
private lemma cvp_proj {dir : ∀ n, Ω n → Fin n → ℝ} (hdm : ∀ n, Measurable (dir n))
    (hdir : ∀ n ω, ∑ i, dir n ω i ^ 2 ≤ 1) (r : ℕ) :
    CvP (fun n => (P n).prod (stdG (Fin n)))
      (fun n q => (∑ l, dir n q.1 l * q.2 l) ^ (2 * r + 2) / n) 0 := by
  refine CvP.of_le (fun ε n => ENNReal.ofReal ((∫ z, (1 + |z|) ^ (2 * r + 2) ∂gaussianReal 0 1) / ε / n))
    (fun ε _ => ?_) fun ε hε => ?_
  · rw [← ENNReal.ofReal_zero]
    exact ENNReal.tendsto_ofReal (tendsto_const_div_atTop_nhds_zero_nat _)
  · filter_upwards [eventually_gt_atTop 0] with n hn
    have hS : MeasurableSet
        {q : Ω n × (Fin n → ℝ) | ε ≤ |(∑ l, dir n q.1 l * q.2 l) ^ (2 * r + 2) / n - 0|} := by
      refine measurableSet_le measurable_const
        ((((Finset.measurable_sum _ fun l _ => ?_).pow_const _).div_const _).sub_const _).abs
      exact ((measurable_pi_apply l).comp ((hdm n).comp measurable_fst)).mul
        ((measurable_pi_apply l).comp measurable_snd)
    rw [Measure.prod_apply hS]
    exact (lintegral_mono fun ω => proj_tail (hdir n ω) hn hε r).trans_eq (by simp)

variable {j k : ℕ} (b : ∀ n, Ω n → Fin n → Fin k → ℝ) (hb : ∀ n, Measurable (b n))

include hb in
/-- Appending fresh standard normals to frozen rows appends an independent standard normal to the limit row. -/
theorem lawConv_snoc {Φ : (Fin j → ℝ) → Fin k → ℝ} (hΦ : CoordPL Φ) (hlaw : LawConv P b Φ) :
    LawConv (fun n => (P n).prod (stdG (Fin n)))
      (fun n q i => Fin.snoc (α := fun _ => ℝ) (b n q.1 i) (q.2 i))
      (fun w : Fin (j + 1) → ℝ => Fin.snoc (α := fun _ => ℝ) (Φ (Fin.init w)) (w (Fin.last j))) := by
  intro f L p hf
  have hΦ' := coordPL_snoc hΦ (Blocks.PLx.coord (Fin.last j))
  have hcA := Limits.pseudoLipschitz_condAvg hf 1
  have hlim : ∫ w, f (Fin.snoc (α := fun _ => ℝ) (Φ (Fin.init w)) (w (Fin.last j))) ∂stdPi (j + 1)
      = ∫ ξ, Limits.condAvg f 1 (Φ ξ) ∂stdPi j := by
    have h := Limits.integral_pi_snoc (fun _ : Fin (j + 1) => gaussianReal 0 1)
      (StableDeg.integrable_comp_Z hΦ' hf)
    simp only [Fin.init_snoc, Fin.snoc_last] at h
    exact h
  obtain ⟨K, hK0, hK⟩ : ∃ K : ℝ, 0 ≤ K ∧ ∀ u : Fin k → ℝ,
      ∫ z, f (Fin.snoc (α := fun _ => ℝ) u z) ^ 2 ∂gaussianReal 0 1 ≤ K * (1 + ‖u‖) ^ (2 * p + 1 + 1) :=
    ⟨_, mul_nonneg (by positivity) (integral_nonneg fun z => by positivity),
      fun u => Limits.condSq_le hf (v := 1) (R := 1) (by simp) u⟩
  set A := ∫ ξ, (1 + ‖Φ ξ‖) ^ (2 * p + 1 + 1) ∂stdPi j
  have hmomv := CvP.vanish_gt (hlaw.momA (2 * p + 1))
  have hT : CvP (fun n => (P n).prod (stdG (Fin n)))
      (fun n q => (∑ i, f (Fin.snoc (α := fun _ => ℝ) (b n q.1 i) (q.2 i))) / n
        - (∑ i, Limits.condAvg f 1 (b n q.1 i)) / n) 0 := by
    refine CvP.of_le (fun ε n => P n {ω | A + 1 ≤ momA (2 * p + 1 + 1) (b n ω)}
      + ENNReal.ofReal (K * (A + 1) / ε ^ 2 / n)) (fun ε _ => ?_) fun ε hε => ?_
    · have h2 : Tendsto (fun n : ℕ => ENNReal.ofReal (K * (A + 1) / ε ^ 2 / n)) atTop (𝓝 0) := by
        rw [← ENNReal.ofReal_zero]
        exact ENNReal.tendsto_ofReal (tendsto_const_div_atTop_nhds_zero_nat _)
      simpa using Tendsto.add hmomv h2
    · filter_upwards [eventually_gt_atTop 0] with n hn
      have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
      have hsnoc : Measurable fun x : (Fin k → ℝ) × ℝ => f (Fin.snoc (α := fun _ => ℝ) x.1 x.2) :=
        (hf.continuous.comp (Continuous.finSnoc (A := fun _ => ℝ) continuous_fst continuous_snd)).measurable
      have hS : MeasurableSet {q : Ω n × (Fin n → ℝ) |
          ε ≤ |(∑ i, f (Fin.snoc (α := fun _ => ℝ) (b n q.1 i) (q.2 i))) / n
            - (∑ i, Limits.condAvg f 1 (b n q.1 i)) / n - 0|} := by
        refine measurableSet_le measurable_const (((((Finset.measurable_sum _ fun i _ => ?_).div_const _).sub
          ((Limits.measurable_avg (hb n) hcA.continuous).comp measurable_fst)).sub_const _).abs)
        exact hsnoc.comp (((measurable_pi_apply i).comp ((hb n).comp measurable_fst)).prodMk
          ((measurable_pi_apply i).comp measurable_snd))
      set E : Set (Ω n) := {ω | A + 1 ≤ momA (2 * p + 1 + 1) (b n ω)}
      have hE : MeasurableSet E :=
        measurableSet_le measurable_const
          (Limits.measurable_avg (hb n) (f := fun u => (1 + ‖u‖) ^ (2 * p + 1 + 1)) (by fun_prop))
      rw [Measure.prod_apply hS]
      refine (lintegral_mono (g := fun ω => E.indicator 1 ω + ENNReal.ofReal (K * (A + 1) / ε ^ 2 / n))
        fun ω => ?_).trans_eq ?_
      · dsimp only
        by_cases hω : ω ∈ E
        · rw [Set.indicator_of_mem hω]
          exact prob_le_one.trans (le_add_of_nonneg_right zero_le)
        · rw [Set.indicator_of_notMem hω, zero_add]
          have hch := Limits.cheb_pi (gaussianReal 0 1) (fun i z => f (Fin.snoc (α := fun _ => ℝ) (b n ω i) z))
            (fun i => Limits.memLp_snoc hf (b n ω i) 1) hn hε
          have hsum : ∑ i, ∫ z, f (Fin.snoc (α := fun _ => ℝ) (b n ω i) z) ^ 2 ∂gaussianReal 0 1
              ≤ K * (n * (A + 1)) :=
            calc _ ≤ ∑ i, K * (1 + ‖b n ω i‖) ^ (2 * p + 1 + 1) := sum_le_sum fun i _ => hK _
              _ = K * (n * momA (2 * p + 1 + 1) (b n ω)) := by
                  rw [← mul_sum, momA, mul_div_cancel₀ _ hn'.ne']
              _ ≤ K * (n * (A + 1)) := by
                  gcongr
                  exact (not_le.1 (show ¬A + 1 ≤ momA (2 * p + 1 + 1) (b n ω) from hω)).le
          refine (le_of_eq ?_).trans (hch.trans (ENNReal.ofReal_le_ofReal ?_))
          · simp only [Set.preimage_setOf_eq, sub_zero]
            rfl
          · refine (div_le_div_of_nonneg_right hsum (by positivity)).trans_eq ?_
            field_simp
      · rw [lintegral_add_right _ measurable_const, lintegral_indicator_one hE, lintegral_const, measure_univ,
          mul_one]
  exact ((hT.add (cvp_fst P (hlaw _ _ _ hcA))).congr fun n q => by ring).congr_lim (by rw [zero_add, hlim])

include hb in
/-- Fresh standard normals behind frozen rows obey the row law of large numbers at every pseudo-Lipschitz test. -/
theorem lawConv_fresh (Φ : (Fin j → ℝ) → Fin k → ℝ) (hΦ : CoordPL Φ) (hlaw : LawConv P b Φ)
    (m : ∀ n, Ω n → Fin n → ℝ)
    (M : (Fin k → ℝ) → ℝ) {L : ℝ} {p : ℕ} (hM : PseudoLipschitz M L p)
    (hdrift : CvP P (fun n ω => (∑ i, (m n ω i - M (b n ω i)) ^ 2) / n) 0)
    (hmom : ∀ q : ℕ, ∃ C : ℝ, Vanish P fun n => {ω | C ≤ (∑ i, |m n ω i - M (b n ω i)| ^ q) / n})
    (β : ∀ n, Ω n → ℝ) (β₀ : ℝ) (hβ : CvP P β β₀)
    (dir : ∀ n, Ω n → Fin n → ℝ) (hdm : ∀ n, Measurable (dir n)) (hdir : ∀ n ω, ∑ i, dir n ω i ^ 2 ≤ 1) :
    LawConv (fun n => (P n).prod (stdG (Fin n)))
      (fun n q i => Fin.snoc (α := fun _ => ℝ) (b n q.1 i)
        (m n q.1 i + β n q.1 * (q.2 i - dir n q.1 i * ∑ l, dir n q.1 l * q.2 l)))
      (fun w : Fin (j + 1) → ℝ => Fin.snoc (α := fun _ => ℝ) (Φ (Fin.init w))
        (M (Φ (Fin.init w)) + β₀ * w (Fin.last j))) := by
  have hΨ : CoordPL fun w : Fin (k + 1) → ℝ => (Fin.snoc (α := fun _ => ℝ) (Fin.init w)
      (M (Fin.init w) + β₀ * w (Fin.last k)) : Fin (k + 1) → ℝ) :=
    coordPL_snoc (G := fun u => u) (fun c => ⟨1, 0, pl_coord c⟩)
      (Blocks.PLx.add ⟨|L|, p, pl_init hM⟩ ((Blocks.PLx.coord (Fin.last k)).const_mul β₀))
  have hideal := (lawConv_snoc P b hb hΦ hlaw).comp hΨ
  simp only [Fin.init_snoc, Fin.snoc_last] at hideal
  refine hideal.transfer fun r => ?_
  have hq : Even (2 * r + 2) := ⟨r + 1, by ring⟩
  have hγ := cvp_fst P ((hβ.sub (CvP.const β₀)).comp (fun x => x ^ (2 * r + 2)) (by fun_prop))
  have hζ : CvP (fun n => stdG (Fin n)) (fun n y => (∑ i, (1 + |y i|) ^ (2 * r + 2)) / n)
      (∫ z, (1 + |z|) ^ (2 * r + 2) ∂gaussianReal 0 1) :=
    CvP.pi_mean (gaussianReal 0 1) (ψ := fun z => (1 + |z|) ^ (2 * r + 2))
      ((memLp_two_iff_integrable_sq (by fun_prop)).2 (by
        simpa only [← pow_mul] using Limits.integrable_one_add_abs_pow ((2 * r + 2) * 2) 1))
  have hZ := (CvP.const (μ := fun n => (P n).prod (stdG (Fin n))) ((4 : ℝ) ^ (2 * r + 2))).mul
    ((cvp_fst P (cvp_even_moment hdrift hmom r)).add (((hγ.mul (cvp_snd P hζ))).add
      ((cvp_fst P (hβ.comp (fun x => x ^ (2 * r + 2)) (by fun_prop))).mul (cvp_proj P hdm hdir r))))
  refine Rate.CvI.zero_of_abs_le Rate.rateIdeal_probRate (hZ.congr_lim (by simp)) fun n q => ?_
  rw [abs_of_nonneg (by positivity)]
  have he : ∀ i, |dir n q.1 i| ≤ 1 := fun i => (sq_le_one_iff_abs_le_one _).1
    ((single_le_sum (f := fun i => dir n q.1 i ^ 2) (fun _ _ => sq_nonneg _) (mem_univ i)).trans (hdir n q.1))
  have hpt : ∀ i, ‖(Fin.snoc (α := fun _ => ℝ) (b n q.1 i)
        (m n q.1 i + β n q.1 * (q.2 i - dir n q.1 i * ∑ l, dir n q.1 l * q.2 l)) : Fin (k + 1) → ℝ)
      - Fin.snoc (α := fun _ => ℝ) (b n q.1 i) (M (b n q.1 i) + β₀ * q.2 i)‖ ^ (2 * r + 2)
      ≤ 4 ^ (2 * r + 2) * ((m n q.1 i - M (b n q.1 i)) ^ (2 * r + 2)
        + ((β n q.1 - β₀) ^ (2 * r + 2) * (1 + |q.2 i|) ^ (2 * r + 2)
          + β n q.1 ^ (2 * r + 2) * (∑ l, dir n q.1 l * q.2 l) ^ (2 * r + 2) * dir n q.1 i ^ 2)) := fun i => by
    refine (pow_le_pow_left₀ (norm_nonneg _) (Limits.norm_snoc_sub_right _ _ _) _).trans ?_
    rw [show m n q.1 i + β n q.1 * (q.2 i - dir n q.1 i * ∑ l, dir n q.1 l * q.2 l)
        - (M (b n q.1 i) + β₀ * q.2 i) = (m n q.1 i - M (b n q.1 i)) + ((β n q.1 - β₀) * q.2 i
          + -(β n q.1 * (dir n q.1 i * ∑ l, dir n q.1 l * q.2 l))) by ring]
    exact dev_pow_le _ _ _ _ _ _ (he i) r
  refine (div_le_div_of_nonneg_right (sum_le_sum fun i _ => hpt i) (Nat.cast_nonneg n)).trans ?_
  rw [← mul_sum, sum_add_distrib, sum_add_distrib, ← mul_sum, ← mul_sum, mul_div_assoc]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  rw [add_div, add_div, mul_div_assoc, ← mul_div_assoc (β n q.1 ^ (2 * r + 2))]
  refine add_le_add le_rfl (add_le_add le_rfl (div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg n)))
  exact mul_le_of_le_one_right (mul_nonneg (hq.pow_nonneg _) (hq.pow_nonneg _)) (hdir n q.1)

end Fresh

end TensorEngine.Programs.Outer
