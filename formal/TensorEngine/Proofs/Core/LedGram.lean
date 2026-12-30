/- A norm has a separate RMS denominator at each position. The leading lookup component of
   its Gram is scaled on *both* indices; the rest is a Gram, up to a uniform entrywise error.
   We prove the scale and quadratic-form consequences, not concentration of that empirical Gram. -/
import TensorEngine.Proofs.Core.LedScale
import TensorEngine.Proofs.Core.Orthogonal

namespace TensorEngine.Core.Cert

open Finset

variable {m : ℕ}

noncomputable def quad (p : Fin m → ℝ) (G : Fin m → Fin m → ℝ) : ℝ :=
  ∑ i, ∑ j, p i * p j * G i j

theorem quad_gram {d : ℕ} (p : Fin m → ℝ) (R : Fin m → Fin d → ℝ) :
    quad p (fun i j => ∑ u, R i u * R j u) = ∑ u, (∑ i, p i * R i u) ^ 2 := by
  simp only [quad, sq, sum_mul_sum]
  simp only [mul_sum]
  rw [sum_comm (s := (univ : Finset (Fin d)))]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_comm]
  exact sum_congr rfl fun u _ => sum_congr rfl fun j _ => by ring

/-- Uniform error costs only its size, even if the weights depend on the Gram. -/
private theorem quad_lower {p : Fin m → ℝ} (hp : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1)
    {G L R : Fin m → Fin m → ℝ} {ε : ℝ} (h : ∀ i j, L i j + R i j - ε ≤ G i j) :
    quad p L + quad p R - ε ≤ quad p G := by
  have hε : quad p (fun _ _ => ε) = ε := by
    simp only [quad, ← sum_mul, ← mul_sum, hs, one_mul]
  calc
    _ = quad p (fun i j => L i j + R i j - ε) := by
      conv_lhs => rw [← hε]
      simp only [quad, mul_sub, mul_add, sum_sub_distrib, sum_add_distrib]
    _ ≤ _ := sum_le_sum fun i _ => sum_le_sum fun j _ =>
      mul_le_mul_of_nonneg_left (h i j) (mul_nonneg (hp i) (hp j))

/-- Per-position version of `led_gram_lower`. The table energies are A², with total V;
    s is any common lower bound for V / (Dᵢ Dⱼ). -/
theorem led_gram_positions {d : ℕ} (L : Finset String) (A : String → ℝ) (D p : Fin m → ℝ)
    (B : String → Fin m → Fin m → Bool) (R : Fin m → Fin d → ℝ) (G : Fin m → Fin m → ℝ)
    {s ε : ℝ} (hp : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1) (hB : ∀ k i, B k i i = true)
    (hD : ∀ i, 0 < D i) (hV : 0 < ∑ k ∈ L, A k ^ 2) (hs0 : 0 ≤ s)
    (share : ∀ i j, s * (D i * D j) ≤ ∑ k ∈ L, A k ^ 2)
    (gram : ∀ i j, |G i j - ((∑ k ∈ L, A k ^ 2 * (if B k i j then 1 else 0)) / (D i * D j) +
      ∑ u, R i u * R j u)| ≤ ε) :
    s / m - ε ≤ quad p G := by
  let V := ∑ k ∈ L, A k ^ 2
  let w := fun k => A k ^ 2 / V
  have hv : 0 < V := hV
  have hw : ∀ k, 0 ≤ w k := fun k => div_nonneg (sq_nonneg _) hv.le
  have hw1 : ∑ k ∈ L, w k = 1 := by
    unfold w
    rw [← sum_div]
    exact div_self hv.ne'
  let H := fun i j => s * ∑ k ∈ L, w k * (if B k i j then 1 else 0)
  have he : quad p H = s * ∑ k ∈ L, w k * ∑ i, ∑ j, p i * p j * (if B k i j then 1 else 0) := by
    simp only [quad, H, mul_sum]
    rw [sum_comm (s := L)]
    refine sum_congr rfl fun i _ => ?_
    rw [sum_comm]
    exact sum_congr rfl fun k _ => sum_congr rfl fun j _ => by ring
  have hr : 0 ≤ quad p (fun i j => ∑ u, R i u * R j u) := by
    rw [quad_gram]
    exact sum_nonneg fun _ _ => sq_nonneg _
  have h := Orthogonal.led_gram_lower L w p B s _ hp hs hw hw1 hB hs0 hr
  rw [← he] at h
  refine (sub_le_sub h (le_refl ε)).trans (quad_lower hp hs ?_)
  intro i j
  have hl : H i j ≤ (∑ k ∈ L, A k ^ 2 * (if B k i j then 1 else 0)) / (D i * D j) := by
    rw [le_div_iff₀ (mul_pos (hD i) (hD j))]
    unfold H
    rw [mul_right_comm, mul_sum]
    refine sum_le_sum fun k _ => ?_
    calc
      _ ≤ V * (w k * (if B k i j then 1 else 0)) := by
        apply mul_le_mul_of_nonneg_right (share i j)
        exact mul_nonneg (hw k) (by split <;> norm_num)
      _ = _ := by rw [← mul_assoc, show V * w k = A k ^ 2 from mul_div_cancel₀ _ hv.ne']
  linarith [(abs_le.mp (gram i j)).1]

/-- The leading RMS at one position before normalization: the lookups' energies and
    the diagonal of the remaining Gram. R is already in RMS units, not normalized by D. -/
noncomputable def leadRMS {d : ℕ} (L : Finset String) (A : String → ℝ) (R : Fin d → ℝ) : ℝ :=
  Real.sqrt ((∑ k ∈ L, A k ^ 2) + ∑ u, R u ^ 2)

/-- Uniform in width n ≥ 1. The table and multiplier realize their separate x* powers from
    below; b bounds the per-position RMS constants at the row exponent. Thus each position's
    lookup variance share lies in [(a·f/b)², 1], and the Gram lower bound loses at most ε.
    The Gram law supplies the approximation, not the share bound. -/
theorem led_gram_scale {c : Cert} {rs : List Replay} {ex : List (String × Exact)}
    {j : ℕ} {x : String} {los : List String} {T : String → ℚ}
    (laws : RowLaws c rs ex x T) (gate : ledFault c rs (scales c rs ex) = none)
    (hl : c.leads.getD j none = some (x, los)) (ha : c.divisorAverage j = some true)
    {d : ℕ} (σ factor : String → ℝ) (p : Fin m → ℝ) (B : String → Fin m → Fin m → Bool)
    (R : Fin m → Fin d → ℝ) (G : Fin m → Fin m → ℝ) {a f b n ε : ℝ}
    (hn : 1 ≤ n) (ha0 : 0 < a) (hf0 : 0 < f) (hb : 0 < b)
    (table : ∀ o ∈ los, ∀ g, c.ops.find? (·.out == o) = some g → ∀ name i,
      g.param = some name → varOf c "sigma" name = some i → a * n ^ (c.lp.at i : ℝ) ≤ σ o)
    (mult : ∀ o ∈ los, ∀ g, c.ops.find? (·.out == o) = some g → ∀ q,
      c.lookupFactor g = some q → f * n ^ (q : ℝ) ≤ |factor o|)
    (hp : ∀ i, 0 ≤ p i) (hs : ∑ i, p i = 1) (hB : ∀ k i, B k i i = true) :
    let A := fun k => σ k * |factor k|
    let D := fun i => leadRMS los.toFinset A (R i)
    (∀ i, D i ≤ b * n ^ (T x : ℝ)) →
    (∀ i j, |G i j - ((∑ k ∈ los.toFinset, A k ^ 2 * (if B k i j then 1 else 0)) / (D i * D j) +
      ∑ u, R i u / D i * (R j u / D j))| ≤ ε) →
    (∀ i, (∑ k ∈ los.toFinset, A k ^ 2) / D i ^ 2 ∈ Set.Icc ((a * f / b) ^ 2) 1) ∧
      (a * f / b) ^ 2 / m - ε ≤ quad p G := by
  intro A D hD gram
  obtain ⟨_, o, ho, s, hread, hle⟩ := led_scale laws gate hl ha
  obtain ⟨g, name, i, q, hg, hname, hi, _, hq, rfl, _⟩ := lookupScale_reads hl ho hread
  have hn0 := zero_lt_one.trans_le hn
  let V := ∑ k ∈ los.toFinset, A k ^ 2
  have hA : a * f * n ^ (T x : ℝ) ≤ A o := by
    calc
      _ ≤ a * f * n ^ ((c.lp.at i + q : ℚ) : ℝ) :=
        mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le hn (by exact_mod_cast hle)) (by positivity)
      _ = a * n ^ (c.lp.at i : ℝ) * (f * n ^ (q : ℝ)) := by
        rw [Rat.cast_add, Real.rpow_add hn0]
        ring
      _ ≤ _ := mul_le_mul (table o ho g hg name i hname hi) (mult o ho g hg q hq)
        (by positivity) (le_trans (by positivity) (table o ho g hg name i hname hi))
  have hV : (a * f * n ^ (T x : ℝ)) ^ 2 ≤ V :=
    (pow_le_pow_left₀ (by positivity) hA 2).trans
      (single_le_sum (f := fun k => A k ^ 2) (fun k _ => sq_nonneg _) (List.mem_toFinset.mpr ho))
  have hv : 0 < V := lt_of_lt_of_le (by positivity) hV
  have hd : ∀ i, 0 < V + ∑ u, R i u ^ 2 := fun _ =>
    add_pos_of_pos_of_nonneg hv (sum_nonneg fun _ _ => sq_nonneg _)
  have pos : ∀ i, 0 < D i := fun i => Real.sqrt_pos.mpr (hd i)
  have share : ∀ i j, (a * f / b) ^ 2 * (D i * D j) ≤ V := by
    intro i j
    calc
      _ ≤ (a * f / b) ^ 2 * ((b * n ^ (T x : ℝ)) * (b * n ^ (T x : ℝ))) :=
        mul_le_mul_of_nonneg_left (mul_le_mul (hD i) (hD j) (pos j).le (by positivity)) (sq_nonneg _)
      _ = (a * f * n ^ (T x : ℝ)) ^ 2 := by
        rw [← sq, ← mul_pow, ← mul_assoc, div_mul_cancel₀ _ hb.ne']
      _ ≤ _ := hV
  refine ⟨fun i => ⟨?_, ?_⟩, led_gram_positions los.toFinset A D p B (fun i u => R i u / D i) G
    hp hs hB pos hv (sq_nonneg _) share gram⟩
  · rw [le_div_iff₀ (pow_pos (pos i) 2), sq (D i)]
    exact share i i
  · rw [div_le_one (pow_pos (pos i) 2), show D i ^ 2 = V + ∑ u, R i u ^ 2 from Real.sq_sqrt (hd i).le]
    exact le_add_of_nonneg_right (sum_nonneg fun _ _ => sq_nonneg _)

end TensorEngine.Core.Cert
