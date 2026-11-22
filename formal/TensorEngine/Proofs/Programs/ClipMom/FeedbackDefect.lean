/- Feedback clipping defects on the original prefix and their contribution to the mean truncation error. -/
import TensorEngine.Proofs.Programs.ClipMom.FeedbackGrowth
import TensorEngine.Proofs.Programs.ClipMom.ProfileMoments
import TensorEngine.Proofs.Rates.L1

open MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.ClipMom.FeedbackCase

open VardimReal

variable {C : Type} [DecidableEq C] {T J p : ℕ} {L B R : ℝ}

local notation "Case" => FeedbackCase C T J p L B R

/-- P71 (4.17) on unmodified executed arguments, for both kinds of nonlinear evaluation. -/
theorem local_defects (s : ℕ) :
    ∃ (A : ℝ) (m : ℕ), 0 ≤ A ∧ ∀ (z : Case) (K : ℝ), 1 ≤ K → ∀ k < T, ∀ W,
      (‖clipDefect z.spec z.width K W k‖ / Real.sqrt z.floor) ^ 4 +
          (‖momentDefect z.spec z.width K W k‖ / Real.sqrt z.floor) ^ 4 ≤
        A / K ^ s * z.vectorBudget W k m := by
  let q := clipExp p s
  obtain ⟨a, r, ha, hscalar⟩ := scalar_growth (C := C) (T := T) (J := J) (p := p)
    (L := L) (B := B) (R := R) q
  -- Use one moment order for the scalar growth estimate and the direct vector reads.
  let U : ℝ := a * (1 + (T : ℝ))
  let D : ℝ := 1 + (T : ℝ) * U + T
  let weight (j : ℕ) := (((j + j : ℕ) : ℝ) + 1) ^ (q - 1)
  let F : ℝ := R ^ 2 * (L * 3 ^ p) ^ 4
  have hU : 0 ≤ U := mul_nonneg ha (by positivity)
  have hD : 0 ≤ D := add_nonneg (add_nonneg zero_le_one (mul_nonneg (Nat.cast_nonneg T) hU)) (Nat.cast_nonneg T)
  have hw (j : ℕ) : 0 ≤ weight j := pow_nonneg (by positivity) _
  have hF : 0 ≤ F := mul_nonneg (sq_nonneg R) (by positivity)
  have hA := mul_nonneg (mul_nonneg (by norm_num : (0 : ℝ) ≤ 2) hF) (mul_nonneg (hw T) hD)
  refine ⟨2 * F * (weight T * D), max q r, hA, ?_⟩
  intro z K hK k hk W
  let V := z.vectorBudget W k (max q r)
  have hV : 1 ≤ V := le_add_of_nonneg_right
    (sum_nonneg fun (b : Fin k) _ => empMoment_nonneg (S := z.spec) z.width W b (max q r))
  have hV0 : 0 ≤ V := zero_le_one.trans hV
  -- Each prefix contributes at most T copies of a nonnegative common bound.
  have hsum {j : ℕ} (hj : j ≤ T) {f : Fin j → ℝ} {x : ℝ} (hx : 0 ≤ x) (hf : ∀ i, f i ≤ x) :
      ∑ i, f i ≤ (T : ℝ) * x := by
    calc
      _ ≤ (j : ℝ) * x := by
        simpa only [card_univ, Fintype.card_fin, nsmul_eq_mul] using
          (sum_le_card_nsmul univ f x fun i _ => hf i)
      _ ≤ _ := mul_le_mul_of_nonneg_right (by exact_mod_cast hj) hx
  have hread (b : Fin k) : |outMoment z.spec z.width W b| ^ q ≤ U * V := by
    have hprefix : z.vectorBudget W b r ≤ (1 + (T : ℝ)) * V := calc
      _ ≤ V + (T : ℝ) * V := add_le_add hV (hsum (b.isLt.trans hk).le hV0 fun l =>
        empMoment_le_vectorBudget z W (l.isLt.trans b.isLt) (le_max_right q r))
      _ = _ := by ring
    exact ((hscalar z b (b.isLt.trans hk) W).trans
      (mul_le_mul_of_nonneg_left hprefix ha)).trans_eq (mul_assoc a _ V).symm
  have hkk : ((k + k : ℕ) : ℝ) ≤ ((T + T : ℕ) : ℝ) := by exact_mod_cast Nat.add_le_add hk.le hk.le
  have hweight : weight k ≤ weight T :=
    pow_le_pow_left₀ (by positivity) (add_le_add hkk (le_refl (1 : ℝ))) (q - 1)
  -- The same bound applies to every class, including both classes read at step k.
  have hbudget (c : C) : defectBudget z.spec z.width W k c q ≤ weight T * (D * V) := by
    have hvec (b : Fin k) :
        (if z.spec.outputClass b = c then empMoment z.spec z.width W b q else 0) ≤ V := by
      split_ifs
      · exact empMoment_le_vectorBudget z W b.isLt (le_max_left q r)
      · exact hV0
    have h := add_le_add (add_le_add hV (hsum hk.le (mul_nonneg hU hV0) hread)) (hsum hk.le hV0 hvec)
    have hfactor : V + (T : ℝ) * (U * V) + T * V = D * V := by
      dsimp only [D]
      ring
    exact (mul_le_mul_of_nonneg_left (h.trans_eq hfactor) (hw k)).trans
      (mul_le_mul_of_nonneg_right hweight (mul_nonneg hD hV0))
  -- Add the two local estimates at decay order 4s, then use K ≥ 1 to obtain order s.
  have hKpos : 0 < K := zero_lt_one.trans_le hK
  have hboth := add_le_add (z.regular.clipDefect_pow_four_le z.width z.balanced hK s hk W)
    (z.regular.momentDefect_pow_four_le z.width z.balanced hK s hk W)
  rw [← mul_add] at hboth
  refine hboth.trans ?_
  calc
    _ ≤ F / K ^ (4 * s) * (weight T * (D * V) + weight T * (D * V)) :=
      mul_le_mul_of_nonneg_left (add_le_add (hbudget _) (hbudget _)) (div_nonneg hF (pow_nonneg hKpos.le _))
    _ = (2 * F * (weight T * D)) / K ^ (4 * s) * V := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_left hA (pow_pos hKpos s)
      (pow_le_pow_right₀ hK (show s ≤ 4 * s by omega))) hV0

private theorem read_defect_step (z : Case) {K D : ℝ} (hK : 1 ≤ K) {k : ℕ} (hk : k < T)
    (W : WIdx z.spec z.width → ℝ)
    (hx : ‖clipDefect z.spec z.width K W k‖ / Real.sqrt z.floor ≤ D)
    (hm : ‖momentDefect z.spec z.width K W k‖ / Real.sqrt z.floor ≤ D) :
    let G := execute z.spec z.width W k
    let g := fun j => |outMoment z.spec z.width W j -
      moments (z.spec.clipped K) z.width (execute z.spec z.width W j) j|
    max (g k) (rowSize z.width (z.spec.inputClass k) (input z.spec z.width G - input (z.spec.clipped K) z.width G)) ≤
      D + L * (1 + 2 * K) ^ p * ∑ b : Fin k, g b := by
  let G := execute z.spec z.width W k
  let μ := fun a : Fin k => outMoment z.spec z.width W a
  let μK := fun a : Fin k => moments (z.spec.clipped K) z.width G a
  let g := fun j => |outMoment z.spec z.width W j -
    moments (z.spec.clipped K) z.width (execute z.spec z.width W j) j|
  let u := fun c => history z.spec c G
  let E := L * (1 + 2 * K) ^ p * ∑ a, |μ a - μK a|
  have hc := z.regular.clipped (K := K) (zero_le_one.trans hK)
  have hE : 0 ≤ E := mul_nonneg hc.L_nonneg (sum_nonneg fun _ _ => abs_nonneg _)
  -- Restrict each clipped scalar read to its own original prefix.
  have hread (a : Fin k) : μK a = moments (z.spec.clipped K) z.width (execute z.spec z.width W a) a := by
    apply moments_congr (z.spec.clipped K) z.width G _ a a.isLt.le le_rfl
    intro t
    dsimp only [G]
    rw [execute_at, execute_at] <;> rfl
  have hsum : (∑ a : Fin k, g a) = ∑ a, |μ a - μK a| :=
    sum_congr rfl fun a _ => congrArg (fun t => |μ a - t|) (hread a).symm
  -- Dividing by the native square root cancels the norm cost of broadcasting the scalar error.
  have rows (c : C) (x y v : ℕ → ℝ) (hd : rowNorm z.width c (x - y) / Real.sqrt z.floor ≤ D)
      (hv : ∀ i : Fin (z.width c), |y i - v i| ≤ E) : rowSize z.width c (x - v) ≤ D + E := by
    have hf : 0 < Real.sqrt z.floor := Real.sqrt_pos.2 (lt_of_lt_of_le zero_lt_one z.balanced.one_le)
    have hl := Real.sqrt_le_sqrt (z.balanced.lower c)
    have hn := hf.trans_le hl
    have hxy := (div_le_div_of_nonneg_left (norm_nonneg (rowVec z.width c (x - y))) hf hl).trans hd
    have hyv : rowNorm z.width c (y - v) ≤ E * Real.sqrt (z.width c) :=
      vn_le_of_abs_le (x := fun i : Fin (z.width c) => y i - v i) hE hv
    have ht : rowNorm z.width c (x - v) ≤ rowNorm z.width c (x - y) + rowNorm z.width c (y - v) :=
      vn_sub_le (fun i : Fin (z.width c) => x i) (fun i => y i) (fun i => v i)
    calc
      rowSize z.width c (x - v) ≤ (rowNorm z.width c (x - y) + rowNorm z.width c (y - v)) /
          Real.sqrt (z.width c) := div_le_div_of_nonneg_right ht hn.le
      _ ≤ D + E := by
        rw [add_div]
        exact add_le_add hxy ((div_le_iff₀ hn).2 hyv)
  change max (g k) (rowSize z.width (z.spec.inputClass k)
    (input z.spec z.width G - input (z.spec.clipped K) z.width G)) ≤ D + L * (1 + 2 * K) ^ p * ∑ a : Fin k, g a
  rw [hsum]
  apply max_le
  · let c := z.spec.momentClass k
    let f := fun (a : Fin k → ℝ) (i : ℕ) => z.spec.ψ k a (u c i)
    let fc := fun (a : Fin k → ℝ) (i : ℕ) => (z.spec.clipped K).ψ k a (u c i)
    have hr := rows c (f μ) (fc μ) (fc μK) hm fun i => by
      simpa only [sub_self, abs_zero, sum_const_zero, add_zero] using hc.moment_lip k hk μ μK (u c i) (u c i)
    have h₁ : outMoment z.spec z.width W k = (∑ i : Fin (z.width c), f μ i) / z.width c :=
      outMoment_eq z.spec z.width W k
    have h₂ : moments (z.spec.clipped K) z.width G k = (∑ i : Fin (z.width c), fc μK i) / z.width c := by
      rw [moments, dif_pos le_rfl] <;> rfl
    -- The absolute difference of averages is at most the RMS of the row differences.
    change |outMoment z.spec z.width W k - moments (z.spec.clipped K) z.width G k| ≤ D + E
    rw [h₁, h₂, ← sub_div, ← sum_sub_distrib, abs_div, Nat.abs_cast]
    exact (div_le_div_of_nonneg_right (abs_sum_le_sum_abs _ _) (Nat.cast_nonneg (z.width c))).trans
      ((mean_abs_le_rowSize (N := z.width) c (z.balanced.pos c) (f μ - fc μK)).trans hr)
  · let c := z.spec.inputClass k
    let f := fun (a : Fin k → ℝ) (i : ℕ) => z.spec.σ k * z.spec.φ k a (u c i)
    let fc := fun (a : Fin k → ℝ) (i : ℕ) => (z.spec.clipped K).σ k * (z.spec.clipped K).φ k a (u c i)
    have hi : input z.spec z.width G = f μ := funext fun i => input_execute z.spec z.width W k i
    change rowSize z.width c (input z.spec z.width G - fc μK) ≤ D + E
    rw [hi]
    apply rows c (f μ) (fc μ) (fc μK) hx
    intro i
    simpa only [sub_self, abs_zero, sum_const_zero, mul_zero, add_zero] using hc.input_lip k hk μ μK (u c i) (u c i)

private theorem fixed_history_defects (s : ℕ) :
    ∃ (A : ℝ) (m : ℕ), 0 ≤ A ∧ ∀ (z : Case) (K : ℝ), 1 ≤ K → ∀ k < T, ∀ W,
      let G := execute z.spec z.width W k
      let U := A / K ^ s * z.vectorBudget W k m
      |outMoment z.spec z.width W k - moments (z.spec.clipped K) z.width G k| ^ 4 ≤ U ∧
        rowSize z.width (z.spec.inputClass k)
          (input z.spec z.width G - input (z.spec.clipped K) z.width G) ^ 4 ≤ U := by
  -- Reserve four powers of the clipped Lipschitz constant for every possible predecessor.
  let t := s + p * T * 4
  let c : ℝ := 1 + |L| * 3 ^ p
  have hc : 0 ≤ c := add_nonneg zero_le_one (mul_nonneg (abs_nonneg L) (pow_nonneg (by norm_num) p))
  obtain ⟨A, m, hA, hlocal⟩ := local_defects (C := C) (T := T) (J := J) (p := p) (L := L) (B := B) (R := R) t
  refine ⟨A * c ^ (T * 4), m, mul_nonneg hA (pow_nonneg hc _), fun z K hK k hk W => ?_⟩
  let g := fun j => |outMoment z.spec z.width W j -
    moments (z.spec.clipped K) z.width (execute z.spec z.width W j) j|
  let v := fun j =>
    let G := execute z.spec z.width W j
    rowSize z.width (z.spec.inputClass j) (input z.spec z.width G - input (z.spec.clipped K) z.width G)
  let e := fun j => max (g j) (v j)
  let ℓ := L * (1 + 2 * K) ^ p
  have hℓ : 0 ≤ ℓ := (z.regular.clipped (K := K) (zero_le_one.trans hK)).L_nonneg
  have hK0 : 0 < K := zero_lt_one.trans_le hK
  let U := A / K ^ t * z.vectorBudget W k m
  have hbudget : 0 ≤ z.vectorBudget W k m :=
    add_nonneg zero_le_one (sum_nonneg fun b _ => empMoment_nonneg z.width W b m)
  have hU : 0 ≤ U := mul_nonneg (div_nonneg hA (pow_nonneg hK0.le t)) hbudget
  let D := Real.sqrt (Real.sqrt U)
  have hD : 0 ≤ D := Real.sqrt_nonneg _
  have hD4 : D ^ 4 = U := calc
    D ^ 4 = (D ^ 2) ^ 2 := by ring
    _ = U := by rw [show D ^ 2 = Real.sqrt U from Real.sq_sqrt (Real.sqrt_nonneg U), Real.sq_sqrt hU]
  have root {x : ℝ} (h : x ^ 4 ≤ U) : x ≤ D :=
    le_of_pow_le_pow_left₀ (n := 4) (by norm_num) hD (h.trans_eq hD4.symm)
  have he : e k ≤ D * (1 + ℓ) ^ k := by
    apply rec_bound (e := e) hℓ
    intro j hj
    have hjT := hj.trans_lt hk
    -- Every earlier local defect is paid for by the same moment order on the prefix at k.
    have hprefix : z.vectorBudget W j m ≤ z.vectorBudget W k m := by
      unfold vectorBudget
      simp only [Fin.sum_univ_eq_sum_range (fun b => empMoment z.spec z.width W b m)]
      exact add_le_add (le_refl (1 : ℝ)) (sum_le_sum_of_subset_of_nonneg (range_mono hj)
        (fun b _ _ => empMoment_nonneg z.width W b m))
    let x := ‖clipDefect z.spec z.width K W j‖ / Real.sqrt z.floor
    let y := ‖momentDefect z.spec z.width K W j‖ / Real.sqrt z.floor
    have hjU : x ^ 4 + y ^ 4 ≤ U := (hlocal z K hK j hjT W).trans
      (mul_le_mul_of_nonneg_left hprefix (div_nonneg hA (pow_nonneg hK0.le t)))
    have hstep := read_defect_step z hK hjT W
      (root ((le_add_of_nonneg_right (by positivity : 0 ≤ y ^ 4)).trans hjU))
      (root ((le_add_of_nonneg_left (by positivity : 0 ≤ x ^ 4)).trans hjU))
    change e j ≤ D + ℓ * ∑ a : Fin j, g a at hstep
    rw [Fin.sum_univ_eq_sum_range g] at hstep
    -- The recurrence bounds each earlier scalar defect by the maximum of the scalar and input defects.
    have hsum : (∑ a ∈ range j, g a) ≤ ∑ a ∈ range j, e a :=
      sum_le_sum fun a _ => le_max_left (g a) (v a)
    exact hstep.trans (add_le_add (le_refl D) (mul_le_mul_of_nonneg_left hsum hℓ))
  -- Bound the solved recurrence uniformly up to T and cancel its K powers against the reserve.
  have hpow : (1 + 2 * K) ^ p ≤ (3 : ℝ) ^ p * K ^ p := by
    rw [← mul_pow]
    exact pow_le_pow_left₀ (by linarith only [hK]) (by linarith only [hK]) p
  have hscale : 1 + ℓ ≤ c * K ^ p := by
    have h := mul_le_mul_of_nonneg_left hpow z.regular.L_nonneg
    dsimp only [c, ℓ]
    rw [abs_of_nonneg z.regular.L_nonneg, add_mul, one_mul, mul_assoc]
    exact add_le_add (one_le_pow₀ hK) h
  have heT : e k ≤ D * (c * K ^ p) ^ T :=
    he.trans (mul_le_mul_of_nonneg_left ((pow_le_pow_right₀ (by linarith only [hℓ] : 1 ≤ 1 + ℓ) hk.le).trans
      (pow_le_pow_left₀ (by linarith only [hℓ] : 0 ≤ 1 + ℓ) hscale T)) hD)
  have hg : 0 ≤ g k := abs_nonneg _
  have hv : 0 ≤ v k := div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)
  have h4 : e k ^ 4 ≤ A * c ^ (T * 4) / K ^ s * z.vectorBudget W k m := calc
    e k ^ 4 ≤ (D * (c * K ^ p) ^ T) ^ 4 := pow_le_pow_left₀ (hg.trans (le_max_left _ _)) heT 4
    _ = D ^ 4 * c ^ (T * 4) * K ^ (p * T * 4) := by
      simp only [mul_pow, pow_mul]
      ring
    _ = _ := by
      rw [hD4]
      dsimp only [U, t]
      rw [pow_add]
      field_simp [hK0.ne'] <;> ring
  exact ⟨(pow_le_pow_left₀ hg (le_max_left (g k) (v k)) 4).trans h4,
    (pow_le_pow_left₀ hv (le_max_right (g k) (v k)) 4).trans h4⟩

/-- P71 (4.17)–(4.19) for the entire input map, including recomputed scalar reads on the original history. -/
theorem input_defect (s : ℕ) :
    ∃ (A : ℝ) (m : ℕ), ∀ (z : Case) (K : ℝ), 1 ≤ K → ∀ k < T, ∀ W,
      rowSize z.width (z.spec.inputClass k)
          (z.run.input k (z.run.paddedHistory W k) - (z.clippedRun K).input k (z.run.paddedHistory W k)) ^ 4 ≤
        A / K ^ s * z.vectorBudget W k m := by
  obtain ⟨A, m, _, h⟩ := fixed_history_defects (C := C) (T := T) (J := J) (p := p) (L := L) (B := B) (R := R) s
  refine ⟨A, m, fun z K hK k hk W => ?_⟩
  have hh : z.run.paddedHistory W k = execute z.spec z.width W k :=
    funext fun b => (execute_eq_outVec z.spec W b).symm
  rw [hh]
  exact (h z K hK k hk W).2

/-- The clipped feedback family satisfies the hypotheses of the profile moment induction. -/
theorem clipping :
    ∃ Λ d D m, ∀ z : Case, z.run.Clipping z.clippedRun T Λ d D m := by
  obtain ⟨Λ, d, hclip⟩ := clipped_boundedLip (C := C) (T := T) (J := J) (p := p) (L := L) (B := B) (R := R)
  choose D m hd using input_defect (C := C) (T := T) (J := J) (p := p) (L := L) (B := B) (R := R)
  exact ⟨Λ, d, D, m, fun z => ⟨run_executes z, hclip z, fun s K hK k hk W => hd s z K hK k hk W⟩⟩

/-- The common mean-square gap is the squared empirical norm in the instruction's output class. -/
theorem clipGap_sq_eq (z : Case) (K : ℝ) (W : WIdx z.spec z.width → ℝ) (k : ℕ) :
    clipGap z.spec z.width K W k ^ 2 = StableDeg.mom 2 (z.run.col W k - (z.clippedRun K).col W k) := by
  have hn : (0 : ℝ) ≤ z.width (z.spec.outputClass k) := Nat.cast_nonneg _
  -- Expand the squared Euclidean norm and take the vector difference coordinatewise.
  simp only [clipGap, div_pow, Real.sq_sqrt hn, EuclideanSpace.real_norm_sq_eq, StableDeg.mom,
    Pi.sub_apply, run, clippedRun, sq_abs]
  rfl

/-- P71 Lemma 8 gives arbitrary inverse powers of the clipping level in mean for balanced feedback runs. -/
theorem mean_gap {k : ℕ} (hk : k < T) (e : ℕ) :
    ∃ A : ℝ, 0 ≤ A ∧ ∀ (z : Case) (K : ℝ), 1 ≤ K →
      ∫⁻ W, ENNReal.ofReal (clipGap z.spec z.width K W k) ∂law z.spec z.width ≤ ENNReal.ofReal (A / K ^ e) := by
  obtain ⟨Λ, d, D, m, hc⟩ := clipping (C := C) (T := T) (J := J) (p := p) (L := L) (B := B) (R := R)
  choose! Mv hM using profile_moment_tables (fun z : Case => z.balanced) (fun z => z.matrices) hc
  have hv : PrefixBounds (fun z : Case => z.run) k Mv := fun z b hb q => hM b (hb.trans hk) q z
  obtain ⟨U, hU, hg⟩ := mean_square_col_gap (fun z : Case => z.balanced) (fun z => z.matrices) hc hk hv (e * 2)
  refine ⟨Real.sqrt U, Real.sqrt_nonneg _, fun z K hK => ?_⟩
  have hs := Rates.lintegral_abs_le_sqrt (law z.spec z.width) (fun W => clipGap z.spec z.width K W k)
    (div_nonneg hU (pow_nonneg (le_trans zero_le_one hK) (e * 2))) (by simpa only [clipGap_sq_eq z] using hg z K hK)
  have hpos (W : WIdx z.spec z.width → ℝ) : 0 ≤ clipGap z.spec z.width K W k := by
    unfold clipGap
    positivity
  simpa only [abs_of_nonneg (hpos _), pow_mul, Real.sqrt_div hU,
    Real.sqrt_sq (pow_nonneg (le_trans zero_le_one hK) e)] using hs

end TensorEngine.Programs.ClipMom.FeedbackCase
