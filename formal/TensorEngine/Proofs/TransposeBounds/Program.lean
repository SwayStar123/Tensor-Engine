/- P51 Theorem 1A (§1.1, §2.3) on the executed program: with probability ≥ 1 − δ, every transposed use of every certified
   ordered rectangular source (the top-left m × d block of an N × N Gaussian matrix, run through `Ops.linearT`) has
   (1 − ε) ρQ ≤ R ≤ (1 + ρ + ε) ρQ, R = ‖y‖²/d, ρQ = ‖δ‖²/d, ρ = m/d. Route: the executed answers have the law of
   the resampled ones (`ansR_law`), the two Gram events per source (`table_tail`), `band_resampled`, a union bound. -/
import Mathlib.Analysis.Complex.ExponentialBounds
import TensorEngine.Proofs.TransposeBounds.ProgramBound
import TensorEngine.Proofs.Programs.General.X.MlpNet

open Finset MeasureTheory
open TensorEngine.Programs (cls blk matsLaw Idx)
open TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.TransposeBounds

/-! ### The rectangular source inside the padded square -/

section Top

variable {N : ℕ}

/-- The first a coordinates of a vector (0 beyond N). -/
def topV (a : ℕ) (v : Fin N → ℝ) : Fin a → ℝ := fun i => if h : (i : ℕ) < N then v ⟨i, h⟩ else 0

/-- The top-left a × b block of a square matrix (0 beyond N). -/
def topBlk (a b : ℕ) (W : Fin N → Fin N → ℝ) : Fin a → Fin b → ℝ :=
  fun i j => if h : (i : ℕ) < N ∧ (j : ℕ) < N then W ⟨i, h.1⟩ ⟨j, h.2⟩ else 0

/-- A vector padded with zeros to length N. -/
def padV (N : ℕ) {a : ℕ} (v : Fin a → ℝ) : Fin N → ℝ := fun i => if h : (i : ℕ) < a then v ⟨i, h⟩ else 0

lemma sum_fin_swap (a N : ℕ) (F : ℕ → ℝ) :
    ∑ i : Fin a, (if (i : ℕ) < N then F i else 0) = ∑ i : Fin N, (if (i : ℕ) < a then F i else 0) := by
  rw [Fin.sum_univ_eq_sum_range (fun i => if i < N then F i else 0),
    Fin.sum_univ_eq_sum_range (fun i => if i < a then F i else 0), ← sum_filter, ← sum_filter]
  congr 1
  ext i
  simp only [mem_filter, mem_range]
  tauto

/-- **The tie.** The rectangular op `Ops.linearT (1/√d)` on the top-left m × d block is √(N/d) times the first d
    coordinates of the padded square op `Ops.linearT (1/√N)` that the program executes. -/
theorem linearT_topBlk {m d : ℕ} (W : Fin N → Fin N → ℝ) (δ : Fin m → ℝ) :
    Ops.linearT (1 / √d) (topBlk m d W) δ = √(N / d) • topV d (Ops.linearT (1 / √N) W (padV N δ)) := by
  funext j
  simp only [Ops.linearT_apply, Pi.smul_apply, smul_eq_mul, topV]
  split_ifs with hj
  · have hN : (0 : ℝ) < N := by exact_mod_cast (Nat.zero_lt_of_lt hj)
    have hsum : ∑ i, δ i * topBlk m d W i j = ∑ i, padV N δ i * W i ⟨j, hj⟩ := by
      have h := sum_fin_swap m N fun i => if h : i < m then
        (if h' : i < N then δ ⟨i, h⟩ * W ⟨i, h'⟩ ⟨j, hj⟩ else 0) else 0
      convert h using 1 <;> refine sum_congr rfl fun i _ => ?_
      · by_cases hi : (i : ℕ) < N <;> simp [topBlk, hi, hj]
      · by_cases hi : (i : ℕ) < m <;> simp [padV, hi]
    rw [hsum, Real.sqrt_div hN.le]
    have hsN : √(N : ℝ) ≠ 0 := (Real.sqrt_pos.2 hN).ne'
    field_simp
  · have h0 : ∀ i : Fin m, topBlk m d W i j = 0 := fun i => by simp [topBlk, hj]
    simp [h0]

end Top

variable {M N K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : InMap)

/-- The executed band from `BandOK` of the executed G-vars, through the tie. -/
lemma band_exec (W : Idx M N → ℝ) {w : Fin M} {m d : ℕ} (hd : 0 < d)
    (hpB : ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = true → ∀ i : Fin N, m ≤ (i : ℕ) → xin X G t i = 0)
    {k : ℕ} (hk : k < K) (hmk : mat k = w) (htk : tr k = true) {ε : ℝ}
    (hB : BandOK ε m d (xin X (gvarsT mat tr X N K W) k) (colOf (gvarsT mat tr X N K W) k)) :
    (1 - ε) * ((∑ i, topV m (xin X (gvarsT mat tr X N K W) k) i ^ 2) / d)
        ≤ (∑ j, Ops.linearT (1 / √d) (topBlk m d (blk W w)) (topV m (xin X (gvarsT mat tr X N K W) k)) j ^ 2) / d ∧
      (∑ j, Ops.linearT (1 / √d) (topBlk m d (blk W w)) (topV m (xin X (gvarsT mat tr X N K W) k)) j ^ 2) / d
        ≤ (1 + m / d + ε) * ((∑ i, topV m (xin X (gvarsT mat tr X N K W) k) i ^ 2) / d) := by
  set G := gvarsT mat tr X N K W
  set x := xin X G k
  have hxB : ∀ i : Fin N, m ≤ (i : ℕ) → x i = 0 := hpB G k hk hmk htk
  have hpad : padV N (topV m x) = x := funext fun i => by
    by_cases hi : (i : ℕ) < m
    · simp [padV, topV, hi]
    · simp [padV, hi, hxB i (not_lt.1 hi)]
  have hg : colOf G k = Ops.linearT (1 / √N) (blk W w) x := by
    funext i
    simp only [colOf, dite_eq_left hk]
    show gvarsT mat tr X N K W i ⟨k, hk⟩ = _
    rw [gvarsT_col mat tr X W hk i, ite_eq_left htk, hmk, ← gvarsT_restrict mat tr X W hk.le, xin_restr X hk.le G le_rfl]
  have hδ : ∑ i, topV m x i ^ 2 = ∑ i, x i ^ 2 := by
    have h := sum_fin_swap m N fun i => if h : i < N then x ⟨i, h⟩ ^ 2 else 0
    convert h using 1 <;> refine sum_congr rfl fun i _ => ?_
    · by_cases hi : (i : ℕ) < N <;> simp [topV, hi]
    · by_cases hi : (i : ℕ) < m
      · simp [hi]
      · simp [hi, hxB i (not_lt.1 hi)]
  have hy : ∑ j, Ops.linearT (1 / √d) (topBlk m d (blk W w)) (topV m x) j ^ 2
      = (∑ j : Fin N, if (j : ℕ) < d then (√N * colOf G k j) ^ 2 else 0) / d := by
    rw [linearT_topBlk, hpad, ← hg]
    have h := sum_fin_swap d N fun j => if h : j < N then (√N * colOf G k ⟨j, h⟩) ^ 2 else 0
    have hd' : (0 : ℝ) < d := by exact_mod_cast hd
    rw [show (∑ j : Fin N, if (j : ℕ) < d then (√N * colOf G k j) ^ 2 else 0)
        = ∑ j : Fin d, if (j : ℕ) < N then (if h : (j : ℕ) < N then (√N * colOf G k ⟨j, h⟩) ^ 2 else 0) else 0 by
      rw [h]
      refine sum_congr rfl fun j _ => ?_
      by_cases hj : (j : ℕ) < d <;> simp [hj]]
    rw [sum_div]
    refine sum_congr rfl fun j _ => ?_
    by_cases hj : (j : ℕ) < N
    · simp only [Pi.smul_apply, smul_eq_mul, topV, dite_eq_left hj, ite_eq_left hj, mul_pow,
        Real.sq_sqrt (Nat.cast_nonneg N), Real.sq_sqrt (div_nonneg (Nat.cast_nonneg N) hd'.le)]
      ring
    · simp [topV, hj]
  unfold BandOK at hB
  rw [hδ, hy, ← mul_div_assoc, ← mul_div_assoc]
  exact ⟨div_le_div_of_nonneg_right hB.1 (Nat.cast_nonneg d), div_le_div_of_nonneg_right hB.2 (Nat.cast_nonneg d)⟩

/-- **P51 Theorem 1A on the executed program.** Sources w ∈ Wc: the top-left m_w × d_w block of the N × N Gaussian
    matrix w (d_w ≤ N), forward inputs supported on the first d_w coordinates, transposed inputs on the first m_w,
    every forward use of w before every transposed use (`Ordered`), at most `cap` uses of w in each direction.
    Under condition (1.3) (u/d ≤ ε²/(1024 (1 + ρ)), u ≥ cap), with probability ≥ 1 − δ every transposed use k of every
    source, y = `Ops.linearT (1/√d)` T δ_k on the first m_w coordinates δ_k of its executed input, satisfies
    (1 − ε) ρQ ≤ R ≤ (1 + ρ + ε) ρQ with R = ‖y‖²/d, ρQ = ‖δ_k‖²/d, ρ = m/d. -/
theorem transpose_sandwich_program (hX : Meas X) (Wc : Finset (Fin M)) (m d : Fin M → ℕ)
    (hd : ∀ w ∈ Wc, d w ≤ N) (hO : ∀ w ∈ Wc, Ordered mat tr w K)
    (hpF : ∀ w ∈ Wc, ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = false →
      ∀ i : Fin N, d w ≤ (i : ℕ) → xin X G t i = 0)
    (hpB : ∀ w ∈ Wc, ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = true →
      ∀ i : Fin N, m w ≤ (i : ℕ) → xin X G t i = 0)
    (cap : ℕ) (hcap : ∀ w ∈ Wc, (univ.filter fun t : Fin K => mat t = w ∧ tr t = false).card ≤ cap ∧
      (univ.filter fun t : Fin K => mat t = w ∧ tr t = true).card ≤ cap)
    {u ε δ : ℝ} (hu : (cap : ℝ) ≤ u) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hδ : (Wc.card : ℝ) * (4 * 9 ^ cap) * Real.exp (-u) ≤ δ)
    (hray : ∀ w ∈ Wc, u / d w ≤ ε ^ 2 / (1024 * (1 + m w / d w))) :
    matsLaw M N {W | ∃ w ∈ Wc, ∃ k < K, mat k = w ∧ tr k = true ∧
      ¬ ((1 - ε) * ((∑ i, topV (m w) (xin X (gvarsT mat tr X N K W) k) i ^ 2) / d w)
          ≤ (∑ j, Ops.linearT (1 / √(d w)) (topBlk (m w) (d w) (blk W w))
              (topV (m w) (xin X (gvarsT mat tr X N K W) k)) j ^ 2) / d w ∧
        (∑ j, Ops.linearT (1 / √(d w)) (topBlk (m w) (d w) (blk W w))
              (topV (m w) (xin X (gvarsT mat tr X N K W) k)) j ^ 2) / d w
          ≤ (1 + m w / d w + ε) * ((∑ i, topV (m w) (xin X (gvarsT mat tr X N K W) k) i ^ 2) / d w))}
      ≤ ENNReal.ofReal δ := by
  have hu0 : 0 ≤ u := (Nat.cast_nonneg cap).trans hu
  set S : Set (Fin N → Fin K → ℝ) := ⋃ w ∈ Wc, ⋃ k ∈ range K, {A | 0 < d w ∧ mat k = w ∧ tr k = true ∧
    ¬ BandOK ε (m w) (d w) (xin X (Fprog mat tr X K A) k) (colOf (Fprog mat tr X K A) k)} with hS
  have hSm : MeasurableSet S := by
    refine Finset.measurableSet_biUnion _ fun w _ => Finset.measurableSet_biUnion _ fun k _ => ?_
    have hF := measurable_Fprog mat tr X hX (n := N) K
    have hx := measurable_xin_of hX hF k
    have hg := measurable_colOf_of hF k
    have hY : Measurable fun A : Fin N → Fin K → ℝ => (∑ j : Fin N,
        if (j : ℕ) < d w then (√N * colOf (Fprog mat tr X K A) k j) ^ 2 else 0) / (d w : ℝ) := by
      refine (Finset.measurable_sum _ fun j _ => ?_).div_const _
      by_cases hj : (j : ℕ) < d w
      · simp only [hj, ite_true]
        fun_prop
      · simp only [hj, ite_false]
        exact measurable_const
    have hb : Measurable fun A : Fin N → Fin K → ℝ => BandOK ε (m w) (d w) (xin X (Fprog mat tr X K A) k) (colOf (Fprog mat tr X K A) k) := by
      unfold BandOK
      exact (measurableSet_setOfPred.1 (measurableSet_le (by fun_prop) hY)).and
        (measurableSet_setOfPred.1 (measurableSet_le hY (by fun_prop)))
    exact measurableSet_setOfPred.2 (measurable_const.and (measurable_const.and (measurable_const.and hb.not)))
  -- the event is an event on the executed answers
  refine le_trans (measure_mono (t := ansR mat tr X K ⁻¹' S) ?_) ?_
  · rintro W ⟨w, hw, k, hk, hmk, htk, hnot⟩
    have hd0 : 0 < d w := by
      rcases Nat.eq_zero_or_pos (d w) with h0 | h0
      · exact absurd (by simp [h0]) hnot
      · exact h0
    simp only [Set.mem_preimage, hS, Set.mem_iUnion, mem_range, exists_prop]
    refine ⟨w, hw, k, hk, hd0, hmk, htk, fun hB => hnot ?_⟩
    rw [← (gvarsT_eq_Fprog mat tr X W K).1] at hB
    exact band_exec mat tr X W hd0 (hpB w hw) hk hmk htk hB
  rw [← Measure.map_apply (measurable_ansR mat tr X hX K) hSm, ansR_law mat tr X hX K,
    Measure.map_apply (measurable_ansS mat tr X hX K) hSm]
  -- off the two Gram events of every source, every transposed use is in the band
  set bad1 : Fin M → Set (Fin N → Fin K → ℝ) := fun w => {E | GramBad (4 * √(m w * u) + 4 * u)
    (projC (∅ : Finset (Fin 0)) 0 (m w)) (fun i l => E i (enum (uses mat tr w false K) l))}
  set bad2 : Fin M → Set (Fin N → Fin K → ℝ) := fun w => {E | GramBad (4 * √(d w * u) + 4 * u)
    (projC (uses mat tr w false K) (fun t => qd (cls mat tr) X (Fprog mat tr X K (ansS mat tr X K E)) t) (d w))
    (fun i l => E i (enum (uses mat tr w true K) l))}
  have hsub2 : ansS mat tr X K ⁻¹' S ⊆ ⋃ w ∈ Wc, (bad1 w ∪ bad2 w) := by
    intro E hE
    simp only [Set.mem_preimage, hS, Set.mem_iUnion, mem_range, exists_prop, Set.mem_ofPred_eq] at hE
    obtain ⟨w, hw, k, hk, hd0, hmk, htk, hnot⟩ := hE
    simp only [Set.mem_iUnion, Set.mem_union, exists_prop]
    refine ⟨w, hw, ?_⟩
    by_contra hc
    push Not at hc
    exact hnot (band_resampled mat tr X (hO w hw) (hd w hw) hd0 (hpF w hw) (hpB w hw)
      ((Nat.cast_le.2 (hcap w hw).1).trans hu) hε hε1 (hray w hw) E hc.1 hc.2 hk hmk htk)
  have h9 : ∀ r ≤ cap, ENNReal.ofReal (2 * 9 ^ r * Real.exp (-u)) ≤ ENNReal.ofReal (2 * 9 ^ cap * Real.exp (-u)) :=
    fun r hr => ENNReal.ofReal_le_ofReal (by gcongr; norm_num)
  have hb1 : ∀ w ∈ Wc, Limits.weightLaw N K (bad1 w) ≤ ENNReal.ofReal (2 * 9 ^ cap * Real.exp (-u)) := by
    intro w hw
    refine (table_tail (fun _ => projC (∅ : Finset (Fin 0)) 0 (m w)) measurable_const ∅ (fun _ _ _ => rfl)
      (enum (uses mat tr w false K)) (enum_injective _) (fun l => notMem_empty _)
      (fun _ => isProjLe_projC (by simp) (by simp)) hu0).trans (h9 _ (hcap w hw).1)
  have hb2 : ∀ w ∈ Wc, Limits.weightLaw N K (bad2 w) ≤ ENNReal.ofReal (2 * 9 ^ cap * Real.exp (-u)) := by
    intro w hw
    have hq : ∀ (t : Fin K) (i : Fin N),
        Measurable fun E => qd (cls mat tr) X (Fprog mat tr X K (ansS mat tr X K E)) t i := fun t i =>
      (measurable_pi_apply i).comp (measurable_qd_of (cls mat tr) hX
        ((measurable_Fprog mat tr X hX K).comp (measurable_ansS mat tr X hX K)) t)
    have hfm : Measurable fun E : Fin N → Fin K → ℝ => projC (uses mat tr w false K)
        (fun t => qd (cls mat tr) X (Fprog mat tr X K (ansS mat tr X K E)) t) (d w) := by
      refine Measurable.of_eval fun i => Measurable.of_eval fun j => ?_
      unfold projC
      exact measurable_const.sub (Finset.measurable_sum _ fun t _ => (hq t i).mul (hq t j))
    refine (table_tail _ hfm (univ.filter fun b : Fin K => ∀ s ∈ uses mat tr w true K, b < s) ?_
      (enum (uses mat tr w true K)) (enum_injective _)
      (fun l hl => lt_irrefl _ ((mem_filter.1 hl).2 _ (enum_mem _ l)))
      (fun E => isProjLe_projC (qd_orthon mat tr X _) fun t ht i hi => qd_support mat tr X _ (hpF w hw _) t t.isLt
        (mem_filter.1 ht).2.1 (mem_filter.1 ht).2.2 i hi) hu0).trans (h9 _ (hcap w hw).2)
    intro E E' hEE
    have hqe : ∀ t ∈ uses mat tr w false K, qd (cls mat tr) X (Fprog mat tr X K (ansS mat tr X K E)) t
        = qd (cls mat tr) X (Fprog mat tr X K (ansS mat tr X K E')) t := by
      intro t ht
      by_cases hne : (uses mat tr w true K).Nonempty
      · set k0 := (uses mat tr w true K).min' hne
        obtain ⟨hm0, ht0⟩ := (mem_filter.1 ((uses mat tr w true K).min'_mem hne)).2
        obtain ⟨hmt, htt⟩ := (mem_filter.1 ht).2
        have htk0 : (t : ℕ) < k0 := hO w hw t k0 t.isLt k0.isLt hmt hm0 htt ht0
        have hle : (k0 : ℕ) ≤ K := k0.isLt.le
        have hpre : (fun i (b : Fin k0) => E i (Fin.castLE hle b)) = fun i b => E' i (Fin.castLE hle b) := by
          funext i b
          refine hEE i _ (mem_filter.2 ⟨mem_univ _, fun s hs => ?_⟩)
          exact lt_of_lt_of_le (Fin.lt_def.2 b.isLt) ((uses mat tr w true K).min'_le s hs)
        have key : ∀ E'' : Fin N → Fin K → ℝ, qd (cls mat tr) X (Fprog mat tr X K (ansS mat tr X K E'')) t
            = qd (cls mat tr) X (Fprog mat tr X k0 (ansS mat tr X k0 fun i b => E'' i (Fin.castLE hle b))) t :=
          fun E'' => (qd_restr mat tr X hle _ htk0.le).symm.trans (by
            rw [Fprog_restr mat tr X K hle, ansS_restr mat tr X K hle])
        rw [key E, key E', hpre]
      · have : E = E' := funext fun i => funext fun b =>
          hEE i b (mem_filter.2 ⟨mem_univ _, fun s hs => absurd ⟨s, hs⟩ hne⟩)
        rw [this]
    funext i j
    unfold projC
    congr 1
    exact sum_congr rfl fun t ht => by simp only [hqe t ht]
  refine (measure_mono hsub2).trans ((measure_biUnion_finset_le Wc _).trans ?_)
  calc ∑ w ∈ Wc, Limits.weightLaw N K (bad1 w ∪ bad2 w)
      ≤ ∑ _w ∈ Wc, ENNReal.ofReal (2 * (2 * 9 ^ cap * Real.exp (-u))) := sum_le_sum fun w hw =>
        (measure_union_le _ _).trans (by
          rw [two_mul (2 * 9 ^ cap * Real.exp (-u)), ENNReal.ofReal_add (by positivity) (by positivity)]
          exact add_le_add (hb1 w hw) (hb2 w hw))
    _ = ENNReal.ofReal (Wc.card * (2 * (2 * 9 ^ cap * Real.exp (-u)))) := by
        rw [sum_const, nsmul_eq_mul, ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_natCast]
    _ ≤ ENNReal.ofReal δ := ENNReal.ofReal_le_ofReal (by linarith)

/-- `transpose_sandwich_program`'s hypotheses are jointly satisfiable by a nontrivial program: one 8192 × 8192
    source (N = m = d = 8192) used forward at k = 0 and transposed at k = 1 (K = 2), constant inputs, cap = 1,
    u = 4, ε = 1, δ = 9/10 < 1. -/
theorem program_witness :
    let mat : ℕ → Fin 1 := fun _ => 0
    let tr : ℕ → Bool := fun k => decide (k = 1)
    let X : InMap := fun _ _ _ => 1
    let Wc : Finset (Fin 1) := {0}
    let md : Fin 1 → ℕ := fun _ => 8192
    Meas X ∧ tr 0 = false ∧ tr 1 = true ∧ (∀ w ∈ Wc, md w ≤ 8192) ∧ (∀ w ∈ Wc, Ordered mat tr w 2) ∧
      (∀ w ∈ Wc, ∀ G : Fin 8192 → Fin 2 → ℝ, ∀ t < 2, mat t = w → tr t = false →
        ∀ i : Fin 8192, md w ≤ (i : ℕ) → xin X G t i = 0) ∧
      (∀ w ∈ Wc, ∀ G : Fin 8192 → Fin 2 → ℝ, ∀ t < 2, mat t = w → tr t = true →
        ∀ i : Fin 8192, md w ≤ (i : ℕ) → xin X G t i = 0) ∧
      (∀ w ∈ Wc, (univ.filter fun t : Fin 2 => mat t = w ∧ tr t = false).card ≤ 1 ∧
        (univ.filter fun t : Fin 2 => mat t = w ∧ tr t = true).card ≤ 1) ∧
      ((1 : ℕ) : ℝ) ≤ 4 ∧ (0 : ℝ) < 1 ∧ (1 : ℝ) ≤ 1 ∧
      (Wc.card : ℝ) * (4 * 9 ^ 1) * Real.exp (-4) ≤ 9 / 10 ∧
      (∀ w ∈ Wc, (4 : ℝ) / md w ≤ 1 ^ 2 / (1024 * (1 + md w / md w))) ∧ (9 / 10 : ℝ) < 1 := by
  intro mat tr X Wc md
  have he : 40 ≤ Real.exp 4 := by
    have h1 := Real.exp_one_gt_d9
    have h4 : Real.exp 4 = Real.exp 1 ^ 4 := by
      rw [← Real.exp_nat_mul]
      norm_num
    have h27 : (2.7 : ℝ) ^ 4 ≤ Real.exp 1 ^ 4 := pow_le_pow_left₀ (by norm_num) (by linarith) 4
    rw [h4]
    norm_num at h27
    linarith
  refine ⟨fun _ _ => measurable_const, rfl, rfl, fun _ _ => le_rfl, fun _ _ s t hs ht _ _ hts htt => ?_,
    fun _ _ _ _ _ _ _ i hi => absurd hi (not_le.2 i.isLt), fun _ _ _ _ _ _ _ i hi => absurd hi (not_le.2 i.isLt),
    fun w hw => ?_, by norm_num, one_pos, le_rfl, ?_, fun _ _ => by norm_num, by norm_num⟩
  · simp only [tr, decide_eq_false_iff_not, decide_eq_true_eq] at hts htt
    omega
  · rw [Finset.mem_singleton.1 hw]
    decide
  · rw [Real.exp_neg]
    have hp := Real.exp_pos 4
    simp only [Wc, card_singleton, Nat.cast_one, one_mul]
    rw [← div_eq_mul_inv, div_le_div_iff₀ hp (by norm_num)]
    linarith

end TensorEngine.TransposeBounds
