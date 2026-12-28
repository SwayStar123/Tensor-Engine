/- The depth-uniform transpose sandwich on the executed program: with probability ≥ 1 − δ, every transposed use of every
   certified ordered rectangular source (the top-left m × d block of an N × N Gaussian matrix, run through
   `Ops.linearT`) has (1 − ε) ρQ ≤ R ≤ (1 + ρ + ε) ρQ, R = ‖y‖²/d, ρQ = ‖δ‖²/d, ρ = m/d. Route: the executed answers
   have the law of the resampled ones (`ansR_law`), the two Gram events per source (`table_tail`), `band_resampled`,
   a union bound.
   `Ordered` spans all K instructions: the next step's forward use of W0 + ΔW follows the transposed ones, and within
   one pass a matrix used transposed in the forward pass (a tied embedding read as Wᵀ e_i, then W h) or recomputed
   after its transposed use (checkpointing) is already out of order. For Wc nonempty, d_w > 0 and δ ≤ 1 the
   hypotheses need d_w ≥ 64 ln 9 (1 + ρ_w) cap / ε²: cap counts every use, batch × seq too. -/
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

/-- **The depth-uniform transpose sandwich on the executed program.** Sources w ∈ Wc: the top-left m_w × d_w block of
    the N × N Gaussian matrix w (m_w, d_w ≤ N), forward inputs supported on the first d_w coordinates, transposed inputs
    on the first m_w, every forward use of w before every transposed use (`Ordered`), at most `cap` uses of w in each
    direction. If u ≥ cap, |Wc| 4 9^cap e^{-u} ≤ δ and u/d_w ≤ ε²/(64 (1 + ρ_w)) for every w ∈ Wc, then with probability
    ≥ 1 − δ every transposed use k of every source, y = `Ops.linearT (1/√d)` T δ_k on the first m_w coordinates δ_k of
    its executed input, satisfies (1 − ε) ρQ ≤ R ≤ (1 + ρ_w + ε) ρQ, R = ‖y‖²/d, ρQ = ‖δ_k‖²/d, ρ_w = m_w/d_w. -/
theorem event_program (hX : Meas X) (Wc : Finset (Fin M)) (m d : Fin M → ℕ)
    (hd : ∀ w ∈ Wc, m w ≤ N ∧ d w ≤ N) (hO : ∀ w ∈ Wc, Ordered mat tr w K)
    (hpF : ∀ w ∈ Wc, ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = false →
      ∀ i : Fin N, d w ≤ (i : ℕ) → xin X G t i = 0)
    (hpB : ∀ w ∈ Wc, ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = true →
      ∀ i : Fin N, m w ≤ (i : ℕ) → xin X G t i = 0)
    (cap : ℕ) (hcap : ∀ w ∈ Wc, (univ.filter fun t : Fin K => mat t = w ∧ tr t = false).card ≤ cap ∧
      (univ.filter fun t : Fin K => mat t = w ∧ tr t = true).card ≤ cap)
    {u ε δ : ℝ} (hu : (cap : ℝ) ≤ u) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hδ : (Wc.card : ℝ) * (4 * 9 ^ cap) * Real.exp (-u) ≤ δ)
    (hray : ∀ w ∈ Wc, u / d w ≤ ε ^ 2 / (64 * (1 + m w / d w))) :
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
    exact hnot (band_resampled mat tr X (hO w hw) (hd w hw).2 hd0 (hpF w hw) (hpB w hw)
      ((Nat.cast_le.2 (hcap w hw).1).trans hu) hε hε1 (hray w hw) E hc.1 hc.2 hk hmk htk)
  have h9 : ∀ r ≤ cap, ENNReal.ofReal (2 * 9 ^ r * Real.exp (-u)) ≤ ENNReal.ofReal (2 * 9 ^ cap * Real.exp (-u)) :=
    fun r hr => ENNReal.ofReal_le_ofReal (by
      gcongr
      norm_num)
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

/-! ### A nontrivial instance -/

/-- column b of a stage-a array (0 if b ≥ a) -/
noncomputable def wcol {n a : ℕ} (G : Fin n → Fin a → ℝ) (b : ℕ) : Fin n → ℝ :=
  fun i => if h : b < a then G i ⟨b, h⟩ else 0

lemma meas_wcol (n a b : ℕ) : Measurable fun G : Fin n → Fin a → ℝ => wcol G b := by
  unfold wcol
  by_cases h : b < a
  · simp only [h, dite_true]
    fun_prop
  · simp only [h, dite_false]
    exact measurable_const

noncomputable def wipn {n : ℕ} (x y : Fin n → ℝ) : ℝ := (∑ i, x i * y i) / n

/-- Witness program: moment feedback in the inputs; matrix 0's forward inputs supported on d = 2^19 and its transposed
    ones on m (N = 2^20); matrix 1 uncertified, used transposed before forward. -/
noncomputable def witX (m : ℕ) : InMap := fun {_} a G i =>
  if a = 0 then (if (i : ℕ) < 2 ^ 19 then 1 else 0)
  else if a = 1 then wcol G 0 i
  else if a = 2 then wcol G 1 i * wipn (wcol G 1) (wcol G 1)
  else if a = 3 then (if (i : ℕ) < 2 ^ 19 then Real.sin (wcol G 2 i) else 0)
  else if a = 4 then (if (i : ℕ) < m then wcol G 3 i * wipn (wcol G 3) (wcol G 3) else 0)
  else if a = 5 then (if (i : ℕ) < m then wcol G 4 i else 0)
  else 0

lemma measWitX (m : ℕ) : Meas (witX m) := by
  intro n a
  have hc := meas_wcol n a
  refine Measurable.of_eval fun i => ?_
  have hci : ∀ b, Measurable fun G : Fin n → Fin a → ℝ => wcol G b i := fun b => (measurable_pi_apply i).comp (hc b)
  have hip : ∀ b, Measurable fun G : Fin n → Fin a → ℝ => wipn (wcol G b) (wcol G b) := fun b => by
    unfold wipn
    exact (Finset.measurable_sum _ fun j _ =>
      (((measurable_pi_apply j).comp (hc b)).mul ((measurable_pi_apply j).comp (hc b)))).div_const _
  simp only [witX]
  split_ifs
  all_goals first
    | exact measurable_const
    | exact hci _
    | exact (hci _).mul (hip _)
    | exact Real.measurable_sin.comp (hci _)

def witMat : ℕ → Fin 2 := fun t => if t = 1 ∨ t = 2 then 1 else 0
def witTr : ℕ → Bool := fun t => decide (t = 1 ∨ t = 4 ∨ t = 5)

/-- `event_program` instantiated (all hypotheses discharged): M = 2 matrices, matrix 1 uncertified and used transposed
    before forward, certified source 0 the top-left m × 2^19 block of a 2^20 square, any m ≤ 2^19 (ρ_w = m / 2^19 up to
    1: rectangular at m = 2^15, ρ_w = 1/16; at m = 2^19 the band reaches 2.1 ρQ), with two forward then two transposed
    uses among K = 6 instructions (inputs with moment feedback, zero beyond d resp. m), cap = 2, u = 20, ε = 1/10,
    δ = 10⁻⁶. -/
theorem event_program_witness (m : ℕ) (hm : m ≤ 2 ^ 19) :
    matsLaw 2 (2 ^ 20) {W | ∃ w ∈ ({0} : Finset (Fin 2)), ∃ k < 6, witMat k = w ∧ witTr k = true ∧
      ¬ ((1 - (1 / 10 : ℝ)) *
            ((∑ i, topV m (xin (witX m) (gvarsT witMat witTr (witX m) (2 ^ 20) 6 W) k) i ^ 2) / (2 ^ 19 : ℕ))
          ≤ (∑ j, Ops.linearT (1 / √((2 ^ 19 : ℕ) : ℝ)) (topBlk m (2 ^ 19) (blk W w))
              (topV m (xin (witX m) (gvarsT witMat witTr (witX m) (2 ^ 20) 6 W) k)) j ^ 2) / (2 ^ 19 : ℕ) ∧
        (∑ j, Ops.linearT (1 / √((2 ^ 19 : ℕ) : ℝ)) (topBlk m (2 ^ 19) (blk W w))
              (topV m (xin (witX m) (gvarsT witMat witTr (witX m) (2 ^ 20) 6 W) k)) j ^ 2) / (2 ^ 19 : ℕ)
          ≤ (1 + (m : ℝ) / (2 ^ 19 : ℕ) + 1 / 10) *
            ((∑ i, topV m (xin (witX m) (gvarsT witMat witTr (witX m) (2 ^ 20) 6 W) k) i ^ 2) / (2 ^ 19 : ℕ)))}
      ≤ ENNReal.ofReal (1 / 1000000) := by
  have h := event_program (M := 2) (N := 2 ^ 20) (K := 6) witMat witTr (witX m) (measWitX m)
    {0} (fun _ => m) (fun _ => 2 ^ 19) (fun _ _ => ⟨hm.trans (by norm_num), by norm_num⟩)
    (fun w hw s t hs ht hms hmt hts htt => by
      rw [Finset.mem_singleton.1 hw] at hms hmt
      simp only [witMat, witTr, decide_eq_true_eq, decide_eq_false_iff_not] at hms hmt hts htt
      by_cases h12 : s = 1 ∨ s = 2
      · simp [h12] at hms
      · by_cases h12' : t = 1 ∨ t = 2
        · simp [h12'] at hmt
        · omega)
    (fun w hw G t ht hmt htt i hi => by
      rw [Finset.mem_singleton.1 hw] at hmt
      simp only [witMat, witTr, decide_eq_false_iff_not] at hmt htt
      have h03 : t = 0 ∨ t = 3 := by
        by_cases h12 : t = 1 ∨ t = 2
        · simp [h12] at hmt
        · omega
      have hi' : ¬ ((i : ℕ) < 2 ^ 19) := not_lt.2 hi
      norm_num at hi'
      rcases h03 with rfl | rfl <;> simp [xin, witX, hi'])
    (fun w hw G t ht hmt htt i hi => by
      rw [Finset.mem_singleton.1 hw] at hmt
      have hle : t ≤ 6 := ht.le
      simp only [witMat, witTr, decide_eq_true_eq] at hmt htt
      have h45 : t = 4 ∨ t = 5 := by
        by_cases h12 : t = 1 ∨ t = 2
        · simp [h12] at hmt
        · omega
      have hi' : ¬ ((i : ℕ) < m) := not_lt.2 hi
      rcases h45 with rfl | rfl <;> simp [xin, witX, hi'])
    2 (fun w hw => by
      rw [Finset.mem_singleton.1 hw]
      decide) (u := 20) (ε := 1 / 10) (δ := 1 / 1000000)
    (by norm_num) (by norm_num) (by norm_num) ?_ ?_
  · exact h
  · have he : (324000000 : ℝ) ≤ Real.exp 20 := by
      have h1 := Real.exp_one_gt_d9
      have h4 : Real.exp 20 = Real.exp 1 ^ 20 := by
        rw [← Real.exp_nat_mul]
        norm_num
      have h27 : (2.7 : ℝ) ^ 20 ≤ Real.exp 1 ^ 20 := pow_le_pow_left₀ (by norm_num) (by linarith) 20
      rw [h4]
      norm_num at h27
      linarith
    rw [Real.exp_neg, card_singleton]
    rw [← div_eq_mul_inv, div_le_iff₀ (Real.exp_pos 20)]
    norm_num
    linarith
  · intro w _
    show (20 : ℝ) / ((2 ^ 19 : ℕ) : ℝ) ≤ (1 / 10) ^ 2 / (64 * (1 + (m : ℝ) / ((2 ^ 19 : ℕ) : ℝ)))
    have hm' : (m : ℝ) ≤ 524288 := by
      have h := hm
      norm_num at h
      exact_mod_cast h
    have h1 : (m : ℝ) / 524288 ≤ 1 := (div_le_one (by norm_num)).2 hm'
    rw [show ((2 ^ 19 : ℕ) : ℝ) = 524288 by norm_num, div_le_div_iff₀ (by norm_num) (by positivity)]
    linarith


end TensorEngine.TransposeBounds
