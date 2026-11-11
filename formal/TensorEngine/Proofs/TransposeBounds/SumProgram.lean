/- P51 §4.5 (the sum lemma, 1B's companion) on the executed program: at every site, the sum of the transposed vectors
   of distinct certified sources, globally ordered (every forward use of every consumer before every transposed use of
   any), does not cancel: with probability ≥ 1 − δ, simultaneously over the sites,
   (1 − ε) D ≤ ‖g‖² ≤ (1 + R + ε) D (D = Σ ‖δ_k‖², R = Σ m_k / d), and g has radial share at most
   1 − (1 − ε)/(1 + R) along any vector every consumer reads forward. Route: the executed event is an event on the
   answers (`ansR_law`), per-source and per-site Gram events (`table_tail`), `site_resampled`, a union bound. -/
import TensorEngine.Proofs.TransposeBounds.Program
import TensorEngine.Proofs.TransposeBounds.SumEvent

open Finset MeasureTheory
open TensorEngine.Programs (cls blk matsLaw Idx)
open TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.TransposeBounds

variable {M N K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : InMap)

/-- The site's cotangent g = Σ_{k∈S} y_k, y_k = `Ops.linearT (1/√d)` of the m_k × d block on δ_k. -/
def siteGrad (m : Fin M → ℕ) (d : ℕ) (S : Finset (Fin K)) (W : Idx M N → ℝ) : Fin d → ℝ :=
  ∑ k ∈ S, Ops.linearT (1 / √d) (topBlk (m (mat k)) d (blk W (mat k)))
    (topV (m (mat k)) (xin X (gvarsT mat tr X N K W) k))

/-- D = Σ_{k∈S} ‖δ_k‖². -/
def siteIn (m : Fin M → ℕ) (S : Finset (Fin K)) (W : Idx M N → ℝ) : ℝ :=
  ∑ k ∈ S, ∑ i, topV (m (mat k)) (xin X (gvarsT mat tr X N K W) k) i ^ 2

/-- R = Σ_{k∈S} m_k / d. -/
def siteRho (m : Fin M → ℕ) (d : ℕ) (S : Finset (Fin K)) : ℝ := ∑ k ∈ S, (m (mat k) : ℝ) / d


/-! ### The tie: `SiteOK` of the executed G-vars gives the executed bands -/

lemma sum_topV_mul (d : ℕ) (y v : Fin N → ℝ) :
    ∑ j : Fin d, topV d y j * topV d v j = ∑ j : Fin N, if (j : ℕ) < d then y j * v j else 0 := by
  have h := sum_fin_swap d N fun j => if h : j < N then y ⟨j, h⟩ * v ⟨j, h⟩ else 0
  convert h using 1
  · refine sum_congr rfl fun i _ => ?_
    by_cases hi : (i : ℕ) < N
    · simp [topV, hi]
    · simp [topV, hi]
  · refine sum_congr rfl fun i _ => ?_
    by_cases hi : (i : ℕ) < d
    · simp [hi]
    · simp [hi]

lemma sum_topV_sq {a : ℕ} {x : Fin N → ℝ} (hx : ∀ i : Fin N, a ≤ (i : ℕ) → x i = 0) :
    ∑ i : Fin a, topV a x i ^ 2 = ∑ i, x i ^ 2 := by
  simp_rw [sq]
  rw [sum_topV_mul]
  refine sum_congr rfl fun i _ => ?_
  by_cases h : (i : ℕ) < a
  · simp [h]
  · simp [h, hx i (not_lt.1 h)]

lemma siteOK_empty (ε R : ℝ) (d : ℕ) (G : Fin N → Fin K → ℝ) :
    SiteOK mat tr X ε R d (∅ : Finset (Fin K)) G := by
  simp [SiteOK, siteD, siteZ]

/-- The executed column of a transposed use is the padded square op. -/
lemma colOf_exec (W : Idx M N → ℝ) {k : ℕ} (hk : k < K) (htk : tr k = true) :
    colOf (gvarsT mat tr X N K W) k
      = Ops.linearT (1 / √N) (blk W (mat k)) (xin X (gvarsT mat tr X N K W) k) := by
  funext i
  simp only [colOf, dite_eq_left hk]
  show gvarsT mat tr X N K W i ⟨k, hk⟩ = _
  rw [gvarsT_col mat tr X W hk i, ite_eq_left htk, ← gvarsT_restrict mat tr X W hk.le,
    xin_restr X hk.le (gvarsT mat tr X N K W) le_rfl]

/-- The executed site from `SiteOK` of the executed G-vars, through the tie. -/
lemma site_exec (W : Idx M N → ℝ) {S : Finset (Fin K)} {d : ℕ} {m : Fin M → ℕ} {ε : ℝ}
    (hSt : ∀ k ∈ S, tr k = true)
    (hpF : ∀ k ∈ S, ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = mat k → tr t = false →
      ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0)
    (hpB : ∀ k ∈ S, ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = mat k → tr t = true →
      ∀ i : Fin N, m (mat k) ≤ (i : ℕ) → xin X G t i = 0)
    (h : SiteOK mat tr X ε (siteRho mat m d S) d S (gvarsT mat tr X N K W)) :
    (1 - ε) * siteIn mat tr X m S W ≤ ∑ j, siteGrad mat tr X m d S W j ^ 2 ∧
      ∑ j, siteGrad mat tr X m d S W j ^ 2 ≤ (1 + siteRho mat m d S + ε) * siteIn mat tr X m S W ∧
      ∀ a : ℕ, (∀ G : Fin N → Fin K → ℝ, ∀ k ∈ S, ∃ f < K, mat f = mat k ∧ tr f = false ∧
          xin X G f = xin X G a) →
        (∑ j, topV d (xin X (gvarsT mat tr X N K W) a) j * siteGrad mat tr X m d S W j) ^ 2
          ≤ (1 - (1 - ε) / (1 + siteRho mat m d S))
            * (∑ j, topV d (xin X (gvarsT mat tr X N K W) a) j ^ 2) * ∑ j, siteGrad mat tr X m d S W j ^ 2 := by
  set G := gvarsT mat tr X N K W with hGdef
  set s : Fin N → ℝ := fun i => ∑ k ∈ S, colOf G k i with hs
  have hleg : ∀ k ∈ S, Ops.linearT (1 / √d) (topBlk (m (mat k)) d (blk W (mat k))) (topV (m (mat k)) (xin X G k))
      = √(N / d) • topV d (colOf G k) := by
    intro k hk
    have hxB := hpB k hk G k k.isLt rfl (hSt k hk)
    have hpad : padV N (topV (m (mat k)) (xin X G k)) = xin X G k := funext fun i => by
      by_cases hi : (i : ℕ) < m (mat k)
      · simp [padV, topV, hi]
      · simp [padV, hi, hxB i (not_lt.1 hi)]
    rw [linearT_topBlk, hpad, ← colOf_exec mat tr X W k.isLt (hSt k hk)]
  have hgrad : ∀ j : Fin d, siteGrad mat tr X m d S W j = √(N / d) * topV d s j := by
    intro j
    unfold siteGrad
    rw [sum_congr rfl hleg, Finset.sum_apply]
    simp only [Pi.smul_apply, smul_eq_mul, ← mul_sum, topV]
    by_cases hj : (j : ℕ) < N
    · simp [hj, hs]
    · simp [hj, hs]
  have hsq : ∑ j, siteGrad mat tr X m d S W j ^ 2 = siteZ d S G / d := by
    have h1 : ∑ j, siteGrad mat tr X m d S W j ^ 2
        = (N / d) * ∑ j : Fin N, if (j : ℕ) < d then s j * s j else 0 := by
      rw [← sum_topV_mul, mul_sum]
      refine sum_congr rfl fun j _ => ?_
      rw [hgrad, mul_pow, Real.sq_sqrt (by positivity), sq]
    have h2 : ∀ j : Fin N, (if (j : ℕ) < d then (√N * s j) ^ 2 else 0)
        = N * if (j : ℕ) < d then s j * s j else 0 := fun j => by
      split_ifs
      · rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg N)]
        ring
      · ring
    show _ = (∑ j : Fin N, if (j : ℕ) < d then (√N * s j) ^ 2 else 0) / d
    rw [h1, sum_congr rfl fun j _ => h2 j, ← mul_sum]
    ring
  have hin : siteIn mat tr X m S W = siteD X S G := by
    unfold siteIn siteD
    exact sum_congr rfl fun k hk => sum_topV_sq (hpB k hk G k k.isLt rfl (hSt k hk))
  rw [hsq, hin]
  refine ⟨h.1, h.2.1, fun a hR => ?_⟩
  have hSO := h.2.2 a (fun k hk => hR G k hk)
  have hT : ∑ j, topV d (xin X G a) j * siteGrad mat tr X m d S W j
      = √(N / d) * ∑ j : Fin N, if (j : ℕ) < d then xin X G a j * s j else 0 := by
    rw [← sum_topV_mul, mul_sum]
    refine sum_congr rfl fun j _ => ?_
    rw [hgrad]
    ring
  have hI : (∑ j : Fin N, if (j : ℕ) < d then xin X G a j * (√N * ∑ k ∈ S, colOf G k j) else 0)
      = √N * ∑ j : Fin N, if (j : ℕ) < d then xin X G a j * s j else 0 := by
    rw [mul_sum]
    refine sum_congr rfl fun j _ => ?_
    split_ifs
    · show xin X G a j * (√N * s j) = √N * (xin X G a j * s j)
      ring
    · simp
  rw [hI] at hSO
  by_cases hne : S.Nonempty
  · obtain ⟨k0, hk0⟩ := hne
    obtain ⟨f, hfK, hmf, htf, hxf⟩ := hR G k0 hk0
    have hsupp : ∀ i : Fin N, d ≤ (i : ℕ) → xin X G a i = 0 := fun i hi => by
      rw [← hxf]
      exact hpF k0 hk0 G f hfK hmf htf i hi
    rw [hT, sum_topV_sq hsupp]
    have hc : (√(N / d : ℝ) * ∑ j : Fin N, if (j : ℕ) < d then xin X G a j * s j else 0) ^ 2
        = (√N * ∑ j : Fin N, if (j : ℕ) < d then xin X G a j * s j else 0) ^ 2 / d := by
      rw [mul_pow, mul_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt (Nat.cast_nonneg N)]
      ring
    rw [hc, ← mul_div_assoc]
    exact div_le_div_of_nonneg_right hSO (Nat.cast_nonneg d)
  · have he : S = ∅ := not_nonempty_iff_eq_empty.1 hne
    have h0 : ∀ j, siteGrad mat tr X m d S W j = 0 := fun j => by simp [siteGrad, he]
    have hZ0 : siteZ d S G = 0 := by simp [siteZ, he]
    simp [h0, hZ0]

/-! ### Measurability of the site event -/

lemma measurable_siteOK (hX : Meas X) (ε R : ℝ) (d : ℕ) (S : Finset (Fin K)) :
    Measurable fun A : Fin N → Fin K → ℝ => SiteOK mat tr X ε R d S (Fprog mat tr X K A) := by
  have hF := measurable_Fprog mat tr X hX (n := N) K
  have hx := fun a => measurable_xin_of hX hF a
  have hc := fun s => measurable_colOf_of hF s
  have hcS : ∀ j : Fin N, Measurable fun A : Fin N → Fin K → ℝ => ∑ k ∈ S, colOf (Fprog mat tr X K A) k j :=
    fun j => Finset.measurable_sum _ fun k _ => (measurable_pi_apply j).comp (hc k)
  have hD : Measurable fun A : Fin N → Fin K → ℝ => siteD X S (Fprog mat tr X K A) :=
    Finset.measurable_sum _ fun k _ => Finset.measurable_sum _ fun i _ =>
      ((measurable_pi_apply i).comp (hx k)).pow_const 2
  have hZ : Measurable fun A : Fin N → Fin K → ℝ => siteZ d S (Fprog mat tr X K A) := by
    unfold siteZ
    refine Finset.measurable_sum _ fun j _ => ?_
    by_cases hj : (j : ℕ) < d
    · simp only [hj, ite_true]
      exact (hcS j).const_mul (√(N : ℝ)) |>.pow_const 2
    · simp only [hj, ite_false]
      exact measurable_const
  unfold SiteOK
  refine (measurableSet_setOfPred.1 (measurableSet_le (measurable_const.mul hD) (hZ.div_const _))).and
    ((measurableSet_setOfPred.1 (measurableSet_le (hZ.div_const _) (measurable_const.mul hD))).and
      (Measurable.forall fun a => Measurable.imp (Measurable.forall fun k => measurable_const.imp
        (Measurable.exists fun f => measurable_const.and (measurable_const.and (measurable_const.and
          (Measurable.eq (hx f) (hx a)))))) ?_))
  refine measurableSet_setOfPred.1 (measurableSet_le ?_ ((measurable_const.mul
    (Finset.measurable_sum _ fun j _ => ((measurable_pi_apply j).comp (hx a)).pow_const 2)).mul hZ))
  refine (Finset.measurable_sum _ fun j _ => ?_).pow_const 2
  by_cases hj : (j : ℕ) < d
  · simp only [hj, ite_true]
    exact ((measurable_pi_apply j).comp (hx a)).mul
      ((hcS j).const_mul _)
  · simp only [hj, ite_false]
    exact measurable_const

/-! ### Tails of the Gram events -/

lemma tail_mono {r c : ℕ} (hr : r ≤ c) (u : ℝ) :
    ENNReal.ofReal (2 * 9 ^ r * Real.exp (-u)) ≤ ENNReal.ofReal (2 * 9 ^ c * Real.exp (-u)) :=
  ENNReal.ofReal_le_ofReal (by
    gcongr
    norm_num)

lemma union_two {α : Type*} [MeasurableSpace α] {μ : Measure α} {s t : Set α} {x : ℝ} (hx : 0 ≤ x)
    (hs : μ s ≤ ENNReal.ofReal x) (ht : μ t ≤ ENNReal.ofReal x) : μ (s ∪ t) ≤ ENNReal.ofReal (2 * x) :=
  (measure_union_le _ _).trans (by
    rw [two_mul, ENNReal.ofReal_add hx hx]
    exact add_le_add hs ht)

lemma sum_const_ofReal {ι : Type*} (s : Finset ι) (c : ℝ) :
    ∑ _i ∈ s, ENNReal.ofReal c = ENNReal.ofReal (s.card * c) := by
  rw [sum_const, nsmul_eq_mul, ENNReal.ofReal_mul (Nat.cast_nonneg _), ENNReal.ofReal_natCast]

section Dep

variable {C : ℕ} (c : ℕ → Fin C) {F T : Finset (Fin K)}

/-- Directions of the earlier uses F depend only on the columns before every use in T. -/
lemma qd_prefix (hFT : ∀ t ∈ F, ∀ s ∈ T, (t : ℕ) < s) {E E' : Fin N → Fin K → ℝ}
    (hEE : ∀ i, ∀ b ∈ univ.filter (fun b : Fin K => ∀ s ∈ T, b < s), E i b = E' i b) :
    ∀ t ∈ F, qd c X (Fprog mat tr X K (ansS mat tr X K E)) t = qd c X (Fprog mat tr X K (ansS mat tr X K E')) t := by
  intro t ht
  by_cases hne : T.Nonempty
  · set k0 := T.min' hne
    have htk0 : (t : ℕ) < k0 := hFT t ht k0 (T.min'_mem hne)
    have hle : (k0 : ℕ) ≤ K := k0.isLt.le
    have hpre : (fun i (b : Fin k0) => E i (Fin.castLE hle b)) = fun i b => E' i (Fin.castLE hle b) := by
      funext i b
      refine hEE i _ (mem_filter.2 ⟨mem_univ _, fun s hs => ?_⟩)
      exact lt_of_lt_of_le (Fin.lt_def.2 b.isLt) (T.min'_le s hs)
    have key : ∀ E'' : Fin N → Fin K → ℝ, qd c X (Fprog mat tr X K (ansS mat tr X K E'')) t
        = qd c X (Fprog mat tr X k0 (ansS mat tr X k0 fun i b => E'' i (Fin.castLE hle b))) t :=
      fun E'' => (qd_restr_of c X hle _ htk0.le).symm.trans (by
        rw [Fprog_restr mat tr X K hle, ansS_restr mat tr X K hle])
    rw [key E, key E', hpre]
  · have : E = E' := funext fun i => funext fun b =>
      hEE i b (mem_filter.2 ⟨mem_univ _, fun s hs => absurd ⟨s, hs⟩ hne⟩)
    rw [this]

/-- A projection of rank at most D read from the directions of F, against the table of T. -/
lemma tail_dep (hX : Meas X) (hFT : ∀ t ∈ F, ∀ s ∈ T, (t : ℕ) < s)
    (P : (Fin K → Fin N → ℝ) → Fin N → Fin N → ℝ) (hPm : Measurable P)
    (hPF : ∀ q q' : Fin K → Fin N → ℝ, (∀ t ∈ F, q t = q' t) → P q = P q') {D : ℕ}
    (hD : ∀ E, IsProjLe D (P fun t => qd c X (Fprog mat tr X K (ansS mat tr X K E)) t)) {u : ℝ} (hu : 0 ≤ u) :
    Limits.weightLaw N K {E | GramBad (4 * √(D * u) + 4 * u)
      (P fun t => qd c X (Fprog mat tr X K (ansS mat tr X K E)) t) (fun i l => E i (enum T l))}
      ≤ ENNReal.ofReal (2 * 9 ^ T.card * Real.exp (-u)) := by
  have hq : Measurable fun E : Fin N → Fin K → ℝ => fun t : Fin K => qd c X (Fprog mat tr X K (ansS mat tr X K E)) t :=
    measurable_pi_iff.2 fun t => measurable_qd_of c hX
      ((measurable_Fprog mat tr X hX K).comp (measurable_ansS mat tr X hX K)) t
  exact table_tail _ (hPm.comp hq) (univ.filter fun b : Fin K => ∀ s ∈ T, b < s)
    (fun E E' hEE => hPF _ _ fun t ht => qd_prefix mat tr X c hFT hEE t ht) (enum T) (enum_injective _)
    (fun l hl => lt_irrefl _ ((mem_filter.1 hl).2 _ (enum_mem _ l))) hD hu

lemma measurable_projC (F : Finset (Fin K)) (d : ℕ) :
    Measurable fun q : Fin K → Fin N → ℝ => projC F q d := by
  refine Measurable.of_eval fun i => Measurable.of_eval fun j => ?_
  unfold projC
  exact measurable_const.sub (Finset.measurable_sum _ fun t _ =>
    (by fun_prop : Measurable fun q : Fin K → Fin N → ℝ => q t i * q t j))

lemma measurable_projQ (F : Finset (Fin K)) : Measurable fun q : Fin K → Fin N → ℝ => projQ F q := by
  refine Measurable.of_eval fun i => Measurable.of_eval fun j => ?_
  unfold projQ
  exact Finset.measurable_sum _ fun t _ =>
    (by fun_prop : Measurable fun q : Fin K → Fin N → ℝ => q t i * q t j)

end Dep

/-- The forward table of a source against diag(1_{i<m}). -/
lemma tail_fwd (w : Fin M) (m : ℕ) {u : ℝ} (hu : 0 ≤ u) :
    Limits.weightLaw N K {E | GramBad (4 * √(m * u) + 4 * u) (projC (∅ : Finset (Fin 0)) 0 m)
      (fun i l => E i (enum (uses mat tr w false K) l))}
      ≤ ENNReal.ofReal (2 * 9 ^ (uses mat tr w false K).card * Real.exp (-u)) :=
  table_tail (fun _ => projC (∅ : Finset (Fin 0)) 0 m) measurable_const ∅ (fun _ _ _ => rfl)
    (enum (uses mat tr w false K)) (enum_injective _) (fun l => notMem_empty _)
    (fun _ => isProjLe_projC (by simp) (by simp)) hu

/-- The transposed table of an ordered source against the projection onto its forward directions. -/
lemma tail_src (hX : Meas X) {w : Fin M} (hO : Ordered mat tr w K) {u : ℝ} (hu : 0 ≤ u) :
    Limits.weightLaw N K {E | GramBad (4 * √(((uses mat tr w false K).card : ℝ) * u) + 4 * u)
      (projQ (uses mat tr w false K) fun t => qd (cls mat tr) X (Fprog mat tr X K (ansS mat tr X K E)) t)
      (fun i l => E i (enum (uses mat tr w true K) l))}
      ≤ ENNReal.ofReal (2 * 9 ^ (uses mat tr w true K).card * Real.exp (-u)) :=
  tail_dep mat tr X (cls mat tr) (F := uses mat tr w false K) (T := uses mat tr w true K) hX
    (fun t ht s hs => hO t s t.isLt s.isLt (mem_filter.1 ht).2.1 (mem_filter.1 hs).2.1 (mem_filter.1 ht).2.2
      (mem_filter.1 hs).2.2)
    (fun q => projQ (uses mat tr w false K) q) (measurable_projQ _)
    (fun q q' h => by
      funext i j
      unfold projQ
      exact sum_congr rfl fun t ht => by rw [h t ht])
    (fun E => isProjLe_projQ (qd_orthon mat tr X _)) hu

/-- The joint forward directions of a site's consumers are orthonormal or zero. -/
lemma qd_jcls_orthon (C : Finset (Fin M)) (G : Fin N → Fin K → ℝ) :
    ∀ t ∈ usesC mat tr C false K, ∀ t' ∈ usesC mat tr C false K,
      ∑ i, qd (jcls mat tr C) X G t i * qd (jcls mat tr C) X G t' i
        = if t = t' ∧ qd (jcls mat tr C) X G t ≠ 0 then 1 else 0 := by
  intro t ht t' ht'
  have hc : jcls mat tr C t = jcls mat tr C t' := by
    simp [jcls, (mem_filter.1 ht).2, (mem_filter.1 ht').2]
  rw [qd_orthon_of (jcls mat tr C) X G hc]
  simp only [Fin.val_inj]

/-- The concatenated transposed table of a site's consumers against the complement of their joint forward span. -/
lemma tail_joint (hX : Meas X) {C : Finset (Fin M)} (hG : GOrdered mat tr C K) {d : ℕ}
    (hpF : ∀ w ∈ C, ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = false →
      ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0) {u : ℝ} (hu : 0 ≤ u) :
    Limits.weightLaw N K {E | GramBad (4 * √(d * u) + 4 * u)
      (projC (usesC mat tr C false K) (fun t => qd (jcls mat tr C) X (Fprog mat tr X K (ansS mat tr X K E)) t) d)
      (fun i l => E i (enum (usesC mat tr C true K) l))}
      ≤ ENNReal.ofReal (2 * 9 ^ (usesC mat tr C true K).card * Real.exp (-u)) := by
  have hsup : ∀ G : Fin N → Fin K → ℝ, ∀ t ∈ usesC mat tr C false K, ∀ i : Fin N, d ≤ (i : ℕ) →
      qd (jcls mat tr C) X G t i = 0 := by
    intro G t ht i hi
    have hjt := (mem_filter.1 ht).2
    refine qd_support_of (jcls mat tr C) X G (fun i : Fin N => d ≤ (i : ℕ)) t (fun a ha hc i hi => ?_) i hi
    have hj : jcls mat tr C a = jcls mat tr C t := hc
    have hja : mat a ∈ C ∧ tr a = false := by
      by_contra hn
      simp [jcls, hn, hjt] at hj
    exact hpF (mat a) hja.1 G a (ha.trans_lt t.isLt) rfl hja.2 i hi
  exact tail_dep mat tr X (jcls mat tr C) (F := usesC mat tr C false K) (T := usesC mat tr C true K) hX
    (fun t ht s hs => hG t s t.isLt s.isLt (mem_filter.1 ht).2.1 (mem_filter.1 hs).2.1 (mem_filter.1 ht).2.2
      (mem_filter.1 hs).2.2)
    (fun q => projC (usesC mat tr C false K) q d) (measurable_projC _ _)
    (fun q q' h => by
      funext i j
      unfold projC
      congr 1
      exact sum_congr rfl fun t ht => by rw [h t ht])
    (fun E => isProjLe_projC (qd_jcls_orthon mat tr X C _) (hsup _)) hu

/-- The same table against the joint forward span. -/
lemma tail_jointQ (hX : Meas X) {C : Finset (Fin M)} (hG : GOrdered mat tr C K) {u : ℝ} (hu : 0 ≤ u) :
    Limits.weightLaw N K {E | GramBad (4 * √(((usesC mat tr C false K).card : ℝ) * u) + 4 * u)
      (projQ (usesC mat tr C false K) fun t => qd (jcls mat tr C) X (Fprog mat tr X K (ansS mat tr X K E)) t)
      (fun i l => E i (enum (usesC mat tr C true K) l))}
      ≤ ENNReal.ofReal (2 * 9 ^ (usesC mat tr C true K).card * Real.exp (-u)) :=
  tail_dep mat tr X (jcls mat tr C) (F := usesC mat tr C false K) (T := usesC mat tr C true K) hX
    (fun t ht s hs => hG t s t.isLt s.isLt (mem_filter.1 ht).2.1 (mem_filter.1 hs).2.1 (mem_filter.1 ht).2.2
      (mem_filter.1 hs).2.2)
    (fun q => projQ (usesC mat tr C false K) q) (measurable_projQ _)
    (fun q q' h => by
      funext i j
      unfold projQ
      exact sum_congr rfl fun t ht => by rw [h t ht])
    (fun E => isProjLe_projQ (qd_jcls_orthon mat tr X C _)) hu

/-- **P51 §4.5 on the executed program.** Certified sources w ∈ Wc as in `transpose_sandwich_program` (m_w × d_w
    blocks, inputs supported, at most `cap` uses each way). Sites v: sets of transposed uses of distinct certified
    sources with common d_v > 0, globally ordered, at most J of them, at most capS forward and capS transposed uses of
    their sources in all. If u ≥ cap, capS, (|Wc| 4 9^cap + V 4 9^capS) e^{-u} ≤ δ and
    u / d_v ≤ ε² / (1024 J (1 + R_v)) at every site, then with probability ≥ 1 − δ, at every site at once,
    (1 − ε) D ≤ ‖g‖² ≤ (1 + R + ε) D, and for every vector y that every consumer reads forward,
    ⟨y, g⟩² ≤ (1 − (1 − ε)/(1 + R)) ‖y‖² ‖g‖². -/
theorem transpose_sum_program (hX : Meas X) (Wc : Finset (Fin M)) (m d : Fin M → ℕ)
    (hd : ∀ w ∈ Wc, m w ≤ N ∧ d w ≤ N)
    (hpF : ∀ w ∈ Wc, ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = false →
      ∀ i : Fin N, d w ≤ (i : ℕ) → xin X G t i = 0)
    (hpB : ∀ w ∈ Wc, ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = true →
      ∀ i : Fin N, m w ≤ (i : ℕ) → xin X G t i = 0)
    (cap : ℕ) (hcap : ∀ w ∈ Wc, (uses mat tr w false K).card ≤ cap ∧ (uses mat tr w true K).card ≤ cap)
    {V : ℕ} (site : Fin V → Finset (Fin K)) (dv : Fin V → ℕ) (hdv : ∀ v, 0 < dv v)
    (hsW : ∀ v, ∀ k ∈ site v, mat k ∈ Wc ∧ tr k = true ∧ d (mat k) = dv v)
    (hdist : ∀ v, Set.InjOn (fun k : Fin K => mat k) (site v : Set (Fin K)))
    (hG : ∀ v, GOrdered mat tr (consumers mat (site v)) K)
    (capS J : ℕ) (hcapS : ∀ v, (usesC mat tr (consumers mat (site v)) false K).card ≤ capS ∧
      (usesC mat tr (consumers mat (site v)) true K).card ≤ capS)
    (hJ : ∀ v, (site v).card ≤ J) (hJ1 : 1 ≤ J)
    {u ε δ : ℝ} (hu : (cap : ℝ) ≤ u) (huS : (capS : ℝ) ≤ u) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hδ : ((Wc.card : ℝ) * (4 * 9 ^ cap) + V * (4 * 9 ^ capS)) * Real.exp (-u) ≤ δ)
    (hsite : ∀ v, u / dv v ≤ ε ^ 2 / (1024 * J * (1 + siteRho mat m (dv v) (site v)))) :
    matsLaw M N {W | ∃ v, ¬ (
      (1 - ε) * siteIn mat tr X m (site v) W ≤ ∑ j, siteGrad mat tr X m (dv v) (site v) W j ^ 2 ∧
      ∑ j, siteGrad mat tr X m (dv v) (site v) W j ^ 2
        ≤ (1 + siteRho mat m (dv v) (site v) + ε) * siteIn mat tr X m (site v) W ∧
      ∀ a : ℕ, (∀ G : Fin N → Fin K → ℝ, ∀ k ∈ site v, ∃ f < K, mat f = mat k ∧ tr f = false ∧
          xin X G f = xin X G a) →
        (∑ j, topV (dv v) (xin X (gvarsT mat tr X N K W) a) j * siteGrad mat tr X m (dv v) (site v) W j) ^ 2
          ≤ (1 - (1 - ε) / (1 + siteRho mat m (dv v) (site v)))
            * (∑ j, topV (dv v) (xin X (gvarsT mat tr X N K W) a) j ^ 2)
            * ∑ j, siteGrad mat tr X m (dv v) (site v) W j ^ 2)}
      ≤ ENNReal.ofReal δ := by
  classical
  have hu0 : 0 ≤ u := (Nat.cast_nonneg cap).trans hu
  set S' : Set (Fin N → Fin K → ℝ) := ⋃ v, {A | ¬ SiteOK mat tr X ε (siteRho mat m (dv v) (site v)) (dv v)
    (site v) (Fprog mat tr X K A)} with hS'
  have hS'm : MeasurableSet S' := MeasurableSet.iUnion fun v =>
    measurableSet_setOfPred.2 (measurable_siteOK mat tr X hX _ _ _ _).not
  have hpFs : ∀ v, ∀ w ∈ consumers mat (site v), ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = false →
      ∀ i : Fin N, dv v ≤ (i : ℕ) → xin X G t i = 0 := by
    intro v w hw G t ht hmt htt i hi
    obtain ⟨k, hk, rfl⟩ := mem_image.1 hw
    obtain ⟨hkW, -, hkd⟩ := hsW v k hk
    exact hpF _ hkW G t ht hmt htt i (by rw [hkd]; exact hi)
  -- the event is an event on the executed answers
  refine le_trans (measure_mono (t := ansR mat tr X K ⁻¹' S') ?_) ?_
  · rintro W ⟨v, hv⟩
    simp only [Set.mem_preimage, hS', Set.mem_iUnion, Set.mem_ofPred_eq]
    refine ⟨v, fun hOK => hv ?_⟩
    rw [← (gvarsT_eq_Fprog mat tr X W K).1] at hOK
    exact site_exec mat tr X W (fun k hk => (hsW v k hk).2.1)
      (fun k hk => hpFs v _ (mem_image_of_mem _ hk)) (fun k hk => hpB (mat k) (hsW v k hk).1) hOK
  rw [← Measure.map_apply (measurable_ansR mat tr X hX K) hS'm, ansR_law mat tr X hX K,
    Measure.map_apply (measurable_ansS mat tr X hX K) hS'm]
  -- off the Gram events of every consumer source and every site, every site is in its bands
  set Wsrc : Finset (Fin M) := Wc.filter fun w => ∃ v, w ∈ consumers mat (site v) with hWsrc
  set bad1 : Fin M → Set (Fin N → Fin K → ℝ) := fun w => {E | GramBad (4 * √(m w * u) + 4 * u)
    (projC (∅ : Finset (Fin 0)) 0 (m w)) (fun i l => E i (enum (uses mat tr w false K) l))} with hbad1
  set badQ : Fin M → Set (Fin N → Fin K → ℝ) := fun w =>
    {E | GramBad (4 * √(((uses mat tr w false K).card : ℝ) * u) + 4 * u)
      (projQ (uses mat tr w false K) fun t => qd (cls mat tr) X (Fprog mat tr X K (ansS mat tr X K E)) t)
      (fun i l => E i (enum (uses mat tr w true K) l))} with hbadQ
  set badH : Fin V → Set (Fin N → Fin K → ℝ) := fun v => {E | GramBad (4 * √(dv v * u) + 4 * u)
    (projC (usesC mat tr (consumers mat (site v)) false K)
      (fun t => qd (jcls mat tr (consumers mat (site v))) X (Fprog mat tr X K (ansS mat tr X K E)) t) (dv v))
    (fun i l => E i (enum (usesC mat tr (consumers mat (site v)) true K) l))} with hbadH
  set badQH : Fin V → Set (Fin N → Fin K → ℝ) := fun v =>
    {E | GramBad (4 * √(((usesC mat tr (consumers mat (site v)) false K).card : ℝ) * u) + 4 * u)
      (projQ (usesC mat tr (consumers mat (site v)) false K)
        fun t => qd (jcls mat tr (consumers mat (site v))) X (Fprog mat tr X K (ansS mat tr X K E)) t)
      (fun i l => E i (enum (usesC mat tr (consumers mat (site v)) true K) l))} with hbadQH
  have hsub : ansS mat tr X K ⁻¹' S' ⊆ (⋃ w ∈ Wsrc, (bad1 w ∪ badQ w)) ∪ ⋃ v, (badH v ∪ badQH v) := by
    intro E hE
    simp only [Set.mem_preimage, hS', Set.mem_iUnion, Set.mem_ofPred_eq] at hE
    obtain ⟨v, hv⟩ := hE
    by_contra hc
    have hA : ∀ w ∈ Wsrc, E ∉ bad1 w ∧ E ∉ badQ w := fun w hw =>
      ⟨fun h => hc (Set.mem_union_left _ (Set.mem_iUnion₂.2 ⟨w, hw, Or.inl h⟩)),
        fun h => hc (Set.mem_union_left _ (Set.mem_iUnion₂.2 ⟨w, hw, Or.inr h⟩))⟩
    have hB : ∀ v, E ∉ badH v ∧ E ∉ badQH v := fun v =>
      ⟨fun h => hc (Set.mem_union_right _ (Set.mem_iUnion.2 ⟨v, Or.inl h⟩)),
        fun h => hc (Set.mem_union_right _ (Set.mem_iUnion.2 ⟨v, Or.inr h⟩))⟩
    refine hv ?_
    by_cases hne : (site v).Nonempty
    · obtain ⟨k0, hk0⟩ := hne
      have hmem : ∀ k ∈ site v, mat k ∈ Wsrc := fun k hk =>
        mem_filter.2 ⟨(hsW v k hk).1, v, mem_image_of_mem _ hk⟩
      refine site_resampled mat tr X (hdv v) ?_ (fun k hk => (hsW v k hk).2.1) (hdist v) (hG v) (hpFs v)
        (fun k hk => hpB (mat k) (hsW v k hk).1) (m := m) (u := u) (ε := ε) (J := J)
        (fun k hk => (Nat.cast_le.2 (hcap (mat k) (hsW v k hk).1).1).trans hu)
        ((Nat.cast_le.2 (hcapS v).1).trans huS) hε hε1 (hJ v) hJ1 (hsite v) E
        (fun k hk => (hA _ (hmem k hk)).1) (fun k hk => (hA _ (hmem k hk)).2) (hB v).1 (hB v).2
      have h := (hd _ (hsW v k0 hk0).1).2
      rwa [(hsW v k0 hk0).2.2] at h
    · rw [not_nonempty_iff_eq_empty.1 hne]
      exact siteOK_empty mat tr X _ _ _ _
  have hb : ∀ w ∈ Wsrc, Limits.weightLaw N K (bad1 w ∪ badQ w) ≤ 
        ENNReal.ofReal (2 * (2 * 9 ^ cap * Real.exp (-u))) := by
    intro w hw
    obtain ⟨hwW, v, hv⟩ := mem_filter.1 hw
    exact union_two (by positivity) ((tail_fwd mat tr w (m w) hu0).trans (tail_mono (hcap w hwW).1 u))
      ((tail_src mat tr X hX (ordered_of_gOrdered mat tr (hG v) hv) hu0).trans (tail_mono (hcap w hwW).2 u))
  have hs : ∀ v, Limits.weightLaw N K (badH v ∪ badQH v)
      ≤ ENNReal.ofReal (2 * (2 * 9 ^ capS * Real.exp (-u))) := fun v =>
    union_two (by positivity) ((tail_joint mat tr X hX (hG v) (hpFs v) hu0).trans (tail_mono (hcapS v).2 u))
      ((tail_jointQ mat tr X hX (hG v) hu0).trans (tail_mono (hcapS v).2 u))
  calc Limits.weightLaw N K (ansS mat tr X K ⁻¹' S')
      ≤ Limits.weightLaw N K ((⋃ w ∈ Wsrc, (bad1 w ∪ badQ w)) ∪ ⋃ v, (badH v ∪ badQH v)) := measure_mono hsub
    _ ≤ Limits.weightLaw N K (⋃ w ∈ Wsrc, (bad1 w ∪ badQ w)) + Limits.weightLaw N K (⋃ v, (badH v ∪ badQH v)) :=
        measure_union_le _ _
    _ ≤ ∑ _w ∈ Wsrc, ENNReal.ofReal (2 * (2 * 9 ^ cap * Real.exp (-u)))
          + ∑ _v : Fin V, ENNReal.ofReal (2 * (2 * 9 ^ capS * Real.exp (-u))) :=
        add_le_add ((measure_biUnion_finset_le _ _).trans (sum_le_sum hb))
          ((measure_iUnion_fintype_le _ _).trans (sum_le_sum fun v _ => hs v))
    _ = ENNReal.ofReal (Wsrc.card * (2 * (2 * 9 ^ cap * Real.exp (-u))))
          + ENNReal.ofReal (V * (2 * (2 * 9 ^ capS * Real.exp (-u)))) := by
        rw [sum_const_ofReal, sum_const_ofReal]
        simp
    _ ≤ ENNReal.ofReal δ := by
        rw [← ENNReal.ofReal_add (by positivity) (by positivity)]
        refine ENNReal.ofReal_le_ofReal ?_
        have hc : (Wsrc.card : ℝ) ≤ Wc.card := Nat.cast_le.2 (card_le_card (filter_subset _ _))
        nlinarith [mul_le_mul_of_nonneg_right hc (show (0 : ℝ) ≤ 4 * 9 ^ cap * Real.exp (-u) by positivity)]

end TensorEngine.TransposeBounds
