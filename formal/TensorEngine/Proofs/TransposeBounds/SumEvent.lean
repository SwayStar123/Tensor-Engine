/- The deterministic step of P51 §4.5 on the resampled program: off the per-consumer forward and span events and the
   site's two events on the concatenated transposed table (against the complement of the consumers' joint forward
   span H, and against H), the sum z = √N Σ_{k∈S} g^k of a site's transposed uses of distinct, globally ordered
   matrices has (1 − ε) D ≤ ‖z‖² / d ≤ (1 + R + ε) D, D = Σ ‖x_k‖², and the radial bound against any vector all
   consumers read forward. -/
import TensorEngine.Proofs.TransposeBounds.SumAlg
import TensorEngine.Proofs.TransposeBounds.SumArith

open Finset
open TensorEngine.Programs (dot cls)
open TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.TransposeBounds

variable {M N K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : InMap) (G : Fin N → Fin K → ℝ)

/-! ### Per-consumer bounds -/

/-- ‖p_k‖ ≤ (√m + 2√u) ‖x_k‖. -/
lemma pPart_norm {k : Fin K} {m : ℕ} {u : ℝ} (hO : Ordered mat tr (mat k) K)
    (hcap : ((uses mat tr (mat k) false K).card : ℝ) ≤ u) (E : Fin N → Fin K → ℝ)
    (hG : G = Fprog mat tr X K (ansS mat tr X K E))
    (h1 : ¬ GramBad (4 * √(m * u) + 4 * u) (projC (∅ : Finset (Fin 0)) 0 m)
      (fun i l => E i (enum (uses mat tr (mat k) false K) l)))
    (hx : ∀ i : Fin N, m ≤ (i : ℕ) → xin X G k i = 0) :
    √(∑ j, fwdPart mat tr X (mat k) (ansS mat tr X K E) G (xin X G k) j ^ 2)
      ≤ (√m + 2 * √u) * √(∑ i, xin X G k i ^ 2) := by
  subst hG
  have hu : 0 ≤ u := (Nat.cast_nonneg _).trans hcap
  refine sqrt_le_mul_sqrt (by positivity) ?_
  rw [← band_sq (Nat.cast_nonneg m) hu]
  exact fwd_part_le mat tr X hO hcap E h1 _ hx

/-- |⟨y, p_k⟩| ≤ (√m + 2√u) ‖x_k‖ ‖y‖. -/
lemma pPart_read {k : Fin K} {m : ℕ} {u : ℝ} (hO : Ordered mat tr (mat k) K)
    (hcap : ((uses mat tr (mat k) false K).card : ℝ) ≤ u) (E : Fin N → Fin K → ℝ)
    (hG : G = Fprog mat tr X K (ansS mat tr X K E))
    (h1 : ¬ GramBad (4 * √(m * u) + 4 * u) (projC (∅ : Finset (Fin 0)) 0 m)
      (fun i l => E i (enum (uses mat tr (mat k) false K) l)))
    (hx : ∀ i : Fin N, m ≤ (i : ℕ) → xin X G k i = 0) (y : Fin N → ℝ) :
    |∑ j, y j * fwdPart mat tr X (mat k) (ansS mat tr X K E) G (xin X G k) j|
      ≤ (√m + 2 * √u) * √(∑ i, xin X G k i ^ 2) * √(∑ j, y j ^ 2) := by
  subst hG
  have hu : 0 ≤ u := (Nat.cast_nonneg _).trans hcap
  refine abs_le_of_sq_le_sq ?_ (by positivity)
  rw [mul_pow, mul_pow, Real.sq_sqrt (sum_nonneg fun i _ => sq_nonneg _),
    Real.sq_sqrt (sum_nonneg fun i _ => sq_nonneg _), ← band_sq (Nat.cast_nonneg m) hu]
  exact fwd_read_le mat tr X hO hcap E h1 _ hx y

/-- ‖Q_k y_k‖ ≤ 3√u ‖x_k‖. -/
lemma fwdProj_norm {k : Fin K} {u : ℝ} (hk : tr k = true) (hcap : ((uses mat tr (mat k) false K).card : ℝ) ≤ u)
    (E : Fin N → Fin K → ℝ)
    (hQ : ¬ GramBad (4 * √(((uses mat tr (mat k) false K).card : ℝ) * u) + 4 * u)
      (projQ (uses mat tr (mat k) false K) fun t => qd (cls mat tr) X G t)
      (fun i l => E i (enum (uses mat tr (mat k) true K) l))) :
    √(∑ i, fwdProj mat tr X G E k i ^ 2) ≤ 3 * √u * √(∑ i, xin X G k i ^ 2) := by
  have hu : 0 ≤ u := (Nat.cast_nonneg _).trans hcap
  set c' : Fin (uses mat tr (mat k) true K).card → ℝ := fun l =>
    if ((enum (uses mat tr (mat k) true K) l : Fin K) : ℕ) ≤ (k : ℕ)
      then coefK mat tr X G k (enum (uses mat tr (mat k) true K) l) else 0 with hc'
  have hy : ∀ j, yvec mat tr X G E k j = ∑ l, E j (enum (uses mat tr (mat k) true K) l) * c' l := fun j => by
    rw [sum_enum (uses mat tr (mat k) true K) fun s : Fin K =>
      E j s * if (s : ℕ) ≤ (k : ℕ) then coefK mat tr X G k s else 0, yvec, tUses, sum_filter]
    exact sum_congr rfl fun s _ => by
      split_ifs
      all_goals simp [mul_comm]
  have hc : ∑ l, c' l ^ 2 = ∑ i, xin X G k i ^ 2 := by
    rw [sum_enum (uses mat tr (mat k) true K) fun s : Fin K =>
      (if (s : ℕ) ≤ (k : ℕ) then coefK mat tr X G k s else 0) ^ 2,
      ← sum_coefK_sq mat tr X G hk, tUses, sum_filter]
    exact sum_congr rfl fun s _ => by
      split_ifs
      all_goals simp
  have hF : ∀ i, fwdProj mat tr X G E k i = ∑ j, projQ (uses mat tr (mat k) false K)
      (fun t => qd (cls mat tr) X G t) i j * ∑ l, E j (enum (uses mat tr (mat k) true K) l) * c' l := fun i =>
    (projQ_apply (uses mat tr (mat k) false K) (fun t => qd (cls mat tr) X G t) (yvec mat tr X G E k) i).symm.trans
      (sum_congr rfl fun j _ => by rw [hy j])
  have hb := projQ_gram_le (F := uses mat tr (mat k) false K) (q := fun t => qd (cls mat tr) X G t)
    (qd_orthon mat tr X G) hcap (fun i l => E i (enum (uses mat tr (mat k) true K) l)) hQ c'
  refine sqrt_le_mul_sqrt (by positivity) ?_
  calc ∑ i, fwdProj mat tr X G E k i ^ 2 = ∑ i, (∑ j, projQ (uses mat tr (mat k) false K)
        (fun t => qd (cls mat tr) X G t) i j * ∑ l, E j (enum (uses mat tr (mat k) true K) l) * c' l) ^ 2 :=
        sum_congr rfl fun i _ => by rw [hF i]
    _ ≤ 9 * u * ∑ l, c' l ^ 2 := hb
    _ = (3 * √u) ^ 2 * ∑ i, xin X G k i ^ 2 := by
        rw [hc, mul_pow, Real.sq_sqrt hu]
        ring

/-- ⟨y, z⟩ = Σ_k ⟨y, p_k⟩ for a vector y that every consumer reads forward. -/
lemma radial_sum {S : Finset (Fin K)} (hSt : ∀ k ∈ S, tr k = true) (hO : ∀ k ∈ S, Ordered mat tr (mat k) K)
    (E : Fin N → Fin K → ℝ) (hG : G = Fprog mat tr X K (ansS mat tr X K E)) (y : Fin N → ℝ)
    (hy : ∀ k ∈ S, ∃ f ∈ uses mat tr (mat k) false K, xin X G f = y) :
    ∑ j, y j * (√N * ∑ k ∈ S, colOf G k j)
      = ∑ k ∈ S, ∑ j, y j * fwdPart mat tr X (mat k) (ansS mat tr X K E) G (xin X G k) j := by
  have hk' : ∀ k ∈ S, ∑ j, y j * (∑ s ∈ tUses mat tr k,
      coefK mat tr X G k s * freshCol mat tr X (mat k) G E s j
        + fwdPart mat tr X (mat k) (ansS mat tr X K E) G (xin X G k) j)
      = ∑ j, y j * fwdPart mat tr X (mat k) (ansS mat tr X K E) G (xin X G k) j := by
    intro k hk
    obtain ⟨f, hf, hfy⟩ := hy k hk
    have h0 : ∑ j, y j * ∑ s ∈ tUses mat tr k, coefK mat tr X G k s * freshCol mat tr X (mat k) G E s j = 0 := by
      simp only [mul_sum]
      rw [sum_comm]
      refine sum_eq_zero fun s _ => ?_
      calc ∑ j, y j * (coefK mat tr X G k s * freshCol mat tr X (mat k) G E s j)
          = coefK mat tr X G k s * ∑ j, y j * freshCol mat tr X (mat k) G E s j := by
            rw [mul_sum]
            exact sum_congr rfl fun j _ => by ring
        _ = 0 := by rw [← hfy, freshCol_orth mat tr X G hf E s, mul_zero]
    simp only [mul_add, sum_add_distrib, h0, zero_add]
  calc ∑ j, y j * (√N * ∑ k ∈ S, colOf G k j)
      = ∑ j, y j * ∑ k ∈ S, (∑ s ∈ tUses mat tr k, coefK mat tr X G k s * freshCol mat tr X (mat k) G E s j
        + fwdPart mat tr X (mat k) (ansS mat tr X K E) G (xin X G k) j) :=
        sum_congr rfl fun j _ => by rw [site_dec0 mat tr X G hSt hO E hG j]
    _ = ∑ k ∈ S, ∑ j, y j * (∑ s ∈ tUses mat tr k, coefK mat tr X G k s * freshCol mat tr X (mat k) G E s j
        + fwdPart mat tr X (mat k) (ansS mat tr X K E) G (xin X G k) j) := by
        simp only [mul_sum]
        exact sum_comm
    _ = _ := sum_congr rfl hk'

/-- **The deterministic site step.** Transposed uses S of distinct matrices (the consumers), globally ordered, inputs
    supported on the first m_w (transposed) and d (forward) coordinates, at most u forward uses per consumer and in
    all; off (per consumer) the forward Gram event and the event of its transposed table against its forward span,
    and (per site) the events of the consumers' concatenated transposed table against the complement P_H of their
    joint forward span H and against H, the site is in its bands at R = Σ_{k∈S} m_k / d. -/
theorem site_resampled {S : Finset (Fin K)} {d : ℕ} {m : Fin M → ℕ} (hd : 0 < d) (hdN : d ≤ N)
    (hSt : ∀ k ∈ S, tr k = true) (hinj : Set.InjOn (fun k : Fin K => mat k) (S : Set (Fin K)))
    (hG : GOrdered mat tr (consumers mat S) K)
    (hpF : ∀ w ∈ consumers mat S, ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = false →
      ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0)
    (hpB : ∀ k ∈ S, ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = mat k → tr t = true →
      ∀ i : Fin N, m (mat k) ≤ (i : ℕ) → xin X G t i = 0)
    {u ε : ℝ} {J : ℕ} (hcap : ∀ k ∈ S, ((uses mat tr (mat k) false K).card : ℝ) ≤ u)
    (hcapS : ((usesC mat tr (consumers mat S) false K).card : ℝ) ≤ u) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hJ : S.card ≤ J) (hJ1 : 1 ≤ J)
    (hsite : u / d ≤ ε ^ 2 / (1024 * J * (1 + ∑ k ∈ S, (m (mat k) : ℝ) / d)))
    (E : Fin N → Fin K → ℝ)
    (h1 : ∀ k ∈ S, ¬ GramBad (4 * √(m (mat k) * u) + 4 * u) (projC (∅ : Finset (Fin 0)) 0 (m (mat k)))
      (fun i l => E i (enum (uses mat tr (mat k) false K) l)))
    (hQ : ∀ k ∈ S, ¬ GramBad (4 * √(((uses mat tr (mat k) false K).card : ℝ) * u) + 4 * u)
      (projQ (uses mat tr (mat k) false K) fun t => qd (cls mat tr) X (Fprog mat tr X K (ansS mat tr X K E)) t)
      (fun i l => E i (enum (uses mat tr (mat k) true K) l)))
    (hH : ¬ GramBad (4 * √(d * u) + 4 * u)
      (projC (usesC mat tr (consumers mat S) false K)
        (fun t => qd (jcls mat tr (consumers mat S)) X (Fprog mat tr X K (ansS mat tr X K E)) t) d)
      (fun i l => E i (enum (usesC mat tr (consumers mat S) true K) l)))
    (hQH : ¬ GramBad (4 * √(((usesC mat tr (consumers mat S) false K).card : ℝ) * u) + 4 * u)
      (projQ (usesC mat tr (consumers mat S) false K)
        fun t => qd (jcls mat tr (consumers mat S)) X (Fprog mat tr X K (ansS mat tr X K E)) t)
      (fun i l => E i (enum (usesC mat tr (consumers mat S) true K) l))) :
    SiteOK mat tr X ε (∑ k ∈ S, (m (mat k) : ℝ) / d) d S (Fprog mat tr X K (ansS mat tr X K E)) := by
  obtain ⟨G, hGd⟩ : ∃ G, G = Fprog mat tr X K (ansS mat tr X K E) := ⟨_, rfl⟩
  rw [← hGd] at hQ hH hQH ⊢
  generalize hRdef : ∑ k ∈ S, (m (mat k) : ℝ) / d = R at hsite ⊢
  have hO : ∀ k ∈ S, Ordered mat tr (mat k) K := fun k hk =>
    ordered_of_gOrdered mat tr hG (mat_mem_consumers mat hk)
  have hu : 0 ≤ u := (Nat.cast_nonneg _).trans hcapS
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  have hJ1' : (1 : ℝ) ≤ J := by exact_mod_cast hJ1
  have hpF' : ∀ w ∈ consumers mat S, ∀ t < K, mat t = w → tr t = false →
      ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0 := fun w hw => hpF w hw G
  have honH := joint_orthon mat tr X G (consumers mat S)
  have hsH := joint_support mat tr X G hpF'
  have hD0 : 0 ≤ siteD X S G := sum_nonneg fun k _ => sum_nonneg fun i _ => sq_nonneg _
  have hR0 : 0 ≤ R := by
    rw [← hRdef]
    exact sum_nonneg fun k _ => by positivity
  have hRd : R * d = ∑ k ∈ S, (m (mat k) : ℝ) := by
    rw [← hRdef, sum_mul]
    exact sum_congr rfl fun k _ => div_mul_cancel₀ _ hd'.ne'
  have hDsum : siteD X S G = ∑ k ∈ S, √(∑ i, xin X G k i ^ 2) ^ 2 :=
    sum_congr rfl fun k _ => (Real.sq_sqrt (sum_nonneg fun i _ => sq_nonneg _)).symm
  have hcc : ∑ l, siteCoef mat tr X G S (enum (usesC mat tr (consumers mat S) true K) l) ^ 2 = siteD X S G :=
    (sum_enum (usesC mat tr (consumers mat S) true K) fun s => siteCoef mat tr X G S s ^ 2).trans
      (sum_siteCoef_sq mat tr X G hSt hinj)
  -- the two parts of the crop
  obtain ⟨Pn, hPn⟩ : ∃ Pn, Pn = ∑ i, (∑ j, projH mat tr X G S d i j * (√N * ∑ k ∈ S, colOf G k j)) ^ 2 :=
    ⟨_, rfl⟩
  obtain ⟨Qn, hQn⟩ : ∃ Qn, Qn = ∑ i, (∑ j, projHQ mat tr X G S i j * (√N * ∑ k ∈ S, colOf G k j)) ^ 2 :=
    ⟨_, rfl⟩
  have hQn0 : 0 ≤ Qn := hQn ▸ sum_nonneg fun i _ => sq_nonneg _
  have hcrop : siteZ d S G = Pn + Qn := by
    rw [hPn, hQn, siteZ]
    refine (sum_congr rfl fun j _ => ?_).trans (crop_sq_eq (F := usesC mat tr (consumers mat S) false K)
      (q := fun t => qd (jcls mat tr (consumers mat S)) X G t) (d := d) honH hsH
      (fun j => √N * ∑ k ∈ S, colOf G k j))
    split_ifs
    all_goals simp
  -- the complement part
  obtain ⟨r, hr⟩ : ∃ r : ℝ, r = (((usesC mat tr (consumers mat S) false K).filter
      fun t : Fin K => qd (jcls mat tr (consumers mat S)) X G t ≠ 0).card : ℝ) := ⟨_, rfl⟩
  have hr0 : 0 ≤ r := by
    rw [hr]
    exact Nat.cast_nonneg _
  have hru : r ≤ u := by
    rw [hr]
    exact (Nat.cast_le.2 (card_filter_le _ _)).trans hcapS
  have hPb : |Pn - ((d : ℝ) - r) * siteD X S G| ≤ (4 * √(d * u) + 4 * u) * siteD X S G := by
    have hPg := projC_gram (F := usesC mat tr (consumers mat S) false K)
      (q := fun t => qd (jcls mat tr (consumers mat S)) X G t) (d := d) honH hdN
      (fun i l => E i (enum (usesC mat tr (consumers mat S) true K) l)) hH
      fun l => siteCoef mat tr X G S (enum (usesC mat tr (consumers mat S) true K) l)
    beta_reduce at hPg
    rw [hcc, ← hr] at hPg
    rw [hPn]
    simp only [site_P mat tr X G hSt hO E hGd hpF']
    exact hPg
  have hPlow : ((d : ℝ) - r - (4 * √(d * u) + 4 * u)) * siteD X S G ≤ Pn := by
    nlinarith [(abs_le.1 hPb).1]
  have hPup : Pn ≤ (d + 4 * √(d * u) + 4 * u) * siteD X S G := by
    nlinarith [(abs_le.1 hPb).2, mul_nonneg hr0 hD0]
  -- the span part
  have hQg := projQ_gram_le (F := usesC mat tr (consumers mat S) false K)
    (q := fun t => qd (jcls mat tr (consumers mat S)) X G t) honH hcapS
    (fun i l => E i (enum (usesC mat tr (consumers mat S) true K) l)) hQH
    fun l => siteCoef mat tr X G S (enum (usesC mat tr (consumers mat S) true K) l)
  beta_reduce at hQg
  rw [hcc] at hQg
  obtain ⟨a, ha⟩ : ∃ a : Fin N → ℝ, a = fun i => ∑ j, projHQ mat tr X G S i j * ∑ l,
      E j (enum (usesC mat tr (consumers mat S) true K) l)
        * siteCoef mat tr X G S (enum (usesC mat tr (consumers mat S) true K) l) := ⟨_, rfl⟩
  obtain ⟨b, hb⟩ : ∃ b : Fin K → Fin N → ℝ, b = fun (k : Fin K) i =>
      fwdPart mat tr X (mat k) (ansS mat tr X K E) G (xin X G k) i + - fwdProj mat tr X G E k i := ⟨_, rfl⟩
  have hQn' : Qn = ∑ i, (a i + ∑ k ∈ S, b k i) ^ 2 := by
    rw [hQn]
    refine sum_congr rfl fun i _ => ?_
    rw [site_Q mat tr X G hSt hO E hGd hpF' i, ha, hb]
    simp only [sub_eq_add_neg]
  have hA : √(∑ i, a i ^ 2) ≤ 3 * √u * √(siteD X S G) := by
    refine sqrt_le_mul_sqrt (by positivity) ?_
    rw [mul_pow, Real.sq_sqrt hu, ha]
    nlinarith [hQg]
  have hbk : ∀ k ∈ S, √(∑ i, b k i ^ 2) ≤ (√(m (mat k)) + 5 * √u) * √(∑ i, xin X G k i ^ 2) := by
    intro k hk
    have hp := pPart_norm mat tr X G (hO k hk) (hcap k hk) E hGd (h1 k hk)
      (hpB k hk G k k.isLt rfl (hSt k hk))
    have hf := fwdProj_norm mat tr X G (hSt k hk) (hcap k hk) E (hQ k hk)
    have hs := sqrt_sum_sq_add_le univ (fun i => fwdPart mat tr X (mat k) (ansS mat tr X K E) G (xin X G k) i)
      fun i => - fwdProj mat tr X G E k i
    simp only [neg_sq] at hs
    rw [hb]
    nlinarith [hs, hp, hf]
  have hagg := agg_le S (fun k => (m (mat k) : ℝ)) (fun k => √(∑ i, xin X G k i ^ 2)) (u := u) (c := 5) (J := J)
    (fun k => Nat.cast_nonneg _) hu (by norm_num) hJ
  beta_reduce at hagg
  rw [← hDsum, ← hRd] at hagg
  have hsu : √u ≤ √(J * u) := Real.sqrt_le_sqrt (by nlinarith)
  have hQs : √Qn ≤ (√(R * d) + 8 * √(J * u)) * √(siteD X S G) := by
    calc √Qn ≤ √(∑ i, a i ^ 2) + ∑ k ∈ S, √(∑ i, b k i ^ 2) := by
          rw [hQn']
          exact (sqrt_sum_sq_add_le univ a fun i => ∑ k ∈ S, b k i).trans
            (add_le_add le_rfl (sqrt_sum_sq_sum_le S fun k i => b k i))
      _ ≤ 3 * √u * √(siteD X S G) + (√(R * d) + 5 * √(J * u)) * √(siteD X S G) :=
          add_le_add hA ((sum_le_sum hbk).trans hagg)
      _ ≤ _ := by linarith [mul_le_mul_of_nonneg_right hsu (Real.sqrt_nonneg (siteD X S G))]
  have hQup : Qn ≤ (√(R * d) + 8 * √(J * u)) ^ 2 * siteD X S G := by
    have h := (Real.sqrt_le_iff.1 hQs).2
    rwa [mul_pow, Real.sq_sqrt hD0] at h
  refine ⟨?_, ?_, ?_⟩
  · rw [hcrop]
    exact sum_lower_arith hd' hr0 hru hε hε1 hJ1' hR0 hsite hD0 (by linarith)
  · rw [hcrop]
    exact sum_upper_arith hd' hu hε hε1 hJ1' hR0 hsite hD0 hPup hQup
  · intro a' ha'
    obtain ⟨I, hI⟩ : ∃ I, I = ∑ j : Fin N, if (j : ℕ) < d then xin X G a' j * (√N * ∑ k ∈ S, colOf G k j) else 0 :=
      ⟨_, rfl⟩
    rw [← hI, hcrop]
    have hY : 0 ≤ ∑ j, xin X G a' j ^ 2 := sum_nonneg fun j _ => sq_nonneg _
    obtain ⟨hIQ, hIC⟩ : I ^ 2 ≤ (∑ j, xin X G a' j ^ 2) * Qn
        ∧ I ^ 2 ≤ (√(R * d) + 2 * √(J * u)) ^ 2 * siteD X S G * ∑ j, xin X G a' j ^ 2 := by
      by_cases hS : S.Nonempty
      · obtain ⟨k0, hk0⟩ := hS
        obtain ⟨f0, hf0K, hf0m, hf0t, hf0x⟩ := ha' k0 hk0
        have hf0 : (⟨f0, hf0K⟩ : Fin K) ∈ usesC mat tr (consumers mat S) false K :=
          (mem_usesC mat tr).2 ⟨by
            show mat f0 ∈ _
            rw [hf0m]
            exact mat_mem_consumers mat hk0, hf0t⟩
        have hyd : ∀ j : Fin N, d ≤ (j : ℕ) → xin X G a' j = 0 := fun j hj => by
          rw [← hf0x]
          exact hpF' (mat k0) (mat_mem_consumers mat hk0) f0 hf0K hf0m hf0t j hj
        have hPy : ∀ i, ∑ j, projH mat tr X G S d i j * xin X G a' j = 0 := fun i => by
          rw [← hf0x]
          exact joint_kill_xin mat tr X G hpF' hf0 i
        have hI1 : I = ∑ j, xin X G a' j * (√N * ∑ k ∈ S, colOf G k j) := by
          rw [hI]
          refine sum_congr rfl fun j _ => ?_
          split_ifs with hj
          · rfl
          · rw [hyd j (not_lt.1 hj), zero_mul]
        have hcs : ∀ i, ∑ j, projHQ mat tr X G S i j * (√N * ∑ k ∈ S, colOf G k j)
            = (if (i : ℕ) < d then √N * ∑ k ∈ S, colOf G k i else 0)
              - ∑ j, projH mat tr X G S d i j * (√N * ∑ k ∈ S, colOf G k j) := fun i =>
          eq_sub_of_add_eq' (crop_split (usesC mat tr (consumers mat S) false K)
            (fun t => qd (jcls mat tr (consumers mat S)) X G t) d (fun j => √N * ∑ k ∈ S, colOf G k j) i)
        have hP0 : ∑ i, xin X G a' i * ∑ j, projH mat tr X G S d i j * (√N * ∑ k ∈ S, colOf G k j) = 0 := by
          rw [show ∑ i, xin X G a' i * ∑ j, projH mat tr X G S d i j * (√N * ∑ k ∈ S, colOf G k j)
              = ∑ j, (√N * ∑ k ∈ S, colOf G k j) * ∑ i, projH mat tr X G S d j i * xin X G a' i from
            sum_mul_symm _ (fun i j => projC_symm i j) _ fun j => √N * ∑ k ∈ S, colOf G k j]
          exact sum_eq_zero fun j _ => by rw [hPy j, mul_zero]
        have hI2 : I = ∑ i, xin X G a' i * ∑ j, projHQ mat tr X G S i j * (√N * ∑ k ∈ S, colOf G k j) := by
          calc I = ∑ i, xin X G a' i * (if (i : ℕ) < d then √N * ∑ k ∈ S, colOf G k i else 0) := by
                rw [hI]
                refine sum_congr rfl fun i _ => ?_
                split_ifs
                all_goals simp
            _ = ∑ i, xin X G a' i * ∑ j, projHQ mat tr X G S i j * (√N * ∑ k ∈ S, colOf G k j)
                + ∑ i, xin X G a' i * ∑ j, projH mat tr X G S d i j * (√N * ∑ k ∈ S, colOf G k j) := by
                rw [← sum_add_distrib]
                refine sum_congr rfl fun i _ => ?_
                rw [hcs i]
                ring
            _ = _ := by rw [hP0, add_zero]
        have hsum : I = ∑ k ∈ S, ∑ j, xin X G a' j
            * fwdPart mat tr X (mat k) (ansS mat tr X K E) G (xin X G k) j := by
          rw [hI1]
          refine radial_sum mat tr X G hSt hO E hGd (xin X G a') fun k hk => ?_
          obtain ⟨f, hfK, hfm, hft, hfx⟩ := ha' k hk
          exact ⟨⟨f, hfK⟩, mem_filter.2 ⟨mem_univ _, hfm, hft⟩, hfx⟩
        have hIabs : |I| ≤ ∑ k ∈ S, (√(m (mat k)) + 2 * √u) * √(∑ i, xin X G k i ^ 2)
            * √(∑ j, xin X G a' j ^ 2) := by
          rw [hsum]
          exact (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun k hk =>
            pPart_read mat tr X G (hO k hk) (hcap k hk) E hGd (h1 k hk) (hpB k hk G k k.isLt rfl (hSt k hk))
              (xin X G a'))
        have hagg2 := agg_le S (fun k => (m (mat k) : ℝ)) (fun k => √(∑ i, xin X G k i ^ 2)) (u := u) (c := 2)
          (J := J) (fun k => Nat.cast_nonneg _) hu (by norm_num) hJ
        beta_reduce at hagg2
        rw [← hDsum, ← hRd] at hagg2
        have habs : |I| ≤ (√(R * d) + 2 * √(J * u)) * √(siteD X S G) * √(∑ j, xin X G a' j ^ 2) :=
          calc |I| ≤ _ := hIabs
            _ = (∑ k ∈ S, (√(m (mat k)) + 2 * √u) * √(∑ i, xin X G k i ^ 2)) * √(∑ j, xin X G a' j ^ 2) := by
                rw [sum_mul]
            _ ≤ _ := mul_le_mul_of_nonneg_right hagg2 (Real.sqrt_nonneg _)
        refine ⟨?_, ?_⟩
        · calc I ^ 2 = (∑ i, xin X G a' i * ∑ j, projHQ mat tr X G S i j * (√N * ∑ k ∈ S, colOf G k j)) ^ 2 := by
                rw [← hI2]
            _ ≤ _ := sum_mul_sq_le_sq_mul_sq univ _ _
            _ = _ := by rw [hQn]
        · have h := pow_le_pow_left₀ (abs_nonneg I) habs 2
          rwa [sq_abs, mul_pow, mul_pow, Real.sq_sqrt hD0, Real.sq_sqrt hY] at h
      · have hS0 := Finset.not_nonempty_iff_eq_empty.1 hS
        have hI0 : I = 0 := by simp [hI, hS0]
        rw [hI0, zero_pow two_ne_zero]
        exact ⟨mul_nonneg hY hQn0, mul_nonneg (mul_nonneg (sq_nonneg _) hD0) hY⟩
    exact sum_angle_arith hd' hr0 hru hε hε1 hJ1' hR0 hsite hD0 hY hPlow hIQ hIC

end TensorEngine.TransposeBounds
