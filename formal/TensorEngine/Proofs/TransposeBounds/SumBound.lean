/- The deterministic step of P51 §4.5 on the resampled program: Lemma 2 for one transposed use in table form
   (`use_split`), then, off the Gram events of a site's consumers (their forward tables, the concatenated transposed
   table against the merged forward span and against its complement), the summed transposed vector Γ = Σ_{k∈S} y_k has
   (1 − ε) D ≤ ‖Γ‖²/d ≤ (1 + R + ε) D and ⟨y, Γ⟩² ≤ (1 − (1 − ε)/(1 + R)) ‖y‖² ‖Γ‖² (`site_resampled`). -/
import TensorEngine.Proofs.TransposeBounds.SumArith
import TensorEngine.Proofs.TransposeBounds.SumProj

open Finset
open TensorEngine.Programs (dot cls)
open TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.TransposeBounds

variable {M N K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : InMap)

/-- **Lemma 2 for one transposed use, in table form.** For a transposed use k of an ordered matrix w in the resampled
    program: crop_d √N g^k = P_w (E c) + p, with c supported on w's transposed uses, ‖c‖² = ‖x‖², P_w the complement
    projection of w's forward directions, p in their span, and ‖p‖² ≤ (m + 4√(mu) + 4u) ‖x‖² off w's forward Gram
    event. (The first half of `band_resampled`.) -/
theorem use_split {w : Fin M} (hO : Ordered mat tr w K) {m d : ℕ}
    (hpF : ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = false → ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0)
    (hpB : ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = true → ∀ i : Fin N, m ≤ (i : ℕ) → xin X G t i = 0)
    {u : ℝ} (hu : 0 ≤ u) (E : Fin N → Fin K → ℝ)
    (h1 : ¬ GramBad (4 * √(m * u) + 4 * u) (projC (∅ : Finset (Fin 0)) 0 m)
      (fun i l => E i (enum (uses mat tr w false K) l)))
    {k : ℕ} (hk : k < K) (hmk : mat k = w) (htk : tr k = true) :
    ∃ (c : Fin K → ℝ) (p : Fin N → ℝ),
      (∀ s : Fin K, ¬ (mat s = w ∧ tr s = true) → c s = 0) ∧
      ∑ s, c s ^ 2 = ∑ i, xin X (Fprog mat tr X K (ansS mat tr X K E)) k i ^ 2 ∧
      (∀ j : Fin N, (if (j : ℕ) < d then √N * colOf (Fprog mat tr X K (ansS mat tr X K E)) k j else 0)
        = (∑ j', projC (uses mat tr w false K)
            (fun t => qd (cls mat tr) X (Fprog mat tr X K (ansS mat tr X K E)) t) d j j' * ∑ s, E j' s * c s) + p j) ∧
      (∀ g : Fin N → ℝ, (∀ t ∈ uses mat tr w false K,
          ∑ j, g j * qd (cls mat tr) X (Fprog mat tr X K (ansS mat tr X K E)) t j = 0) → ∑ j, g j * p j = 0) ∧
      ∑ j, p j ^ 2 ≤ (m + 4 * √(m * u) + 4 * u) * ∑ i, xin X (Fprog mat tr X K (ansS mat tr X K E)) k i ^ 2 := by
  set A := ansS mat tr X K E
  set G := Fprog mat tr X K A
  set q : ℕ → Fin N → ℝ := qd (cls mat tr) X G
  set x := xin X G k
  set Fw := uses mat tr w false K with hFw
  set Tw := uses mat tr w true K with hTw
  set Tk := Tw.filter fun s : Fin K => (s : ℕ) ≤ k with hTk
  set c : ℕ → ℝ := fun s => ∑ i, q s i * x i
  set α : ℕ → ℝ := fun t => ∑ i, colOf A t i * x i
  set p : Fin N → ℝ := fun j => ∑ t ∈ Fw, α t * q t j
  set cK : Fin K → ℝ := fun s => if mat s = w ∧ tr s = true then (if (s : ℕ) ≤ k then c s else 0) else 0
  set z : Fin N → ℝ := fun j => ∑ s, E j s * cK s
  set v : Fin N → ℝ := fun i => ∑ j, projC Fw (fun t => q t) d i j * z j
  have hon : ∀ t ∈ Fw, ∀ t' ∈ Fw, ∑ i, q t i * q t' i = if t = t' ∧ q t ≠ 0 then 1 else 0 :=
    qd_orthon mat tr X G
  have hsF : ∀ t ∈ Fw, ∀ i : Fin N, d ≤ (i : ℕ) → q t i = 0 := fun t ht i hi =>
    qd_support mat tr X G (hpF G) t t.isLt (mem_filter.1 ht).2.1 (mem_filter.1 ht).2.2 i hi
  have hxB : ∀ i : Fin N, m ≤ (i : ℕ) → x i = 0 := hpB G k hk hmk htk
  have hE : ∀ (s : Fin K) (j : Fin N), colOf E s j = E j s := fun s j => by simp [colOf]
  have hzk : ∀ j, z j = ∑ s ∈ Tk, c s * E j s := fun j => by
    show ∑ s, E j s * cK s = _
    rw [hTk, sum_filter, hTw, uses, sum_filter]
    refine sum_congr rfl fun s _ => ?_
    show E j s * (if mat s = w ∧ tr s = true then (if (s : ℕ) ≤ k then c s else 0) else 0) = _
    split_ifs <;> ring
  have hcsq : ∑ s, cK s ^ 2 = ∑ i, x i ^ 2 := by
    have h := sum_coef_sq mat tr X G hmk htk
    rw [sum_fin_succ_filter hk (fun s => mat s = w ∧ tr s = true) (fun s => dot (q s) x ^ 2), sum_filter,
      sum_filter] at h
    rw [← h]
    refine sum_congr rfl fun s _ => ?_
    show (if mat s = w ∧ tr s = true then (if (s : ℕ) ≤ k then c s else 0) else 0) ^ 2 = _
    split_ifs <;> simp [dot, c]
  have hdec := gvar_bwd_eq mat tr X hO hk hmk htk A
  rw [sum_fin_succ_filter hk (fun s => mat s = w ∧ tr s = true)
    (fun s => dot (qd (cls mat tr) X G s) x • colOf A s), ← sum_filter] at hdec
  have hg : ∀ j, √N * colOf G k j = ∑ s ∈ Tk, c s * colOf A s j + p j := fun j => by
    have h := congrFun hdec j
    simp only [Pi.smul_apply, smul_eq_mul, Pi.add_apply, Finset.sum_apply] at h
    rw [h]
    rfl
  have hcolT : ∀ s ∈ Tk, ∀ j, c s * colOf A s j = c s * (E j s - ∑ t ∈ Fw, q t j * ∑ i, q t i * E i s) := by
    intro s hs j
    obtain ⟨hms, hts⟩ := (mem_filter.1 (mem_filter.1 hs).1).2
    have hb := ansS_col_bwd mat tr X hO s.isLt hms hts E
    by_cases hq0 : q s = 0
    · have h0 : c s = 0 := by simp [c, hq0]
      rw [h0, zero_mul, zero_mul]
    · rw [show colOf A s = _ from hb, ite_eq_right hq0]
      congr 1
      simp only [Pi.sub_apply, hE, Finset.sum_apply, hFw, uses, sum_filter]
      congr 1
      refine sum_congr rfl fun t _ => ?_
      split_ifs <;> simp [dot, hE, q, G, A, mul_comm]
  -- crop_d √N g = v + p
  have hK1 : ∀ j : Fin N, (if (j : ℕ) < d then √N * colOf G k j else 0) = v j + p j := by
    intro j
    rw [show v j = _ from projC_apply z j]
    split_ifs with hj
    · rw [hg j, sum_congr rfl fun s hs => hcolT s hs j, hzk j]
      simp_rw [hzk]
      congr 1
      simp only [mul_sub, sum_sub_distrib, mul_sum]
      congr 1
      rw [sum_comm]
      refine sum_congr rfl fun t _ => ?_
      rw [sum_comm]
      exact sum_congr rfl fun i _ => sum_congr rfl fun s _ => by ring
    · have hp0 : p j = 0 := sum_eq_zero fun t ht => by rw [hsF t ht j (not_lt.1 hj), mul_zero]
      rw [hp0, sum_eq_zero fun t ht => by rw [hsF t ht j (not_lt.1 hj), zero_mul]]
      ring
  -- p lies in the span of the forward directions
  have hspan : ∀ g : Fin N → ℝ, (∀ t ∈ Fw, ∑ j, g j * q t j = 0) → ∑ j, g j * p j = 0 := by
    intro g hg0
    simp only [p, mul_sum]
    rw [sum_comm]
    refine sum_eq_zero fun t ht => ?_
    rw [← mul_zero (α t), ← hg0 t ht, mul_sum]
    exact sum_congr rfl fun j _ => by ring
  -- the forward part
  have hpq : ∀ t ∈ Fw, ∑ j, q t j * p j = if q t = 0 then 0 else α t := fun t ht => by
    simp only [p, mul_sum]
    rw [sum_comm]
    calc ∑ t' ∈ Fw, ∑ j, q t j * (α t' * q t' j) = ∑ t' ∈ Fw, α t' * (if t = t' ∧ q t ≠ 0 then 1 else 0) :=
          sum_congr rfl fun t' ht' => by
            rw [← hon t ht t' ht', mul_sum]
            exact sum_congr rfl fun j _ => by ring
      _ = _ := by by_cases h0 : q t = 0 <;> simp [h0, ht]
  have hpp : ∑ j, p j ^ 2 = ∑ t ∈ Fw, α t * (if q t = 0 then 0 else α t) := by
    simp only [sq]
    calc ∑ j, p j * p j = ∑ j, (∑ t ∈ Fw, α t * q t j) * p j := rfl
      _ = _ := by
        simp only [sum_mul]
        rw [sum_comm]
        refine sum_congr rfl fun t ht => ?_
        rw [← hpq t ht, mul_sum]
        exact sum_congr rfl fun j _ => by ring
  have hαE : ∀ t ∈ Fw, α t * (if q t = 0 then 0 else α t) ≤ (∑ i, E i t * x i) ^ 2 := fun t ht => by
    obtain ⟨hmt, htt⟩ := (mem_filter.1 ht).2
    by_cases h0 : q t = 0
    · rw [ite_eq_left h0, mul_zero]
      positivity
    · have hb := ansS_col_fwd mat tr X hO t.isLt hmt htt E
      have : α t = ∑ i, E i t * x i := by
        simp only [α]
        rw [show colOf A t = _ from hb, ite_eq_right h0]
        simp [hE]
      rw [ite_eq_right h0, this, sq]
  set B : Fin N → Fin Fw.card → ℝ := fun i l => ∑ j, projC (∅ : Finset (Fin 0)) 0 m i j * E j (enum Fw l)
  have hB : ∀ c0 : Fin Fw.card → ℝ,
      ∑ i, (∑ l, B i l * c0 l) ^ 2 ≤ (m + (4 * √(m * u) + 4 * u)) * ∑ l, c0 l ^ 2 := by
    intro c0
    obtain ⟨-, -, D', hD', htr⟩ := isProjLe_projC (F := (∅ : Finset (Fin 0))) (q := 0) (d := m) (N := N)
      (by simp) (by simp)
    have h := not_lt.1 (not_exists.1 h1 c0)
    rw [htr] at h
    have hre : ∀ i, ∑ l, B i l * c0 l
        = ∑ j, projC (∅ : Finset (Fin 0)) 0 m i j * ∑ l, E j (enum Fw l) * c0 l := fun i => by
      simp only [B, sum_mul, mul_sum]
      rw [sum_comm]
      exact sum_congr rfl fun j _ => sum_congr rfl fun l _ => by ring
    simp only [hre]
    have hD : (D' : ℝ) ≤ m := by exact_mod_cast hD'
    have := (abs_le.1 h).2
    nlinarith [sum_nonneg fun l (_ : l ∈ univ) => sq_nonneg (c0 l)]
  have hBx : ∀ l, ∑ i, B i l * x i = ∑ i, E i (enum Fw l) * x i := fun l => by
    simp only [B, sum_mul]
    rw [sum_comm]
    refine sum_congr rfl fun j _ => ?_
    calc ∑ i, projC (∅ : Finset (Fin 0)) 0 m i j * E j (enum Fw l) * x i
        = E j (enum Fw l) * ∑ i, projC (∅ : Finset (Fin 0)) 0 m j i * x i := by
          rw [mul_sum]
          exact sum_congr rfl fun i _ => by
            rw [projC_symm]
            ring
      _ = E j (enum Fw l) * x j := by
          rw [projC_apply]
          split_ifs with h
          · simp
          · simp [hxB j (not_lt.1 h)]
  have htb := transpose_bound B (by positivity) hB x
  simp only [hBx] at htb
  rw [sum_enum Fw (fun t => (∑ i, E i t * x i) ^ 2)] at htb
  have hK3 : ∑ j, p j ^ 2 ≤ (m + 4 * √(m * u) + 4 * u) * ∑ i, x i ^ 2 := by
    rw [hpp]
    refine (sum_le_sum hαE).trans (htb.trans (le_of_eq ?_))
    ring
  exact ⟨cK, p, fun s hs => if_neg hs, hcsq, hK1, hspan, hK3⟩

/-- The site inequalities for a summed transposed vector Γ (in crop_d √N g units), the site's input energy `Din` and the
    target y: (1 − ε) Din ≤ ‖Γ‖²/d ≤ (1 + R + ε) Din and ⟨y, Γ⟩² ≤ (1 − (1 − ε)/(1 + R)) ‖crop_d y‖² ‖Γ‖². -/
def SiteOK (ε R : ℝ) (d : ℕ) (Din : ℝ) (y Γ : Fin N → ℝ) : Prop :=
  (1 - ε) * Din ≤ (∑ j, Γ j ^ 2) / d ∧ (∑ j, Γ j ^ 2) / d ≤ (1 + R + ε) * Din ∧
    (∑ j, y j * Γ j) ^ 2
      ≤ (1 - (1 - ε) / (1 + R)) * (∑ j : Fin N, if (j : ℕ) < d then y j ^ 2 else 0) * ∑ j, Γ j ^ 2

/- Projection identities for the merged span and each consumer's forward span. -/

private lemma site_inner_swap (P : Fin N → Fin N → ℝ) (hs : ∀ i j, P i j = P j i)
    (x z : Fin N → ℝ) :
    ∑ i, x i * (∑ j, P i j * z j) = ∑ i, (∑ j, P i j * x j) * z i := by
  simp only [mul_sum, sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun j _ => sum_congr rfl fun i _ => by
    rw [hs i j]
    ring

private lemma site_image_orth (P : Fin N → Fin N → ℝ) (hs : ∀ i j, P i j = P j i)
    (z v : Fin N → ℝ) (hv : ∀ i, ∑ j, P i j * v j = 0) :
    ∑ i, (∑ j, P i j * z j) * v i = 0 := by
  calc
    _ = ∑ i, v i * (∑ j, P i j * z j) := sum_congr rfl fun i _ => mul_comm _ _
    _ = ∑ i, (∑ j, P i j * v j) * z i := site_inner_swap P hs v z
    _ = 0 := by simp only [hv, zero_mul, sum_const_zero]

private lemma site_projC_support {F : Finset (Fin K)} {q : Fin K → Fin N → ℝ} {d : ℕ}
    (hs : ∀ t ∈ F, ∀ i : Fin N, d ≤ (i : ℕ) → q t i = 0) (z : Fin N → ℝ)
    (i : Fin N) (hi : d ≤ (i : ℕ)) : ∑ j, projC F q d i j * z j = 0 := by
  rw [projC_apply, if_neg (not_lt.2 hi)]
  rw [sum_eq_zero fun t ht => by rw [hs t ht i hi, zero_mul]]
  exact sub_self 0

private lemma site_projC_crop {F : Finset (Fin K)} {q : Fin K → Fin N → ℝ} {d : ℕ}
    (hs : ∀ t ∈ F, ∀ i : Fin N, d ≤ (i : ℕ) → q t i = 0) (z : Fin N → ℝ) (i : Fin N) :
    ∑ j, projC F q d i j * (if (j : ℕ) < d then z j else 0) = ∑ j, projC F q d i j * z j := by
  have hq : ∀ t ∈ F, ∑ j, q t j * (if (j : ℕ) < d then z j else 0) = ∑ j, q t j * z j := by
    intro t ht
    refine sum_congr rfl fun j _ => ?_
    split_ifs with hj
    · rfl
    · rw [hs t ht j (not_lt.1 hj), zero_mul, zero_mul]
  rw [projC_apply, projC_apply]
  rw [sum_congr rfl fun t ht => by rw [hq t ht]]
  congr 1
  split_ifs
  · rfl
  · rfl

private lemma site_projC_fixed {F : Finset (Fin K)} {q : Fin K → Fin N → ℝ} {d : ℕ}
    (z : Fin N → ℝ) (hz : ∀ i : Fin N, d ≤ (i : ℕ) → z i = 0)
    (hq : ∀ t ∈ F, ∑ i, z i * q t i = 0) (i : Fin N) : ∑ j, projC F q d i j * z j = z i := by
  have hq' : ∀ t ∈ F, ∑ j, q t j * z j = 0 := fun t ht =>
    (sum_congr rfl fun j _ => mul_comm _ _).trans (hq t ht)
  rw [projC_apply, sum_eq_zero fun t ht => by rw [hq' t ht, mul_zero], sub_zero]
  split_ifs with hi
  · rfl
  · exact (hz i (not_lt.1 hi)).symm

private lemma site_projC_projS {F : Finset (Fin K)} {q : Fin K → Fin N → ℝ} {d : ℕ}
    (hon : ∀ t ∈ F, ∀ t' ∈ F, ∑ i, q t i * q t' i = if t = t' ∧ q t ≠ 0 then 1 else 0)
    (hs : ∀ t ∈ F, ∀ i : Fin N, d ≤ (i : ℕ) → q t i = 0) (z : Fin N → ℝ) (i : Fin N) :
    ∑ j, projC F q d i j * (∑ l, projS F q j l * z l) = 0 := by
  simp_rw [projS_apply]
  let a : Fin K → ℝ := fun t => ∑ l, q t l * z l
  change ∑ j, projC F q d i j * (∑ t ∈ F, q t j * a t) = 0
  rw [sum_congr rfl fun j _ =>
    (show projC F q d i j * (∑ t ∈ F, q t j * a t)
      = ∑ t ∈ F, projC F q d i j * (q t j * a t) by rw [mul_sum])]
  rw [sum_comm]
  refine sum_eq_zero fun t ht => ?_
  calc
    _ = (∑ j, projC F q d i j * q t j) * a t := by
      rw [sum_mul]
      exact sum_congr rfl fun j _ => by ring
    _ = 0 := by rw [projC_q hon hs ht i, zero_mul]

private lemma site_nested_fixed {F H : Finset (Fin K)} {q r : Fin K → Fin N → ℝ} {d : ℕ}
    (hsH : ∀ t ∈ H, ∀ i : Fin N, d ≤ (i : ℕ) → r t i = 0)
    (hkill : ∀ t ∈ F, ∀ i, ∑ j, projC H r d i j * q t j = 0) (z : Fin N → ℝ) (i : Fin N) :
    ∑ j, projC F q d i j * (∑ l, projC H r d j l * z l) = ∑ j, projC H r d i j * z j := by
  exact site_projC_fixed _ (site_projC_support hsH z)
    (fun t ht => site_image_orth _ projC_symm z (q t) (hkill t ht)) i

private lemma site_remainder_split {F H : Finset (Fin K)} {q r : Fin K → Fin N → ℝ} {d : ℕ}
    (hsF : ∀ t ∈ F, ∀ i : Fin N, d ≤ (i : ℕ) → q t i = 0)
    (hsH : ∀ t ∈ H, ∀ i : Fin N, d ≤ (i : ℕ) → r t i = 0)
    (hkill : ∀ t ∈ F, ∀ i, ∑ j, projC H r d i j * q t j = 0) (z : Fin N → ℝ) (i : Fin N) :
    ∑ j, projC F q d i j * z j = (∑ j, projC H r d i j * z j)
      + ∑ j, projC F q d i j * (∑ l, projS H r j l * z l) := by
  have hadd : ∀ j : Fin N, (if (j : ℕ) < d then z j else 0)
      = (∑ l, projC H r d j l * z l) + ∑ l, projS H r j l * z l := by
    intro j
    rw [projC_apply, projS_apply]
    ring
  calc
    _ = ∑ j, projC F q d i j * (if (j : ℕ) < d then z j else 0) :=
      (site_projC_crop hsF z i).symm
    _ = ∑ j, projC F q d i j *
        ((∑ l, projC H r d j l * z l) + ∑ l, projS H r j l * z l) := by
      exact sum_congr rfl fun j _ => by rw [hadd j]
    _ = _ := by
      rw [sum_congr rfl fun j _ => mul_add _ _ _, sum_add_distrib, site_nested_fixed hsH hkill z i]

private lemma site_remainder_orth {F H : Finset (Fin K)} {q r : Fin K → Fin N → ℝ} {d : ℕ}
    (hon : ∀ t ∈ H, ∀ t' ∈ H, ∑ i, r t i * r t' i = if t = t' ∧ r t ≠ 0 then 1 else 0)
    (hsH : ∀ t ∈ H, ∀ i : Fin N, d ≤ (i : ℕ) → r t i = 0)
    (hkill : ∀ t ∈ F, ∀ i, ∑ j, projC H r d i j * q t j = 0)
    (v z p : Fin N → ℝ)
    (hp : ∀ g : Fin N → ℝ, (∀ t ∈ F, ∑ j, g j * q t j = 0) → ∑ j, g j * p j = 0) :
    ∑ i, (∑ j, projC H r d i j * v j) *
      (p i + ∑ j, projC F q d i j * (∑ l, projS H r j l * z l)) = 0 := by
  have hAp := hp (fun i => ∑ j, projC H r d i j * v j)
    (fun t ht => site_image_orth _ projC_symm v (q t) (hkill t ht))
  rw [sum_congr rfl fun i _ => mul_add _ _ _, sum_add_distrib, hAp, zero_add]
  rw [site_inner_swap _ projC_symm]
  simp_rw [site_nested_fixed hsH hkill v]
  exact site_image_orth _ projC_symm v _ (site_projC_projS hon hsH z)

/- Concatenating the disjoint coefficient vectors and applying the table Gram bounds. -/

private lemma site_coeff_norm (S : Finset (Fin K)) (c : Fin K → Fin K → ℝ)
    (hdist : Set.InjOn (fun k : Fin K => mat k) (S : Set (Fin K)))
    (hc : ∀ k ∈ S, ∀ s : Fin K, ¬ (mat s = mat k ∧ tr s = true) → c k s = 0) :
    ∑ s, (∑ k ∈ S, c k s) ^ 2 = ∑ k ∈ S, ∑ s, c k s ^ 2 := by
  classical
  have hcross : ∀ k ∈ S, ∀ l ∈ S, l ≠ k → ∀ s, c k s * c l s = 0 := by
    intro k hk l hl hlk s
    by_cases h : mat s = mat k ∧ tr s = true
    · have hl0 : c l s = 0 := hc l hl s (by
        intro h'
        exact hlk (hdist hk hl (h.1.symm.trans h'.1)).symm)
      rw [hl0, mul_zero]
    · rw [hc k hk s h, zero_mul]
  calc
    _ = ∑ k ∈ S, ∑ l ∈ S, ∑ s, c k s * c l s := by
      simp only [sq, sum_mul_sum]
      rw [sum_comm]
      exact sum_congr rfl fun k _ => sum_comm
    _ = ∑ k ∈ S, ∑ s, c k s ^ 2 := by
      refine sum_congr rfl fun k hk => ?_
      rw [sum_eq_single k]
      · simp only [sq]
      · intro l hl hlk
        exact sum_eq_zero fun s _ => hcross k hk l hl hlk s
      · intro hk'
        exact (hk' hk).elim

private lemma site_enum_sum (T : Finset (Fin K)) (c f : Fin K → ℝ)
    (hc : ∀ s, s ∉ T → c s = 0) :
    ∑ l, f (enum T l) * c (enum T l) = ∑ s, f s * c s := by
  rw [sum_enum T (fun s => f s * c s)]
  apply sum_subset
  · intro s hs
    exact mem_univ s
  · intro s _ hs
    rw [hc s hs, mul_zero]

private lemma site_gram_coeff (T : Finset (Fin K)) (P : Fin N → Fin N → ℝ)
    (E : Fin N → Fin K → ℝ) (c : Fin K → ℝ) {β : ℝ}
    (hc : ∀ s, s ∉ T → c s = 0)
    (h : ¬ GramBad β P (fun i l => E i (enum T l))) :
    |∑ i, (∑ j, P i j * ∑ s, E j s * c s) ^ 2 - (∑ i, P i i) * ∑ s, c s ^ 2|
      ≤ β * ∑ s, c s ^ 2 := by
  have he : ∀ j, ∑ l, E j (enum T l) * c (enum T l) = ∑ s, E j s * c s :=
    fun j => site_enum_sum T c (E j) hc
  have hn : ∑ l, c (enum T l) ^ 2 = ∑ s, c s ^ 2 := by
    simpa only [sq] using site_enum_sum T c c hc
  have hb := not_lt.1 (not_exists.1 h (fun l => c (enum T l)))
  simp only [he, hn] at hb
  exact hb

private lemma site_pair_sq_le (p h : Fin N → ℝ) {a b D : ℝ}
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hD : 0 ≤ D)
    (hp : ∑ j, p j ^ 2 ≤ a ^ 2 * D) (hh : ∑ j, h j ^ 2 ≤ b ^ 2 * D) :
    ∑ j, (p j + h j) ^ 2 ≤ (a + b) ^ 2 * D := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq univ p h
  have hprod := mul_le_mul hp hh (sum_nonneg fun j _ => sq_nonneg (h j))
    (mul_nonneg (sq_nonneg a) hD)
  have hcross_sq : (∑ j, p j * h j) ^ 2 ≤ (a * b * D) ^ 2 := by
    calc
      _ ≤ (∑ j, p j ^ 2) * ∑ j, h j ^ 2 := hcs
      _ ≤ (a ^ 2 * D) * (b ^ 2 * D) := hprod
      _ = _ := by ring
  have hcross : ∑ j, p j * h j ≤ a * b * D := by
    exact (abs_le_of_sq_le_sq' hcross_sq (mul_nonneg (mul_nonneg ha hb) hD)).2
  have hexpand : ∑ j, (p j + h j) ^ 2 = (∑ j, p j ^ 2)
      + 2 * (∑ j, p j * h j) + ∑ j, h j ^ 2 := by
    simp only [add_sq, sum_add_distrib, mul_assoc, ← mul_sum]
  rw [hexpand]
  nlinarith only [hp, hh, hcross]

private lemma site_coeff_support (S : Finset (Fin K)) (c : Fin K → Fin K → ℝ)
    (hc : ∀ k ∈ S, ∀ s : Fin K, ¬ (mat s = mat k ∧ tr s = true) → c k s = 0)
    {k : Fin K} (hk : k ∈ S) :
    ∀ s, s ∉ usesC mat tr (consumers mat S) true K → c k s = 0 := by
  classical
  intro s hs
  apply hc k hk s
  intro h
  apply hs
  refine mem_filter.2 ⟨mem_univ s, ?_, h.2⟩
  rw [h.1]
  exact mem_image.2 ⟨k, hk, rfl⟩

private lemma site_sum_table (S : Finset (Fin K)) (E : Fin N → Fin K → ℝ)
    (c : Fin K → Fin K → ℝ) (j : Fin N) :
    ∑ s, E j s * (∑ k ∈ S, c k s) = ∑ k ∈ S, ∑ s, E j s * c k s := by
  simp only [mul_sum]
  exact sum_comm

/- The orthogonal decomposition of the sum and the bound on its remainder. -/

private lemma site_family_geometry (S : Finset (Fin K)) (F : Fin K → Finset (Fin K))
    (H : Finset (Fin K)) (q r : Fin K → Fin N → ℝ) (d : ℕ)
    (z p γ : Fin K → Fin N → ℝ)
    (hon : ∀ t ∈ H, ∀ t' ∈ H, ∑ i, r t i * r t' i = if t = t' ∧ r t ≠ 0 then 1 else 0)
    (hsH : ∀ t ∈ H, ∀ i : Fin N, d ≤ (i : ℕ) → r t i = 0)
    (hsF : ∀ k ∈ S, ∀ t ∈ F k, ∀ i : Fin N, d ≤ (i : ℕ) → q t i = 0)
    (hkill : ∀ k ∈ S, ∀ t ∈ F k, ∀ i, ∑ j, projC H r d i j * q t j = 0)
    (hdec : ∀ k ∈ S, ∀ i, γ k i = (∑ j, projC (F k) q d i j * z k j) + p k i)
    (hspan : ∀ k ∈ S, ∀ g : Fin N → ℝ,
      (∀ t ∈ F k, ∑ j, g j * q t j = 0) → ∑ j, g j * p k j = 0) :
    let A := fun i => ∑ j, projC H r d i j * ∑ k ∈ S, z k j
    let b := fun k i => p k i + ∑ j, projC (F k) q d i j * (∑ l, projS H r j l * z k l)
    (∀ i, ∑ k ∈ S, γ k i = A i + ∑ k ∈ S, b k i) ∧
      ∑ i, A i * (∑ k ∈ S, b k i) = 0 := by
  dsimp only
  have hA : ∀ i, (∑ j, projC H r d i j * ∑ k ∈ S, z k j)
      = ∑ k ∈ S, ∑ j, projC H r d i j * z k j := by
    intro i
    simp only [mul_sum]
    exact sum_comm
  constructor
  · intro i
    rw [hA i, ← sum_add_distrib]
    refine sum_congr rfl fun k hk => ?_
    rw [hdec k hk i, site_remainder_split (hsF k hk) hsH (hkill k hk) (z k) i]
    ring
  · let A : Fin N → ℝ := fun i => ∑ j, projC H r d i j * ∑ k ∈ S, z k j
    let b : Fin K → Fin N → ℝ := fun k i =>
      p k i + ∑ j, projC (F k) q d i j * (∑ l, projS H r j l * z k l)
    change ∑ i, A i * (∑ k ∈ S, b k i) = 0
    rw [sum_congr rfl fun i _ =>
      (show A i * (∑ k ∈ S, b k i) = ∑ k ∈ S, A i * b k i by rw [mul_sum])]
    rw [sum_comm]
    refine sum_eq_zero fun k hk => ?_
    exact site_remainder_orth hon hsH (hkill k hk) (fun j => ∑ l ∈ S, z l j)
      (z k) (p k) (hspan k hk)

private lemma site_remainder_bound {F H T : Finset (Fin K)} {q r : Fin K → Fin N → ℝ}
    {d mw cS : ℕ} {u D : ℝ} (hu : 0 ≤ u) (hcS : H.card ≤ cS) (hcSu : (cS : ℝ) ≤ u)
    (honF : ∀ t ∈ F, ∀ t' ∈ F, ∑ i, q t i * q t' i = if t = t' ∧ q t ≠ 0 then 1 else 0)
    (hsF : ∀ t ∈ F, ∀ i : Fin N, d ≤ (i : ℕ) → q t i = 0)
    (honH : ∀ t ∈ H, ∀ t' ∈ H, ∑ i, r t i * r t' i = if t = t' ∧ r t ≠ 0 then 1 else 0)
    (E : Fin N → Fin K → ℝ) (c : Fin K → ℝ) (p : Fin N → ℝ)
    (hc : ∀ s, s ∉ T → c s = 0) (hcn : ∑ s, c s ^ 2 = D)
    (hp : ∑ i, p i ^ 2 ≤ (mw + 4 * √(mw * u) + 4 * u) * D)
    (h4 : ¬ GramBad (4 * √(cS * u) + 4 * u) (projS H r) (fun i l => E i (enum T l))) :
    ∑ i, (p i + ∑ j, projC F q d i j * (∑ l, projS H r j l * ∑ s, E l s * c s)) ^ 2
      ≤ (√(mw : ℝ) + 5 * √u) ^ 2 * D := by
  have hD : 0 ≤ D := hcn ▸ sum_nonneg fun s _ => sq_nonneg (c s)
  obtain ⟨-, -, D', hD', htr⟩ := isProjLe_projS honH
  have hgram := site_gram_coeff T (projS H r) E c hc h4
  rw [hcn, htr] at hgram
  have hrank : (D' : ℝ) ≤ cS := by exact_mod_cast hD'.trans hcS
  have hroot : √((cS : ℝ) * u) ≤ u := by
    calc
      _ ≤ √(u ^ 2) := Real.sqrt_le_sqrt (by
        nlinarith [mul_le_mul_of_nonneg_right hcSu hu])
      _ = u := Real.sqrt_sq hu
  have hconst : (D' : ℝ) + (4 * √((cS : ℝ) * u) + 4 * u) ≤ 9 * u := by linarith
  have hQ : ∑ i, (∑ l, projS H r i l * ∑ s, E l s * c s) ^ 2 ≤ 9 * u * D := by
    calc
      _ ≤ ((D' : ℝ) + (4 * √((cS : ℝ) * u) + 4 * u)) * D := by
        linarith [(abs_le.1 hgram).2]
      _ ≤ _ := mul_le_mul_of_nonneg_right hconst hD
  have hcontract := proj_sq_le (projC F q d) projC_symm (projC_idem honF hsF)
    (fun j => ∑ l, projS H r j l * ∑ s, E l s * c s)
  have hcoef : (mw : ℝ) + 4 * √(mw * u) + 4 * u = (√(mw : ℝ) + 2 * √u) ^ 2 := by
    rw [Real.sqrt_mul (Nat.cast_nonneg mw), add_sq, mul_pow,
      Real.sq_sqrt (Nat.cast_nonneg mw), Real.sq_sqrt hu]
    ring
  rw [hcoef] at hp
  have hh : ∑ i, (∑ j, projC F q d i j * (∑ l, projS H r j l * ∑ s, E l s * c s)) ^ 2
      ≤ (3 * √u) ^ 2 * D := by
    have heq : (3 * √u) ^ 2 = 9 * u := by
      rw [mul_pow, Real.sq_sqrt hu]
      ring
    rw [heq]
    exact hcontract.trans hQ
  have hpair := site_pair_sq_le p _ (by positivity : 0 ≤ √(mw : ℝ) + 2 * √u)
    (by positivity : 0 ≤ 3 * √u) hD hp hh
  have heq : √(mw : ℝ) + 2 * √u + 3 * √u = √(mw : ℝ) + 5 * √u := by ring
  rw [heq] at hpair
  exact hpair

private lemma site_consumer_geometry (S : Finset (Fin K)) (G : Fin N → Fin K → ℝ) {d : ℕ}
    (hx : ∀ t < K, mat t ∈ consumers mat S → tr t = false →
      ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0) {k : Fin K} (hk : k ∈ S) :
    (∀ t ∈ uses mat tr (mat k) false K, ∀ i : Fin N, d ≤ (i : ℕ) → qd (cls mat tr) X G t i = 0) ∧
    (∀ t ∈ uses mat tr (mat k) false K, ∀ i : Fin N,
      ∑ j, projC (usesC mat tr (consumers mat S) false K)
        (fun s => qd (cls (mmat mat tr (consumers mat S)) mtr) X G s) d i j *
          qd (cls mat tr) X G t j = 0) := by
  have hC : mat k ∈ consumers mat S := mem_image.2 ⟨k, hk, rfl⟩
  have hF : ∀ s < K, mat s = mat k → tr s = false →
      ∀ i : Fin N, d ≤ (i : ℕ) → xin X G s i = 0 := by
    intro s hs hms hts
    have hm : mat s ∈ consumers mat S := by
      rw [hms]
      exact hC
    exact hx s hs hm hts
  constructor
  · intro t ht i hi
    exact qd_support mat tr X G hF t t.isLt (mem_filter.1 ht).2.1 (mem_filter.1 ht).2.2 i hi
  · intro t ht i
    have hm : mat t ∈ consumers mat S := by
      rw [(mem_filter.1 ht).2.1]
      exact hC
    exact projC_merged_qd mat tr X G (consumers mat S) hx t.isLt hm (mem_filter.1 ht).2.2 i

private lemma site_target_orth (S : Finset (Fin K)) (G : Fin N → Fin K → ℝ)
    (z : Fin K → Fin N → ℝ) {d a : ℕ}
    (hx : ∀ t < K, mat t ∈ consumers mat S → tr t = false →
      ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0)
    (hy : S.Nonempty → ∃ f : Fin K, mat f ∈ consumers mat S ∧ tr f = false ∧ xin X G f = xin X G a) :
    ∑ i, xin X G a i * (∑ j, projC (usesC mat tr (consumers mat S) false K)
      (fun t => qd (cls (mmat mat tr (consumers mat S)) mtr) X G t) d i j * ∑ k ∈ S, z k j) = 0 := by
  have hsum : ∀ i, (∑ j, projC (usesC mat tr (consumers mat S) false K)
      (fun t => qd (cls (mmat mat tr (consumers mat S)) mtr) X G t) d i j * ∑ k ∈ S, z k j)
      = ∑ k ∈ S, ∑ j, projC (usesC mat tr (consumers mat S) false K)
        (fun t => qd (cls (mmat mat tr (consumers mat S)) mtr) X G t) d i j * z k j := by
    intro i
    simp only [mul_sum]
    exact sum_comm
  have hmul : ∀ i, xin X G a i * (∑ j, projC (usesC mat tr (consumers mat S) false K)
      (fun t => qd (cls (mmat mat tr (consumers mat S)) mtr) X G t) d i j * ∑ k ∈ S, z k j)
      = ∑ k ∈ S, xin X G a i * (∑ j, projC (usesC mat tr (consumers mat S) false K)
        (fun t => qd (cls (mmat mat tr (consumers mat S)) mtr) X G t) d i j * z k j) := by
    intro i
    rw [hsum i, mul_sum]
  rw [sum_congr rfl fun i _ => hmul i, sum_comm]
  refine sum_eq_zero fun k hk => ?_
  obtain ⟨f, hm, htf, hyf⟩ := hy ⟨k, hk⟩
  have hkill : ∀ i : Fin N, ∑ j, projC (usesC mat tr (consumers mat S) false K)
      (fun t => qd (cls (mmat mat tr (consumers mat S)) mtr) X G t) d i j * xin X G a j = 0 := by
    intro i
    rw [← hyf]
    exact projC_merged_xin mat tr X G (consumers mat S) hx f.isLt hm htf i
  rw [site_inner_swap _ projC_symm]
  simp only [hkill, zero_mul, sum_const_zero]

/- Cauchy–Schwarz and the final site arithmetic. -/

private lemma site_angle (y Γ A B : Fin N → ℝ) {d : ℕ} {ε R : ℝ} (hR : 0 ≤ R)
    (hdec : ∀ i, Γ i = A i + B i) (hyA : ∑ i, y i * A i = 0)
    (hBs : ∀ i : Fin N, d ≤ (i : ℕ) → B i = 0)
    (hb : (1 + R) * (∑ i, B i ^ 2) ≤ (R + ε) * ∑ i, Γ i ^ 2) :
    (∑ i, y i * Γ i) ^ 2 ≤ (1 - (1 - ε) / (1 + R)) *
      (∑ i : Fin N, if (i : ℕ) < d then y i ^ 2 else 0) * ∑ i, Γ i ^ 2 := by
  have hpos : 0 < 1 + R := by linarith
  have hcoef : (1 + R) * (1 - (1 - ε) / (1 + R)) = R + ε := by
    rw [mul_sub, mul_one, mul_div_cancel₀ _ hpos.ne']
    ring
  have hbf : ∑ i, B i ^ 2 ≤ (1 - (1 - ε) / (1 + R)) * ∑ i, Γ i ^ 2 := by
    refine le_of_mul_le_mul_left ?_ hpos
    rw [← mul_assoc, hcoef]
    exact hb
  have hdot : ∑ i, y i * Γ i = ∑ i : Fin N, (if (i : ℕ) < d then y i else 0) * B i := by
    calc
      _ = ∑ i, y i * (A i + B i) := sum_congr rfl fun i _ => by rw [hdec i]
      _ = ∑ i, y i * B i := by
        simp only [mul_add, sum_add_distrib]
        rw [hyA, zero_add]
      _ = _ := by
        refine sum_congr rfl fun i _ => ?_
        split_ifs with hi
        · rfl
        · rw [hBs i (not_lt.1 hi), mul_zero, mul_zero]
  have hcrop : (∑ i : Fin N, (if (i : ℕ) < d then y i else 0) ^ 2)
      = ∑ i : Fin N, if (i : ℕ) < d then y i ^ 2 else 0 := by
    refine sum_congr rfl fun i _ => ?_
    split_ifs
    · rfl
    · norm_num
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq univ
    (fun i : Fin N => if (i : ℕ) < d then y i else 0) B
  rw [hcrop, ← hdot] at hcs
  refine hcs.trans ?_
  calc
    _ ≤ (∑ i : Fin N, if (i : ℕ) < d then y i ^ 2 else 0) *
        ((1 - (1 - ε) / (1 + R)) * ∑ i, Γ i ^ 2) := by
      apply mul_le_mul_of_nonneg_left hbf
      apply sum_nonneg
      intro i _
      split_ifs
      · exact sq_nonneg _
      · exact le_rfl
    _ = _ := by ring

private lemma site_assemble (S : Finset (Fin K)) (mm : Fin K → ℝ) {d J : ℕ} {u ε D r : ℝ}
    (y Γ A B : Fin N → ℝ) (hd : 0 < d) (hm : ∀ k ∈ S, 0 ≤ mm k)
    (hJ : S.card ≤ J) (hJ1 : 1 ≤ J) (hr0 : 0 ≤ r) (hru : r ≤ u) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hsite : u / d ≤ ε ^ 2 / (1024 * J * (1 + ∑ k ∈ S, mm k / d))) (hD : 0 ≤ D)
    (hdec : ∀ i, Γ i = A i + B i) (hAB : ∑ i, A i * B i = 0) (hyA : ∑ i, y i * A i = 0)
    (hΓs : ∀ i : Fin N, d ≤ (i : ℕ) → Γ i = 0) (hAs : ∀ i : Fin N, d ≤ (i : ℕ) → A i = 0)
    (ha : |∑ i, A i ^ 2 - (d - r) * D| ≤ (4 * √(d * u) + 4 * u) * D)
    (hb : ∑ i, B i ^ 2 ≤ (∑ k ∈ S, (√(mm k) + 5 * √u) ^ 2) * D) :
    SiteOK ε (∑ k ∈ S, mm k / d) d D y Γ := by
  have hcross : ∑ i, 2 * A i * B i = 0 := by
    simp_rw [mul_assoc]
    rw [← mul_sum, hAB, mul_zero]
  have hsq : ∑ i, Γ i ^ 2 = (∑ i, A i ^ 2) + ∑ i, B i ^ 2 := by
    rw [sum_congr rfl fun i _ => congrArg (fun x : ℝ => x ^ 2) (hdec i)]
    simp only [add_sq, sum_add_distrib, hcross, add_zero]
  obtain ⟨hlo, hhi, hang⟩ := site_arith S mm (by exact_mod_cast hd) hm hJ hJ1 hr0 hru hε hε1 hsite
    hD (sum_nonneg fun i _ => sq_nonneg (B i)) ha hb
  refine ⟨?_, ?_, ?_⟩
  · rw [hsq]
    exact hlo
  · rw [hsq]
    exact hhi
  · apply site_angle y Γ A B
    · exact sum_nonneg fun k hk => div_nonneg (hm k hk) (Nat.cast_nonneg d)
    · exact hdec
    · exact hyA
    · intro i hi
      have h := hdec i
      rw [hΓs i hi, hAs i hi, zero_add] at h
      exact h.symm
    · rw [hsq]
      exact hang

private lemma site_split_exists (S : Finset (Fin K)) (m : Fin M → ℕ) {d : ℕ}
    (hST : ∀ k ∈ S, tr k = true) (hG : GOrdered mat tr (consumers mat S) K)
    (hpF : ∀ w ∈ consumers mat S, ∀ G : Fin N → Fin K → ℝ, ∀ t < K,
      mat t = w → tr t = false → ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0)
    (hpB : ∀ w ∈ consumers mat S, ∀ G : Fin N → Fin K → ℝ, ∀ t < K,
      mat t = w → tr t = true → ∀ i : Fin N, m w ≤ (i : ℕ) → xin X G t i = 0)
    {u : ℝ} (hu : 0 ≤ u) (E : Fin N → Fin K → ℝ)
    (h1 : ∀ w ∈ consumers mat S, ¬ GramBad (4 * √(m w * u) + 4 * u)
      (projC (∅ : Finset (Fin 0)) 0 (m w)) (fun i l => E i (enum (uses mat tr w false K) l))) :
    ∃ (c : Fin K → Fin K → ℝ) (p : Fin K → Fin N → ℝ), ∀ k ∈ S,
      (∀ s : Fin K, ¬ (mat s = mat k ∧ tr s = true) → c k s = 0) ∧
      (∑ s, c k s ^ 2 = ∑ i, xin X (Fprog mat tr X K (ansS mat tr X K E)) k i ^ 2) ∧
      (∀ j : Fin N, (if (j : ℕ) < d then
          √N * colOf (Fprog mat tr X K (ansS mat tr X K E)) k j else 0)
        = (∑ j', projC (uses mat tr (mat k) false K)
          (fun t => qd (cls mat tr) X (Fprog mat tr X K (ansS mat tr X K E)) t) d j j' *
            ∑ s, E j' s * c k s) + p k j) ∧
      (∀ g : Fin N → ℝ, (∀ t ∈ uses mat tr (mat k) false K,
        ∑ j, g j * qd (cls mat tr) X (Fprog mat tr X K (ansS mat tr X K E)) t j = 0) →
          ∑ j, g j * p k j = 0) ∧
      ∑ j, p k j ^ 2 ≤ (m (mat k) + 4 * √(m (mat k) * u) + 4 * u) *
        ∑ i, xin X (Fprog mat tr X K (ansS mat tr X K E)) k i ^ 2 := by
  classical
  have hC (k : S) : mat (k : Fin K) ∈ consumers mat S := mem_image.2 ⟨k, k.property, rfl⟩
  have hs := fun k : S => use_split mat tr X (hG.ordered (hC k))
    (hpF _ (hC k)) (hpB _ (hC k)) hu E (h1 _ (hC k)) (k : Fin K).isLt rfl (hST k k.property)
  choose c p hc using hs
  refine ⟨fun k => if hk : k ∈ S then c ⟨k, hk⟩ else 0,
    fun k => if hk : k ∈ S then p ⟨k, hk⟩ else 0, ?_⟩
  intro k hk
  simpa only [dif_pos hk] using hc ⟨k, hk⟩

/-- **The deterministic step of P51 §4.5.** A site: transposed uses S of distinct matrices (its consumers C) with
    common input dimension d, globally ordered, the target y = x̃^a a forward input of some consumer. Off the forward
    Gram event of every consumer (`h1`) and the two Gram events of the concatenated transposed table of C, against the
    complement of the merged forward span at level 4√(du) + 4u (`h3`) and against the span itself, of rank ≤ cS ≤ u, at
    level 4√(cS u) + 4u (`h4`), the summed vector is in the site band. -/
theorem site_resampled (S : Finset (Fin K)) (m : Fin M → ℕ) {d : ℕ} (hdN : d ≤ N) (hd : 0 < d)
    (hST : ∀ k ∈ S, tr k = true)
    (hdist : Set.InjOn (fun k : Fin K => mat k) (S : Set (Fin K)))
    (hG : GOrdered mat tr (consumers mat S) K)
    (hpF : ∀ w ∈ consumers mat S, ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = false →
      ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0)
    (hpB : ∀ w ∈ consumers mat S, ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = true →
      ∀ i : Fin N, m w ≤ (i : ℕ) → xin X G t i = 0)
    {a : ℕ} (hy : ∀ G : Fin N → Fin K → ℝ, S.Nonempty →
      ∃ f : Fin K, mat f ∈ consumers mat S ∧ tr f = false ∧ xin X G f = xin X G a)
    {u ε : ℝ} {J cS : ℕ} (hJ : S.card ≤ J) (hJ1 : 1 ≤ J)
    (hcS : (usesC mat tr (consumers mat S) false K).card ≤ cS) (hcSu : (cS : ℝ) ≤ u)
    (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hsite : u / d ≤ ε ^ 2 / (1024 * J * (1 + siteRho mat m d S)))
    (E : Fin N → Fin K → ℝ)
    (h1 : ∀ w ∈ consumers mat S, ¬ GramBad (4 * √(m w * u) + 4 * u) (projC (∅ : Finset (Fin 0)) 0 (m w))
      (fun i l => E i (enum (uses mat tr w false K) l)))
    (h3 : ¬ GramBad (4 * √(d * u) + 4 * u)
      (projC (usesC mat tr (consumers mat S) false K)
        (fun t => qd (cls (mmat mat tr (consumers mat S)) mtr) X (Fprog mat tr X K (ansS mat tr X K E)) t) d)
      (fun i l => E i (enum (usesC mat tr (consumers mat S) true K) l)))
    (h4 : ¬ GramBad (4 * √(cS * u) + 4 * u)
      (projS (usesC mat tr (consumers mat S) false K)
        (fun t => qd (cls (mmat mat tr (consumers mat S)) mtr) X (Fprog mat tr X K (ansS mat tr X K E)) t))
      (fun i l => E i (enum (usesC mat tr (consumers mat S) true K) l))) :
    SiteOK ε (siteRho mat m d S) d (∑ k ∈ S, ∑ i, xin X (Fprog mat tr X K (ansS mat tr X K E)) k i ^ 2)
      (xin X (Fprog mat tr X K (ansS mat tr X K E)) a)
      (fun j => ∑ k ∈ S, if (j : ℕ) < d then √N * colOf (Fprog mat tr X K (ansS mat tr X K E)) k j else 0) := by
  classical
  have hu : 0 ≤ u := (Nat.cast_nonneg cS).trans hcSu
  obtain ⟨c, p, hsplit⟩ := site_split_exists mat tr X S m hST hG hpF hpB hu E h1
  let G := Fprog mat tr X K (ansS mat tr X K E)
  let C := consumers mat S
  let F : Fin K → Finset (Fin K) := fun k => uses mat tr (mat k) false K
  let H := usesC mat tr C false K
  let T := usesC mat tr C true K
  let q : Fin K → Fin N → ℝ := fun t => qd (cls mat tr) X G t
  let r : Fin K → Fin N → ℝ := fun t => qd (cls (mmat mat tr C) mtr) X G t
  let z : Fin K → Fin N → ℝ := fun k j => ∑ s, E j s * c k s
  let A : Fin N → ℝ := fun i => ∑ j, projC H r d i j * ∑ k ∈ S, z k j
  let b : Fin K → Fin N → ℝ := fun k i =>
    p k i + ∑ j, projC (F k) q d i j * (∑ l, projS H r j l * z k l)
  let B : Fin N → ℝ := fun i => ∑ k ∈ S, b k i
  have hx : ∀ t < K, mat t ∈ C → tr t = false →
      ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0 := by
    intro t ht hmt htt
    exact hpF (mat t) hmt G t ht rfl htt
  have hon := merged_orthon mat tr X G C
  have hsH := merged_support mat tr X G C hx
  have hsF := fun (k : Fin K) (hk : k ∈ S) => (site_consumer_geometry mat tr X S G hx hk).1
  have hkill := fun (k : Fin K) (hk : k ∈ S) => (site_consumer_geometry mat tr X S G hx hk).2
  obtain ⟨hdec, hAB⟩ := site_family_geometry S F H q r d z p
    (fun k j => if (j : ℕ) < d then √N * colOf G k j else 0) hon hsH hsF hkill
    (fun k hk => (hsplit k hk).2.2.1) (fun k hk => (hsplit k hk).2.2.2.1)
  have hc : ∀ k ∈ S, ∀ s : Fin K, ¬ (mat s = mat k ∧ tr s = true) → c k s = 0 :=
    fun k hk => (hsplit k hk).1
  have hcn : ∑ s, (∑ k ∈ S, c k s) ^ 2 = ∑ k ∈ S, ∑ i, xin X G k i ^ 2 := by
    rw [site_coeff_norm mat tr S c hdist hc]
    exact sum_congr rfl fun k hk => (hsplit k hk).2.1
  have hcs : ∀ s, s ∉ T → (∑ k ∈ S, c k s) = 0 := by
    intro s hs
    exact sum_eq_zero fun k hk => site_coeff_support mat tr S c hc hk s hs
  have ha : |∑ i, A i ^ 2 - (d - ((H.filter fun t => r t ≠ 0).card : ℝ)) *
      (∑ k ∈ S, ∑ i, xin X G k i ^ 2)|
      ≤ (4 * √(d * u) + 4 * u) * ∑ k ∈ S, ∑ i, xin X G k i ^ 2 := by
    have h := site_gram_coeff T (projC H r d) E (fun s => ∑ k ∈ S, c k s) hcs h3
    rw [projC_trace hon, Fin.card_filter_val_lt, min_eq_right hdN, hcn] at h
    simpa only [site_sum_table S E c] using h
  have hbper : ∀ k ∈ S, ∑ i, b k i ^ 2 ≤ (√(m (mat k) : ℝ) + 5 * √u) ^ 2 *
      ∑ i, xin X G k i ^ 2 := by
    intro k hk
    exact site_remainder_bound hu hcS hcSu (qd_orthon mat tr X G) (hsF k hk) hon E (c k) (p k)
      (site_coeff_support mat tr S c hc hk) (hsplit k hk).2.1 (hsplit k hk).2.2.2.2 h4
  have hb := sum_family_sq_le S b (fun k => √(m (mat k) : ℝ) + 5 * √u)
    (fun k => ∑ i, xin X G k i ^ 2) (fun k _ => by positivity)
    (fun k _ => sum_nonneg fun i _ => sq_nonneg (xin X G k i)) hbper
  have hru : ((H.filter fun t => r t ≠ 0).card : ℝ) ≤ u :=
    (Nat.cast_le.2 ((card_filter_le _ _).trans hcS)).trans hcSu
  refine site_assemble S (fun k => (m (mat k) : ℝ)) (xin X G a) _ A B hd
    (fun k _ => Nat.cast_nonneg _) hJ hJ1 (Nat.cast_nonneg _) hru hε hε1 hsite
    (sum_nonneg fun k _ => sum_nonneg fun i _ => sq_nonneg (xin X G k i)) hdec hAB ?_ ?_
    (site_projC_support hsH (fun j => ∑ k ∈ S, z k j)) ha hb
  · exact site_target_orth mat tr X S G z hx (hy G)
  · intro i hi
    exact sum_eq_zero fun k _ => if_neg (not_lt.2 hi)

end TensorEngine.TransposeBounds
