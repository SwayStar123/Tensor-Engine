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
    beta_reduce at h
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

/-- **The deterministic step of P51 §4.5.** A site: transposed uses S of distinct matrices (its consumers C) with
    common input dimension d, globally ordered, the target y = x̃^a a forward input of every consumer. Off the forward
    Gram event of every consumer (`h1`) and the two Gram events of the concatenated transposed table of C, against the
    complement of the merged forward span at level 4√(du) + 4u (`h3`) and against the span itself, of rank ≤ cS ≤ u, at
    level 4√(cS u) + 4u (`h4`), the summed vector is in the site band.

    PLAN (G the resampled G-vars, C = consumers, FS / TS = `usesC C false / true`, q̃ the merged directions,
    Π = `projC FS q̃ d`, Q = `projS FS q̃`, so crop_d = Π + Q by `projC_add_projS`).
    1. For k ∈ S, `use_split` at w = mat k (`hG.ordered`, `h1`): c_k, p_k with crop_d √N g^k = P_k (E c_k) + p_k.
       Let z_k = E c_k, ζ = Σ_{k∈S} z_k = E c with c = Σ_k c_k; the supports of the c_k are disjoint (`hdist`), so
       ‖c‖² = Σ_k ‖c_k‖² = Din.
    2. A := Π ζ, B := Γ − A = Σ_k (p_k + h_k), h_k := P_k z_k − Π z_k = P_k (Q z_k) (Π q_t = 0 for the per-matrix
       directions, `projC_merged_qd`; Π z = Π crop_d z).
    3. ⟨A, B⟩ = 0: ⟨Π ζ, p_k⟩ = 0 by `use_split`'s span clause and Π q_t = 0; ⟨Π ζ, P_k Q z_k⟩ = 0 as Π Q = 0 and
       Π q_t = 0. So ‖Γ‖² = ‖A‖² + ‖B‖² (`proj_inner`).
    4. ⟨y, A⟩ = 0: y = x̃^f for a consumer forward use f (`hy`), Π y = 0 (`projC_merged_xin`), Π symmetric. So
       ⟨y, Γ⟩² = ⟨crop_d y, B⟩² ≤ ‖crop_d y‖² ‖B‖² (B is supported on the first d coordinates).
    5. `h3` at c (through `sum_enum` over TS; c vanishes off TS): |‖A‖² − tr Π · Din| ≤ (4√(du) + 4u) Din, with
       tr Π = d − r, r = #{t ∈ FS : q̃_t ≠ 0} ≤ cS ≤ u (`projC_trace`, `merged_orthon`).
    6. `h4` at c_k: ‖Q z_k‖² ≤ (cS + 4√(cS u) + 4u) ‖c_k‖² ≤ 9u ‖x_k‖² (`isProjLe_projS`); `proj_sq_le` for P_k gives
       ‖h_k‖² ≤ 9u ‖x_k‖²; with ‖p_k‖² ≤ (√m_k + 2√u)² ‖x_k‖², ‖p_k + h_k‖² ≤ (√m_k + 5√u)² ‖x_k‖²
       (`sum_family_sq_le` on the pair), then `sum_family_sq_le` over S: ‖B‖² ≤ Σ_k (√m_k + 5√u)² · Din.
    7. `site_arith` (mm k := m (mat k), a := ‖A‖², b := ‖B‖²), then the third inequality from 4 and
       (1 + R) b ≤ (R + ε)(a + b). -/
theorem site_resampled (S : Finset (Fin K)) (m : Fin M → ℕ) {d : ℕ} (hdN : d ≤ N) (hd : 0 < d)
    (hST : ∀ k ∈ S, tr k = true)
    (hdist : Set.InjOn (fun k : Fin K => mat k) (S : Set (Fin K)))
    (hG : GOrdered mat tr (consumers mat S) K)
    (hpF : ∀ w ∈ consumers mat S, ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = false →
      ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0)
    (hpB : ∀ w ∈ consumers mat S, ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = true →
      ∀ i : Fin N, m w ≤ (i : ℕ) → xin X G t i = 0)
    {a : ℕ} (hy : ∀ G : Fin N → Fin K → ℝ, ∀ k ∈ S,
      ∃ f : Fin K, mat f = mat k ∧ tr f = false ∧ xin X G f = xin X G a)
    {u ε : ℝ} {J cS : ℕ} (hJ : S.card ≤ J) (hJ1 : 1 ≤ J)
    (hcS : (usesC mat tr (consumers mat S) false K).card ≤ cS) (hcSu : (cS : ℝ) ≤ u)
    (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hsite : u / d ≤ ε ^ 2 / (1024 * J ^ 2 * (1 + siteRho mat m d S)))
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
  sorry

end TensorEngine.TransposeBounds
