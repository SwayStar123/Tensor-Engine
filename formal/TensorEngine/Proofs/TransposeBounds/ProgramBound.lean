/- The deterministic step of P51 Theorem 1A (§2.3) on the resampled program: off the two Gram events of an ordered
   matrix (forward table, fresh transposed table against I_d − Σ q_t q_tᵀ), every transposed use has
   (1 − ε) ‖x‖² ≤ ‖crop_d √N g‖² / d ≤ (1 + m/d + ε) ‖x‖² (Lemma 2's `gvar_bwd_eq`, then `event_errors_le`). -/
import TensorEngine.Proofs.TransposeBounds.Chronology
import TensorEngine.Proofs.TransposeBounds.Event
import TensorEngine.Proofs.TransposeBounds.ProgramEvent

open Finset
open TensorEngine.Programs (dot cls)
open TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.TransposeBounds

/-- The band arithmetic: ‖p‖² ≤ (m + 4√(mu) + 4u) Δ and ‖v‖² within (4√(du) + 4u) Δ of (d − r) Δ, r ≤ u, give
    (1 − ε) Δ ≤ (‖p‖² + ‖v‖²) / d ≤ (1 + m/d + ε) Δ under condition (1.3). -/
theorem band_arith {m d u ε r Δ Pp V : ℝ} (hd : 0 < d) (hm : 0 ≤ m) (hr0 : 0 ≤ r) (hru : r ≤ u) (hε : 0 < ε)
    (hε1 : ε ≤ 1) (hray : u / d ≤ ε ^ 2 / (64 * (1 + m / d))) (hΔ : 0 ≤ Δ) (hP0 : 0 ≤ Pp)
    (hP : Pp ≤ (m + 4 * √(m * u) + 4 * u) * Δ) (hV : |V - (d - r) * Δ| ≤ (4 * √(d * u) + 4 * u) * Δ) :
    (1 - ε) * Δ ≤ (Pp + V) / d ∧ (Pp + V) / d ≤ (1 + m / d + ε) * Δ := by
  have hu : 0 ≤ u := hr0.trans hru
  set ρ := m / d with hρ
  set x := u / d with hx
  have hρ0 : 0 ≤ ρ := div_nonneg hm hd.le
  have hx0 : 0 ≤ x := div_nonneg hu hd.le
  obtain ⟨e1, e2⟩ := event_errors_le ρ x ε hρ0 hx0 hε hε1 hray
  have hsr : 0 ≤ √ρ := Real.sqrt_nonneg ρ
  have hsx : 0 ≤ √x := Real.sqrt_nonneg x
  have hm' : m = d * ρ := by
    rw [hρ]
    field_simp
  have hu' : u = d * x := by
    rw [hx]
    field_simp
  have h1 : √(m * u) = d * (√ρ * √x) := by
    rw [hm', hu', show d * ρ * (d * x) = d ^ 2 * (ρ * x) by ring, Real.sqrt_mul (by positivity),
      Real.sqrt_sq hd.le, Real.sqrt_mul hρ0]
  have h2 : √(d * u) = d * √x := by
    rw [hu', ← mul_assoc, ← sq, Real.sqrt_mul (by positivity), Real.sqrt_sq hd.le]
  set P' := Pp / d
  set V' := V / d
  have hPp : Pp = d * P' := (mul_div_cancel₀ Pp hd.ne').symm
  have hVV : V = d * V' := (mul_div_cancel₀ V hd.ne').symm
  have hsum : (Pp + V) / d = P' + V' := by rw [add_div]
  rw [hsum]
  rw [hPp, h1, hm', hu'] at hP
  rw [hVV, h2, hu'] at hV
  have hP' : P' ≤ (ρ + 4 * (√ρ * √x) + 4 * x) * Δ := by
    refine le_of_mul_le_mul_left ?_ hd
    linarith
  set q := r / d
  have hq0 : 0 ≤ q := div_nonneg hr0 hd.le
  have hqx : q ≤ x := div_le_div_of_nonneg_right hru hd.le
  have hr' : r = d * q := (mul_div_cancel₀ r hd.ne').symm
  rw [hr', show d * V' - (d - d * q) * Δ = d * (V' - (1 - q) * Δ) by ring, abs_mul, abs_of_pos hd,
    show (4 * (d * √x) + 4 * (d * x)) * Δ = d * ((4 * √x + 4 * x) * Δ) by ring] at hV
  have hV' := abs_le.1 (le_of_mul_le_mul_left hV hd)
  have hP0' : 0 ≤ P' := div_nonneg hP0 hd.le
  constructor
  · nlinarith [mul_le_mul_of_nonneg_right hqx hΔ, mul_le_mul_of_nonneg_right e1 hΔ]
  · nlinarith [mul_nonneg hq0 hΔ, mul_le_mul_of_nonneg_right e2 hΔ]

/-! ### The projection off a family of orthonormal-or-zero vectors -/

section Proj

variable {N K : ℕ} (F : Finset (Fin K)) (q : Fin K → Fin N → ℝ) (d : ℕ)

/-- P = diag(1_{i < d}) − Σ_{t∈F} q_t q_tᵀ. -/
def projC (i j : Fin N) : ℝ := (if i = j ∧ (i : ℕ) < d then 1 else 0) - ∑ t ∈ F, q t i * q t j

variable {F q d}

lemma projC_symm (i j : Fin N) : projC F q d i j = projC F q d j i := by
  unfold projC
  congr 1
  · by_cases h : i = j
    · subst h
      rfl
    · simp [h, Ne.symm h]
  · exact sum_congr rfl fun t _ => mul_comm _ _

lemma projC_apply (z : Fin N → ℝ) (i : Fin N) :
    ∑ j, projC F q d i j * z j = (if (i : ℕ) < d then z i else 0) - ∑ t ∈ F, q t i * ∑ j, q t j * z j := by
  simp only [projC, sub_mul, sum_sub_distrib, sum_mul, mul_sum]
  congr 1
  · by_cases h : (i : ℕ) < d
    · simp [h]
    · simp [h]
  · rw [sum_comm]
    exact sum_congr rfl fun t _ => sum_congr rfl fun j _ => by ring

variable (hon : ∀ t ∈ F, ∀ t' ∈ F, ∑ i, q t i * q t' i = if t = t' ∧ q t ≠ 0 then 1 else 0)
  (hs : ∀ t ∈ F, ∀ i : Fin N, d ≤ (i : ℕ) → q t i = 0)

include hon hs in
lemma projC_q {t : Fin K} (ht : t ∈ F) (i : Fin N) : ∑ j, projC F q d i j * q t j = 0 := by
  rw [projC_apply]
  have h1 : (if (i : ℕ) < d then q t i else 0) = q t i := by
    split_ifs with h
    · rfl
    · exact (hs t ht i (not_lt.1 h)).symm
  have h2 : ∑ t' ∈ F, q t' i * ∑ j, q t' j * q t j = if q t = 0 then 0 else q t i := by
    rw [sum_congr rfl fun t' ht' => by rw [hon t' ht' t ht]]
    by_cases h0 : q t = 0
    · simp [h0, ite_and, ht]
    · simp [h0, ite_and, ht]
  rw [h1, h2]
  split_ifs with h0
  · rw [h0, Pi.zero_apply, sub_zero]
  · exact sub_self _

include hon hs in
lemma projC_idem (i j : Fin N) : ∑ k, projC F q d i k * projC F q d k j = projC F q d i j := by
  rw [projC_apply]
  have h0 : ∀ t ∈ F, ∑ k, q t k * projC F q d k j = 0 := fun t ht => by
    rw [← projC_q hon hs ht j]
    exact sum_congr rfl fun k _ => by
      rw [projC_symm]
      ring
  rw [sum_congr rfl fun t ht => by rw [h0 t ht, mul_zero], sum_const_zero, sub_zero]
  split_ifs with h
  · rfl
  · have : ∀ t ∈ F, q t i * q t j = 0 := fun t ht => by rw [hs t ht i (not_lt.1 h), zero_mul]
    simp [projC, h, sum_eq_zero this]

include hon in
lemma projC_trace :
    ∑ i, projC F q d i i =
      ((univ.filter fun i : Fin N => (i : ℕ) < d).card : ℝ) - (F.filter fun t => q t ≠ 0).card := by
  simp only [projC, true_and, sum_sub_distrib]
  congr 1
  · rw [sum_boole]
  · rw [sum_comm, sum_congr rfl fun t ht => hon t ht t ht]
    simp only [true_and]
    rw [sum_boole]

include hon hs in
lemma isProjLe_projC : IsProjLe d (projC F q d) := by
  have htr := projC_trace hon (d := d)
  have hnn : 0 ≤ ∑ i, projC F q d i i := by
    rw [← sum_congr rfl fun i _ => projC_idem hon hs i i]
    exact sum_nonneg fun i _ => by
      rw [sum_congr rfl fun k _ => by rw [projC_symm k i]]
      exact sum_nonneg fun k _ => mul_self_nonneg _
  have hle : (F.filter fun t => q t ≠ 0).card ≤ (univ.filter fun i : Fin N => (i : ℕ) < d).card := by
    exact_mod_cast (sub_nonneg.1 (htr ▸ hnn))
  refine ⟨projC_symm, projC_idem hon hs, _, (Nat.sub_le _ _).trans ?_, by rw [htr, Nat.cast_sub hle]⟩
  rw [Fin.card_filter_val_lt]
  exact min_le_right _ _

include hon in
/-- Bessel for orthonormal-or-zero vectors. -/
lemma sum_dir_coef_sq_le (y : Fin N → ℝ) :
    ∑ t ∈ F, (if q t = 0 then 0 else ∑ i, q t i * y i) ^ 2 ≤ ∑ i, y i ^ 2 := by
  set c : Fin K → ℝ := fun t => if q t = 0 then 0 else ∑ i, q t i * y i with hc
  have h2 : ∑ i, y i * ∑ t ∈ F, c t * q t i = ∑ t ∈ F, c t ^ 2 := by
    simp only [mul_sum]
    rw [sum_comm]
    refine sum_congr rfl fun t _ => ?_
    by_cases h0 : q t = 0
    · simp [c, h0]
    · simp only [c, h0, ite_false, sq, mul_sum]
      exact sum_congr rfl fun i _ => by ring
  have h3 : ∑ i, (∑ t ∈ F, c t * q t i) ^ 2 = ∑ t ∈ F, c t ^ 2 := by
    simp only [sq, sum_mul_sum]
    rw [sum_comm]
    refine sum_congr rfl fun t ht => ?_
    rw [sum_comm]
    calc ∑ t' ∈ F, ∑ i, c t * q t i * (c t' * q t' i)
        = ∑ t' ∈ F, c t * c t' * (if t = t' ∧ q t ≠ 0 then 1 else 0) := sum_congr rfl fun t' ht' => by
          rw [← hon t ht t' ht', mul_sum]
          exact sum_congr rfl fun i _ => by ring
      _ = c t * c t := by
          by_cases h0 : q t = 0
          · simp [c, h0, ht]
          · simp [c, h0, ht]
  have h4 : 0 ≤ ∑ i, (y i - ∑ t ∈ F, c t * q t i) ^ 2 := sum_nonneg fun i _ => sq_nonneg _
  have h5 : ∑ i, (y i - ∑ t ∈ F, c t * q t i) ^ 2
      = ∑ i, y i ^ 2 - 2 * ∑ i, y i * ∑ t ∈ F, c t * q t i + ∑ i, (∑ t ∈ F, c t * q t i) ^ 2 := by
    rw [mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  linarith

end Proj

/-! ### Uses of a matrix and their enumeration -/

section Enum

variable {K : ℕ}

/-- The uses t < K of matrix w in direction b. -/
def uses {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (w : Fin M) (b : Bool) (K : ℕ) : Finset (Fin K) :=
  univ.filter fun t : Fin K => mat t = w ∧ tr t = b

/-- An enumeration of a set of instructions. -/
def enum (S : Finset (Fin K)) (l : Fin S.card) : Fin K := S.equivFin.symm l

lemma enum_injective (S : Finset (Fin K)) : Function.Injective (enum S) :=
  Subtype.val_injective.comp S.equivFin.symm.injective

lemma enum_mem (S : Finset (Fin K)) (l : Fin S.card) : enum S l ∈ S := (S.equivFin.symm l).2

lemma sum_enum {β : Type*} [AddCommMonoid β] (S : Finset (Fin K)) (h : Fin K → β) :
    ∑ l, h (enum S l) = ∑ s ∈ S, h s := by
  show ∑ l, h (S.equivFin.symm l : Fin K) = _
  rw [S.equivFin.symm.sum_comp (fun s : S => h s)]
  exact sum_coe_sort S h

/-- A sum over the instructions s ≤ k with property P, as a sum over a set of instructions below K. -/
lemma sum_fin_succ_filter {β : Type*} [AddCommMonoid β] {k : ℕ} (hk : k < K) (P : ℕ → Prop) [DecidablePred P]
    (h : ℕ → β) :
    ∑ s : Fin (k + 1), (if P s then h s else 0)
      = ∑ s ∈ (univ.filter fun s : Fin K => P s).filter fun s : Fin K => (s : ℕ) ≤ k, h s := by
  rw [Fin.sum_univ_eq_sum_range (fun s => if P s then h s else 0) (k + 1), ← sum_filter,
    ← sum_image (g := Fin.val) (fun a _ b _ hab => Fin.ext hab)]
  congr 1
  ext s
  simp only [mem_filter, mem_range, mem_image, mem_univ, true_and]
  constructor
  · rintro ⟨hs, hP⟩
    refine ⟨⟨s, by omega⟩, ⟨hP, ?_⟩, rfl⟩
    simp
    omega
  · rintro ⟨t, ⟨hP, ht⟩, rfl⟩
    exact ⟨by omega, hP⟩

end Enum

/-! ### The band on the resampled program -/

variable {M N K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : InMap)

/-- The band of a transposed use with input x and G-var g: (1 − ε) ‖x‖² ≤ ‖crop_d √N g‖² / d ≤ (1 + m/d + ε) ‖x‖². -/
def BandOK (ε : ℝ) (m d : ℕ) (x g : Fin N → ℝ) : Prop :=
  (1 - ε) * ∑ i, x i ^ 2 ≤ (∑ j : Fin N, if (j : ℕ) < d then (√N * g j) ^ 2 else 0) / d ∧
    (∑ j : Fin N, if (j : ℕ) < d then (√N * g j) ^ 2 else 0) / d ≤ (1 + m / d + ε) * ∑ i, x i ^ 2

/-- The directions of one class are orthonormal or zero. -/
lemma qd_orthon {w : Fin M} {b : Bool} (G : Fin N → Fin K → ℝ) :
    ∀ t ∈ uses mat tr w b K, ∀ t' ∈ uses mat tr w b K,
      ∑ i, qd (cls mat tr) X G t i * qd (cls mat tr) X G t' i
        = if t = t' ∧ qd (cls mat tr) X G t ≠ 0 then 1 else 0 := by
  intro t ht t' ht'
  obtain ⟨hm, hb⟩ := (mem_filter.1 ht).2
  obtain ⟨hm', hb'⟩ := (mem_filter.1 ht').2
  by_cases htt : t = t'
  · subst htt
    have := dot_qd_self mat tr X G t
    simp only [dot] at this
    rw [this]
    by_cases h0 : qd (cls mat tr) X G t = 0
    · simp [h0]
    · simp [h0]
  · have := dot_qd_ne mat tr X G (Fin.val_injective.ne htt)
      ((cls_eq_iff mat tr).2 ⟨hm.trans hm'.symm, hb.trans hb'.symm⟩)
    simp only [dot] at this
    rw [this]
    simp [htt]

/-- Lemma 2's forward part of a transposed use with input x: p = Σ_{t ∈ F_w} ⟨a_t, x⟩ q_t. -/
def fwdPart (w : Fin M) (A G : Fin N → Fin K → ℝ) (x : Fin N → ℝ) (j : Fin N) : ℝ :=
  ∑ t ∈ uses mat tr w false K, (∑ i, colOf A t i * x i) * qd (cls mat tr) X G t j

/-- The fresh column of a transposed use s: (I − Σ_{t ∈ F_w} q_t q_tᵀ) e_s. -/
def freshCol (w : Fin M) (G E : Fin N → Fin K → ℝ) (s : Fin K) (j : Fin N) : ℝ :=
  E j s - ∑ t ∈ uses mat tr w false K, qd (cls mat tr) X G t j * ∑ i, qd (cls mat tr) X G t i * E i s

/-- **Lemma 2, resampled.** For an ordered matrix w and its transposed use k:
    √N g^k = Σ_{s ≤ k, transposed use of w} c_s (I − Σ_{t∈F_w} q_t q_tᵀ) e_s + p, c_s = ⟨q_s, x⟩. -/
theorem bwd_decomp {w : Fin M} (hO : Ordered mat tr w K) {k : ℕ} (hk : k < K) (hmk : mat k = w) (htk : tr k = true)
    (E : Fin N → Fin K → ℝ) (j : Fin N) :
    √N * colOf (Fprog mat tr X K (ansS mat tr X K E)) k j
      = ∑ s ∈ (uses mat tr w true K).filter (fun s : Fin K => (s : ℕ) ≤ k),
          (∑ i, qd (cls mat tr) X (Fprog mat tr X K (ansS mat tr X K E)) s i
            * xin X (Fprog mat tr X K (ansS mat tr X K E)) k i)
          * freshCol mat tr X w (Fprog mat tr X K (ansS mat tr X K E)) E s j
        + fwdPart mat tr X w (ansS mat tr X K E) (Fprog mat tr X K (ansS mat tr X K E))
          (xin X (Fprog mat tr X K (ansS mat tr X K E)) k) j := by
  set A := ansS mat tr X K E
  set G := Fprog mat tr X K A
  set q : ℕ → Fin N → ℝ := qd (cls mat tr) X G
  set x := xin X G k
  have hdec := gvar_bwd_eq mat tr X hO hk hmk htk A
  rw [sum_fin_succ_filter hk (fun s => mat s = w ∧ tr s = true)
    (fun s => dot (qd (cls mat tr) X G s) x • colOf A s), ← sum_filter] at hdec
  have h := congrFun hdec j
  simp only [Pi.smul_apply, smul_eq_mul, Pi.add_apply, Finset.sum_apply] at h
  rw [h]
  congr 1
  refine sum_congr rfl fun s hs => ?_
  obtain ⟨hms, hts⟩ := (mem_filter.1 (mem_filter.1 hs).1).2
  have hb := ansS_col_bwd mat tr X hO s.isLt hms hts E
  by_cases hq0 : q s = 0
  · have h0 : qd (cls mat tr) X G s = 0 := hq0
    simp [dot, h0, hq0]
  · rw [show colOf A s = _ from hb, ite_eq_right hq0]
    simp only [Pi.sub_apply, freshCol, Finset.sum_apply, uses, sum_filter]
    congr 2
    · simp [colOf]
    · refine sum_congr rfl fun t _ => ?_
      split_ifs
      all_goals simp [dot, colOf, G, A, mul_comm]

/-- **The forward part, read.** Off the forward Gram event of an ordered matrix w, for x supported on the first m
    coordinates and any y: ⟨y, p⟩² ≤ (m + 4√(mu) + 4u) ‖x‖² ‖y‖². -/
theorem fwd_read_le {w : Fin M} (hO : Ordered mat tr w K) {m : ℕ} {u : ℝ}
    (hcap : ((uses mat tr w false K).card : ℝ) ≤ u) (E : Fin N → Fin K → ℝ)
    (h1 : ¬ GramBad (4 * √(m * u) + 4 * u) (projC (∅ : Finset (Fin 0)) 0 m)
      (fun i l => E i (enum (uses mat tr w false K) l)))
    (x : Fin N → ℝ) (hx : ∀ i : Fin N, m ≤ (i : ℕ) → x i = 0) (y : Fin N → ℝ) :
    (∑ j, y j * fwdPart mat tr X w (ansS mat tr X K E) (Fprog mat tr X K (ansS mat tr X K E)) x j) ^ 2
      ≤ (m + 4 * √(m * u) + 4 * u) * (∑ i, x i ^ 2) * ∑ j, y j ^ 2 := by
  set A := ansS mat tr X K E
  set G := Fprog mat tr X K A
  set q : ℕ → Fin N → ℝ := qd (cls mat tr) X G
  set Fw := uses mat tr w false K with hFw
  set c0 : Fin Fw.card → ℝ := fun l => if q (enum Fw l) = 0 then 0 else ∑ j, q (enum Fw l) j * y j with hc0
  set B : Fin N → Fin Fw.card → ℝ := fun i l => ∑ j, projC (∅ : Finset (Fin 0)) 0 m i j * E j (enum Fw l)
  have hE : ∀ (s : Fin K) (j : Fin N), colOf E s j = E j s := fun s j => by simp [colOf]
  have hu0 : 0 ≤ u := (Nat.cast_nonneg _).trans hcap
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
          · simp [hx j (not_lt.1 h)]
  have hread : ∑ j, y j * fwdPart mat tr X w A G x j = ∑ i, x i * ∑ l, B i l * c0 l := by
    have hterm : ∀ t ∈ Fw, (∑ i, colOf A t i * x i) * ∑ j, y j * q t j
        = (∑ i, E i t * x i) * (if q t = 0 then 0 else ∑ j, q t j * y j) := fun t ht => by
      obtain ⟨hmt, htt⟩ := (mem_filter.1 ht).2
      by_cases h0 : q t = 0
      · simp [h0]
      · rw [show colOf A t = _ from ansS_col_fwd mat tr X hO t.isLt hmt htt E, ite_eq_right h0, ite_eq_right h0]
        simp only [hE]
        congr 1
        exact sum_congr rfl fun j _ => by ring
    calc ∑ j, y j * fwdPart mat tr X w A G x j
        = ∑ t ∈ Fw, (∑ i, colOf A t i * x i) * ∑ j, y j * q t j := by
          simp only [fwdPart, mul_sum]
          rw [sum_comm]
          exact sum_congr rfl fun t _ => sum_congr rfl fun j _ => by ring
      _ = ∑ t ∈ Fw, (∑ i, E i t * x i) * (if q t = 0 then 0 else ∑ j, q t j * y j) := sum_congr rfl hterm
      _ = ∑ l, (∑ i, B i l * x i) * c0 l := by
          rw [← sum_enum Fw (fun t => (∑ i, E i t * x i) * (if q t = 0 then 0 else ∑ j, q t j * y j))]
          exact sum_congr rfl fun l _ => by rw [hBx]
      _ = _ := by
          simp only [sum_mul, mul_sum]
          rw [sum_comm]
          exact sum_congr rfl fun i _ => sum_congr rfl fun l _ => by ring
  have hc0sq : ∑ l, c0 l ^ 2 ≤ ∑ j, y j ^ 2 := by
    rw [sum_enum Fw (fun t => (if q t = 0 then 0 else ∑ j, q t j * y j) ^ 2)]
    exact sum_dir_coef_sq_le (qd_orthon mat tr X G) y
  have hβ : 0 ≤ (m : ℝ) + (4 * √(m * u) + 4 * u) := by positivity
  rw [hread]
  calc _ ≤ (∑ i, x i ^ 2) * ∑ i, (∑ l, B i l * c0 l) ^ 2 := sum_mul_sq_le_sq_mul_sq _ _ _
    _ ≤ (∑ i, x i ^ 2) * ((m + (4 * √(m * u) + 4 * u)) * ∑ l, c0 l ^ 2) :=
        mul_le_mul_of_nonneg_left (hB c0) (sum_nonneg fun i _ => sq_nonneg _)
    _ ≤ (∑ i, x i ^ 2) * ((m + (4 * √(m * u) + 4 * u)) * ∑ j, y j ^ 2) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hc0sq hβ) (sum_nonneg fun i _ => sq_nonneg _)
    _ = _ := by ring

/-- The forward part's size: ‖p‖² ≤ (m + 4√(mu) + 4u) ‖x‖² (`fwd_read_le` at y = p). -/
theorem fwd_part_le {w : Fin M} (hO : Ordered mat tr w K) {m : ℕ} {u : ℝ}
    (hcap : ((uses mat tr w false K).card : ℝ) ≤ u) (E : Fin N → Fin K → ℝ)
    (h1 : ¬ GramBad (4 * √(m * u) + 4 * u) (projC (∅ : Finset (Fin 0)) 0 m)
      (fun i l => E i (enum (uses mat tr w false K) l)))
    (x : Fin N → ℝ) (hx : ∀ i : Fin N, m ≤ (i : ℕ) → x i = 0) :
    ∑ j, fwdPart mat tr X w (ansS mat tr X K E) (Fprog mat tr X K (ansS mat tr X K E)) x j ^ 2
      ≤ (m + 4 * √(m * u) + 4 * u) * ∑ i, x i ^ 2 := by
  have hu0 : 0 ≤ u := (Nat.cast_nonneg _).trans hcap
  have h := fwd_read_le mat tr X hO hcap E h1 x hx
    (fwdPart mat tr X w (ansS mat tr X K E) (Fprog mat tr X K (ansS mat tr X K E)) x)
  set S := ∑ j, fwdPart mat tr X w (ansS mat tr X K E) (Fprog mat tr X K (ansS mat tr X K E)) x j ^ 2
  have hS : 0 ≤ S := sum_nonneg fun j _ => sq_nonneg _
  simp only [← sq] at h
  rcases hS.eq_or_lt with h0 | hpos
  · rw [← h0]
    positivity
  · refine le_of_mul_le_mul_right ?_ hpos
    nlinarith

/-- **The deterministic step.** Off the Gram events of an ordered matrix w (its forward table against
    diag(1_{i<m}) at level 4√(mu) + 4u, its transposed table against I_d − Σ_{t∈F} q_t q_tᵀ at level 4√(du) + 4u),
    every transposed use k of w in the resampled program is in the band. -/
theorem band_resampled {w : Fin M} (hO : Ordered mat tr w K) {m d : ℕ} (hdN : d ≤ N) (hd : 0 < d)
    (hpF : ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = false → ∀ i : Fin N, d ≤ (i : ℕ) → xin X G t i = 0)
    (hpB : ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = true → ∀ i : Fin N, m ≤ (i : ℕ) → xin X G t i = 0)
    {u ε : ℝ} (hcap : ((uses mat tr w false K).card : ℝ) ≤ u) (hε : 0 < ε) (hε1 : ε ≤ 1)
    (hray : u / d ≤ ε ^ 2 / (64 * (1 + m / d))) (E : Fin N → Fin K → ℝ)
    (h1 : ¬ GramBad (4 * √(m * u) + 4 * u) (projC (∅ : Finset (Fin 0)) 0 m)
      (fun i l => E i (enum (uses mat tr w false K) l)))
    (h2 : ¬ GramBad (4 * √(d * u) + 4 * u)
      (projC (uses mat tr w false K) (fun t => qd (cls mat tr) X (Fprog mat tr X K (ansS mat tr X K E)) t) d)
      (fun i l => E i (enum (uses mat tr w true K) l)))
    {k : ℕ} (hk : k < K) (hmk : mat k = w) (htk : tr k = true) :
    BandOK ε m d (xin X (Fprog mat tr X K (ansS mat tr X K E)) k) (colOf (Fprog mat tr X K (ansS mat tr X K E)) k) := by
  set A := ansS mat tr X K E
  set G := Fprog mat tr X K A
  set q : ℕ → Fin N → ℝ := qd (cls mat tr) X G
  set x := xin X G k
  set Fw := uses mat tr w false K with hFw
  set Tw := uses mat tr w true K
  set Tk := Tw.filter fun s : Fin K => (s : ℕ) ≤ k with hTk
  set P := projC Fw (fun t => q t) d
  set c : ℕ → ℝ := fun s => ∑ i, q s i * x i
  set p : Fin N → ℝ := fwdPart mat tr X w A G x
  set c' : Fin Tw.card → ℝ := fun l => if (enum Tw l : ℕ) ≤ k then c (enum Tw l) else 0
  set z : Fin N → ℝ := fun j => ∑ l, E j (enum Tw l) * c' l
  set v : Fin N → ℝ := fun i => ∑ j, P i j * z j
  have hon : ∀ t ∈ Fw, ∀ t' ∈ Fw, ∑ i, q t i * q t' i = if t = t' ∧ q t ≠ 0 then 1 else 0 :=
    qd_orthon mat tr X G
  have hsF : ∀ t ∈ Fw, ∀ i : Fin N, d ≤ (i : ℕ) → q t i = 0 := fun t ht i hi =>
    qd_support mat tr X G (hpF G) t t.isLt (mem_filter.1 ht).2.1 (mem_filter.1 ht).2.2 i hi
  have hxB : ∀ i : Fin N, m ≤ (i : ℕ) → x i = 0 := hpB G k hk hmk htk
  have hzk : ∀ j, z j = ∑ s ∈ Tk, c s * E j s := fun j => by
    rw [show z j = ∑ s ∈ Tw, E j s * if (s : ℕ) ≤ k then c s else 0 from
      sum_enum Tw (fun s : Fin K => E j s * if (s : ℕ) ≤ k then c s else 0), hTk, sum_filter]
    exact sum_congr rfl fun s _ => by
      split_ifs
      all_goals ring
  have hc'sq : ∑ l, c' l ^ 2 = ∑ i, x i ^ 2 := by
    rw [show ∑ l, c' l ^ 2 = ∑ s ∈ Tw, (if (s : ℕ) ≤ k then c s else 0) ^ 2 from
      sum_enum Tw (fun s : Fin K => (if (s : ℕ) ≤ k then c s else 0) ^ 2)]
    have h := sum_coef_sq mat tr X G hmk htk
    rw [sum_fin_succ_filter hk (fun s => mat s = w ∧ tr s = true) (fun s => dot (q s) x ^ 2)] at h
    rw [← h, sum_filter]
    exact sum_congr rfl fun s _ => by
      split_ifs
      all_goals simp [dot, c]
  have hg : ∀ j, √N * colOf G k j = ∑ s ∈ Tk, c s * freshCol mat tr X w G E s j + p j :=
    bwd_decomp mat tr X hO hk hmk htk E
  -- crop_d √N g = v + p
  have hK1 : ∀ j : Fin N, (if (j : ℕ) < d then √N * colOf G k j else 0) = v j + p j := by
    intro j
    rw [show v j = _ from projC_apply z j]
    split_ifs with hj
    · rw [hg j, hzk j]
      simp_rw [hzk]
      simp only [freshCol]
      congr 1
      simp only [mul_sub, sum_sub_distrib, mul_sum]
      congr 1
      rw [sum_comm]
      refine sum_congr rfl fun t _ => ?_
      rw [sum_comm]
      exact sum_congr rfl fun i _ => sum_congr rfl fun s _ => by ring
    · have hp0 : p j = 0 := by
        simp only [p, fwdPart]
        exact sum_eq_zero fun t ht => by rw [show qd (cls mat tr) X G t j = 0 from hsF t ht j (not_lt.1 hj), mul_zero]
      rw [hp0, sum_eq_zero fun t ht => by rw [hsF t ht j (not_lt.1 hj), zero_mul]]
      ring
  -- the cross term vanishes
  have hvq : ∀ t ∈ Fw, ∑ j, v j * q t j = 0 := fun t ht => by
    simp only [v, sum_mul]
    rw [sum_comm]
    refine sum_eq_zero fun i _ => ?_
    calc ∑ j, P j i * z i * q t j = z i * ∑ j, P i j * q t j := by
          rw [mul_sum]
          exact sum_congr rfl fun j _ => by
            rw [show P j i = P i j from projC_symm j i]
            ring
      _ = 0 := by rw [projC_q hon hsF ht i, mul_zero]
  have hK2 : ∑ j, v j * p j = 0 := by
    simp only [p, fwdPart, mul_sum]
    rw [sum_comm]
    refine sum_eq_zero fun t ht => ?_
    rw [← mul_zero (∑ i, colOf A t i * x i), ← hvq t ht, mul_sum]
    exact sum_congr rfl fun j _ => by ring
  have hK3 := fwd_part_le mat tr X hO hcap E h1 x hxB
  -- the fresh part
  have hK4 : |∑ j, v j ^ 2 - (d - ((Fw.filter fun t : Fin K => q t ≠ 0).card : ℝ)) * ∑ i, x i ^ 2|
      ≤ (4 * √(d * u) + 4 * u) * ∑ i, x i ^ 2 := by
    have h := not_lt.1 (not_exists.1 h2 c')
    rw [projC_trace hon, Fin.card_filter_val_lt, min_eq_right hdN, hc'sq] at h
    exact h
  have hsq : ∑ j : Fin N, (if (j : ℕ) < d then (√N * colOf G k j) ^ 2 else 0)
      = ∑ j, p j ^ 2 + ∑ j, v j ^ 2 := by
    have h : ∀ j : Fin N, (if (j : ℕ) < d then (√N * colOf G k j) ^ 2 else 0) = (v j + p j) ^ 2 := fun j => by
      rw [← hK1 j]
      split_ifs
      all_goals simp
    have h2vp : ∑ j, 2 * v j * p j = 0 := by
      simp_rw [mul_assoc]
      rw [← mul_sum, hK2, mul_zero]
    rw [sum_congr rfl fun j _ => h j]
    simp only [add_sq, sum_add_distrib, h2vp]
    ring
  have hr : ((Fw.filter fun t : Fin K => q t ≠ 0).card : ℝ) ≤ u := (Nat.cast_le.2 (card_filter_le _ _)).trans hcap
  obtain ⟨b1, b2⟩ := band_arith (by exact_mod_cast hd) (Nat.cast_nonneg m) (Nat.cast_nonneg _) hr hε hε1 hray
    (sum_nonneg fun i _ => sq_nonneg (x i)) (sum_nonneg fun j _ => sq_nonneg (p j)) hK3 hK4
  unfold BandOK
  rw [hsq]
  exact ⟨b1, b2⟩

end TensorEngine.TransposeBounds
