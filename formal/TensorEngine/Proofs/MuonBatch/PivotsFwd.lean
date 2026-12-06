/- Rows that show that the pivot of a forward use of W is nonzero (the input of the forward use at column p = t B + b is
   act(h1_p)). With the Gram matrix K = (⟨x_a, x_b⟩) of the training inputs nonsingular and act' ≠ 0, one can move the
   G-vars of the transposed uses of step t − 1 (resp. the first-layer columns, at step 0) so that h1 of the columns
   t B + a (a < b) does not move while h1_p does: h1_(tB+a) = base − (η/B) Σ_a' K_(a'a) δx1_(a') act'(h1_(a')), and
   K z = e_b has a solution z. -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.MuonBatch.PivotsMu
import TensorEngine.Proofs.MuonBatch.Shift

set_option linter.deprecated false

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open SpanBatch

section Fwd

variable {C : Cfg} {μ : ℝ} {ks : ℕ} {nz : ℝ → ℝ} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam : ℝ}

lemma ker_comm (a b : ℕ) : C.ker a b = C.ker b a := by
  unfold Cfg.ker
  exact Finset.sum_congr rfl fun k _ => mul_comm _ _

/-- The Gram matrix of the inputs is nonsingular: K z = e_b has a solution. -/
lemma exists_dual (hK : (Matrix.of fun a b : Fin C.B => C.ker a b).det ≠ 0) {b : ℕ} (hb : b < C.B) :
    ∃ z : ℕ → ℝ, ∀ a : Fin C.B, ∑ a' : Fin C.B, C.ker a a' * z a' = if (a : ℕ) = b then 1 else 0 := by
  set K : Matrix (Fin C.B) (Fin C.B) ℝ := Matrix.of fun a b => C.ker a b with hKdef
  set v : Fin C.B → ℝ := K⁻¹.mulVec (Pi.single ⟨b, hb⟩ 1) with hv
  refine ⟨fun a => if h : a < C.B then v ⟨a, h⟩ else 0, fun a => ?_⟩
  have h1 : K.mulVec v = Pi.single ⟨b, hb⟩ 1 := by
    rw [hv, Matrix.mulVec_mulVec, Matrix.mul_nonsing_inv K (isUnit_iff_ne_zero.2 hK), Matrix.one_mulVec]
  have h2 := congrFun h1 a
  rw [Pi.single_apply] at h2
  have h3 : (a = ⟨b, hb⟩) ↔ ((a : ℕ) = b) := by
    constructor
    · intro h; rw [h]
    · intro h; exact Fin.ext h
  simp only [Matrix.mulVec, dotProduct, hKdef, Matrix.of_apply] at h2
  simp only [h3] at h2
  rw [← h2]
  refine Finset.sum_congr rfl fun a' _ => ?_
  simp [a'.isLt]

/-- h1 of the columns of step 0: Σ_k x_b(k) u(k) (no corrections yet). -/
lemma h1B_init (u m : ℕ → ℝ) {b : ℕ} (hb : b < C.B) :
    h1B C μ ks nz act dact η lam u m b = ∑ k : Fin C.d, C.x b k * u k := by
  have h := h1B_col C μ ks nz act dact η lam u m 0 hb
  simp only [zero_mul, zero_add] at h
  rw [h]
  simp

variable (hB : 0 < C.B) (hK : (Matrix.of fun a b : Fin C.B => C.ker a b).det ≠ 0) (hη : η ≠ 0)
  (hdact : ∀ x, dact x ≠ 0)
include hB hK hη hdact

/-- **The rows for a forward pivot.** For every column p there are two rows ξ, ξ' at stage fIdx p (given the
    nonzero slopes of the transposed uses of the previous step) with the same h1 on every earlier column and a
    different h1 on column p. -/
lemma fwd_exists {p : ℕ} (hp : p < C.lay.nb)
    (hsl : ∀ t', p / C.B = t' + 1 → ∀ a < C.B,
      pg (muTh C μ ks nz act dact dl η lam (C.lay.fIdx p)) 0 (C.lay.bIdx (t' * C.B + a)) (C.lay.bIdx (t' * C.B + a)) ≠ 0) :
    ∃ ξ ξ' : Fin (C.lay.fIdx p) → ℝ,
      (∀ p' < p, h1B C μ ks nz act dact η lam (muRow C μ ks nz act dact dl η lam (C.lay.fIdx p) ξ')
          (muMom C μ ks nz act dact dl η lam (C.lay.fIdx p)) p'
        = h1B C μ ks nz act dact η lam (muRow C μ ks nz act dact dl η lam (C.lay.fIdx p) ξ)
          (muMom C μ ks nz act dact dl η lam (C.lay.fIdx p)) p') ∧
      h1B C μ ks nz act dact η lam (muRow C μ ks nz act dact dl η lam (C.lay.fIdx p) ξ')
          (muMom C μ ks nz act dact dl η lam (C.lay.fIdx p)) p
        ≠ h1B C μ ks nz act dact η lam (muRow C μ ks nz act dact dl η lam (C.lay.fIdx p) ξ)
          (muMom C μ ks nz act dact dl η lam (C.lay.fIdx p)) p := by
  set u := C.lay.fIdx p with hu
  set b := p % C.B with hbdef
  have hb : b < C.B := Nat.mod_lt _ hB
  have hpt : p = (p / C.B) * C.B + b := by
    rw [hbdef]
    have := Nat.div_add_mod p C.B
    rw [mul_comm] at this
    omega
  obtain ⟨z, hz⟩ := exists_dual hK hb
  have heu : C.lay.e ≤ u := C.lay.e_le_fIdx p
  have hed : C.lay.e = C.d + 1 := rfl
  have hBr : (C.B : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hB.ne'
  refine ⟨fun _ => 0, ?_⟩
  rcases Nat.eq_zero_or_pos (p / C.B) with h0 | hpos
  · -- step 0: move the first-layer columns of U
    have hpb : p = b := by rw [hpt, h0]; ring
    set tg : ℕ → ℝ := fun k => if h : k < C.d then ∑ a' : Fin C.B, z a' * C.x a' ⟨k, h⟩ else 0 with htg
    obtain ⟨ξ', hξ', hg⟩ := exists_coords C.lay.tMat C.lay.tTr (fun _ => 1) (φ := muPhi C μ ks nz act dact dl η lam)
      (muTh C μ ks nz act dact dl η lam u) (fun k => k) strictMono_id C.d
      (fun i hi => by omega) (fun i hi => by
        rw [muL_first C μ ks nz act dact dl η lam (by omega) (by omega)]; exact one_ne_zero)
      (fun _ => 0) tg
    have hrow0 : ∀ k : Fin C.d, muRow C μ ks nz act dact dl η lam u (fun _ => 0) k = 0 := fun k => by
      rw [muRow_first C μ ks nz act dact dl η lam (by omega) (by omega)]
    have hrow1 : ∀ k : Fin C.d, muRow C μ ks nz act dact dl η lam u ξ' k = tg k := fun k => hg k k.isLt
    have hval : ∀ a : ℕ, a < C.B → h1B C μ ks nz act dact η lam (muRow C μ ks nz act dact dl η lam u ξ')
        (muMom C μ ks nz act dact dl η lam u) a = if a = b then 1 else 0 := by
      intro a ha
      rw [h1B_init _ _ ha]
      have h1 : ∀ k : Fin C.d, C.x a k * muRow C μ ks nz act dact dl η lam u ξ' k
          = C.x a k * ∑ a' : Fin C.B, z a' * C.x a' k := fun k => by
        rw [hrow1 k]
        simp [htg]
      rw [Finset.sum_congr rfl fun k _ => h1 k]
      have := hz ⟨a, ha⟩
      simp only at this
      rw [← this]
      simp only [Cfg.ker, Finset.mul_sum, Finset.sum_mul]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun a' _ => Finset.sum_congr rfl fun k _ => ?_
      ring
    have hval0 : ∀ a : ℕ, a < C.B → h1B C μ ks nz act dact η lam (muRow C μ ks nz act dact dl η lam u (fun _ => 0))
        (muMom C μ ks nz act dact dl η lam u) a = 0 := by
      intro a ha
      rw [h1B_init _ _ ha]
      simp [hrow0]
    refine ⟨ξ', fun p' hp' => ?_, ?_⟩
    · have hp'B : p' < C.B := by omega
      rw [hval p' hp'B, hval0 p' hp'B, if_neg (by omega)]
    · rw [hpb, hval b hb, hval0 b hb, if_pos rfl]
      exact one_ne_zero
  · -- step t' + 1: move the G-vars of the transposed uses of step t'
    obtain ⟨t', ht'⟩ : ∃ t', p / C.B = t' + 1 := ⟨p / C.B - 1, by omega⟩
    have hpe : p = (t' + 1) * C.B + b := by
      have := hpt
      rw [ht'] at this
      exact this
    have hsl' := hsl t' ht'
    set mom := muMom C μ ks nz act dact dl η lam u with hmom
    set row0 := muRow C μ ks nz act dact dl η lam u (fun _ => 0) with hrow0
    set D : ℕ → ℝ := fun a => dact (h1B C μ ks nz act dact η lam row0 mom (t' * C.B + a)) with hD
    set J : ℕ → ℕ := fun a => C.lay.bIdx (t' * C.B + a) with hJ
    have hJm : StrictMono J := fun a a' h => C.lay.bIdx_lt_bIdx (by omega)
    have hJu : ∀ i < C.B, J i < u := fun i hi => C.lay.bIdx_lt_fIdx (by
      have : (t' + 1) * C.B = t' * C.B + C.B := by ring
      omega)
    set tg : ℕ → ℝ := fun a => row0 (J a) + z a / D a with htg
    obtain ⟨ξ', hξ', hg⟩ := exists_coords C.lay.tMat C.lay.tTr (fun _ => 1) (φ := muPhi C μ ks nz act dact dl η lam)
      (muTh C μ ks nz act dact dl η lam u) J hJm C.B hJu (fun i hi => hsl' i hi) (fun _ => 0) tg
    set row1 := muRow C μ ks nz act dact dl η lam u ξ' with hrow1
    have hagree : ∀ i, i < C.lay.bIdx (t' * C.B) → row1 i = row0 i := by
      intro i hi
      refine muRow_congr_lt C μ ks nz act dact dl η lam (fun _ => 0) ξ' (C.lay.bIdx (t' * C.B)) (fun i' hi' => ?_) hi
      refine hξ' i' fun k hk hik => ?_
      have : C.lay.bIdx (t' * C.B) ≤ C.lay.bIdx (t' * C.B + k) := C.lay.bIdx_le_bIdx (by omega)
      simp only [hJ] at hik
      omega
    have hshift : ∀ q b'', q = (t' + 1) * C.B + b'' → b'' < C.B →
        h1B C μ ks nz act dact η lam row1 mom q
          = h1B C μ ks nz act dact η lam row0 mom q - η / C.B * (if b'' = b then 1 else 0) := by
      intro q b'' hq hb''
      subst hq
      rw [h1B_shift row0 row1 mom t' hb'' (fun i hi => (hagree i hi).symm)]
      congr 2
      have := hz ⟨b'', hb''⟩
      simp only at this
      rw [← this]
      refine Finset.sum_congr rfl fun a _ => ?_
      have h1 : row1 (C.lay.bIdx (t' * C.B + a)) - row0 (C.lay.bIdx (t' * C.B + a)) = z a / D a := by
        have h1' : row1 (J a) = tg a := hg a a.isLt
        show row1 (J a) - row0 (J a) = z a / D a
        rw [h1']
        show row0 (J a) + z a / D a - row0 (J a) = z a / D a
        ring
      rw [h1, ker_comm b'' a]
      have hD' : D a ≠ 0 := hdact _
      field_simp
      rfl
    refine ⟨ξ', fun p' hp' => ?_, ?_⟩
    · by_cases hlt : p' < (t' + 1) * C.B
      · have hdiv : p' / C.B ≤ t' := by
          have : p' < C.B * (t' + 1) := by rw [mul_comm]; exact hlt
          have := Nat.div_lt_of_lt_mul this
          omega
        exact (h1B_congr row0 row1 mom (t' * C.B) (fun i hi => (hagree i hi).symm) p'
          (Nat.mul_le_mul_right _ hdiv)).symm
      · have hge : (t' + 1) * C.B ≤ p' := not_lt.1 hlt
        obtain ⟨b'', hb''e⟩ : ∃ b'', p' = (t' + 1) * C.B + b'' := ⟨p' - (t' + 1) * C.B, by omega⟩
        have hb''b : b'' < b := by omega
        rw [hshift p' b'' hb''e (by omega), if_neg (by omega)]
        simp
    · rw [hshift p b hpe hb, if_pos rfl]
      have : η / C.B ≠ 0 := div_ne_zero hη hBr
      intro h
      apply this
      linarith

end Fwd

end TensorEngine.Programs.GenX.MuonBatch
