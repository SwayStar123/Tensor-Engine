/- The executed Muon direction expressed on coherent gradient histories. -/
import TensorEngine.Proofs.MuonBatch.Rows
import TensorEngine.Proofs.SpanBatch.Sums
import TensorEngine.Proofs.SpanBatch.Gram
import TensorEngine.Proofs.Programs.Muon.Cont

open Finset Matrix

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open Muon (coreIter gramN orthogonalise_core nzExec)

variable (B : ℕ) (μ : ℝ) (ks : ℕ) (lam ε0 : ℝ)

/-- The Nesterov history weights, including the batch mean. -/
def nestCoeff (t : ℕ) (s : Fin (t + 1)) : ℝ :=
  (1 / (B : ℝ)) * if s = Fin.last t then 1 + μ else μ ^ (t - s.val + 1)

/-- Muon applied to the coherent history with its physical batch-mean scaling restored. -/
def muonMat : MatMap :=
  fun n t W G i j => W i j - lam * Real.sqrt n * Ops.orthogonalise ks (ε0 / Real.sqrt n)
    (fun l k => (1 / (n * Real.sqrt n)) * ∑ s, nestCoeff B μ t s * G s l k) i j

private def diagN (t : ℕ) : Matrix (Fin ((t + 1) * B)) (Fin ((t + 1) * B)) ℝ :=
  Matrix.diagonal fun p => (1 / (B : ℝ)) * if p.val / B = t then 1 + μ else μ ^ (t - p.val / B + 1)

private def gramBlock {t : ℕ} (f : Factor t B → Factor t B ⊕ Factor t B)
    (g : FactorGram t B) : Matrix (Fin ((t + 1) * B)) (Fin ((t + 1) * B)) ℝ :=
  Matrix.of fun p q => g (f (finProdFinEquiv.symm p)) (f (finProdFinEquiv.symm q))

/-- Newton–Schulz induces a span form with coefficient matrices on the two Gram blocks. -/
def muonMat_spanForm (t : ℕ) : (muonMat B μ ks lam ε0).SpanForm B t where
  c := 1
  K p q g := -lam * coreIter ks (nzExec ε0) (gramBlock B Sum.inl g) (gramBlock B Sum.inr g) (diagN B μ t) (finProdFinEquiv p) (finProdFinEquiv q)
  eq n W d h := by
    funext i j
    let A : Matrix (Fin n) (Fin ((t + 1) * B)) ℝ := Matrix.of fun i p => d (finProdFinEquiv.symm p) i
    let D : Matrix (Fin n) (Fin ((t + 1) * B)) ℝ := Matrix.of fun j p => h (finProdFinEquiv.symm p) j
    let C₀ := diagN B μ t
    have hn : (0 : ℝ) < n := by exact_mod_cast Fin.pos i
    have hs : Real.sqrt n ≠ 0 := (Real.sqrt_pos.mpr hn).ne'
    have hN : (fun l k => (1 / (n * Real.sqrt n)) * ∑ s, nestCoeff B μ t s * outerHist d h s l k)
        = Matrix.of.symm ((1 / (n * Real.sqrt n)) • (A * C₀ * Dᵀ)) := by
      funext l k
      change _ = (1 / (n * Real.sqrt n)) * (A * C₀ * Dᵀ) l k
      congr 1
      rw [Matrix.mul_apply, ← finProdFinEquiv.sum_comp, Fintype.sum_prod_type]
      simp only [C₀, diagN, Matrix.mul_diagonal, Matrix.transpose_apply, A, D, Matrix.of_apply, outerHist]
      refine Finset.sum_congr rfl fun s _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun b _ => ?_
      simp only [SpanBatch.factor_col, Equiv.symm_apply_apply, col_div b.isLt, nestCoeff]
      have he : (s : ℕ) = t ↔ s = Fin.last t := ⟨fun h => Fin.ext h, fun h => congrArg Fin.val h⟩
      simp only [he]
      ring
    have hA : gramN A A = gramBlock B Sum.inl (factorGram d h) := by
      ext p q
      simp only [A, gramN, gramBlock, factorGram, Matrix.of_apply, Sum.elim_inl, Matrix.smul_apply,
        Matrix.mul_apply, Matrix.transpose_apply, smul_eq_mul, one_div_mul_eq_div]
    have hD : gramN D D = gramBlock B Sum.inr (factorGram d h) := by
      ext p q
      simp only [D, gramN, gramBlock, factorGram, Matrix.of_apply, Sum.elim_inr, Matrix.smul_apply,
        Matrix.mul_apply, Matrix.transpose_apply, smul_eq_mul, one_div_mul_eq_div]
    have hO := orthogonalise_core (Fin.pos i) ks ε0 A D C₀
    rw [hA, hD] at hO
    have hOij := congrArg (fun M : Matrix (Fin n) (Fin n) ℝ => M i j) hO
    simp only [Matrix.of_apply, Matrix.mul_apply, Matrix.smul_apply, Matrix.transpose_apply, smul_eq_mul] at hOij
    simp only [muonMat, one_mul]
    rw [hN, hOij, SpanBatch.sum_flat]
    simp only [A, D, C₀, Matrix.of_apply, Finset.sum_mul, Equiv.apply_symm_apply]
    conv_lhs =>
      arg 2
      arg 2
      rw [Finset.sum_comm]
    have hR : Real.sqrt n / n = 1 / Real.sqrt n := by
      field_simp
      simpa only [pow_two] using Real.mul_self_sqrt hn.le
    rw [sub_eq_add_neg, ← neg_mul, ← neg_mul]
    simp only [div_eq_mul_inv, Finset.mul_sum, Finset.sum_mul]
    refine congrArg (W i j + ·) (Finset.sum_congr rfl fun p _ => ?_)
    refine Finset.sum_congr rfl fun q _ => ?_
    have hRR : Real.sqrt n * (1 / (n : ℝ)) = (Real.sqrt n)⁻¹ := by simpa [div_eq_mul_inv] using hR
    linear_combination (-lam * coreIter ks (nzExec ε0) (gramBlock B Sum.inl (factorGram d h))
      (gramBlock B Sum.inr (factorGram d h)) (diagN B μ t) p q * d (finProdFinEquiv.symm p) i
        * h (finProdFinEquiv.symm q) j) * hRR

/-- The Frobenius normalization moment of the Nesterov history. -/
def muonTau {t : ℕ} (g : FactorGram t B) : ℝ :=
  Muon.gramTr (gramBlock B Sum.inl g) (gramBlock B Sum.inr g) (diagN B μ t)

/-- Muon's coefficients are continuous wherever its Frobenius normalization is continuous. -/
lemma muonMat_spanForm_continuousAt {t : ℕ} {g : FactorGram t B}
    (hnz : ContinuousAt (nzExec ε0) (muonTau B μ g))
    (p q : Factor t B) : ContinuousAt ((muonMat_spanForm B μ ks lam ε0 t).K p q) g := by
  have hblock (f : Factor t B → Factor t B ⊕ Factor t B) : Continuous (gramBlock B f) := by
    refine continuous_pi fun i => continuous_pi fun j => ?_
    change Continuous (fun g : FactorGram t B => g (f (finProdFinEquiv.symm i)) (f (finProdFinEquiv.symm j)))
    exact (continuous_apply _).comp (continuous_apply _)
  have hc := Muon.continuousAt_coreIter ks (hblock Sum.inl) (hblock Sum.inr) (diagN B μ t) hnz
  exact continuousAt_const.mul ((continuous_apply (finProdFinEquiv q)).continuousAt.comp
    ((continuous_apply (finProdFinEquiv p)).continuousAt.comp hc))

section Batch

open SpanBatch

variable {C : Cfg} {μ : ℝ} {ks : ℕ} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam ε0 : ℝ}

private lemma gramBlock_left (m : ℕ → ℝ) (t : ℕ) :
    gramBlock C.B Sum.inl (readGram C m t) = gdB C m ((t + 1) * C.B) := by
  ext i j
  simp only [gramBlock, readGram, gramIdx, gdB, Matrix.of_apply, Equiv.apply_symm_apply]

private lemma gramBlock_right (m : ℕ → ℝ) (t : ℕ) :
    gramBlock C.B Sum.inr (readGram C m t) = gxB C m ((t + 1) * C.B) := by
  ext i j
  simp only [gramBlock, readGram, gramIdx, gxB, Matrix.of_apply, Equiv.apply_symm_apply]

lemma muonTau_at_moments (C : Cfg) (μ : ℝ) (m : ℕ → ℝ) (t : ℕ) :
    muonTau C.B μ (readGram C m t) = tauB C μ m t := by
  simp only [muonTau, gramBlock_left, gramBlock_right]
  rfl

lemma coeff_at_moments (C : Cfg) (μ : ℝ) (ks : ℕ) (lam ε0 : ℝ) (m : ℕ → ℝ) (t : ℕ)
    (p q : Factor t C.B) :
    (muonMat_spanForm C.B μ ks lam ε0 t).K p q (readGram C m t) =
      -lam * coreB C μ ks (nzExec ε0) m t (finProdFinEquiv p) (finProdFinEquiv q) := by
  simp only [muonMat_spanForm, gramBlock_left, gramBlock_right]
  rfl

/-- The generic program's span equation for the executed Muon map. -/
theorem muon_readsSpan :
    ReadsSpan C (fun _ => 1) (muCore C μ ks (nzExec ε0)) act dact dl η lam (muonMat C.B μ ks lam ε0) := by
  intro n Ws t ht
  dsimp only
  intro W i j
  let R := muRw C μ ks (nzExec ε0) act dact dl η lam Ws
  let M := muMo C μ ks (nzExec ε0) act dact dl η lam Ws
  let D : Factor t C.B → Fin n → ℝ := left (c := fun _ => 1) (K := coreB C μ ks (nzExec ε0))
    (act := act) (dact := dact) (dl := dl) (η := η) (lam := lam) Ws
  let H : Factor t C.B → Fin n → ℝ := right (c := fun _ => 1) (K := coreB C μ ks (nzExec ε0))
    (act := act) (dact := dact) (dl := dl) (η := η) (lam := lam) Ws
  have hh : outerHist D H =
      (fun s i j => ∑ a : Fin C.B, d2B C μ ks (nzExec ε0) act dact dl η lam (R i) M (s.val * C.B + a)
        * act (h1B C μ ks (nzExec ε0) act dact η lam (R j) M (s.val * C.B + a))) := by
    funext s i j
    simp only [outerHist, D, H, left, right, factor_col, Prod.fst, Prod.snd, R, M, h1B, d2B]
  rw [← hh, (muonMat_spanForm C.B μ ks lam ε0 t).eq n W D H]
  have hg : readGram C M t = factorGram D H := realized_gram Ws (core_causal C μ ks (nzExec ε0)) ht
  simp only [muonMat_spanForm, one_mul]
  have hs : (∑ p : Factor t C.B, ∑ q : Factor t C.B,
      (muonMat_spanForm C.B μ ks lam ε0 t).K p q (factorGram D H) * D p i * H q j) =
      -lam * ∑ p : Fin ((t + 1) * C.B), ∑ q : Fin ((t + 1) * C.B),
        coreB C μ ks (nzExec ε0) M t p q * d2B C μ ks (nzExec ε0) act dact dl η lam (R i) M p
          * act (h1B C μ ks (nzExec ε0) act dact η lam (R j) M q) := by
    rw [sum_flat]
    simp_rw [← hg, coeff_at_moments, Equiv.apply_symm_apply, mul_assoc (-lam), ← Finset.mul_sum]
    congr 1
    refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => ?_
    simp only [D, H, left, right, Equiv.apply_symm_apply, h1B, d2B, R, M]
  change W i j + (∑ p, ∑ q, (muonMat_spanForm C.B μ ks lam ε0 t).K p q (factorGram D H) * D p i * H q j)
    / Real.sqrt n = _
  rw [hs]
  ring

end Batch

end TensorEngine.Programs.GenX.MuonBatch
