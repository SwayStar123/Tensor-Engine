/- A rank-unstable program with a transpose and a nonzero Ż term: the master theorem still holds at every degree.

   One matrix W, σ = 1, K = 4. Use 0 is transposed with input x̃^0 = 1 (g^0 = Wᵀ 1/√n); uses 1, 2, 3 are forward with
   inputs x̃^1 = g^0 (its limit Z^1 carries a Ż term: use 0 is an opposite use), x̃^2 = g^0 + m_1 (g^0)², x̃^3 = g^0,
   with the moment m_1 = (1/n) Σ_i g^0_i. The limit moment is E Z^0 = 0, so the limit inputs of uses 1 and 2 coincide
   and the limit pivot of use 2 is zero; but the executed input x̃^2 is not proportional to g^0 almost surely, so the
   empirical pivot of use 2 is nonzero almost surely: `RankStableG` fails (use 2 is read again by use 3). Only use 0 is
   followed by an opposite use and its limit pivot is 1, so `RankStableOpp` holds and `master_rankStableOpp` gives
   every degree and every moment. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.X.MlpStep
import TensorEngine.Proofs.Programs.General.X.MlpNet
import TensorEngine.Proofs.Programs.NoRank.Opp
import TensorEngine.Proofs.Programs.NonSmooth.NoAtom

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.GenX.NoRankWitness

/-- The matrix of every instruction. -/
def wMat : ℕ → Fin 1 := fun _ => 0

/-- Only use 0 is transposed. -/
def wTr : ℕ → Bool := fun k => decide (k = 0)

/-- No scalings. -/
def wSig : ℕ → ℝ := fun _ => 1

/-- The inputs: x̃^0 = 1, x̃^2 = g^0 + m_1 (g^0)², x̃^k = g^0 otherwise. -/
def wPhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m u =>
  if k = 0 then 1 else if k = 2 then eg u 0 + eg m 1 * (eg u 0 * eg u 0) else eg u 0

/-- The moments: m_1 = (1/n) Σ_i g^0_i, 0 otherwise. -/
def wPsi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k _ u => if k = 1 then eg u 0 else 0

lemma jointPL_wPhi : JointPL wPhi := by
  intro a
  apply Plx.pl
  by_cases h0 : a = 0
  · subst h0
    simp only [wPhi, ↓reduceIte]
    exact plx_const 1
  by_cases h2 : a = 2
  · subst h2
    simp only [wPhi, h0, ↓reduceIte]
    exact (plx_eg_right 0).add ((plx_eg_left 1).mul ((plx_eg_right 0).mul (plx_eg_right 0)))
  · simp only [wPhi, h0, h2, ↓reduceIte]
    exact plx_eg_right 0

lemma jointPL_wPsi : JointPL wPsi := by
  intro a
  apply Plx.pl
  by_cases h : a = 1
  · subst h
    simp only [wPsi, ↓reduceIte]
    exact plx_eg_right 0
  · simp [wPsi, h]
    exact plx_const 0

/-- The limit moment m*_1 = E Z^0 vanishes: Z^0 is a multiple of ξ_0. -/
lemma momStar_one (K : ℕ) : pg (thetaStarG wMat wTr wSig wPhi wPsi K 2) 4 1 1 = 0 := by
  rw [momStar_eq wMat wTr wSig wPhi wPsi (by norm_num : 1 < 2)]
  have hz : ∀ ξ : Fin 1 → ℝ, zG wMat wTr wSig wPhi 1 (thetaStarG wMat wTr wSig wPhi wPsi K 1) ξ ⟨0, one_pos⟩
      = pg (thetaStarG wMat wTr wSig wPhi wPsi K 1) 0 0 0 * ξ ⟨0, one_pos⟩ := fun ξ =>
    zG_first_use wMat wTr wSig wPhi (k := 0) (fun s hs => absurd hs (Nat.not_lt_zero s)) 1 le_rfl _ ξ
  simp only [wPsi, ↓reduceIte, eg, dite_true, one_pos, hz, stdPi]
  rw [integral_const_mul, integral_eval (μ := fun _ : Fin 1 => gaussianReal 0 1) (i := ⟨0, one_pos⟩),
    integral_id_gaussianReal, mul_zero]

lemma cls_zero_ne (t : ℕ) (ht : t ≠ 0) : cls wMat wTr 0 ≠ cls wMat wTr t := by
  rw [Ne, cls_eq_iff]
  simp [wTr, ht]

lemma cls_pos (s t : ℕ) (hs : s ≠ 0) (ht : t ≠ 0) : cls wMat wTr s = cls wMat wTr t := by
  rw [cls_eq_iff]
  simp [wMat, wTr, hs, ht]

/-- Gram-Schmidt of use 2 in its class (forward uses 1, 2; use 0 is the other class): the pivot is the residual
    norm of input 2 against input 1. -/
lemma chol_two {N : ℕ} (c : ℕ → Fin N) (h01 : c 0 ≠ c 1) (h02 : c 0 ≠ c 2) (h12 : c 1 = c 2) (Γ : ℕ → ℕ → ℝ) :
    cholRec c Γ 2 2 = √(Γ 2 2 - (Γ 2 1 / √(Γ 1 1)) ^ 2) := by
  have l11 : cholRec c Γ 1 1 = √(Γ 1 1) := by
    rw [cholRec_diag]
    simp [h01]
  have l21 : cholRec c Γ 2 1 = Γ 2 1 / √(Γ 1 1) := by
    rw [cholRec_lt_same c Γ (by norm_num) h12, l11]
    simp [h02]
  rw [cholRec_diag]
  simp [Fin.sum_univ_two, h02, h12, l21]

lemma sqrt_sub_div_sq (v : ℝ) : √(v - (v / √v) ^ 2) = 0 := by
  rcases le_or_gt v 0 with h | h
  · simp [Real.sqrt_eq_zero_of_nonpos h]
  · have : v ^ 2 / v = v := by
      field_simp
    rw [div_pow, Real.sq_sqrt h.le, this]
    simp

/-- **The limit pivot of use 2 is zero**: the limit inputs of uses 1 and 2 are both Z^0. -/
lemma limit_pivot :
    cholRec (cls wMat wTr) (gramG wMat wTr wSig wPhi 2 (thetaStarG wMat wTr wSig wPhi wPsi 4 2)) 2 2 = 0 := by
  have hin : ∀ a, 1 ≤ a → a ≤ 2 → ∀ ξ, inpM wSig wPhi (thetaStarG wMat wTr wSig wPhi wPsi 4 2) 2 a
      (zG wMat wTr wSig wPhi 2 (thetaStarG wMat wTr wSig wPhi wPsi 4 2) ξ)
      = inpM wSig wPhi (thetaStarG wMat wTr wSig wPhi wPsi 4 2) 2 1
        (zG wMat wTr wSig wPhi 2 (thetaStarG wMat wTr wSig wPhi wPsi 4 2) ξ) := by
    intro a ha1 ha2 ξ
    interval_cases a
    · rfl
    · simp [inpM, wSig, wPhi, eg, momStar_one]
  have hΓ : ∀ a b, 1 ≤ a → a ≤ 2 → 1 ≤ b → b ≤ 2 →
      gramG wMat wTr wSig wPhi 2 (thetaStarG wMat wTr wSig wPhi wPsi 4 2) a b
        = gramG wMat wTr wSig wPhi 2 (thetaStarG wMat wTr wSig wPhi wPsi 4 2) 1 1 := by
    intro a b ha1 ha2 hb1 hb2
    simp only [gramG, hin a ha1 ha2, hin b hb1 hb2]
  rw [chol_two _ (cls_zero_ne 1 one_ne_zero) (cls_zero_ne 2 two_ne_zero) (cls_pos 1 2 one_ne_zero two_ne_zero),
    hΓ 2 2 (by norm_num) le_rfl (by norm_num) le_rfl, hΓ 2 1 (by norm_num) le_rfl le_rfl (by norm_num)]
  exact sqrt_sub_div_sq _

/-- **The limit pivot of use 0 is 1.** -/
lemma limit_pivot_zero :
    cholRec (cls wMat wTr) (gramG wMat wTr wSig wPhi 0 (thetaStarG wMat wTr wSig wPhi wPsi 4 0)) 0 0 = 1 := by
  rw [cholRec_diag]
  simp [gramG, inpM, wSig, wPhi, stdPi]

/-! ### Null sets of the Gaussian product law -/

/-- Updating one entry inside an injectively indexed linear form. -/
lemma sum_update_inj {ι κ : Type*} [Fintype κ] [DecidableEq ι] (g : κ → ι) (hg : Function.Injective g)
    (ξ : ι → ℝ) (k0 : κ) (v : ℝ) (c : κ → ℝ) :
    ∑ k, Function.update ξ (g k0) v (g k) * c k = ∑ k, ξ (g k) * c k + (v - ξ (g k0)) * c k0 := by
  classical
  have e : ∀ k, Function.update ξ (g k0) v (g k) * c k
      = ξ (g k) * c k + if k = k0 then (v - ξ (g k0)) * c k0 else 0 := by
    intro k
    by_cases hk : k = k0
    · subst hk
      simp only [Function.update_self, ite_true]
      ring
    · simp [Function.update_of_ne (fun h => hk (hg h)), hk]
  simp only [e, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]

/-- **A nontrivial linear form of a product Gaussian vanishes with probability 0.** -/
lemma pi_null_of_lin {ι κ : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] (g : κ → ι) (hg : Function.Injective g)
    (c : κ → ℝ) (k0 : κ) (hk0 : c k0 ≠ 0) :
    Measure.pi (fun _ : ι => gaussianReal 0 1) {ξ | ∑ k, ξ (g k) * c k = 0} = 0 := by
  set e := Fintype.equivFin ι
  have hmp := measurePreserving_piCongrLeft (fun _ : ι => gaussianReal 0 1) e.symm
  have hS : MeasurableSet {ξ : ι → ℝ | ∑ k, ξ (g k) * c k = 0} :=
    measurableSet_eq_fun (Finset.measurable_sum _ fun k _ => (measurable_pi_apply _).mul_const _) measurable_const
  rw [← hmp.measure_preimage hS.nullMeasurableSet]
  have hΦ : ∀ ξ : Fin (Fintype.card ι) → ℝ, MeasurableEquiv.piCongrLeft (fun _ : ι => ℝ) e.symm ξ = fun i => ξ (e i) := by
    intro ξ
    funext i
    rw [MeasurableEquiv.coe_piCongrLeft]
    simp [Equiv.piCongrLeft_apply_eq_cast]
  have hset : MeasurableEquiv.piCongrLeft (fun _ : ι => ℝ) e.symm ⁻¹' {ξ : ι → ℝ | ∑ k, ξ (g k) * c k = 0}
      = {ξ | ∑ k, ξ (e (g k)) * c k = 0} := by
    ext ξ
    simp [hΦ]
  rw [hset]
  refine NonSmooth.stdPi_zero_null_of_affine (e (g k0)) (κ := fun ξ => ∑ k, ξ (e (g k)) * c k)
    (Finset.measurable_sum _ fun k _ => (measurable_pi_apply _).mul_const _) fun ξ =>
    ⟨c k0, ∑ k, ξ (e (g k)) * c k - ξ (e (g k0)) * c k0, hk0, fun x => ?_⟩
  have h := sum_update_inj (fun k => e (g k)) (e.injective.comp hg) ξ k0 x c
  rw [h]
  ring

/-- The column sum Σ_i W_ij vanishes with probability 0. -/
lemma colSum_null {n : ℕ} (j : Fin n) :
    matsLaw 1 n {Ws | ∑ k : Fin n, Ws (0, k, j) * 1 = 0} = 0 :=
  pi_null_of_lin (fun k : Fin n => ((0 : Fin 1), k, j)) (fun a b h => by simpa using h) (fun _ => 1) j one_ne_zero

/-- The total sum Σ_ij W_ij vanishes with probability 0. -/
lemma totalSum_null {n : ℕ} (hn : 0 < n) :
    matsLaw 1 n {Ws | ∑ k : Fin n × Fin n, Ws (0, k.1, k.2) * 1 = 0} = 0 :=
  pi_null_of_lin (fun k : Fin n × Fin n => ((0 : Fin 1), k.1, k.2)) (fun a b h => by simpa [Prod.ext_iff] using h)
    (fun _ => 1) (⟨0, hn⟩, ⟨0, hn⟩) one_ne_zero

/-- Two column sums coincide with probability 0. -/
lemma colDiff_null {n : ℕ} {i0 i1 : Fin n} (h01 : i0 ≠ i1) :
    matsLaw 1 n {Ws | ∑ k : Fin 2 × Fin n, Ws (0, k.2, ![i0, i1] k.1) * ![(1 : ℝ), -1] k.1 = 0} = 0 :=
  pi_null_of_lin (fun k : Fin 2 × Fin n => ((0 : Fin 1), k.2, ![i0, i1] k.1))
    (fun ⟨a1, a2⟩ ⟨b1, b2⟩ h => by
      simp only [Prod.mk.injEq, true_and] at h
      refine Prod.ext ?_ h.1
      fin_cases a1 <;> fin_cases b1 <;> simp_all [h01.symm])
    (fun k => ![(1 : ℝ), -1] k.1) (0, i0) (by simp)

/-! ### The executed program -/

section Exec

variable {n : ℕ} (Ws : Idx 1 n → ℝ)

local notation "G2" => gvarsT wMat wTr (xM wSig wPhi wPsi) n 2 Ws

lemma xin_zero (j : Fin n) : xin (xM wSig wPhi wPsi) (gvarsT wMat wTr (xM wSig wPhi wPsi) n 0 Ws) 0 j = 1 := by
  rw [xin_xM_gvarsT wMat wTr Ws wSig wPhi wPsi (show 0 ≤ 2 by norm_num) j]
  simp [wSig, wPhi]

/-- g^0_j = (1/√n) Σ_i W_ij. -/
lemma col_zero (j : Fin n) : G2 j ⟨0, two_pos⟩ = (∑ i, Ws (0, i, j)) * (1 / √n) := by
  rw [gvarsT_col wMat wTr (xM wSig wPhi wPsi) Ws (show 0 < 2 by norm_num) j]
  simp [wTr, wMat, blk, xin_zero, Ops.linearT]

lemma mom_one : momF wPsi G2 1 = (∑ i, G2 i ⟨0, two_pos⟩) / n := by
  rw [momF_eq]
  simp [wPsi, eg]

lemma xin_one (j : Fin n) : xin (xM wSig wPhi wPsi) G2 1 j = G2 j ⟨0, two_pos⟩ := by
  rw [xin_xM wSig wPhi wPsi G2 (show 1 ≤ 2 by norm_num) j]
  simp [wSig, wPhi, eg]

lemma xin_two (j : Fin n) : xin (xM wSig wPhi wPsi) G2 2 j
    = G2 j ⟨0, two_pos⟩ + momF wPsi G2 1 * (G2 j ⟨0, two_pos⟩ * G2 j ⟨0, two_pos⟩) := by
  rw [xin_xM wSig wPhi wPsi G2 le_rfl j]
  simp [wSig, wPhi, eg]

/-- **The empirical pivot of use 2 is the residual norm of x̃^2 = g^0 + m_1 (g^0)² against x̃^1 = g^0.** -/
lemma empPivot_eq : empPivot wMat wTr wSig wPhi wPsi n 2 Ws
    = √(ip (xin (xM wSig wPhi wPsi) G2 2) (xin (xM wSig wPhi wPsi) G2 2)
      - (ip (xin (xM wSig wPhi wPsi) G2 2) (xin (xM wSig wPhi wPsi) G2 1)
        / √(ip (xin (xM wSig wPhi wPsi) G2 1) (xin (xM wSig wPhi wPsi) G2 1))) ^ 2) := by
  unfold empPivot
  exact chol_two _ (cls_zero_ne 1 one_ne_zero) (cls_zero_ne 2 two_ne_zero) (cls_pos 1 2 one_ne_zero two_ne_zero) _

end Exec

/-- A zero pivot means x is a multiple of a (or a = 0). -/
lemma dep_of_pivot_zero {n : ℕ} (hn : 0 < n) (a x : Fin n → ℝ)
    (h : √(ip x x - (ip x a / √(ip a a)) ^ 2) = 0) : ip a a = 0 ∨ ∃ c, ∀ j, x j = c * a j := by
  have hN : (0 : ℝ) < n := Nat.cast_pos.2 hn
  rcases eq_or_ne (ip a a) 0 with h0 | h0
  · exact Or.inl h0
  refine Or.inr ?_
  have hA : 0 < ip a a :=
    lt_of_le_of_ne (div_nonneg (Finset.sum_nonneg fun j _ => mul_self_nonneg _) hN.le) h0.symm
  have hr := Real.sqrt_eq_zero'.1 h
  rw [div_pow, Real.sq_sqrt hA.le] at hr
  have hsum : ∑ j, (x j - ip x a / ip a a * a j) ^ 2 ≤ 0 := by
    have e : ∑ j, (x j - ip x a / ip a a * a j) ^ 2
        = n * (ip x x - ip x a ^ 2 / ip a a) := by
      have e1 : ∀ j, (x j - ip x a / ip a a * a j) ^ 2
          = x j * x j - 2 * (ip x a / ip a a) * (x j * a j) + (ip x a / ip a a) ^ 2 * (a j * a j) := fun j => by
        ring
      simp only [e1, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
      simp only [ip] at hA ⊢
      have hSA : ∑ j, a j * a j ≠ 0 := fun h' => by simp [h'] at hA
      field_simp
      ring
    rw [e]
    exact mul_nonpos_of_nonneg_of_nonpos hN.le (by linarith)
  have hz := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (x j - ip x a / ip a a * a j)).1
    (le_antisymm hsum (Finset.sum_nonneg fun j _ => sq_nonneg _))
  exact ⟨ip x a / ip a a, fun j => by simpa [sub_eq_zero] using hz j (Finset.mem_univ j)⟩

/-- **The empirical pivot of use 2 is nonzero almost surely** (n ≥ 2): it vanishes only if Σ_ij W_ij = 0 (m_1 = 0),
    or g^0_0 = 0, or g^0_1 = 0, or g^0_0 = g^0_1 (x̃^2 is a multiple of g^0 only then); each is the zero set of a
    nontrivial linear form of the Gaussian entries. -/
lemma empPivot_null {n : ℕ} (hn : 2 ≤ n) :
    matsLaw 1 n {Ws | empPivot wMat wTr wSig wPhi wPsi n 2 Ws = 0} = 0 := by
  have hn0 : 0 < n := by omega
  have hs : (1 / √(n : ℝ)) ≠ 0 := by positivity
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hn0.ne'
  set i0 : Fin n := ⟨0, hn0⟩
  set i1 : Fin n := ⟨1, hn⟩
  have h01 : i0 ≠ i1 := by simp [i0, i1, Fin.ext_iff]
  refine measure_mono_null (fun Ws hWs => ?_) (measure_union_null (measure_union_null
    (measure_union_null (totalSum_null hn0) (colSum_null i0)) (colSum_null i1)) (colDiff_null h01))
  replace hWs : empPivot wMat wTr wSig wPhi wPsi n 2 Ws = 0 := hWs
  set a : Fin n → ℝ := fun j => gvarsT wMat wTr (xM wSig wPhi wPsi) n 2 Ws j ⟨0, two_pos⟩ with ha
  set m : ℝ := momF wPsi (gvarsT wMat wTr (xM wSig wPhi wPsi) n 2 Ws) 1 with hm
  have hx1 : xin (xM wSig wPhi wPsi) (gvarsT wMat wTr (xM wSig wPhi wPsi) n 2 Ws) 1 = a := funext (xin_one Ws)
  have hx2 : xin (xM wSig wPhi wPsi) (gvarsT wMat wTr (xM wSig wPhi wPsi) n 2 Ws) 2
      = fun j => a j + m * (a j * a j) := funext (xin_two Ws)
  rw [empPivot_eq Ws, hx1, hx2] at hWs
  have hcol : ∀ j, a j = 0 → ∑ i, Ws (0, i, j) * 1 = 0 := fun j h => by
    have h2 : a j = (∑ i, Ws (0, i, j)) * (1 / √n) := col_zero Ws j
    rw [h] at h2
    simp only [mul_one]
    exact (mul_eq_zero.1 h2.symm).resolve_right hs
  rcases dep_of_pivot_zero hn0 a _ hWs with hA | ⟨c, hc⟩
  · have h' : ∑ j, a j * a j = 0 := (div_eq_zero_iff.1 hA).resolve_right hn'
    have h0 : a i0 = 0 := mul_self_eq_zero.1
      ((Finset.sum_eq_zero_iff_of_nonneg fun j _ => mul_self_nonneg (a j)).1 h' i0 (Finset.mem_univ _))
    exact Or.inl (Or.inl (Or.inr (hcol i0 h0)))
  by_cases hm0 : m = 0
  · refine Or.inl (Or.inl (Or.inl ?_))
    rw [hm, mom_one Ws] at hm0
    have h1 : ∑ i, a i = 0 := (div_eq_zero_iff.1 hm0).resolve_right hn'
    have h2 : ∑ i, a i = (∑ i, ∑ j, Ws (0, j, i)) * (1 / √n) := by
      rw [Finset.sum_mul]
      exact Finset.sum_congr rfl fun i _ => col_zero Ws i
    rw [h2] at h1
    have h3 := (mul_eq_zero.1 h1).resolve_right hs
    show ∑ k : Fin n × Fin n, Ws (0, k.1, k.2) * 1 = 0
    rw [Fintype.sum_prod_type, Finset.sum_comm]
    simpa using h3
  by_cases h0 : a i0 = 0
  · exact Or.inl (Or.inl (Or.inr (hcol i0 h0)))
  by_cases h1 : a i1 = 0
  · exact Or.inl (Or.inr (hcol i1 h1))
  refine Or.inr ?_
  have e0 : a i0 + m * (a i0 * a i0) = c * a i0 := hc i0
  have e1 : a i1 + m * (a i1 * a i1) = c * a i1 := hc i1
  have f0 : 1 + m * a i0 = c := mul_right_cancel₀ h0 (by linear_combination e0)
  have f1 : 1 + m * a i1 = c := mul_right_cancel₀ h1 (by linear_combination e1)
  have hd : m * (a i0 - a i1) = 0 := by linear_combination f0 - f1
  have h5 : a i0 = a i1 := sub_eq_zero.1 ((mul_eq_zero.1 hd).resolve_left hm0)
  have h6 : (∑ i, Ws (0, i, i0)) * (1 / √n) = (∑ i, Ws (0, i, i1)) * (1 / √n) := by
    rw [← col_zero Ws i0, ← col_zero Ws i1]
    exact h5
  have h7 := mul_right_cancel₀ hs h6
  show ∑ k : Fin 2 × Fin n, Ws (0, k.2, ![i0, i1] k.1) * ![(1 : ℝ), -1] k.1 = 0
  simp [Fintype.sum_prod_type, Fin.sum_univ_two, h7]

/-- **`RankStableG` fails**: the limit pivot of use 2 is zero (`limit_pivot`) and it is read again by use 3, but the
    empirical pivot is nonzero with probability 1 at every n ≥ 2. -/
theorem not_rankStableG : ¬ RankStableG wMat wTr wSig wPhi wPsi 4 := by
  intro h
  have ht := h 2 3 (by norm_num) (by norm_num) rfl limit_pivot
  have h1 : ∀ n : ℕ, 2 ≤ n → matsLaw 1 n {Ws | empPivot wMat wTr wSig wPhi wPsi n 2 Ws ≠ 0} = 1 := by
    intro n hn
    have h0 := empPivot_null hn
    rw [show {Ws | empPivot wMat wTr wSig wPhi wPsi n 2 Ws ≠ 0}
      = {Ws | empPivot wMat wTr wSig wPhi wPsi n 2 Ws = 0}ᶜ from rfl,
      prob_compl_eq_one_sub₀ (NullMeasurableSet.of_null h0), h0, tsub_zero]
  have h2 : Tendsto (fun n : ℕ => matsLaw 1 n {Ws | empPivot wMat wTr wSig wPhi wPsi n 2 Ws ≠ 0}) atTop (𝓝 1) :=
    tendsto_const_nhds.congr' ((eventually_ge_atTop 2).mono fun n hn => (h1 n hn).symm)
  exact one_ne_zero (tendsto_nhds_unique h2 ht)

/-- **`RankStableOpp` holds**: only use 0 is followed by an opposite use, and its limit pivot is 1. -/
lemma rankStableOpp_witness : NoRank.RankStableOpp wMat wTr wSig wPhi wPsi 4 := by
  intro u j huj _ _ hne h0
  have hu : u = 0 := by
    by_contra hu
    exact hne (by simp [wTr, hu, show j ≠ 0 by omega])
  subst hu
  exact absurd (limit_pivot_zero.symm.trans h0) one_ne_zero

/-- **A rank-unstable program with a transpose obeys the master theorem at every degree and every moment.** -/
theorem rank_unstable_witness :
    JointPL wPhi ∧ JointPL wPsi ∧ ¬ RankStableG wMat wTr wSig wPhi wPsi 4 ∧
    ((∀ p : ℕ, StableDeg.ConvDeg p (fun n Ws => gvarsT wMat wTr (xM wSig wPhi wPsi) n 4 Ws)
        (zG wMat wTr wSig wPhi 4 (thetaStarG wMat wTr wSig wPhi wPsi 4 4))) ∧
      ∀ b ≤ 4, CvP (fun n => matsLaw 1 n) (fun n Ws => momF wPsi (gvarsT wMat wTr (xM wSig wPhi wPsi) n 4 Ws) b)
        (momStar wMat wTr wSig wPhi wPsi 4 b)) :=
  ⟨jointPL_wPhi, jointPL_wPsi, not_rankStableG,
    NoRank.master_rankStableOpp wMat wTr wSig wPhi wPsi jointPL_wPhi jointPL_wPsi 4 rankStableOpp_witness⟩

end TensorEngine.Programs.GenX.NoRankWitness
