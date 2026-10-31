/- The k = 2 tuple of the rows as i-row averages: the coherence and output change are averages of `psiC2`, `psiO2` at
   a random parameter `thI` and a random function `mF`, built from j-row averages (`thJ`), at the sign of ℓ'(f₀). -/
import TensorEngine.Soundness.K2Law
import TensorEngine.Soundness.Resp

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (CvP Tight stdPi stdG)

/-! ## The tuple of the rows, as row averages -/

section Model

variable {d : ℕ} (S : Setup 2 d)

/-- b̃ = φ'(h₀)(η + κ φ(h₀)/su) on a j-row; θ = (1/su, κ, 1/R, α). -/
def jB (θ : Fin 4 → ℝ) (r : Fin (d + 1) → ℝ) : ℝ :=
  deriv S.φ (hRowK S r) * (r (Fin.last d) + θ 1 * θ 0 * S.φ (hRowK S r))

/-- u' = φ(h₀ - σ Λ(b̃ / R)) on a j-row. -/
def jU' (σ : ℝ) (θ : Fin 4 → ℝ) (r : Fin (d + 1) → ℝ) : ℝ := S.φ (hRowK S r - σ * S.lamK (θ 2 * jB S θ r))

/-- v = u' - α u on a j-row. -/
def jV (σ : ℝ) (θ : Fin 4 → ℝ) (r : Fin (d + 1) → ℝ) : ℝ := jU' S σ θ r - θ 3 * S.φ (hRowK S r)

/-- h₁ = c₁ a G on an i-row (a = rms u). -/
def iH1 (a : ℝ) (w : Fin 3 → ℝ) : ℝ := S.c (hidL 0, .sigma) * a * w 0

/-- t = ŷ = Z φ'(h₁) / ρ_y on an i-row; θ = (su, α, β - rv m, rv, 1/ρ_y, 1/r₁). -/
def iT (θ : Fin 6 → ℝ) (w : Fin 3 → ℝ) : ℝ := w 1 * deriv S.φ (iH1 S (θ 0) w) * θ 4

/-- h₁' = c₁(α su G + β' t + rv ζ) - c₁μ F(t) on an i-row. -/
def iH1' (θ : Fin 6 → ℝ) (F : ℝ → ℝ) (w : Fin 3 → ℝ) : ℝ :=
  S.c (hidL 0, .sigma) * (θ 1 * θ 0 * w 0 + θ 2 * iT S θ w + θ 3 * w 2) - S.c (hidL 0, .mu) * F (iT S θ w)

/-- The coherence summand Z (φ(h₁') - φ(h₁)). -/
def psiC2 (θ : Fin 6 → ℝ) (F : ℝ → ℝ) (w : Fin 3 → ℝ) : ℝ := w 1 * (S.φ (iH1' S θ F w) - S.φ (iH1 S (θ 0) w))

/-- The readout-update summand dn(φ(h₁)/r₁) φ(h₁'). -/
def psiO2 (θ : Fin 6 → ℝ) (F : ℝ → ℝ) (w : Fin 3 → ℝ) : ℝ := S.dnK (S.φ (iH1 S (θ 0) w) * θ 5) * S.φ (iH1' S θ F w)

variable {n : ℕ}

/-- su = rms u. -/
def mSu (q : JRows d n × IRows n) : ℝ := rms fun j => S.φ (hRowK S (q.1 j))

/-- y = Z_out ⊙ φ'(h₁). -/
def mY (q : JRows d n × IRows n) : Fin n → ℝ := fun i => q.2 i 1 * deriv S.φ (iH1 S (mSu S q) (q.2 i))

def mRy (q : JRows d n × IRows n) : ℝ := rms (mY S q)

/-- κ = (G·y)/(n ρ_y) - (u·η)/(n su): ξ / |bp₁| = η + κ u / su. -/
def mKappa (q : JRows d n × IRows n) : ℝ :=
  (∑ i, q.2 i 0 * mY S q i) / (n * mRy S q) - (∑ j, q.1 j (Fin.last d) * S.φ (hRowK S (q.1 j))) / (n * mSu S q)

def thJ0 (q : JRows d n × IRows n) : Fin 4 → ℝ := ![1 / mSu S q, mKappa S q, 0, 0]

/-- R = rms b̃: b̂ = b̃ / R. -/
def mR (q : JRows d n × IRows n) : ℝ := rms fun j => jB S (thJ0 S q) (q.1 j)

def thJ1 (q : JRows d n × IRows n) : Fin 4 → ℝ := ![1 / mSu S q, mKappa S q, 1 / mR S q, 0]

/-- α = ⟨u, u'⟩ / ⟨u, u⟩. -/
def mAlpha (σ : ℝ) (q : JRows d n × IRows n) : ℝ :=
  ((∑ j, S.φ (hRowK S (q.1 j)) * jU' S σ (thJ1 S q) (q.1 j)) / n) / mSu S q ^ 2

/-- The j-row parameter (1/su, κ, 1/R, α). -/
def thJ (σ : ℝ) (q : JRows d n × IRows n) : Fin 4 → ℝ := ![1 / mSu S q, mKappa S q, 1 / mR S q, mAlpha S σ q]

def mRv (σ : ℝ) (q : JRows d n × IRows n) : ℝ := rms fun j => jV S σ (thJ S σ q) (q.1 j)

/-- β = η·v / n. -/
def mBeta (σ : ℝ) (q : JRows d n × IRows n) : ℝ := (∑ j, q.1 j (Fin.last d) * jV S σ (thJ S σ q) (q.1 j)) / n

/-- m = (1/n) Σ ŷ_i ζ_i: the `e (e·ζ)` part of the third use. -/
def mM (q : JRows d n × IRows n) : ℝ := (∑ i, mY S q i / mRy S q * q.2 i 2) / n

def mR1 (q : JRows d n × IRows n) : ℝ := rms fun i => S.φ (iH1 S (mSu S q) (q.2 i))

/-- The i-row parameter (su, α, β - rv m, rv, 1/ρ_y, 1/r₁). -/
def thI (σ : ℝ) (q : JRows d n × IRows n) : Fin 6 → ℝ :=
  ![mSu S q, mAlpha S σ q, mBeta S σ q - mRv S σ q * mM S q, mRv S σ q, 1 / mRy S q, 1 / mR1 S q]

/-- The random function F_n(t) = (1/n) Σ_j dn(σ t φ(h₀)/su) u'_j. -/
def mF (σ : ℝ) (q : JRows d n × IRows n) (t : ℝ) : ℝ :=
  (∑ j, S.dnK (σ * t * (1 / mSu S q) * S.φ (hRowK S (q.1 j))) * jU' S σ (thJ S σ q) (q.1 j)) / n

def mCoh (σ : ℝ) (q : JRows d n × IRows n) : ℝ := (∑ i, psiC2 S (thI S σ q) (mF S σ q) (q.2 i)) / n

def mOut (σ : ℝ) (q : JRows d n × IRows n) : ℝ :=
  S.c (Fin.last 2, .sigma) * mCoh S σ q -
    S.c (Fin.last 2, .mu) * σ * ((∑ i, psiO2 S (thI S σ q) (mF S σ q) (q.2 i)) / n)

section Helpers

private lemma k2h0_restOf (q : JRows d n × IRows n) (j : Fin n) : k2h0 S (restOf q) j = hRowK S (q.1 j) := by
  unfold k2h0
  rw [congrFun (Setup.hInit_zero S _ _) j, xstar_zero_sigma, Real.rpow_zero, mul_one]
  unfold hRowK
  congr 1

private lemma hidIn_restOf (q : JRows d n × IRows n) :
    hidIn 0 S (xstar 2) (restOf q) = fun j => S.φ (hRowK S (q.1 j)) :=
  funext fun j => by
    show S.φ (k2h0 S (restOf q) j) = _
    rw [k2h0_restOf]

private lemma rms_hidIn_restOf (q : JRows d n × IRows n) : rms (hidIn 0 S (xstar 2) (restOf q)) = mSu S q := by
  rw [hidIn_restOf]
  rfl

/-- `n^-1/2 = 1/√n`. -/
private lemma rpow_hid (n : ℕ) : (n : ℝ) ^ xstar 2 (hidL (0 : Fin (2 - 1)), .sigma) = (Real.sqrt n)⁻¹ := by
  rw [xstar_hid_sigma, show (-1 : ℝ) / 2 = -(1 / 2) by norm_num, Real.rpow_neg (Nat.cast_nonneg n),
    ← Real.sqrt_eq_rpow]

private lemma sum_unitDir_mul (hn : 0 < n) (a : Fin n → ℝ) :
    ∑ j, unitDir a j * a j = Real.sqrt (∑ i, a i ^ 2) := by
  have h : ∀ j, unitDir a j * a j = Real.sqrt (∑ i, a i ^ 2) * unitDir a j ^ 2 := fun j => by
    conv_lhs => rw [eq_sqrt_mul_unitDir a j]
    ring
  simp only [h, ← Finset.mul_sum, sum_sq_unitDir hn, mul_one]

/-- The unit direction of a vector of nonzero RMS. -/
private lemma unitDir_eq {a : Fin n → ℝ} (ha : rms a ≠ 0) (j : Fin n) :
    unitDir a j = a j / (Real.sqrt n * rms a) := by
  have hs : ∑ i, a i ^ 2 ≠ 0 := fun h => ha (by simp [rms, h])
  rw [sqrt_mul_rms]
  simp only [unitDir, hs, ↓reduceIte]

private lemma k2h1_restOf (hn : 0 < n) (q : JRows d n × IRows n) (hsu : mSu S q ≠ 0) (i : Fin n) :
    k2h1 S (restOf q) (fun i => q.2 i 0) i = iH1 S (mSu S q) (q.2 i) := by
  have hsum : ∑ j, rk1 (hidU S 0 (xstar 2) (restOf q)) (fun i => q.2 i 0) (i, j) * hidIn 0 S (xstar 2) (restOf q) j =
      q.2 i 0 * (Real.sqrt n * mSu S q) := by
    simp only [rk1, mul_assoc, ← Finset.mul_sum]
    rw [show ∑ j, hidU S 0 (xstar 2) (restOf q) j * hidIn 0 S (xstar 2) (restOf q) j =
      Real.sqrt (∑ j, hidIn 0 S (xstar 2) (restOf q) j ^ 2) from sum_unitDir_mul hn _, ← sqrt_mul_rms,
      rms_hidIn_restOf]
  have h := hInit_hidAsm_succ (S := S) 0 (xstar 2) (restOf q) (rk1 (hidU S 0 (xstar 2) (restOf q)) fun i => q.2 i 0) i
  refine h.trans ?_
  show _ * hidG 0 S (xstar 2) (restOf q) _ i = _
  simp only [hidG, hsum, rpow_hid, iH1]
  have : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 (Nat.cast_pos.2 hn)).ne'
  field_simp

/-- The readout's init scale `c₂ n⁻¹`. -/
private def a2 (n : ℕ) : ℝ := S.c (Fin.last 2, .sigma) * (n : ℝ) ^ xstar 2 (Fin.last 2, .sigma)

private lemma a2_pos (hS : Hyp S) (hn : 0 < n) : 0 < a2 S n := coef_pos S (xstar 2) hS hn _ _

private abbrev gR (q : JRows d n × IRows n) : Fin n → ℝ := fun i => q.2 i 0

private abbrev etaR (q : JRows d n × IRows n) : Fin n → ℝ := fun j => q.1 j (Fin.last d)

private abbrev zetaR (q : JRows d n × IRows n) : Fin n → ℝ := fun i => q.2 i 2

private lemma k2Y_restOf (hn : 0 < n) (q : JRows d n × IRows n) (hsu : mSu S q ≠ 0) (i : Fin n) :
    k2Y S (restOf q) (gR q) i = a2 S n * mY S q i := by
  have h1 : S.hInit (xstar 2) (k2z S (restOf q) (gR q)) 1 i = iH1 S (mSu S q) (q.2 i) := k2h1_restOf S hn q hsu i
  have h2 : S.init (xstar 2) (k2z S (restOf q) (gR q)) (.inr (.inr i)) = a2 S n * q.2 i 1 := by
    unfold Setup.init k2z a2
    rw [hidAsm_ne 0 _ _ (out_not_hid i)]
    rfl
  show S.init (xstar 2) (k2z S (restOf q) (gR q)) (.inr (.inr i)) *
    deriv S.φ (S.hInit (xstar 2) (k2z S (restOf q) (gR q)) 1 i) = _
  rw [h1, h2, mY]
  ring

private lemma rms_k2Y (hS : Hyp S) (hn : 0 < n) (q : JRows d n × IRows n) (hsu : mSu S q ≠ 0) :
    rms (k2Y S (restOf q) (gR q)) = a2 S n * mRy S q := by
  have : k2Y S (restOf q) (gR q) = fun i => a2 S n * mY S q i := funext (k2Y_restOf S hn q hsu)
  rw [this, rms_smul, abs_of_pos (a2_pos S hS hn)]
  rfl

/-- `ξ = Z_hᵀ bp₁` of the rows' tuple. -/
private def xiR (q : JRows d n × IRows n) : Fin n → ℝ :=
  lawVec (hidU S 0 (xstar 2) (restOf q)) (gR q) (k2Y S (restOf q) (gR q)) (etaR q)

/-- `u' = φ(h₀')` of the rows' tuple. -/
private def uR (q : JRows d n × IRows n) : Fin n → ℝ := k2U S ((restOf q, gR q), xiR S q)

/-- `v = (I - û ûᵀ) u'`. -/
private def vR (q : JRows d n × IRows n) : Fin n → ℝ := fun j =>
  uR S q j - (∑ l, hidU S 0 (xstar 2) (restOf q) l * uR S q l) * hidU S 0 (xstar 2) (restOf q) j

private lemma k2Of_eq (q : JRows d n × IRows n) : k2Of S q = (((restOf q, gR q), xiR S q),
    fun i => (∑ l, hidU S 0 (xstar 2) (restOf q) l * uR S q l) * gR q i +
      lawVec (unitDir (k2Y S (restOf q) (gR q))) (etaR q) (vR S q) (zetaR q) i) := rfl

private lemma hidU_restOf (q : JRows d n × IRows n) (hsu : mSu S q ≠ 0) (l : Fin n) :
    hidU S 0 (xstar 2) (restOf q) l = S.φ (hRowK S (q.1 l)) / (Real.sqrt n * mSu S q) := by
  show unitDir (hidIn 0 S (xstar 2) (restOf q)) l = _
  rw [unitDir_eq (by rwa [rms_hidIn_restOf]), rms_hidIn_restOf, hidIn_restOf]

private lemma sum_hidU_mul (q : JRows d n × IRows n) (hsu : mSu S q ≠ 0) (a : Fin n → ℝ) :
    ∑ l, hidU S 0 (xstar 2) (restOf q) l * a l = (∑ l, S.φ (hRowK S (q.1 l)) * a l) / (Real.sqrt n * mSu S q) := by
  simp only [hidU_restOf S q hsu, Finset.sum_div, div_mul_eq_mul_div]

private lemma k2b_restOf (hS : Hyp S) (hn : 0 < n) (q : JRows d n × IRows n) (hsu : mSu S q ≠ 0)
    (hy : mRy S q ≠ 0) (j : Fin n) :
    k2b S (restOf q) (xiR S q) j = Real.sqrt n * (a2 S n * mRy S q) * jB S (thJ0 S q) (q.1 j) := by
  have hY : ∀ i, k2Y S (restOf q) (gR q) i = a2 S n * mY S q i := k2Y_restOf S hn q hsu
  have hsY : Real.sqrt (∑ i, k2Y S (restOf q) (gR q) i ^ 2) = Real.sqrt n * (a2 S n * mRy S q) := by
    rw [← sqrt_mul_rms, rms_k2Y S hS hn q hsu]
  have hGY : ∑ i, gR q i * k2Y S (restOf q) (gR q) i = a2 S n * ∑ i, q.2 i 0 * mY S q i := by
    simp only [hY, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  have hsn : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 (Nat.cast_pos.2 hn)).ne'
  have hn2 : (n : ℝ) = Real.sqrt n ^ 2 := (Real.sq_sqrt (Nat.cast_nonneg n)).symm
  have hE : ∑ l, S.φ (hRowK S (q.1 l)) * etaR q l = ∑ l, q.1 l (Fin.last d) * S.φ (hRowK S (q.1 l)) :=
    Finset.sum_congr rfl fun l _ => mul_comm _ _
  unfold k2b xiR lawVec
  simp only [sum_hidU_mul S q hsu, hE]
  simp only [hsY, hGY, hidU_restOf S q hsu, k2h0_restOf, jB, thJ0, mKappa, Matrix.cons_val_zero,
    Matrix.cons_val_one]
  generalize Real.sqrt n = s at *
  rw [hn2]
  field_simp
  ring

/-- The scales of the rows' tuple that must not vanish. -/
private structure Reg (q : JRows d n × IRows n) : Prop where
  su : mSu S q ≠ 0
  y : mRy S q ≠ 0
  b : mR S q ≠ 0

/-- s = sign ℓ'(f₀) of the rows' tuple. -/
private abbrev sg (q : JRows d n × IRows n) : ℝ := k2sgn S (restOf q) (gR q)

private lemma rms_k2b (hS : Hyp S) (hn : 0 < n) (q : JRows d n × IRows n) (hsu : mSu S q ≠ 0) (hy : mRy S q ≠ 0) :
    rms (k2b S (restOf q) (xiR S q)) = Real.sqrt n * (a2 S n * mRy S q) * mR S q := by
  have hy' : 0 < mRy S q := lt_of_le_of_ne (rms_nonneg _) hy.symm
  have : k2b S (restOf q) (xiR S q) = fun j => Real.sqrt n * (a2 S n * mRy S q) * jB S (thJ0 S q) (q.1 j) :=
    funext (k2b_restOf S hS hn q hsu hy)
  rw [this, rms_smul, abs_of_pos (mul_pos (Real.sqrt_pos.2 (Nat.cast_pos.2 hn)) (mul_pos (a2_pos S hS hn) hy'))]
  rfl

private lemma reg_of_ne (hS : Hyp S) (hn : 0 < n) (q : JRows d n × IRows n) (hsu : mSu S q ≠ 0) (hy : mRy S q ≠ 0)
    (hb : rms (k2b S (restOf q) (xiR S q)) ≠ 0) : Reg S q :=
  ⟨hsu, hy, fun h => hb (by rw [rms_k2b S hS hn q hsu hy, h, mul_zero])⟩

private lemma uR_eq (hS : Hyp S) (hn : 0 < n) (q : JRows d n × IRows n) (h : Reg S q) (j : Fin n) :
    uR S q j = jU' S (sg S q) (thJ1 S q) (q.1 j) := by
  have hy' : 0 < mRy S q := lt_of_le_of_ne (rms_nonneg _) h.y.symm
  have hc : 0 < Real.sqrt n * (a2 S n * mRy S q) :=
    mul_pos (Real.sqrt_pos.2 (Nat.cast_pos.2 hn)) (mul_pos (a2_pos S hS hn) hy')
  show S.φ (k2h0 S (restOf q) j - sg S q * S.lamK (k2b S (restOf q) (xiR S q) j / rms (k2b S (restOf q) (xiR S q)))) = _
  rw [k2h0_restOf, k2b_restOf S hS hn q h.su h.y, rms_k2b S hS hn q h.su h.y, mul_div_mul_left _ _ hc.ne']
  simp [jU', thJ1, thJ0, jB, div_eq_inv_mul]

private lemma uR_eq' (hS : Hyp S) (hn : 0 < n) (q : JRows d n × IRows n) (h : Reg S q) (j : Fin n) :
    uR S q j = jU' S (sg S q) (thJ S (sg S q) q) (q.1 j) := by
  rw [uR_eq S hS hn q h]
  simp [jU', thJ1, thJ, jB]

private lemma sum_hidU_uR (hS : Hyp S) (hn : 0 < n) (q : JRows d n × IRows n) (h : Reg S q) :
    ∑ l, hidU S 0 (xstar 2) (restOf q) l * uR S q l = Real.sqrt n * mAlpha S (sg S q) q * mSu S q := by
  have hsn : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 (Nat.cast_pos.2 hn)).ne'
  have hn2 : (n : ℝ) = Real.sqrt n ^ 2 := (Real.sq_sqrt (Nat.cast_nonneg n)).symm
  have hn0 : (n : ℝ) ≠ 0 := (Nat.cast_pos.2 hn).ne'
  rw [sum_hidU_mul S q h.su]
  simp only [uR_eq S hS hn q h, mAlpha]
  generalize Real.sqrt n = s at *
  rw [hn2] at hn0 ⊢
  field_simp

private lemma vR_eq (hS : Hyp S) (hn : 0 < n) (q : JRows d n × IRows n) (h : Reg S q) (j : Fin n) :
    vR S q j = jV S (sg S q) (thJ S (sg S q) q) (q.1 j) := by
  have hsn : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 (Nat.cast_pos.2 hn)).ne'
  unfold vR
  rw [sum_hidU_uR S hS hn q h, hidU_restOf S q h.su, uR_eq' S hS hn q h]
  have h3 : thJ S (sg S q) q 3 = mAlpha S (sg S q) q := rfl
  simp only [jV, h3]
  have := h.su
  field_simp

private lemma vR_fun (hS : Hyp S) (hn : 0 < n) (q : JRows d n × IRows n) (h : Reg S q) :
    vR S q = fun j => jV S (sg S q) (thJ S (sg S q) q) (q.1 j) :=
  funext (vR_eq S hS hn q h)

private lemma sqrt_sum_vR (hS : Hyp S) (hn : 0 < n) (q : JRows d n × IRows n) (h : Reg S q) :
    Real.sqrt (∑ j, vR S q j ^ 2) = Real.sqrt n * mRv S (sg S q) q := by
  rw [← sqrt_mul_rms, vR_fun S hS hn q h]
  rfl

private lemma sum_eta_vR (hS : Hyp S) (hn : 0 < n) (q : JRows d n × IRows n) (h : Reg S q) :
    ∑ j, etaR q j * vR S q j = n * mBeta S (sg S q) q := by
  have hn0 : (n : ℝ) ≠ 0 := (Nat.cast_pos.2 hn).ne'
  rw [vR_fun S hS hn q h, mBeta]
  field_simp

private lemma unitDir_Y (hS : Hyp S) (hn : 0 < n) (q : JRows d n × IRows n) (h : Reg S q) (l : Fin n) :
    unitDir (k2Y S (restOf q) (gR q)) l = mY S q l / mRy S q / Real.sqrt n := by
  have ha := (a2_pos S hS hn).ne'
  have hsn : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 (Nat.cast_pos.2 hn)).ne'
  have := h.y
  rw [unitDir_eq (by rw [rms_k2Y S hS hn q h.su]; exact mul_ne_zero ha h.y), k2Y_restOf S hn q h.su,
    rms_k2Y S hS hn q h.su]
  field_simp

private lemma sum_unitDir_Y_zeta (hS : Hyp S) (hn : 0 < n) (q : JRows d n × IRows n) (h : Reg S q) :
    ∑ l, unitDir (k2Y S (restOf q) (gR q)) l * zetaR q l = Real.sqrt n * mM S q := by
  have hsn : 0 < Real.sqrt n := Real.sqrt_pos.2 (Nat.cast_pos.2 hn)
  have hn0 : (n : ℝ) ≠ 0 := (Nat.cast_pos.2 hn).ne'
  have hsq : Real.sqrt n * Real.sqrt n = n := Real.mul_self_sqrt (Nat.cast_nonneg n)
  have h1 : ∑ l, unitDir (k2Y S (restOf q) (gR q)) l * zetaR q l =
      (∑ l, mY S q l / mRy S q * q.2 l 2) / Real.sqrt n := by
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [unitDir_Y S hS hn q h]
    simp only [zetaR]
    ring
  rw [h1, mM]
  field_simp
  rw [sq, hsq]

private lemma wR_eq (hS : Hyp S) (hn : 0 < n) (q : JRows d n × IRows n) (h : Reg S q) (i : Fin n) :
    (n : ℝ) ^ xstar 2 (hidL (0 : Fin (2 - 1)), .sigma) *
      ((∑ l, hidU S 0 (xstar 2) (restOf q) l * uR S q l) * gR q i +
        lawVec (unitDir (k2Y S (restOf q) (gR q))) (etaR q) (vR S q) (zetaR q) i) =
    mAlpha S (sg S q) q * mSu S q * q.2 i 0 +
      (mBeta S (sg S q) q - mRv S (sg S q) q * mM S q) * (mY S q i / mRy S q) + mRv S (sg S q) q * q.2 i 2 := by
  have hsn : Real.sqrt n ≠ 0 := (Real.sqrt_pos.2 (Nat.cast_pos.2 hn)).ne'
  have hn2 : (n : ℝ) = Real.sqrt n ^ 2 := (Real.sq_sqrt (Nat.cast_nonneg n)).symm
  unfold lawVec
  rw [sum_hidU_uR S hS hn q h, sum_eta_vR S hS hn q h, sqrt_sum_vR S hS hn q h,
    sum_unitDir_Y_zeta S hS hn q h, unitDir_Y S hS hn q h i, rpow_hid]
  have := h.y
  generalize Real.sqrt n = s at *
  rw [hn2]
  field_simp
  ring

private lemma k2Y_div (hS : Hyp S) (hn : 0 < n) (q : JRows d n × IRows n) (h : Reg S q) (i : Fin n) :
    k2Y S (restOf q) (gR q) i / rms (k2Y S (restOf q) (gR q)) = mY S q i / mRy S q := by
  rw [k2Y_restOf S hn q h.su, rms_k2Y S hS hn q h.su, mul_div_mul_left _ _ (a2_pos S hS hn).ne']

private lemma iT_eq (σ : ℝ) (q : JRows d n × IRows n) (i : Fin n) :
    iT S (thI S σ q) (q.2 i) = mY S q i / mRy S q := by
  have h0 : thI S σ q 0 = mSu S q := rfl
  have h4 : thI S σ q 4 = 1 / mRy S q := rfl
  simp only [iT, h0, h4, mY]
  ring

private lemma k2F_eq (hS : Hyp S) (hn : 0 < n) (q : JRows d n × IRows n) (h : Reg S q) :
    k2F S (restOf q) (gR q) (xiR S q) = mF S (sg S q) q := by
  funext t
  unfold k2F mF
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  have hu : S.φ (k2h0' S (restOf q) (gR q) (xiR S q) j) = uR S q j := rfl
  rw [hu, uR_eq' S hS hn q h, rms_hidIn_restOf, hidIn_restOf]
  congr 2
  show _ * _ * (S.φ (hRowK S (q.1 j)) / mSu S q) = _
  ring

private lemma k2h1'_eq (hS : Hyp S) (hn : 0 < n) (q : JRows d n × IRows n) (h : Reg S q) (i : Fin n) :
    k2h1' S (k2Of S q) i = iH1' S (thI S (sg S q) q) (mF S (sg S q) q) (q.2 i) := by
  have h0 : thI S (sg S q) q 0 = mSu S q := rfl
  have h1 : thI S (sg S q) q 1 = mAlpha S (sg S q) q := rfl
  have h2 : thI S (sg S q) q 2 = mBeta S (sg S q) q - mRv S (sg S q) q * mM S q := rfl
  have h3 : thI S (sg S q) q 3 = mRv S (sg S q) q := rfl
  have e := wR_eq S hS hn q h i
  show S.c (hidL 0, .sigma) * (n : ℝ) ^ xstar 2 (hidL 0, .sigma) *
    ((∑ l, hidU S 0 (xstar 2) (restOf q) l * uR S q l) * gR q i +
      lawVec (unitDir (k2Y S (restOf q) (gR q))) (etaR q) (vR S q) (zetaR q) i) -
    S.c (hidL 0, .mu) * k2F S (restOf q) (gR q) (xiR S q)
      (k2Y S (restOf q) (gR q) i / rms (k2Y S (restOf q) (gR q))) = _
  rw [k2Y_div S hS hn q h, k2F_eq S hS hn q h, mul_assoc, e]
  simp only [iH1', iT_eq, h0, h1, h2, h3]

private lemma reg_of_ok (hS : Hyp S) (hn : 0 < n) (q : JRows d n × IRows n) (hq : k2Of S q ∉ k2Bad S) : Reg S q := by
  rw [k2Of_eq] at hq
  simp only [k2Bad, Set.mem_ofPred_eq, not_or] at hq
  obtain ⟨h1, h2, h3, -, -⟩ := hq
  have hsu : mSu S q ≠ 0 := by rwa [← rms_hidIn_restOf]
  have hy : mRy S q ≠ 0 := fun hz => h2 (by rw [rms_k2Y S hS hn q hsu, hz, mul_zero])
  exact reg_of_ne S hS hn q hsu hy h3

end Helpers

/-- Off the bad set, the coherence of the rows' tuple is the i-row average at the sign of ℓ'(f₀). -/
lemma k2coh_of (hS : Hyp S) (hn : 0 < n) (q : JRows d n × IRows n) (hq : k2Of S q ∉ k2Bad S) :
    k2coh S (k2Of S q) = mCoh S (k2sgn S (k2Of S q).1.1.1 (k2Of S q).1.1.2) q := by
  have h := reg_of_ok S hS hn q hq
  unfold k2coh mCoh
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  show q.2 i 1 * (S.φ (k2h1' S (k2Of S q) i) - S.φ (k2h1 S (restOf q) (gR q) i)) =
    psiC2 S (thI S (sg S q) q) (mF S (sg S q) q) (q.2 i)
  rw [k2h1'_eq S hS hn q h, k2h1_restOf S hn q h.su]
  rfl

lemma k2out_of (hS : Hyp S) (hn : 0 < n) (q : JRows d n × IRows n) (hq : k2Of S q ∉ k2Bad S) :
    k2out S (k2Of S q) = mOut S (k2sgn S (k2Of S q).1.1.1 (k2Of S q).1.1.2) q := by
  have h := reg_of_ok S hS hn q hq
  have hr1 : rms (S.φ ∘ k2h1 S (restOf q) (gR q)) = mR1 S q := by
    unfold mR1
    congr 1
    funext i
    exact congrArg S.φ (k2h1_restOf S hn q h.su i)
  have hs : ∑ i, S.dnK (S.φ (k2h1 S (restOf q) (gR q) i) / rms (S.φ ∘ k2h1 S (restOf q) (gR q))) *
      S.φ (k2h1' S (k2Of S q) i) = ∑ i, psiO2 S (thI S (sg S q) q) (mF S (sg S q) q) (q.2 i) := by
    refine Finset.sum_congr rfl fun i _ => ?_
    have h0 : thI S (sg S q) q 0 = mSu S q := rfl
    have h5 : thI S (sg S q) q 5 = 1 / mR1 S q := rfl
    rw [k2h1'_eq S hS hn q h, k2h1_restOf S hn q h.su, hr1, psiO2, h0, h5, div_eq_mul_one_div]
  unfold k2out mOut
  rw [k2coh_of S hS hn q hq]
  exact congrArg (fun T : ℝ => S.c (Fin.last 2, .sigma) * mCoh S (sg S q) q -
    S.c (Fin.last 2, .mu) * sg S q * (T / n)) hs

lemma k2sgn_of (hS : Hyp S) (q : JRows d n × IRows n) (hq : k2Of S q ∉ k2Bad S) :
    k2sgn S (k2Of S q).1.1.1 (k2Of S q).1.1.2 = 1 ∨ k2sgn S (k2Of S q).1.1.1 (k2Of S q).1.1.2 = -1 := by
  rw [k2Of_eq] at hq
  simp only [k2Bad, Set.mem_ofPred_eq, not_or] at hq
  obtain ⟨-, -, -, hl, -⟩ := hq
  rcases Real.sign_apply_eq_of_ne_zero _ hl with h | h
  · exact Or.inr h
  · exact Or.inl h

end Model

end TensorEngine.Soundness
