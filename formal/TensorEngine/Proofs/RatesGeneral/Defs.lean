/- Definitions the RatesGeneral claims are stated about: the explicit constants of the non-asymptotic NETSOR⊤+
   master theorem (`Programs.GenX`, the program object of `netsor_moment_master_theorem`). No proofs here.

   Two calculi carry the constants, each a closed-form recursion over program data:
   * tail constants `RC` (A, B) of a quantitative convergence in probability (`CvR`): P(|X_n − c| ≥ t) ≤
     A/(n t²) + B/n for every n ≥ 1 and t > 0 (Chebyshev, so the dependence on a failure probability δ is 1/δ);
   * regularity constants `QC` (L, p, g) of a function F(θ, e) of a parameter θ (within distance 1 of θ₀) and a
     Gaussian row e (`QPL`): growth L (1 + ‖e‖)^g and Lipschitz modulus L (1 + ‖e‖ + ‖e'‖)^p in (θ, e).
   The row map (`GenX.stG`) gets `qSt`; the empirical parameters (`GenX.thetaHatG`) get `rPar`; the test averages
   `rTest`; the limit parameters are bounded by `thBd`. Program data: σ, the regularity constants of the input and
   moment nonlinearities with the moments as parameter (`PhiReg`), a lower bound lam on every limit pivot, a bound
   Θ on the limit parameters and the largest class size (`cMax`). The constants are uniform over instructions. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Limits.Defs

open MeasureTheory

noncomputable section

namespace TensorEngine.RatesGen

/-! ### Quantitative convergence in probability -/

/-- Tail constants (A, B). -/
structure RC where
  A : ℝ
  B : ℝ

/-- X_n → c with tail constants r: P(|X_n − c| ≥ t) ≤ r.A / (n t²) + r.B / n for every n ≥ 1 and t > 0. -/
def CvR {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (μ : ∀ n, Measure (Ω n)) (X : ∀ n, Ω n → ℝ) (c : ℝ)
    (r : RC) : Prop :=
  ∀ n : ℕ, 1 ≤ n → ∀ t : ℝ, 0 < t → μ n {ω | t ≤ |X n ω - c|} ≤ ENNReal.ofReal (r.A / (n * t ^ 2) + r.B / n)

/-- X + Y or X − Y. -/
def rAdd (x y : RC) : RC := ⟨4 * (x.A + y.A), x.B + y.B⟩

/-- A sum of m terms, each with tail constants x. -/
def rSum (m : ℕ) (x : RC) : RC := ⟨(m : ℝ) ^ 3 * x.A, m * x.B⟩

/-- X Y, the limits bounded by |c| ≤ Cb (of X) and |d| ≤ Db (of Y). -/
def rMul (x y : RC) (Cb Db : ℝ) : RC := ⟨4 * (x.A * (1 + Db) ^ 2 + y.A * Cb ^ 2), x.B + 2 * y.B + y.A⟩

/-- X⁻¹, the limit c with |c| ≥ lam > 0. -/
def rInv (x : RC) (lam : ℝ) : RC := ⟨4 * x.A / lam ^ 4, 4 * x.A / lam ^ 2 + 2 * x.B⟩

/-- √X, the limit c with √c ≥ lam > 0 (|√x − √c| ≤ |x − c| / √c for every real x). -/
def rSqrt (x : RC) (lam : ℝ) : RC := ⟨x.A / lam ^ 2, x.B⟩

/-- Entrywise maximum (constants valid for both). -/
def rMax (x y : RC) : RC := ⟨max x.A y.A, max x.B y.B⟩

/-- The sup norm of m entries, each with tail constants x (union bound). -/
def rScale (m : ℕ) (x : RC) : RC := ⟨m * x.A, m * x.B⟩

/-! ### Regularity in (parameter, row) -/

/-- Regularity constants: L, the Lipschitz degree p, the growth degree g. -/
structure QC where
  L : ℝ
  p : ℕ
  g : ℕ

/-- F is regular with constants c for parameters within distance 1 of θ₀: |F θ e| ≤ c.L (1 + ‖e‖)^c.g and
    |F θ e − F θ' e'| ≤ c.L (1 + ‖e‖ + ‖e'‖)^c.p (‖θ − θ'‖ + ‖e − e'‖) (sup norms). -/
def QPL {Θ : Type*} [SeminormedAddCommGroup Θ] {m : ℕ} (F : Θ → (Fin m → ℝ) → ℝ) (θ₀ : Θ) (c : QC) : Prop :=
  (∀ θ e, ‖θ - θ₀‖ ≤ 1 → |F θ e| ≤ c.L * (1 + ‖e‖) ^ c.g) ∧
  ∀ θ θ' e e', ‖θ - θ₀‖ ≤ 1 → ‖θ' - θ₀‖ ≤ 1 →
    |F θ e - F θ' e'| ≤ c.L * (1 + ‖e‖ + ‖e'‖) ^ c.p * (‖θ - θ'‖ + ‖e - e'‖)

/-- A row coordinate e_j. -/
def qCoord : QC := ⟨1, 0, 1⟩

/-- A parameter coordinate, 1-Lipschitz in θ, bounded by Θ at θ₀. -/
def qPar (Θ : ℝ) : QC := ⟨Θ + 1, 0, 0⟩

def qAdd (x y : QC) : QC := ⟨x.L + y.L, max x.p y.p, max x.g y.g⟩

def qMul (x y : QC) : QC := ⟨2 * x.L * y.L, max (x.g + y.p) (y.g + x.p), x.g + y.g⟩

def qSum (m : ℕ) (x : QC) : QC := ⟨m * x.L, x.p, x.g⟩

def qSmul (c : ℝ) (x : QC) : QC := ⟨|c| * x.L, x.p, x.g⟩

def qMax (x y : QC) : QC := ⟨max x.L y.L, max x.p y.p, max x.g y.g⟩

/-- ψ ∘ (F_j)_j for ψ pseudo-Lipschitz with constant Lψ and degree pψ (`Limits.PseudoLipschitz`) and |ψ 0| ≤ Lψ,
    every component F_j with constants x. -/
def qComp (Lψ : ℝ) (pψ : ℕ) (x : QC) : QC := ⟨Lψ * (1 + 2 * x.L) ^ (pψ + 1), x.g * pψ + x.p, x.g * (pψ + 1)⟩

/-- A bound on E (1 + ‖ξ‖)^q, ξ ~ N(0, I_m) (sup norm): E|ξ_i|^q ≤ q! E e^|ξ_i| ≤ 4 q!. -/
def gm (m q : ℕ) : ℝ := 4 * ((m : ℝ) + 1) ^ (q + 1) * q.factorial

/-- Tail constants of a row average (1/n) Σ_i F(θ̂, e_i) (rows e_i iid N(0, I_m)) around ∫ F(θ*, ξ) dN(0, I_m), for
    F with constants c around θ* and ‖θ̂ − θ*‖ → 0 with tail constants R. -/
def rLLN (m : ℕ) (c : QC) (R : RC) : RC :=
  ⟨4 * c.L ^ 2 * (2 ^ c.p * gm m c.p + 1) ^ 2 * R.A + 4 * c.L ^ 2 * gm m (2 * c.g),
   R.A + 2 * R.B + 4 ^ c.p * gm m (2 * c.p)⟩

/-- Tail constants of a Gram-Schmidt pivot √((1/n) Σ_i R(θ̂, e_i)²) around √(E R(θ*, ξ)²) = L* (rows iid N(0, I_m)),
    for R with constants c around θ*, ‖θ̂ − θ*‖ with tail constants R0, and L* = 0 or L* ≥ lam: the triangle
    inequality in ℓ²(rows) (perturbation term; ‖(1 + 2‖e‖)^p‖² averaged on a Chebyshev event) plus, when L* ≥ lam,
    |avg R*² − E R*²| / lam (exact iid variance ≤ E R*⁴). At L* = 0, R(θ*, ·) ≡ 0, so the second term vanishes. -/
def rDiag (m : ℕ) (c : QC) (R0 : RC) (lam : ℝ) : RC :=
  ⟨4 * c.L ^ 2 * (4 ^ c.p * gm m (2 * c.p) + 1) * R0.A + 4 * c.L ^ 4 * gm m (4 * c.g) / lam ^ 2,
   R0.A + 2 * R0.B + 16 ^ c.p * gm m (4 * c.p)⟩

/-- Running maximum f 0 ⊔ ... ⊔ f k. -/
def upTo (f : ℕ → ℝ) : ℕ → ℝ
  | 0 => f 0
  | k + 1 => max (upTo f k) (f (k + 1))

/-- ψ(m, F) for ψ regular in the moments m (the parameter: a 1-Lipschitz image of θ) and in the row (`QPL` with
    constants c, `PhiReg`), every row component F_j with constants x. -/
def qCompQ (c x : QC) : QC := ⟨c.L * (1 + 2 * x.L) ^ max (c.p + 1) c.g, x.g * c.p + x.p, x.g * c.g⟩

/-- g ∘ F for g κ-Lipschitz and bounded by κ (growth degree 0). -/
def qBdd (κ : ℝ) (x : QC) : QC := ⟨κ * (1 + x.L), x.p, 0⟩

/-- Running maximum c 0 ⊔ ... ⊔ c k. -/
def qUpTo (c : ℕ → QC) : ℕ → QC
  | 0 => c 0
  | k + 1 => qMax (qUpTo c k) (c (k + 1))

/-- Union bound over two families of events. -/
def rUnion (x y : RC) : RC := ⟨x.A + y.A, x.B + y.B⟩

/-- A bound on |∫ F(θ*, ξ) dN(0, I_m)| for F with constants c (growth). -/
def iBd (m : ℕ) (c : QC) : ℝ := c.L * gm m c.g

/-- The largest number of uses of one class among the first K instructions (class map cl). -/
def cMax {N : ℕ} (cl : ℕ → Fin N) (K : ℕ) : ℕ :=
  (Finset.range K).sup fun k => ((Finset.range K).filter fun u => cl u = cl k).card

/-- f_a(m; u) is regular (`QPL`) in the moments m ∈ ℝ^a, as the parameter, within distance 1 of every m₀ with
    ‖m₀‖ ≤ Θ, and in the row u, with constants c a, for every a ≤ K. -/
def PhiReg (f : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (c : ℕ → QC) (Θ : ℝ) (K : ℕ) : Prop :=
  ∀ a ≤ K, ∀ m₀ : Fin a → ℝ, ‖m₀‖ ≤ Θ → QPL (fun m u => f a m u) m₀ (c a)

/-- The quantitative nondegeneracy of one use with limit pivot p: p ≥ lam if its matrix is used again (`reused`, its
    inverse pivot enters the row map), else p = 0 or p ≥ lam. -/
def PivotOK (lam p : ℝ) (reused : Prop) : Prop := (reused → lam ≤ p) ∧ (p = 0 ∨ lam ≤ p)

/-- The width from which P(X ∉ [x*/F², F² x*]) ≤ δ follows from tail constants r (x* > 0, F > 1): the smaller
    deviation x*(1 − F⁻²) has probability at most (r.A / (x*(1 − F⁻²))² + r.B) / n. -/
def widthMin (r : RC) (xs F δ : ℝ) : ℝ := (r.A / (xs * (1 - 1 / F ^ 2)) ^ 2 + r.B) / δ

/-! ### The row map: constants of every state coordinate, stage by stage

  cm bounds the number of uses of a class (`cMax`): every sum of `GenX.aRow`, `gamRow`, `newG`, `newD` runs over the
  earlier uses of one class, so it has at most min k cm nonzero terms. -/

section Row

variable (σ : ℕ → ℝ) (cφ : ℕ → QC) (Θ : ℝ) (cm : ℕ)

/-- The answer coordinate a_s (s ≤ k) from state constants x (`GenX.aRow`). -/
def qRowA (k : ℕ) (x : QC) : QC := qAdd qCoord (qSum (min k cm) (qMul (qPar Θ) x))

/-- The revealed column γ_s (`GenX.gamRow`). -/
def qRowGam (k : ℕ) (x : QC) : QC :=
  qMul (qPar Θ) (qAdd (qMul (qPar Θ) (qRowA Θ cm k x)) (qSum (min k cm) (qMul (qPar Θ) x)))

/-- The new G-var coordinate (`GenX.newG`). -/
def qNewG (k : ℕ) (x : QC) : QC :=
  qAdd (qAdd (qSum (min k cm) (qMul (qPar Θ) (qRowGam Θ cm k x))) (qMul (qPar Θ) (qRowA Θ cm k x)))
    (qSum (min k cm) (qMul (qPar Θ) x))

/-- An input x̃^a (a ≤ k) read from the state, the moments from the parameters (`GenX.inpM`). -/
def qInp (k : ℕ) (x : QC) : QC := qSmul (upTo (fun a => |σ a|) k) (qCompQ (qUpTo cφ k) x)

/-- The Gram-Schmidt residual x̃^k − Σ_(u<k, same class) L_ku dir_u (`GenX.newD` without the factor λ_k). -/
def qRes (k : ℕ) (x : QC) : QC := qAdd (qInp σ cφ k x) (qSum (min k cm) (qMul (qPar Θ) x))

/-- The new direction coordinate (`GenX.newD`). -/
def qNewD (k : ℕ) (x : QC) : QC := qMul (qPar Θ) (qAdd (qInp σ cφ k x) (qSum (min k cm) (qMul (qPar Θ) x)))

/-- Constants of every coordinate of the stage-k row map `GenX.stG k θ e`, for θ within 1 of θ*_k. -/
def qSt : ℕ → QC
  | 0 => ⟨0, 0, 0⟩
  | k + 1 => qMax (qSt k) (qMax (qNewG Θ cm k (qSt k)) (qNewD σ cφ Θ cm k (qSt k)))

/-- The stage-k Gram integrands x̃^a x̃^b (a, b ≤ k). -/
def qGram (k : ℕ) : QC := qMul (qInp σ cφ k (qSt σ cφ Θ cm k)) (qInp σ cφ k (qSt σ cφ Θ cm k))

/-- The stage-k Ż integrands a_t x̃^k and a_t dir_u. -/
def qZd (k : ℕ) : QC :=
  qMax (qMul (qRowA Θ cm k (qSt σ cφ Θ cm k)) (qInp σ cφ k (qSt σ cφ Θ cm k)))
    (qMul (qRowA Θ cm k (qSt σ cφ Θ cm k)) (qSt σ cφ Θ cm k))

/-- The stage-k h integrand dir_t e_k (rows of length k + 1). -/
def qHs (k : ℕ) : QC := qMul (qSt σ cφ Θ cm k) qCoord

variable (cψ : ℕ → QC)

/-- The stage-k moment integrand ψ_k(m; z). -/
def qMom (k : ℕ) : QC := qCompQ (cψ k) (qSt σ cφ Θ cm k)

end Row

/-! ### The empirical parameters -/

/-- Tail constants of the Cholesky entries L̂_ab with b < j (`Programs.cholRec` of the empirical Gram matrix), every
    Gram entry with tail constants g, every limit pivot ≥ lam, every limit Cholesky entry bounded by Θ. -/
def rChol (g : RC) (lam Θ : ℝ) : ℕ → RC
  | 0 => ⟨0, 0⟩
  | j + 1 => rMax (rChol g lam Θ j)
      (rMax (rSqrt (rAdd g (rSum j (rMul (rChol g lam Θ j) (rChol g lam Θ j) Θ Θ))) lam)
        (rMul (rAdd g (rSum j (rMul (rChol g lam Θ j) (rChol g lam Θ j) Θ Θ)))
          (rInv (rSqrt (rAdd g (rSum j (rMul (rChol g lam Θ j) (rChol g lam Θ j) Θ Θ))) lam) lam)
          (Θ ^ 2) lam⁻¹))

section Par

variable (σ : ℕ → ℝ) (cφ cψ : ℕ → QC) (lam Θ : ℝ) (cm : ℕ)

/-- Tail constants of ‖θ̂_k − θ*_k‖ (`GenX.thetaHatG` vs `GenX.thetaStarG`, sup norm): the old entries, plus a union
    bound over the entries row k adds (at most min (k+1) cm Cholesky, h and Ż entries, one inverse pivot, one
    moment). Off-diagonal Cholesky entries and pivots ≥ lam: `rChol` to the class rank (depth min (k+1) cm); a
    last-use pivot (0 or ≥ lam): `rDiag` of the residual, its parameters the old ones and the off-diagonal row. -/
def rPar : ℕ → RC
  | 0 => ⟨0, 0⟩
  | k + 1 =>
    let R := rPar k
    let L := rChol (rLLN (k + 1) (qGram σ cφ Θ cm k) R) lam Θ (min (k + 1) cm)
    let D := rDiag (k + 1) (qRes σ cφ Θ cm k (qSt σ cφ Θ cm k)) (rUnion R (rScale (min k cm) L)) lam
    let z := rLLN (k + 1) (qZd σ cφ Θ cm k) R
    rUnion R (rUnion (rScale (min (k + 1) cm) (rUnion (rMax L D) (rUnion (rLLN (k + 1) (qHs σ cφ Θ cm k) R)
        (rAdd z (rSum (min k cm) (rMul L z Θ (iBd k (qZd σ cφ Θ cm k))))))))
      (rUnion (rInv L lam) (rLLN (k + 1) (qMom σ cφ Θ cm cψ k) R)))

/-- Tail constants of a test average (1/n) Σ_i f(g^0_i, ..., g^(K-1)_i), f pseudo-Lipschitz (Lf, pf), |f 0| ≤ Lf. -/
def rTest (K : ℕ) (Lf : ℝ) (pf : ℕ) : RC := rLLN K (qComp Lf pf (qSt σ cφ Θ cm K)) (rPar σ cφ cψ lam Θ cm K)

/-- Tail constants of the last moment m_K (a function of all K G-vars and the earlier moments). -/
def rMomTop (K : ℕ) : RC := rLLN K (qMom σ cφ Θ cm cψ K) (rPar σ cφ cψ lam Θ cm K)

/-- Tail constants of every moment m_b, b ≤ K. -/
def rMom (K : ℕ) : RC := rMax (rPar σ cφ cψ lam Θ cm K) (rMomTop σ cφ cψ lam Θ cm K)

end Par

section Bound

variable (σ : ℕ → ℝ) (cφ cψ : ℝ → ℕ → QC) (lam : ℝ) (cm : ℕ)

/-- A bound on every entry of the limit parameters θ*_k, the regularity constants cφ Θ, cψ Θ valid for moments
    bounded by Θ: |L*| ≤ √Γ*_kk ≤ √I_gram, |λ*| ≤ 1/lam, |c*| ≤ I_Ż (1 + cm √I_gram), |m*| ≤ I_mom, h* = 0 (the I
    from `iBd` at the bound of the earlier stages). -/
def thBd : ℕ → ℝ
  | 0 => 0
  | k + 1 =>
    let Θ := thBd k
    let Ig := iBd k (qGram σ (cφ Θ) Θ cm k)
    max Θ (max lam⁻¹ (max (Real.sqrt Ig) (max (iBd k (qZd σ (cφ Θ) Θ cm k) * (1 + cm * Real.sqrt Ig))
      (iBd k (qMom σ (cφ Θ) Θ cm (cψ Θ) k)))))

end Bound

/-! ### The program of T μP SGD steps (`GenX.tPhi`, `GenX.tPsi`): regularity constants

  κ bounds the Lipschitz constants of act, act' and ℓ', |act 0|, |ℓ' 0| and sup |act'| (act' bounded, as for tanh,
  gelu, silu: with an unbounded act' the growth degree doubles at every step). The moments are the parameter,
  bounded by Θ (`PhiReg`). Mirrors `GenX.h1F`, `GenX.h2F`, `GenX.vF`, `GenX.d2F` (sums over at most T steps). -/

section Train

variable (κ η Θ : ℝ) (T : ℕ)

/-- g ∘ F for g κ-Lipschitz with |g 0| ≤ κ. -/
def qLip (x : QC) : QC := qComp κ 0 x

/-- h1_t (`GenX.h1F`), cumulative over the steps. -/
def tH1 : ℕ → QC
  | 0 => qCoord
  | t + 1 => qMax (tH1 t) (qAdd (tH1 t) (qMul (qSmul η (qAdd qCoord (qSmul η (qSum T
      (qMul (qPar Θ) (qLip κ (tH1 t))))))) (qBdd κ (tH1 t))))

/-- v_t (`GenX.vF`) from the constants x of h2_s, s < t. -/
def tV (x : QC) : QC := qAdd qCoord (qSmul η (qSum T (qMul (qLip κ (qPar Θ)) (qLip κ x))))

/-- h2_t (`GenX.h2F`), cumulative over the steps. -/
def tH2 : ℕ → QC
  | 0 => qCoord
  | t + 1 => qMax (tH2 t) (qAdd qCoord (qSmul η (qSum T (qMul (qPar Θ)
      (qMul (qMul (qLip κ (qPar Θ)) (tV κ η Θ T (tH2 t))) (qBdd κ (tH2 t)))))))

/-- δh2_t (`GenX.d2F`), t ≤ T. -/
def tD2 : QC := qMul (qMul (qLip κ (qPar Θ)) (tV κ η Θ T (tH2 κ η Θ T T))) (qBdd κ (tH2 κ η Θ T T))

/-- Constants of every input `GenX.tPhi … a` (a ≤ `GenX.tK T`; a = tK T reads h1_(T+1)). -/
def tPhiC : QC := qMax ⟨1, 0, 0⟩ (qMax (qLip κ (tH1 κ η Θ T (T + 1))) (tD2 κ η Θ T))

/-- Constants of every moment `GenX.tPsi … a` (a ≤ `GenX.tK T`; a = tK T reads h1_(T+1)). -/
def tPsiC : QC :=
  qMax (qMul (qLip κ (tH1 κ η Θ T (T + 1))) (qLip κ (tH1 κ η Θ T (T + 1))))
    (qMax (qMul (tV κ η Θ T (tH2 κ η Θ T T)) (qLip κ (tH2 κ η Θ T T))) (qMul (tD2 κ η Θ T) (tD2 κ η Θ T)))

end Train

end TensorEngine.RatesGen
