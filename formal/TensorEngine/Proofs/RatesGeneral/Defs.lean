/- Definitions the RatesGeneral claims are stated about: the explicit constants of the non-asymptotic NETSOR⊤+
   master theorem (`Programs.GenX`, the program object of `netsor_moment_master_theorem`). No proofs here.

   Two calculi carry the constants, each a closed-form recursion over program data:
   * tail constants `RC` (A, B) of a quantitative convergence in probability (`CvR`): P(|X_n − c| ≥ t) ≤
     A/(n t²) + B/n for every n ≥ 1 and t > 0 (Chebyshev, so the dependence on a failure probability δ is 1/δ);
   * regularity constants `QC` (L, p, g) of a function F(θ, e) of a parameter θ (within distance 1 of θ₀) and a
     Gaussian row e (`QPL`): growth L (1 + ‖e‖)^g and Lipschitz modulus L (1 + ‖e‖ + ‖e'‖)^p in (θ, e).
   The row map (`GenX.stG`) gets `qSt`; the empirical parameters (`GenX.thetaHatG`) get `rPar`; the test averages
   `rTest`; the limit parameters are bounded by `thBd`. Program data: σ, joint pseudo-Lipschitz constants and
   degrees of the input and moment nonlinearities (`JointPLc`), a lower bound lam on every limit pivot, and a bound
   Θ on the limit parameters. Every sum is bounded by the number of instructions, every class by the worst case. -/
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

/-- Running maximum f 0 ⊔ ... ⊔ f k. -/
def upTo (f : ℕ → ℝ) : ℕ → ℝ
  | 0 => f 0
  | k + 1 => max (upTo f k) (f (k + 1))

/-- Running maximum (natural numbers). -/
def upToN (f : ℕ → ℕ) : ℕ → ℕ
  | 0 => f 0
  | k + 1 => max (upToN f k) (f (k + 1))

/-- f(m; u) (m, u ∈ ℝ^a) is pseudo-Lipschitz jointly in (m, u) with constant L a and degree p a, and |f(0; 0)| ≤ L a,
    for every a ≤ K. -/
def JointPLc (f : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (L : ℕ → ℝ) (p : ℕ → ℕ) (K : ℕ) : Prop :=
  ∀ a ≤ K, Limits.PseudoLipschitz (fun v : Fin (a + a) → ℝ =>
      f a (fun b => v (Fin.castAdd a b)) (fun c => v (Fin.natAdd a c))) (L a) (p a) ∧ |f a 0 0| ≤ L a

/-! ### The row map: constants of every state coordinate, stage by stage -/

section Row

variable (σ : ℕ → ℝ) (Lφ : ℕ → ℝ) (pφ : ℕ → ℕ) (Θ : ℝ)

/-- The answer coordinate a_s (s ≤ k) from state constants x (`GenX.aRow`). -/
def qRowA (k : ℕ) (x : QC) : QC := qAdd qCoord (qSum k (qMul (qPar Θ) x))

/-- The revealed column γ_s (`GenX.gamRow`). -/
def qRowGam (k : ℕ) (x : QC) : QC :=
  qMul (qPar Θ) (qAdd (qMul (qPar Θ) (qRowA Θ k x)) (qSum k (qMul (qPar Θ) x)))

/-- The new G-var coordinate (`GenX.newG`). -/
def qNewG (k : ℕ) (x : QC) : QC :=
  qAdd (qAdd (qSum k (qMul (qPar Θ) (qRowGam Θ k x))) (qMul (qPar Θ) (qRowA Θ k x))) (qSum k (qMul (qPar Θ) x))

/-- An input x̃^a (a ≤ k) read from the state, the moments from the parameters (`GenX.inpM`). -/
def qInp (k : ℕ) (x : QC) : QC :=
  qSmul (upTo (fun a => |σ a|) k) (qComp (upTo Lφ k) (upToN pφ k) (qMax (qPar Θ) x))

/-- The new direction coordinate (`GenX.newD`). -/
def qNewD (k : ℕ) (x : QC) : QC := qMul (qPar Θ) (qAdd (qInp σ Lφ pφ Θ k x) (qSum k (qMul (qPar Θ) x)))

/-- Constants of every coordinate of the stage-k row map `GenX.stG k θ e`, for θ within 1 of θ*_k. -/
def qSt : ℕ → QC
  | 0 => ⟨0, 0, 0⟩
  | k + 1 => qMax (qSt k) (qMax (qNewG Θ k (qSt k)) (qNewD σ Lφ pφ Θ k (qSt k)))

variable (Lψ : ℕ → ℝ) (pψ : ℕ → ℕ)

/-- Constants of every row function averaged at stage k: the Gram integrands x̃^a x̃^b, the Ż integrands
    a_t x̃^k and a_t dir_u, the h integrand dir_t e_k, the moment ψ_k. -/
def qAvg (k : ℕ) : QC :=
  qMax (qMul (qInp σ Lφ pφ Θ k (qSt σ Lφ pφ Θ k)) (qInp σ Lφ pφ Θ k (qSt σ Lφ pφ Θ k)))
    (qMax (qMul (qRowA Θ k (qSt σ Lφ pφ Θ k)) (qInp σ Lφ pφ Θ k (qSt σ Lφ pφ Θ k)))
      (qMax (qMul (qRowA Θ k (qSt σ Lφ pφ Θ k)) (qSt σ Lφ pφ Θ k))
        (qMax (qMul (qSt σ Lφ pφ Θ k) qCoord)
          (qComp (Lψ k) (pψ k) (qMax (qPar Θ) (qSt σ Lφ pφ Θ k))))))

/-- A bound on |∫ F(θ*_k, ξ)| for the row functions of `qAvg`. -/
def iBd (k : ℕ) : ℝ := (qAvg σ Lφ pφ Θ Lψ pψ k).L * gm k (qAvg σ Lφ pφ Θ Lψ pψ k).g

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

variable (σ : ℕ → ℝ) (Lφ : ℕ → ℝ) (pφ : ℕ → ℕ) (Lψ : ℕ → ℝ) (pψ : ℕ → ℕ) (lam Θ : ℝ)

/-- Tail constants of a new parameter row's averages at stage k (Gram entries, h, the Ż averages, the moment). -/
def rAvg (R : RC) (k : ℕ) : RC := rLLN (k + 1) (qAvg σ Lφ pφ Θ Lψ pψ k) R

/-- Tail constants of ‖θ̂_k − θ*_k‖ (`GenX.thetaHatG` vs `GenX.thetaStarG`, sup norm over every entry). -/
def rPar : ℕ → RC
  | 0 => ⟨0, 0⟩
  | k + 1 => rScale ((k + 1) * (k + 1) * 5) (rMax (rPar k)
      (rMax (rAvg σ Lφ pφ Lψ pψ Θ (rPar k) k)
        (rMax (rChol (rAvg σ Lφ pφ Lψ pψ Θ (rPar k) k) lam Θ (k + 1))
          (rMax (rAdd (rAvg σ Lφ pφ Lψ pψ Θ (rPar k) k)
              (rSum k (rMul (rChol (rAvg σ Lφ pφ Lψ pψ Θ (rPar k) k) lam Θ (k + 1))
                (rAvg σ Lφ pφ Lψ pψ Θ (rPar k) k) Θ (iBd σ Lφ pφ Θ Lψ pψ k))))
            (rInv (rChol (rAvg σ Lφ pφ Lψ pψ Θ (rPar k) k) lam Θ (k + 1)) lam)))))

/-- Tail constants of a test average (1/n) Σ_i f(g^0_i, ..., g^(K-1)_i), f pseudo-Lipschitz (Lf, pf), |f 0| ≤ Lf. -/
def rTest (K : ℕ) (Lf : ℝ) (pf : ℕ) : RC :=
  rLLN K (qComp Lf pf (qSt σ Lφ pφ Θ K)) (rPar σ Lφ pφ Lψ pψ lam Θ K)

/-- Tail constants of the last moment m_K (a function of all K G-vars and the earlier moments). -/
def rMomTop (K : ℕ) : RC :=
  rLLN K (qComp (Lψ K) (pψ K) (qMax (qPar Θ) (qSt σ Lφ pφ Θ K))) (rPar σ Lφ pφ Lψ pψ lam Θ K)

/-- A bound on every entry of the limit parameters θ*_k: |L*| ≤ √Γ*_kk ≤ 1 + I, |λ*| ≤ 1/lam,
    |c*| ≤ I + k (1 + I) I, |m*| ≤ I, h* = 0 (I = `iBd` at the bound of the earlier stages). -/
def thBd : ℕ → ℝ
  | 0 => 0
  | k + 1 => max (thBd k) (max lam⁻¹
      ((1 + iBd σ Lφ pφ (thBd k) Lψ pψ k) * (1 + k * iBd σ Lφ pφ (thBd k) Lψ pψ k)))

end Par

/-! ### The program of T μP SGD steps (`GenX.tPhi`, `GenX.tPsi`): joint pseudo-Lipschitz constants

  κ bounds the Lipschitz constants of act, act' and ℓ' and their values at 0. Mirrors the recursions `GenX.h1F`,
  `GenX.h2F`, `GenX.vF`, `GenX.d2F` (sums over at most T earlier steps). Products such as act'(h) g need no
  boundedness of act'. -/

section Train

variable (κ η : ℝ) (T : ℕ)

/-- g ∘ F for g κ-Lipschitz with |g 0| ≤ κ. -/
def qLip (x : QC) : QC := qComp κ 0 x

/-- h1_t (`GenX.h1F`), cumulative over the steps. -/
def tH1 : ℕ → QC
  | 0 => qCoord
  | t + 1 => qMax (tH1 t) (qAdd (tH1 t) (qMul (qSmul η (qAdd qCoord (qSmul η (qSum T
      (qMul qCoord (qLip κ (tH1 t))))))) (qLip κ (tH1 t))))

/-- v_t (`GenX.vF`) from the constants x of h2_s, s < t. -/
def tV (x : QC) : QC := qAdd qCoord (qSmul η (qSum T (qMul (qLip κ qCoord) (qLip κ x))))

/-- h2_t (`GenX.h2F`), cumulative over the steps. -/
def tH2 : ℕ → QC
  | 0 => qCoord
  | t + 1 => qMax (tH2 t) (qAdd qCoord (qSmul η (qSum T (qMul qCoord
      (qMul (qMul (qLip κ qCoord) (tV κ η T (tH2 t))) (qLip κ (tH2 t)))))))

/-- δh2_t (`GenX.d2F`), t ≤ T. -/
def tD2 : QC := qMul (qMul (qLip κ qCoord) (tV κ η T (tH2 κ η T T))) (qLip κ (tH2 κ η T T))

/-- Joint constants of every input `GenX.tPhi … a` (a ≤ `GenX.tK T`; a = tK T reads h1_(T+1)). -/
def tPhiC : QC := qMax ⟨1, 0, 0⟩ (qMax (qLip κ (tH1 κ η T (T + 1))) (tD2 κ η T))

/-- Joint constants of every moment `GenX.tPsi … a` (a ≤ `GenX.tK T`; a = tK T reads h1_(T+1)). -/
def tPsiC : QC :=
  qMax (qMul (qLip κ (tH1 κ η T (T + 1))) (qLip κ (tH1 κ η T (T + 1))))
    (qMax (qMul (tV κ η T (tH2 κ η T T)) (qLip κ (tH2 κ η T T))) (qMul (tD2 κ η T) (tD2 κ η T)))

end Train

end TensorEngine.RatesGen
