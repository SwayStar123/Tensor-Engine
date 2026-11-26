"""Square BP-like Tensor Programs with Gaussian initial rows and moment feedback."""
from .core import Claim, claim_exports

AREA = "BPLikePlus"
LEAN_IMPORTS = (
    "TensorEngine.Proofs.Programs.BPLikePlus.Square",
    "TensorEngine.Proofs.Programs.BPLikePlus.SquareWitness",
)
LEAN_OPENS = ("MeasureTheory", "scoped MatrixOrder")
EXTRA_THEOREMS = ("Programs.IV.bplikeFeedback_of_signed",)

NETSOR_BPLIKE_PLUS_MASTER_AS = Claim(
    name="netsor_bplike_plus_master_as",
    used_by="No rule consumes this claim",
    statement=(
        "Corrected square BP-like NETSOR⊤⁺ (TP2 [F:270-294], erratum 9a#22). Gaussian initial rows admit nonzero "
        "means and singular covariance, with centered readouts independent of the other inputs. Assumes: at "
        "every width, flipping the readouts at fixed matrices and recomputing the moments on the executed run "
        "almost surely fixes forward inputs and negates transposed inputs. With jointly pseudo-Lipschitz input "
        "and moment maps and no rank hypothesis, the G-row limit is Gaussian with TP2's extended covariance. "
        "Each computed moment tends to its recursive expectation. Pseudo-Lipschitz row tests, jointly pseudo-Lipschitz tests of the row "
        "and computed moments, and the moments themselves have O(n⁻²) bad-event probabilities and converge "
        "almost surely under every coupling. External parameters, initial scalars and the general "
        "polynomially bounded test class are outside its scope."
    ),
    terms=(),
    lean_identity="""
∀ {M d : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ)
  (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ) (K : ℕ)
  (ro : Fin d → Bool), S.PosSemidef →
  (∀ i, ro i = true → μ i = 0) → (∀ i j, ro i ≠ ro j → S i j = 0) →
  Programs.IV.JointPLV φ → Programs.IV.JointPLV ψ → Programs.IV.BPLikeFeedback mat tr σ φ ψ μ S ro K →
  let α := Programs.IV.momLimV mat tr σ φ ψ μ (CFC.sqrt S) K
  let G := Programs.IV.gvarsV mat tr σ φ ψ
  ∃ cov : Matrix (Fin (d + K)) (Fin (d + K)) ℝ,
    Programs.IV.ExtendedCovariance mat tr σ φ μ S K α cov ∧
    (∀ b (hb : b ≤ K), α b = ∫ u, ψ b (fun j => α j) (Programs.IV.rowPrefix hb u)
      ∂(Programs.IV.ivRow (Fin.append μ 0) cov)) ∧
    (∀ (f : (Fin (d + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p →
      Rate.CvI.{0} Rate.InvSqRate (fun n => Programs.IV.ivLaw M n μ S)
        (fun n q => (∑ j, f (Fin.append (q.1 j) (G n q.1 K q.2 j))) / n)
        (∫ u, f u ∂(Programs.IV.ivRow (Fin.append μ 0) cov))) ∧
    (∀ (f : (Fin K → ℝ) → (Fin (d + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ),
      Limits.PseudoLipschitz (fun w : Fin (K + (d + K)) → ℝ =>
        f (fun b => w (Fin.castAdd (d + K) b)) (fun i => w (Fin.natAdd K i))) L p →
      Rate.CvI.{0} Rate.InvSqRate (fun n => Programs.IV.ivLaw M n μ S)
        (fun n q => (∑ j, f (fun b => Programs.IV.momV ψ q.1 (G n q.1 K q.2) b)
          (Fin.append (q.1 j) (G n q.1 K q.2 j))) / n)
        (∫ u, f (fun b => α b) u ∂(Programs.IV.ivRow (Fin.append μ 0) cov))) ∧
    (∀ b ≤ K, Rate.CvI.{0} Rate.InvSqRate (fun n => Programs.IV.ivLaw M n μ S)
      (fun n q => Programs.IV.momV ψ q.1 (G n q.1 K q.2) b) (α b)) ∧
    ∀ {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω)
      (q : ∀ n, Ω → (Fin n → Fin d → ℝ) × (Programs.Idx M n → ℝ)),
      (∀ n, Measurable (q n)) → (∀ n, P.map (q n) = Programs.IV.ivLaw M n μ S) →
      (∀ (f : (Fin (d + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ), Limits.PseudoLipschitz f L p →
        ∀ᵐ ω ∂P, Filter.Tendsto (fun n => (∑ j, f (Fin.append ((q n ω).1 j)
          (G n (q n ω).1 K (q n ω).2 j))) / n) Filter.atTop
          (nhds (∫ u, f u ∂(Programs.IV.ivRow (Fin.append μ 0) cov)))) ∧
      (∀ (f : (Fin K → ℝ) → (Fin (d + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ),
        Limits.PseudoLipschitz (fun w : Fin (K + (d + K)) → ℝ =>
          f (fun b => w (Fin.castAdd (d + K) b)) (fun i => w (Fin.natAdd K i))) L p →
        ∀ᵐ ω ∂P, Filter.Tendsto (fun n =>
          let V := (q n ω).1
          let g := G n V K (q n ω).2
          (∑ j, f (fun b => Programs.IV.momV ψ V g b) (Fin.append (V j) (g j))) / n) Filter.atTop
          (nhds (∫ u, f (fun b => α b) u ∂(Programs.IV.ivRow (Fin.append μ 0) cov)))) ∧
      ∀ᵐ ω ∂P, ∀ b ≤ K, Filter.Tendsto
        (fun n => Programs.IV.momV ψ (q n ω).1 (G n (q n ω).1 K (q n ω).2) b)
        Filter.atTop (nhds (α b))
""",
)

NETSOR_BPLIKE_PLUS_WITNESS = Claim(
    name="netsor_bplike_plus_witness",
    used_by="Witness for netsor_bplike_plus_master_as",
    statement=(
        "With independent input coordinates x ~ N(1,1) and v ~ N(0,1), compute g₀ = Wx, θ = mean(x²), "
        "and g₁ = Wᵀ((1+θ) v g₀). Flipping v fixes the forward input and negates the transpose input at every "
        "width. The output variances are 2 and 18. The executed θ and mean(g₁²) converge to 2 and 18 "
        "with O(n⁻²) bad-event probabilities."
    ),
    terms=(),
    lean_identity="""
let mat : ℕ → Fin 1 := fun _ => 0
let σ : ℕ → ℝ := fun _ => 1
let tr := Programs.IV.SquareWitness.tr
let φ := Programs.IV.SquareWitness.φ
let ψ := Programs.IV.SquareWitness.ψ
let μ := Programs.IV.SquareWitness.μ
let S : Matrix (Fin 2) (Fin 2) ℝ := 1
let α := Programs.IV.momLimV mat tr σ φ ψ μ (CFC.sqrt S) 2
let moment := fun n (q : (Fin n → Fin 2 → ℝ) × (Programs.Idx 1 n → ℝ)) =>
  Programs.IV.momV ψ q.1 (Programs.IV.gvarsV mat tr σ φ ψ n q.1 2 q.2)
Programs.IV.JointPLV φ ∧ Programs.IV.JointPLV ψ ∧
Programs.IV.BPLikeFeedback mat tr σ φ ψ μ S Programs.IV.SquareWitness.ro 2 ∧
φ 1 ![1] ![1, 1, 1] ≠ φ 1 ![2] ![1, 1, 1] ∧
(∃ K : Matrix (Fin 4) (Fin 4) ℝ, Programs.IV.ExtendedCovariance mat tr σ φ μ S 2 α K ∧
  K 2 2 = 2 ∧ K 3 3 = 18) ∧
α 0 = 2 ∧ α 2 = 18 ∧
Rate.CvI.{0} Rate.InvSqRate (fun n => Programs.IV.ivLaw 1 n μ S) (fun n q => moment n q 0) 2 ∧
Rate.CvI.{0} Rate.InvSqRate (fun n => Programs.IV.ivLaw 1 n μ S) (fun n q => moment n q 2) 18
""",
)

CLAIMS = (NETSOR_BPLIKE_PLUS_MASTER_AS, NETSOR_BPLIKE_PLUS_WITNESS)

__all__ = claim_exports(globals())
