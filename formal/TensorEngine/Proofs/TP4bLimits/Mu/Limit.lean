import TensorEngine.Proofs.TP4bLimits.Mu.Correctness
import TensorEngine.Proofs.TP4bLimits.Mu.Regularity

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Mu

open OuterAS
open Limits (PseudoLipschitz)

variable {M V S B D : ℕ}

abbrev Selection (M V S T D : ℕ) := Fin D → Fin (T+1) × Row M V S

def selected {T : ℕ} (u : Routine M V S B) (o : Outputs M V S B) (q : Selection M V S T D)
    (j : Fin D) : Row M V S := (assignments u o (q j).1.val).1.subst (q j).2

def empirical {T n : ℕ} (u : Routine M V S B) (o : Outputs M V S B) (q : Selection M V S T D)
    (f : (Fin D → ℝ) → ℝ) (c : Fin S → ℝ) (x : PrimitiveDraw M V n) : ℝ :=
  (∑ i, f (fun j => (q j).2.eval (run u o (initial c x) (q j).1.val).1 i)) / n

def Encoding.test {es : Fin D → Row M V S} (C : Encoding es) (f : (Fin D → ℝ) → ℝ)
    (z : Fin (C.length + C.length) → ℝ) : ℝ := f (fun j => z (C.slot j))

def Encoding.limit {es : Fin D → Row M V S} (C : Encoding es) (f : (Fin D → ℝ) → ℝ)
    (c : Fin S → ℝ) : ℝ := C.prog.encoded.ketAvg (C.test f) c

theorem selection_pl {k : ℕ} (slot : Fin D → Fin k) {f : (Fin D → ℝ) → ℝ}
    {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) :
    PseudoLipschitz (fun z => f (fun j => z (slot j))) |L| p := by
  sorry

theorem empirical_selected {T n : ℕ} (u : Routine M V S B) (o : Outputs M V S B)
    (ho : ∀ b, (o b).kernels SmoothKernel) (q : Selection M V S T D)
    (f : (Fin D → ℝ) → ℝ) (c : Fin S → ℝ) (x : PrimitiveDraw M V n) :
    empirical u o q f c x = (∑ i, f (fun j => (selected u o q j).eval (initial c x) i)) / n := by
  unfold empirical
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  apply congrArg f
  funext j
  exact (subst_eval (assignments_correct u o ho (initial c x) i.pos (q j).1.val).1 (q j).2 i).symm

theorem empirical_eq {T n : ℕ} (u : Routine M V S B) (o : Outputs M V S B)
    (ho : ∀ b, (o b).kernels SmoothKernel) (q : Selection M V S T D) (C : Encoding (selected u o q))
    (f : (Fin D → ℝ) → ℝ) (c : Fin S → ℝ) (x : PrimitiveDraw M V n) :
    empirical u o q f c x = C.prog.avg (C.test f) c x := by
  simp only [empirical_selected u o ho, PrimitiveProgram.avg, Encoding.test, C.correct]

/-- One compiled assignment gives the limit for every test and every supplied Gaussian realization. -/
structure ReadoutLaw.{w} {T : ℕ} (u : Routine M V S B) (o : Outputs M V S B)
    (q : Selection M V S T D) (C : Encoding (selected u o q)) : Prop where
  inProb : ∀ {Ω : ℕ → Type w} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    (X : ∀ n, Ω n → PrimitiveDraw M V n), (∀ n, MeasurePreserving (X n) (μ n) (primitiveLaw M V n)) →
    ∀ (θ : ∀ n, Ω n → Fin S → ℝ) (c : Fin S → ℝ), (∀ s, CvP μ (fun n ω => θ n ω s) (c s)) →
    ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
    CvP μ (fun n ω => empirical u o q f (θ n ω) (X n ω)) (C.limit f c)
  ae : ∀ {Ω : Type w} [MeasurableSpace Ω] {μ : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw M V n),
    (∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n)) →
    ∀ (θ : ℕ → Ω → Fin S → ℝ) (c : Fin S → ℝ), (∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 c)) →
    ∀ᵐ ω ∂μ, ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
    Tendsto (fun n => empirical u o q f (θ n ω) (X n ω)) atTop (𝓝 (C.limit f c))

def MuLimit.{w} {T : ℕ} (u : Routine M V S B) (o : Outputs M V S B) (q : Selection M V S T D) : Prop :=
  ∃ C : Encoding (selected u o q), ReadoutLaw.{w} u o q C

/-- Gaussian μ-limit for a representable architecture [thm:mulimit_anyarch, TP4b:2198-2252,2284-2327]. -/
theorem architecture_mu_limit.{w} {T : ℕ} (u : Routine M V S B) (hu : u.Regular)
    (o : Outputs M V S B) (ho : ∀ b, (o b).kernels SmoothKernel)
    (q : Selection M V S T D) (hq : ∀ j, (q j).2.kernels KernelPL) : MuLimit.{w} u o q := by
  obtain ⟨C⟩ := encode_family (es := selected u o q) (fun j => encode_row _ (subst_regular
    (assignments_regular u hu o ho (q j).1.val).1 _ (hq j)))
  refine ⟨C, ?_, ?_⟩
  · intro Ω _ μ X hX θ c hθ f L p hf
    simpa only [empirical_eq u o ho q C, Encoding.limit] using
      nexort_in_probability C.prog (f := C.test f) (selection_pl C.slot hf) hX hθ
  · intro Ω _ μ X hX θ c hθ
    filter_upwards [nexort_ae C.prog C.length hX hθ] with ω hω
    intro f L p hf
    simpa only [empirical_eq u o ho q C, Encoding.limit] using hω (C.test f) |L| p (selection_pl C.slot hf)

/-- Shared random scalar initialization on the given space [eqn:scalar_param_init, TP4b:2263]. -/
theorem random_scalar_mu_limit {T : ℕ} (u : Routine M V S B) (o : Outputs M V S B)
    (ho : ∀ b, (o b).kernels SmoothKernel) (q : Selection M V S T D) (C : Encoding (selected u o q))
    {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw M V n)
    (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n))
    (θ : ℕ → Ω → Fin S → ℝ) (c : Ω → Fin S → ℝ)
    (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 (c ω)))
    (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ) (hf : PseudoLipschitz f L p) :
    ∀ᵐ ω ∂μ, Tendsto (fun n => empirical u o q f (θ n ω) (X n ω)) atTop (𝓝 (C.limit f (c ω))) := by
  sorry

/-- A shared Gaussian scalar gives a random limit also in probability [eqn:scalar_param_init]. -/
theorem random_scalar_mu_limit_in_probability {T : ℕ} (u : Routine M V S B) (o : Outputs M V S B)
    (ho : ∀ b, (o b).kernels SmoothKernel) (q : Selection M V S T D) (C : Encoding (selected u o q))
    {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw M V n)
    (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n))
    (θ : ℕ → Ω → Fin S → ℝ) (c : Ω → Fin S → ℝ)
    (hθ : CvP (fun _ => μ) (fun n ω => ‖θ n ω - c ω‖) 0)
    (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ) (hf : PseudoLipschitz f L p) (hc : Measurable c) :
    CvP (fun _ => μ) (fun n ω => empirical u o q f (θ n ω) (X n ω) - C.limit f (c ω)) 0 := by
  sorry

end TensorEngine.Programs.Mu
