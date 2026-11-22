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
    ∀ (θ : ℕ → Ω → Fin S → ℝ) (c : Ω → Fin S → ℝ), (∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 (c ω))) →
    ∀ᵐ ω ∂μ, ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      Tendsto (fun n => empirical u o q f (θ n ω) (X n ω)) atTop (𝓝 (C.limit f (c ω)))
  sharedInProb : ∀ {Ω : Type w} [MeasurableSpace Ω] {μ : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw M V n),
    (∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n)) →
    ∀ (θ : ℕ → Ω → Fin S → ℝ) (c : Ω → Fin S → ℝ), Measurable c →
    CvP (fun _ => μ) (fun n ω => ‖θ n ω - c ω‖) 0 →
    ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      CvP (fun _ => μ) (fun n ω => empirical u o q f (θ n ω) (X n ω) - C.limit f (c ω)) 0

def MuLimit.{w} {T : ℕ} (u : Routine M V S B) (o : Outputs M V S B) (q : Selection M V S T D) : Prop :=
  Nonempty (Encoding (selected u o q)) ∧ ∀ C : Encoding (selected u o q), ReadoutLaw.{w} u o q C

/-- Shared random scalar initialization on the given space [eqn:scalar_param_init, TP4b:2263]. -/
theorem random_scalar_mu_limit {T : ℕ} (u : Routine M V S B) (o : Outputs M V S B)
    (ho : ∀ b, (o b).kernels SmoothKernel) (q : Selection M V S T D) (C : Encoding (selected u o q))
    {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw M V n)
    (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n))
    (θ : ℕ → Ω → Fin S → ℝ) (c : Ω → Fin S → ℝ)
    (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 (c ω))) :
    ∀ᵐ ω ∂μ, ∀ (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      Tendsto (fun n => empirical u o q f (θ n ω) (X n ω)) atTop (𝓝 (C.limit f (c ω))) := by
  sorry

/-- Convergence in probability to a measurable random center on the given space [eqn:scalar_param_init]. -/
theorem random_scalar_mu_limit_in_probability {T : ℕ} (u : Routine M V S B) (o : Outputs M V S B)
    (ho : ∀ b, (o b).kernels SmoothKernel) (q : Selection M V S T D) (C : Encoding (selected u o q))
    {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw M V n)
    (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n))
    (θ : ℕ → Ω → Fin S → ℝ) (c : Ω → Fin S → ℝ)
    (hθ : CvP (fun _ => μ) (fun n ω => ‖θ n ω - c ω‖) 0)
    (f : (Fin D → ℝ) → ℝ) (L : ℝ) (p : ℕ) (hf : PseudoLipschitz f L p) (hc : Measurable c) :
    CvP (fun _ => μ) (fun n ω => empirical u o q f (θ n ω) (X n ω) - C.limit f (c ω)) 0 := by
  sorry

/-- Gaussian μ-limit for a representable architecture [thm:mulimit_anyarch, TP4b:2198-2252,2284-2327]. -/
theorem architecture_mu_limit.{w} {T : ℕ} (u : Routine M V S B) (hu : u.Regular)
    (o : Outputs M V S B) (ho : ∀ b, (o b).kernels SmoothKernel)
    (q : Selection M V S T D) (hq : ∀ j, (q j).2.kernels KernelPL) : MuLimit.{w} u o q := by
  refine ⟨encode_family (es := selected u o q) (fun j => encode_row _ (subst_regular
    (assignments_regular u hu o ho (q j).1.val).1 _ (hq j))), fun C => ⟨?_, ?_, ?_⟩⟩
  · intro Ω _ μ X hX θ c hθ f L p hf
    simpa only [empirical_eq u o ho q C, Encoding.limit] using
      nexort_in_probability C.prog (f := C.test f) (selection_pl C.slot hf) hX hθ
  · intro Ω _ μ X hX θ c hθ
    exact random_scalar_mu_limit u o ho q C X hX θ c hθ
  · intro Ω _ μ X hX θ c hc hθ f L p hf
    exact random_scalar_mu_limit_in_probability u o ho q C X hX θ c hθ f L p hf hc

/-- Coordinate tests on a common event give joint convergence of the actual finite logits. -/
theorem ReadoutLaw.predictions_ae.{w} {T : ℕ} {u : Routine M V S B} {o : Outputs M V S B}
    {q : Selection M V S T D} {C : Encoding (selected u o q)} (h : ReadoutLaw.{w} u o q C)
    {Ω : Type w} [MeasurableSpace Ω] {μ : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw M V n)
    (hX : ∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n))
    (θ : ℕ → Ω → Fin S → ℝ) (c : Ω → Fin S → ℝ)
    (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 (c ω))) :
    ∀ᵐ ω ∂μ, Tendsto (fun n j => (q j).2.mean (run u o (initial (θ n ω) (X n ω)) (q j).1.val).1)
      atTop (𝓝 (fun j => C.limit (fun z => z j) (c ω))) := by
  filter_upwards [h.ae X hX θ c hθ] with ω hω
  exact tendsto_pi_nhds.2 fun j => hω (fun z => z j) 1 0 (Programs.pseudoLipschitz_coord j)

/-- A fixed sequence of finite test sets gives one event for the entire prediction trajectory [TP4b:2198-2206]. -/
theorem prediction_trajectory_ae.{w} (u : Routine M V S B) (hu : u.Regular)
    (o : Outputs M V S B) (ho : ∀ b, (o b).kernels SmoothKernel)
    (test : ℕ → Fin D → Row M V S) (ht : ∀ t j, (test t j).kernels KernelPL) :
    let q := fun (t : ℕ) (j : Fin D) => (Fin.last t, test t j)
    ∃ C : (t : ℕ) → Encoding (selected u o (q t)),
      ∀ {Ω : Type w} [MeasurableSpace Ω] {μ : Measure Ω} (X : ∀ n, Ω → PrimitiveDraw M V n),
      (∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n)) →
      ∀ (θ : ℕ → Ω → Fin S → ℝ) (c : Ω → Fin S → ℝ), (∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 (c ω))) →
      ∀ᵐ ω ∂μ, ∀ t, Tendsto (fun n j => (test t j).mean (run u o (initial (θ n ω) (X n ω)) t).1)
        atTop (𝓝 (fun j => (C t).limit (fun z => z j) (c ω))) := by
  let q (t : ℕ) : Selection M V S t D := fun j => (Fin.last t, test t j)
  have laws (t : ℕ) : MuLimit.{w} u o (q t) := architecture_mu_limit u hu o ho (q t) (ht t)
  let C (t : ℕ) := Classical.choice (laws t).1
  refine ⟨C, ?_⟩
  intro Ω _ μ X hX θ c hθ
  exact ae_all_iff.2 fun t => ((laws t).2 (C t)).predictions_ae X hX θ c hθ

end TensorEngine.Programs.Mu
