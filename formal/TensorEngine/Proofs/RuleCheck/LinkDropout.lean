/- The link from the proven dropout claims to the per-op theorems' `hid` hypotheses (`PerOpDropout.lean`): the
   hypothesis is discharged by the proven `dropout_forward_identity_holds` / `dropout_noise_identity_holds` (area
   Dropout) at every N, for a family of probability spaces, keep probabilities q(N) (the noise ratio r² = (1 - q)/q has
   the factor's scale), masks and inputs that meet the claims' own hypotheses. The statements are about the real second
   moments of the executed map y = m x / q.

   * `forward_dropout_of_claim`: E[(m x / q)²] has the scale the model computes for the forward;
   * `backward_dropout_of_claim`: the same with the output gradient g for x (the mask independent of g: the stated
     approximation of `primitives.dropout.MASK_INDEPENDENT_GRADIENT`, here a hypothesis);
   * `delta_dropout_noise_of_claim`: the op's own noise y_i - x_i, with no noise in its input, has the scale of
     claims.DROPOUT_NOISE (pairwise independent masks, a vector of nn(N) coordinates). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Dropout
import TensorEngine.Proofs.RuleCheck.PerOpDropout
import TensorEngine.Proofs.RuleCheck.ModelSpec

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

theorem dropout_ratio_nonneg {q : ℝ} (h0 : 0 < q) (h1 : q ≤ 1) : 0 ≤ (1 - q) / q :=
  div_nonneg (by linarith) h0.le

/-- `forward` of dropout, from claims.DROPOUT_FORWARD itself: for every N a probability space with a {0, 1}-valued mask
    of mean q(N) independent of the input x (in L²), the noise ratio² (1 - q)/q of the factor's scale and the input's
    mean square of the model's scale. Then the output's second moment E[(m x / q)²] has the scale the model computes. -/
theorem forward_dropout_of_claim (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "dropout") (x ρ : Exp)
    (rest : List Exp) (p : Option ParamScales) (ctx : Ctx) (hf : ctx.factor = some ρ) (s : Effects)
    (ts : List Exp) (s' : Effects) (h : (forwardPrim op (x :: rest) p ctx).run s = .ok (ts, s'))
    (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (q : ℝ → ℝ) (m xv : ∀ N, Ω N → ℝ) (hq0 : ∀ N, 0 < q N) (hq1 : ∀ N, q N ≤ 1)
    (hm : ∀ N, Measurable (m N)) (hxm : ∀ N, Measurable (xv N)) (hx2 : ∀ N, MemLp (xv N) 2)
    (h01 : ∀ N ω, m N ω = 0 ∨ m N ω = 1) (hmq : ∀ N, ∫ ω, m N ω = q N) (hind : ∀ N, IndepFun (m N) (xv N))
    (hxs : Upper A r (fun N => ∫ ω, (xv N ω) ^ 2) x) (hrs : Upper A r (fun N => (1 - q N) / q N) ρ) :
    ∃ mm, maxList ts = some mm ∧ Upper A r (fun N => ∫ ω, (m N ω * xv N ω / q N) ^ 2) mm := by
  refine forward_dropout_sound hr op hk x ρ rest p ctx hf s ts s' h _ (fun N => ∫ ω, (xv N ω) ^ 2)
    (fun N => (1 - q N) / q N) hxs hrs
    ⟨fun N _ => integral_nonneg fun ω => sq_nonneg _, fun N _ => dropout_ratio_nonneg (hq0 N) (hq1 N)⟩ (fun N hN => ?_)
  exact (dropout_forward_identity_holds (q N) (m N) (xv N) (hq0 N) (hq1 N) (hm N) (hxm N) (hx2 N) (h01 N) (hmq N)
    (hind N)).2.1

/-- `backward` of dropout, from the same identity with the output gradient g for x (the mask independent of g: a
    hypothesis, the approximation the primitive states). The rule's one entry is the max of the claim's two terms. -/
theorem backward_dropout_of_claim (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "dropout") (xs : List Exp)
    (g ρ : Exp) (p : Option ParamScales) (a : Assumptions) (s : Effects) (out : List (Option Exp)) (s' : Effects)
    (h : (backward op xs g p (some ρ) a).run s = .ok (out, s'))
    (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (q : ℝ → ℝ) (m gv : ∀ N, Ω N → ℝ) (hq0 : ∀ N, 0 < q N) (hq1 : ∀ N, q N ≤ 1)
    (hm : ∀ N, Measurable (m N)) (hgm : ∀ N, Measurable (gv N)) (hg2 : ∀ N, MemLp (gv N) 2)
    (h01 : ∀ N ω, m N ω = 0 ∨ m N ω = 1) (hmq : ∀ N, ∫ ω, m N ω = q N) (hind : ∀ N, IndepFun (m N) (gv N))
    (hgs : Upper A r (fun N => ∫ ω, (gv N ω) ^ 2) g) (hrs : Upper A r (fun N => (1 - q N) / q N) ρ) :
    ∃ mm, out = [some mm] ∧ Upper A r (fun N => ∫ ω, (m N ω * gv N ω / q N) ^ 2) mm := by
  refine backward_dropout_sound hr op hk xs g ρ p a s out s' h _ (fun N => ∫ ω, (gv N ω) ^ 2)
    (fun N => (1 - q N) / q N) hgs hrs
    ⟨fun N _ => integral_nonneg fun ω => sq_nonneg _, fun N _ => dropout_ratio_nonneg (hq0 N) (hq1 N)⟩ (fun N hN => ?_)
  exact (dropout_forward_identity_holds (q N) (m N) (gv N) (hq0 N) (hq1 N) (hm N) (hgm N) (hg2 N) (h01 N) (hmq N)
    (hind N)).2.1

/-- `delta` of dropout in its own noise channel with no noise on its input, from claims.DROPOUT_NOISE itself: the
    noise y_i - x_i = (m_i / q - 1) x_i of coordinate i (masks pairwise independent, mean q(N), the vector of masks
    independent of the input vector) has second moment r² E[x_i²], of the scale the model computes. -/
theorem delta_dropout_noise_of_claim (op : OpInfo) (hk : op.kind = "dropout") (ρ : Exp) (ctx : Ctx)
    (hf : ctx.factor = some ρ) (hown : dropoutNoiseChannel op = some ctx.channel) (x : Exp) (xr : List Exp)
    (dr : List (Option Exp)) (p : Option ParamScales) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (delta op (x :: xr) (none :: dr) p ctx).run s = .ok (ts, s'))
    (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (nn : ℝ → ℕ) (q : ℝ → ℝ) (m xv : ∀ N, Fin (nn N) → Ω N → ℝ) (i : ∀ N, Fin (nn N))
    (hq0 : ∀ N, 0 < q N) (hq1 : ∀ N, q N ≤ 1) (hm : ∀ N j, Measurable (m N j)) (hxm : ∀ N j, Measurable (xv N j))
    (hx2 : ∀ N j, MemLp (xv N j) 2) (h01 : ∀ N j ω, m N j ω = 0 ∨ m N j ω = 1) (hmq : ∀ N j, ∫ ω, m N j ω = q N)
    (hpair : ∀ N j j', j ≠ j' → IndepFun (m N j) (m N j'))
    (hind : ∀ N, IndepFun (fun ω j => m N j ω) (fun ω j => xv N j ω))
    (hxs : Upper A r (fun N => ∫ ω, (xv N (i N) ω) ^ 2) x) (hrs : Upper A r (fun N => (1 - q N) / q N) ρ) :
    UpperSum A r (fun N => ∫ ω, (m N (i N) ω * xv N (i N) ω / q N - xv N (i N) ω) ^ 2) ts := by
  refine upperSum_of_le (q := fun N => ∫ ω, (m N (i N) ω * xv N (i N) ω / q N - xv N (i N) ω) ^ 2)
    (q' := fun N => (1 + (1 - q N) / q N) * 0 + (1 - q N) / q N * ∫ ω, (xv N (i N) ω) ^ 2) ?_ 1 ?_ ?_
  · exact delta_dropout_noise_sound op hk ρ ctx hf hown x xr none dr p s ts s' h _ _ (fun _ => 0)
      (fun N => (1 - q N) / q N) hxs (fun N _ => rfl) hrs
      ⟨fun N _ => integral_nonneg fun ω => sq_nonneg _, fun N _ => le_refl _,
        fun N _ => dropout_ratio_nonneg (hq0 N) (hq1 N)⟩ 1 (fun N hN => (one_mul _).ge)
  · intro N hN
    have := (dropout_noise_identity_holds (nn N) (q N) (m N) (xv N) (hq0 N) (hq1 N) (hm N) (hxm N) (hx2 N) (h01 N)
      (hmq N) (hpair N) (hind N)).2.2.2 (i N)
    rw [this]; simp
  · intro N hN
    exact add_nonneg (by simp) (mul_nonneg (dropout_ratio_nonneg (hq0 N) (hq1 N)) (integral_nonneg fun ω => sq_nonneg _))

end TensorEngine.Rules
