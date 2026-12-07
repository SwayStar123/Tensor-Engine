/- The test classes of the induction (P76 §5 and §6; gap G5a).

   The invariant is stated for the Borel tests of a class T (`PrefixInvariant`). The induction step needs: T contains
   the constants, the coordinates and the inputs and is closed under sums and products (the seeds (5.10), (6.8)), its
   Borel members are μ_k-integrable, the smoothed test F_* of a member is a member, it is closed under composition with
   norm-nonincreasing maps between lengths (masks and f ↦ f(·, 0)), and a member at k + 1 has moment
   envelopes of every order and Lipschitz envelopes in T on every parameter box ((4.13)–(4.14), (6.11)–(6.14);
   `Envelope`).
   Polynomially bounded functions (Theorem A, `polyClass`) and controlled functions without transposes (Theorem B,
   `ctrlClass`) form such classes. -/
import TensorEngine.Proofs.Programs.Measurable.SmoothStar
import TensorEngine.Proofs.Programs.Measurable.ACZero

open Finset MeasureTheory ProbabilityTheory
open scoped RealInnerProductSpace

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

/-- Order-r moment and Lipschitz envelopes H, L of f at k + 1 on the box ‖a‖ ≤ B, s ∈ [s₀, S] (P76 (4.13)–(4.14)). -/
def Envelope {k : ℕ} {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (v : (Fin k → ℝ) → E)
    (f : (Fin (k + 1) → ℝ) → ℝ) (r : ℕ) (B s₀ S : ℝ) (H L : (Fin k → ℝ) → ℝ) : Prop :=
  ∀ u a s, ‖a‖ ≤ B → s₀ ≤ s → s ≤ S →
    MemLp (fun z => f (Fin.snoc (α := fun _ => ℝ) u (⟪a, v u⟫ + s * z))) r (gaussianReal 0 1) ∧
    ∫ z, |f (Fin.snoc (α := fun _ => ℝ) u (⟪a, v u⟫ + s * z))| ^ r ∂gaussianReal 0 1 ≤ H u ∧
    ∀ a' s', ‖a'‖ ≤ B → s₀ ≤ s' → s' ≤ S →
      |smoothK (fun u y => f (Fin.snoc (α := fun _ => ℝ) u y)) v a s u
        - smoothK (fun u y => f (Fin.snoc (α := fun _ => ℝ) u y)) v a' s' u| ≤ L u * (‖a - a'‖ + |s - s'|)

/-- Envelopes at m(u) are envelopes at u when f(m(u), y) = f(u, y) and v(m(u)) = v(u). -/
lemma Envelope.comp {k : ℕ} {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {v : (Fin k → ℝ) → E}
    {f : (Fin (k + 1) → ℝ) → ℝ} {r : ℕ} {B s₀ S : ℝ} {H L : (Fin k → ℝ) → ℝ} (h : Envelope v f r B s₀ S H L)
    (m : (Fin k → ℝ) → Fin k → ℝ)
    (hf : ∀ u y, f (Fin.snoc (α := fun _ => ℝ) (m u) y) = f (Fin.snoc (α := fun _ => ℝ) u y))
    (hv : ∀ u, v (m u) = v u) : Envelope v f r B s₀ S (fun u => H (m u)) fun u => L (m u) :=
  fun u a s ha hs hsS => by
    obtain ⟨h1, h2, h3⟩ := h (m u) a s ha hs hsS
    simp only [hf, hv] at h1 h2
    exact ⟨h1, h2, fun a' s' ha' hs' hs'S => by simpa only [smoothK, hf, hv] using h3 a' s' ha' hs' hs'S⟩

/-- A Borel g with |g| ≤ C|b|, b continuous with ∫|b|^r dN(0, 1) < ∞, is in L^r(N(0, 1)). -/
lemma memLp_of_abs_le {g b : ℝ → ℝ} (hg : Measurable g) (hb : Continuous b) {C : ℝ} {r : ℕ}
    (hi : Integrable (fun x => |b x| ^ r) (gaussianReal 0 1)) (h : ∀ x, |g x| ≤ C * |b x|) :
    MemLp g r (gaussianReal 0 1) := by
  rcases Nat.eq_zero_or_pos r with rfl | hr
  · rw [Nat.cast_zero, memLp_zero_iff_aestronglyMeasurable]
    exact hg.aestronglyMeasurable
  have hm : MemLp b r (gaussianReal 0 1) := by
    refine (integrable_norm_rpow_iff hb.aestronglyMeasurable (Nat.cast_ne_zero.2 hr.ne')
      (ENNReal.natCast_ne_top r)).1 (hi.congr ?_)
    refine Filter.Eventually.of_forall fun x => ?_
    show |b x| ^ r = ‖b x‖ ^ (r : ENNReal).toReal
    rw [Real.norm_eq_abs, ENNReal.toReal_natCast, Real.rpow_natCast]
  exact hm.of_le_mul hg.aestronglyMeasurable (Filter.Eventually.of_forall fun x => by
    simpa only [Real.norm_eq_abs] using h x)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (θ : ℕ → ℝ)

/-- A class T of tests closed enough for the induction step. -/
structure TestClass (T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop) : Prop where
  const_mem : ∀ {k} (c : ℝ), T k fun _ => c
  add_mem : ∀ {k f g}, T k f → T k g → T k fun u => f u + g u
  mul_mem : ∀ {k f g}, T k f → T k g → T k fun u => f u * g u
  eg_mem : ∀ {k} (j : ℕ), T k fun u => eg u j
  inp_mem : ∀ {k} (a : ℕ), T k (inp σ φ k a)
  integrable : ∀ {k f}, Measurable f → T k f → Integrable f (limLaw mat tr σ φ θ k)
  smoothStar_mem : ∀ {k f}, Measurable f → T (k + 1) f → T k (smoothStar mat tr σ φ θ (limLaw mat tr σ φ θ k) f)
  comp_mem : ∀ {k m f}, T m f → ∀ r : (Fin k → ℝ) → Fin m → ℝ, (∀ u, ‖r u‖ ≤ ‖u‖) → T k fun u => f (r u)
  envelope : ∀ {k f}, Measurable f → T (k + 1) f → ∀ (r : ℕ) (B s₀ S : ℝ), 0 < s₀ →
    ∃ H L, Measurable H ∧ T k H ∧ Measurable L ∧ T k L ∧ (∀ u, 0 ≤ L u) ∧
      Envelope (regVec mat tr σ φ (limLaw mat tr σ φ θ k)) f r B s₀ S H L

namespace TestClass

variable {mat tr σ φ θ} {T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop} (hT : TestClass mat tr σ φ θ T) {k : ℕ}
include hT

lemma sum_mem {ι : Type*} (S : Finset ι) {F : ι → (Fin k → ℝ) → ℝ} (hF : ∀ j ∈ S, T k (F j)) :
    T k fun u => ∑ j ∈ S, F j u := by
  classical
  induction S using Finset.induction_on with
  | empty => simpa using hT.const_mem (k := k) 0
  | insert a S ha ih =>
    simp_rw [sum_insert ha]
    exact hT.add_mem (hF a (mem_insert_self a S)) (ih fun j hj => hF j (mem_insert_of_mem hj))

lemma pow_mem {f : (Fin k → ℝ) → ℝ} (hf : T k f) (q : ℕ) : T k fun u => f u ^ q := by
  induction q with
  | zero => simpa using hT.const_mem (k := k) 1
  | succ q ih => simpa [pow_succ] using hT.mul_mem ih hf

lemma sub_mem {f g : (Fin k → ℝ) → ℝ} (hf : T k f) (hg : T k g) : T k fun u => f u - g u := by
  simpa [sub_eq_add_neg] using hT.add_mem hf (hT.mul_mem (hT.const_mem (-1)) hg)

lemma resStar_mem (ν : Measure (Fin k → ℝ)) : T k (resStar mat tr σ φ ν) :=
  hT.sub_mem (hT.inp_mem k) (hT.sum_mem _ fun j _ => hT.mul_mem (hT.const_mem _) (hT.inp_mem j))

variable (hφm : ∀ a, Measurable (φ a))
include hφm

lemma memLp_inp (a : ℕ) : MemLp (inp σ φ k a) 2 (limLaw mat tr σ φ θ k) :=
  (memLp_two_iff_integrable_sq (measurable_inp hφm k a).aestronglyMeasurable).2
    (hT.integrable ((measurable_inp hφm k a).pow_const 2)
      (by simpa [sq] using hT.mul_mem (hT.inp_mem a) (hT.inp_mem a)))

lemma integrable_resStar_sq :
    Integrable (fun u => resStar mat tr σ φ (limLaw mat tr σ φ θ k) u ^ 2) (limLaw mat tr σ φ θ k) :=
  hT.integrable ((measurable_resStar hφm).pow_const 2) (hT.pow_mem (hT.resStar_mem _) 2)

/-- (2.4) for a Borel test of the class: μ_(k+1) f = μ_k F_*. -/
lemma integral_limLaw_succ {f : (Fin (k + 1) → ℝ) → ℝ} (hf : Measurable f) (hfT : T (k + 1) f) :
    ∫ y, f y ∂(limLaw mat tr σ φ θ (k + 1)) =
      ∫ u, smoothStar mat tr σ φ θ (limLaw mat tr σ φ θ k) f u ∂(limLaw mat tr σ φ θ k) :=
  Programs.Measurable.integral_limLaw_succ hφm hf (hT.integrable hf hfT)

end TestClass

end TensorEngine.Programs.Measurable
