/- P484 §4.2 and Lemma 4.1: parametrised Gaussian transitions, their evaluation at one parameter,
and one backward step. -/
import TensorEngine.Proofs.DyckTracking.KernelPOsc
import TensorEngine.Proofs.DyckTracking.Regular

open MeasureTheory ProbabilityTheory Real Filter

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback Programs.Measurable

variable {ι : Type} {k p d : ℕ} {ρ V S l : ι → ℝ} {b : ι → ℕ → ℝ} {μ : ι → Param p → Measure (Row k)}
  {ν : ι → Param p → Measure (Row (k+1))} {M : ι → Row k → Jet p} {Sj : ι → Jet p}

local notation "γ" => gaussianReal 0 1

/-- A transition for every parameter: mean and std are jets in the parameter, and the std is live or the step is
the zero extension. -/
structure PTransition (μ : ι → Param p → Measure (Row k)) (ν : ι → Param p → Measure (Row (k+1))) (d : ℕ)
    (V l S : ι → ℝ) (b : ι → ℕ → ℝ) (M : ι → Row k → Jet p) (Sj : ι → Jet p) : Prop where
  mean : ∀ i, POsc (V i) d (fun _ => b i) (M i)
  degree : 1 ≤ d
  low_pos : ∀ i, 0 < l i
  scale_nonneg : ∀ i, 0 ≤ S i
  branch : (∀ i, Std (S i) (l i) (Sj i)) ∨ ((∀ i u a x, M i u a x = 0) ∧ ∀ i a x, Sj i a x = 0)
  next : ∀ i x, inside x → ν i x = ((μ i x).prod γ).map (extend (fun u => M i u (base p) x) (Sj i (base p) x))
  poly : ∀ i x, inside x → PolyMoments (ν i x)

/-- At one parameter a parametrised transition is the fixed-parameter `Transition`. -/
lemma PTransition.at (H : PTransition μ ν d V l S b M Sj) {x : Param p} (hx : inside x) :
    Transition (fun i => μ i x) (fun i => ν i x) d V l S b (fun i u => M i u (base p) x)
      (fun i => Sj i (base p) x) where
  channel i := by
    refine { toOsc := (H.mean i).at (base p) hx, degree := H.degree, low := H.low_pos i, high := ?_, branch := ?_ }
    · rcases H.branch with hs | ⟨_, hz⟩
      · exact (le_abs_self _).trans ((hs i).bd (base p) x hx)
      · rw [hz]
        exact H.scale_nonneg i
    · rcases H.branch with hs | ⟨hm, hz⟩
      · exact .inl ((hs i).low x hx)
      · exact .inr ⟨hz i _ _, funext fun u => hm i u _ _⟩
  live := by
    rcases H.branch with hs | ⟨_, hz⟩
    · exact .inl fun i => (H.low_pos i).trans_le ((hs i).low x hx)
    · exact .inr fun i => hz i _ _
  next i := H.next i x hx
  poly i := H.poly i x hx

lemma ctl_kc (h1 : ∀ i, 1 ≤ ρ i) (hl : Ctl ρ fun i => (l i)⁻¹) (q p n : ℕ) : Ctl ρ fun i => kc q (l i) p n := by
  induction p generalizing n with
  | zero =>
    have e : (fun i => kc q (l i) 0 n) = fun i => hCost n q * (l i)⁻¹ ^ n := by
      funext i
      rw [kc, div_eq_mul_inv, inv_pow]
    rw [e]
    exact (Ctl.const ρ (hCost n q)).mul h1 (hl.pow h1 n)
  | succ p ih =>
    simp only [kc]
    exact ((ih n).add h1 ((Ctl.const ρ (2^p)).mul h1 (ih (n+1)))).add h1 ((Ctl.const ρ (4^p)).mul h1 (ih (n+2)))

lemma ctl_dk (h1 : ∀ i, 1 ≤ ρ i) (hl : Ctl ρ fun i => (l i)⁻¹) (q p n : ℕ) : Ctl ρ fun i => dk q (l i) p n := by
  induction p generalizing n with
  | zero =>
    have e : (fun i => dk q (l i) 0 n) = fun i => hCost (n+1) q * (l i)⁻¹ ^ (n+1) := by
      funext i
      rw [dk, div_eq_mul_inv, inv_pow]
    rw [e]
    exact (Ctl.const ρ (hCost (n+1) q)).mul h1 (hl.pow h1 (n+1))
  | succ p ih =>
    simp only [dk]
    exact (((ih n).add h1 ((Ctl.const ρ (2^p)).mul h1 (ctl_kc h1 hl q p (n+1)))).add h1
      ((Ctl.const ρ (2^p)).mul h1 (ih (n+1)))).add h1 ((Ctl.const ρ (4^p)).mul h1 (ih (n+2)))

lemma ctl_posCost (h1 : ∀ i, 1 ≤ ρ i) (hV : Ctl ρ V) (hS : Ctl ρ S) (hl : Ctl ρ fun i => (l i)⁻¹) (q p : ℕ) :
    Ctl ρ fun i => posCost (V i) (S i) (l i) q p :=
  ((((Ctl.const ρ 1).add h1 hV).add h1 hS).pow h1 (q + 2*p)).mul h1
    ((ctl_kc h1 hl q p 0).add h1 (hV.mul h1 (ctl_dk h1 hl q p 0)))

/-- The step jet evaluated at a parameter is the shipped kernel of the evaluated test. -/
lemma stepRow_base {F : Row (k+1) → Jet p} {M : Row k → Jet p} {Sj : Jet p} {x : Param p}
    (hF : ∀ a, Measurable (F · a x)) (hs : 0 < Sj (base p) x) (u : Row k) :
    stepRow F M Sj u (base p) x = kernel (fun v => M v (base p) x) (Sj (base p) x) (fun z => F z (base p) x) u := by
  have hG : Measurable fun y => F (append u y) (base p) x :=
    (hF (base p)).comp ((measurable_snoc k).comp (measurable_const.prodMk measurable_id))
  change kerJ 0 (fun y => F (append u y)) (M u) Sj (base p) x = _
  rw [kerJ_base]
  change _ = ∫ z, F (append u (M u (base p) x + Sj (base p) x * z)) (base p) x ∂γ
  rw [integral_mul_hn (G := fun y => F (append u y) (base p) x) hG hs 0 (M u (base p) x)]
  simp [he]

/-- Lemma 4.1: one step of a parametrised transition maps parametrised oscillations to parametrised oscillations,
and is the kernel at every parameter. -/
theorem PTransition.step (H : PTransition μ ν d V l S b M Sj) (h1 : ∀ i, 1 ≤ ρ i) (hV : Ctl ρ V) (hS : Ctl ρ S)
    (hl : Ctl ρ fun i => (l i)⁻¹) (q : ℕ) :
    ∃ (q' : ℕ) (c : ι → ℝ), Ctl ρ c ∧ ∀ (i : ι) (A : ℝ) (w : Mask p → ℕ → ℝ) (F : Row (k+1) → Jet p),
      POsc A q w F → ∃ (w' : Mask p → ℕ → ℝ) (F' : Row k → Jet p), POsc (A * c i) q' w' F' ∧
        (∀ a j, w' a j ≤ w a j + b i j * w a k) ∧
        ∀ x, inside x → ∀ u, F' u (base p) x =
          kernel (fun v => M i v (base p) x) (Sj i (base p) x) (fun z => F z (base p) x) u := by
  rcases H.branch with hs | ⟨hm, hz⟩
  · refine ⟨d * (q + 2*p + 1), fun i => posCost (V i) (S i) (l i) q p, ctl_posCost h1 hV hS hl q p,
      fun i A w F hF => ⟨_, stepRow F (M i) (Sj i), kernel_posc hF (H.mean i) (hs i) H.degree, fun _ _ => le_rfl,
        fun x hx u => stepRow_base (x := x) (fun a => (hF.meas a).comp (measurable_id.prodMk measurable_const))
          ((H.low_pos i).trans_le ((hs i).low x hx)) u⟩⟩
  · refine ⟨q, fun _ => 1, Ctl.const ρ 1, fun i A w F hF => ⟨w, fun u => F (append u 0), by simpa using hF.dead,
      fun a j => le_add_of_nonneg_right (mul_nonneg ((H.mean i).weights (base p) j) (hF.weights a k)), ?_⟩⟩
    intro x hx u
    simp [kernel, hm, hz]
end TensorEngine.DyckTracking
