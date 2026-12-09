/- p7c §§1, 5 and P71 §4: pseudo-Lipschitz programs for the shipped evaluator, moment-free (`PLProgram`) and with
   jointly pseudo-Lipschitz moment feedback (`FeedbackPLProgram`, `FeedbackLipProgram`), the clipped program (every
   argument clipped, moment reads included), and the executed vectors, scalars and empirical moments. -/
import TensorEngine.Proofs.Limits.Clip
import TensorEngine.Proofs.VardimReal.Bridge
import TensorEngine.Proofs.VardimReal.Propagate

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal

open TensorEngine.Limits (clip)

variable {C : Type} (S : Spec C)

/-- p7c (1.1), moment-free: every `σ_k φ_k` is pseudo-Lipschitz of degree `p` with constant `L`. -/
structure PLProgram (T : ℕ) (L : ℝ) (p : ℕ) : Prop where
  L_nonneg : 0 ≤ L
  momentFree : ∀ k < T, ∀ μ μ' u, S.φ k μ u = S.φ k μ' u
  pl : ∀ k < T, Limits.PseudoLipschitz (fun u => S.σ k * S.φ k 0 u) L p

variable {S} in
/-- A program over a horizon T has the same assumptions over every shorter horizon. -/
theorem PLProgram.mono {T T' : ℕ} {L : ℝ} {p : ℕ} (P : PLProgram S T L p) (h : T' ≤ T) : PLProgram S T' L p :=
  ⟨P.L_nonneg, fun k hk => P.momentFree k (hk.trans_le h), fun k hk => P.pl k (hk.trans_le h)⟩

variable {S} in
/-- A Lipschitz program is pseudo-Lipschitz of degree zero; the `ℓ¹` gap costs a factor `T` in the sup norm. -/
theorem LipschitzProgram.toPL {T : ℕ} {L : ℝ} (P : LipschitzProgram S T L) :
    PLProgram S T (L * T) 0 := by
  refine ⟨mul_nonneg P.L_nonneg T.cast_nonneg, P.momentFree, fun k hk u v => ?_⟩
  have hs : ∑ j, |u j - v j| ≤ T * ‖u - v‖ :=
    (Limits.sum_abs_comp_le id u v).trans (by gcongr)
  have := P.L_nonneg
  calc _ ≤ L * ∑ j, |u j - v j| := P.lipschitz k hk u v
    _ ≤ L * (T * ‖u - v‖) := by gcongr
    _ = _ := by ring

/-- P71 (2.1): every input `σ_k φ_k` and moment map `ψ_b` is jointly pseudo-Lipschitz of degree `p` with constant
    `L` in (moments, history row), the sup norm on `ℝ^(k+k)`. Joint PL feedback; `VardimReal.FeedbackProgram` is the
    degree-1 feedback class of `cdc_plus_master_real_ratios`. -/
structure FeedbackPLProgram (T : ℕ) (L : ℝ) (p : ℕ) : Prop where
  L_nonneg : 0 ≤ L
  input_pl : ∀ k < T, Limits.PseudoLipschitz (fun v : Fin (k + k) → ℝ =>
    S.σ k * S.φ k (fun b => v (Fin.castAdd k b)) (fun c => v (Fin.natAdd k c))) L p
  moment_pl : ∀ b < T, Limits.PseudoLipschitz (fun v : Fin (b + b) → ℝ =>
    S.ψ b (fun a => v (Fin.castAdd b a)) (fun c => v (Fin.natAdd b c))) L p

/-- `ℓ¹`-Lipschitz feedback: inputs with constant `L` in the history row and `Lm` in the moments, moment maps
    jointly with `Lm`; `Lm = 0` is a moment-free program without its moment maps. -/
structure FeedbackLipProgram (T : ℕ) (L Lm : ℝ) : Prop where
  L_nonneg : 0 ≤ L
  Lm_nonneg : 0 ≤ Lm
  input_lip : ∀ k < T, ∀ μ μ' u u', |S.σ k * S.φ k μ u - S.σ k * S.φ k μ' u'| ≤
    Lm * ∑ b, |μ b - μ' b| + L * ∑ j, |u j - u' j|
  moment_lip : ∀ b < T, ∀ μ μ' u u', |S.ψ b μ u - S.ψ b μ' u'| ≤
    Lm * (∑ a, |μ a - μ' a| + ∑ j, |u j - u' j|)

/-- The program with every argument of every input and moment map clipped, `f^K = f ∘ clip_K` (P71 (4.4)). -/
def Spec.clipped (K : ℝ) : Spec C :=
  { S with
    φ := fun k μ u => S.φ k (fun b => clip K (μ b)) fun j => clip K (u j)
    ψ := fun b μ u => S.ψ b (fun a => clip K (μ a)) fun j => clip K (u j) }

/-- The `ℓ¹` norm of the joint argument is the sum of the parts' `ℓ¹` norms. -/
theorem sum_abs_append {a : ℕ} (μ u : Fin a → ℝ) :
    ∑ i, |(Fin.append μ u : Fin (a + a) → ℝ) i| = ∑ b, |μ b| + ∑ j, |u j| := by
  simp only [Fin.sum_univ_add, Fin.append_left, Fin.append_right]

/-- The `ℓ¹` gap of two joint arguments is the sum of the parts' gaps. -/
theorem sum_abs_append_sub {a : ℕ} (μ μ' u u' : Fin a → ℝ) :
    ∑ i, |(Fin.append μ u : Fin (a + a) → ℝ) i - Fin.append μ' u' i| =
      ∑ b, |μ b - μ' b| + ∑ j, |u j - u' j| := by
  simp only [Fin.sum_univ_add, Fin.append_left, Fin.append_right]

variable {S}

/-- A feedback program over a horizon T has the same assumptions over every shorter horizon. -/
theorem FeedbackPLProgram.mono {T T' : ℕ} {L : ℝ} {p : ℕ} (P : FeedbackPLProgram S T L p) (h : T' ≤ T) :
    FeedbackPLProgram S T' L p :=
  ⟨P.L_nonneg, fun k hk => P.input_pl k (hk.trans_le h), fun b hb => P.moment_pl b (hb.trans_le h)⟩

/-- Joint pseudo-Lipschitz maps are jointly continuous. -/
theorem FeedbackPLProgram.continuous_input {T : ℕ} {L : ℝ} {p : ℕ} (P : FeedbackPLProgram S T L p) {k : ℕ}
    (hk : k < T) : Continuous fun x : (Fin k → ℝ) × (Fin k → ℝ) => S.σ k * S.φ k x.1 x.2 :=
  ((P.input_pl k hk).continuous.comp (Fin.continuous_append _ _)).congr fun x => by
    simp only [Function.comp, Fin.append_left, Fin.append_right]

theorem FeedbackPLProgram.continuous_moment {T : ℕ} {L : ℝ} {p : ℕ} (P : FeedbackPLProgram S T L p) {b : ℕ}
    (hb : b < T) : Continuous fun x : (Fin b → ℝ) × (Fin b → ℝ) => S.ψ b x.1 x.2 :=
  ((P.moment_pl b hb).continuous.comp (Fin.continuous_append _ _)).congr fun x => by
    simp only [Function.comp, Fin.append_left, Fin.append_right]

/-- A map of `(μ, u)`, `ℓ¹`-Lipschitz with constant `Lm` in `μ` and `L` in `u`, is continuous. -/
private theorem continuous_of_lip {a : ℕ} {f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ} {L Lm : ℝ} (hL : 0 ≤ L)
    (hLm : 0 ≤ Lm) (h : ∀ μ μ' u u', |f μ u - f μ' u'| ≤ Lm * ∑ b, |μ b - μ' b| + L * ∑ j, |u j - u' j|) :
    Continuous fun x : (Fin a → ℝ) × (Fin a → ℝ) => f x.1 x.2 := by
  have hl : Limits.PseudoLipschitz (fun v : Fin (a + a) → ℝ =>
      f (fun b => v (Fin.castAdd a b)) (fun c => v (Fin.natAdd a c))) ((Lm + L) * a) 0 := fun v v' => by
    have hs := Limits.sum_abs_comp_le (Fin.castAdd a) v v'
    have hs' := Limits.sum_abs_comp_le (Fin.natAdd a) v v'
    calc _ ≤ Lm * ∑ b, |v (Fin.castAdd a b) - v' (Fin.castAdd a b)| +
          L * ∑ j, |v (Fin.natAdd a j) - v' (Fin.natAdd a j)| := h _ _ _ _
      _ ≤ Lm * (a * ‖v - v'‖) + L * (a * ‖v - v'‖) := by gcongr
      _ = _ := by ring
  exact (hl.continuous.comp (Fin.continuous_append _ _)).congr fun x => by
    simp only [Function.comp, Fin.append_left, Fin.append_right]

theorem FeedbackLipProgram.continuous_input {T : ℕ} {L Lm : ℝ} (P : FeedbackLipProgram S T L Lm) {k : ℕ}
    (hk : k < T) : Continuous fun x : (Fin k → ℝ) × (Fin k → ℝ) => S.σ k * S.φ k x.1 x.2 :=
  continuous_of_lip P.L_nonneg P.Lm_nonneg (P.input_lip k hk)

theorem FeedbackLipProgram.continuous_moment {T : ℕ} {L Lm : ℝ} (P : FeedbackLipProgram S T L Lm) {b : ℕ}
    (hb : b < T) : Continuous fun x : (Fin b → ℝ) × (Fin b → ℝ) => S.ψ b x.1 x.2 :=
  continuous_of_lip P.Lm_nonneg P.Lm_nonneg fun μ μ' u u' => (P.moment_lip b hb μ μ' u u').trans_eq (mul_add _ _ _)

variable (S) in
/-- The program with its moment maps set to zero. -/
def Spec.dropMoments : Spec C := { S with ψ := fun _ _ _ => 0 }

/-- A moment-free program without its moment maps has jointly pseudo-Lipschitz feedback. -/
theorem PLProgram.dropMoments {T : ℕ} {L : ℝ} {p : ℕ} (P : PLProgram S T L p) :
    FeedbackPLProgram S.dropMoments T L p := by
  have := P.L_nonneg
  refine ⟨this, fun k hk v v' => ?_, fun b _ v v' => ?_⟩
  swap
  · simp only [Spec.dropMoments, sub_self, abs_zero]
    positivity
  have hu : ∀ w : Fin (k + k) → ℝ, ‖fun c => w (Fin.natAdd k c)‖ ≤ ‖w‖ := fun w =>
    (pi_norm_le_iff_of_nonneg (norm_nonneg w)).2 fun c => norm_le_pi_norm w _
  have hd : ‖(fun c => v (Fin.natAdd k c)) - fun c => v' (Fin.natAdd k c)‖ ≤ ‖v - v'‖ := hu (v - v')
  simp only [Spec.dropMoments]
  rw [P.momentFree k hk (fun b => v (Fin.castAdd k b)) 0, P.momentFree k hk (fun b => v' (Fin.castAdd k b)) 0]
  refine (P.pl k hk _ _).trans ?_
  gcongr
  · exact hu v
  · exact hu v'

variable (S)

/-- A moment reads only the first `b` vectors. -/
theorem moments_congr [DecidableEq C] (n : C → ℕ) {a a' : ℕ} (G : Fin a → ℕ → ℝ) (G' : Fin a' → ℕ → ℝ)
    (b : ℕ) (hb : b ≤ a) (hb' : b ≤ a') (h : ∀ t : Fin b, G (Fin.castLE hb t) = G' (Fin.castLE hb' t)) :
    moments S n G b = moments S n G' b := by
  induction b using Nat.strong_induction_on with
  | _ b ih =>
    rw [moments, moments, dite_eq_left hb, dite_eq_left hb']
    have hm : (fun t : Fin b => moments S n G t) = fun t : Fin b => moments S n G' t := funext fun t =>
      ih t t.isLt (t.isLt.le.trans hb) (t.isLt.le.trans hb') fun s => h (Fin.castLE t.isLt.le s)
    have hh : (fun t => G (Fin.castLE hb t)) = fun t => G' (Fin.castLE hb' t) := funext h
    rw [hm, hh]

variable [DecidableEq C]

theorem moments_execute (n : C → ℕ) (W : WIdx S n → ℝ) {b k : ℕ} (hb : b ≤ k) :
    moments S n (execute S n W k) b = moments S n (execute S n W b) b :=
  moments_congr S n _ _ b hb le_rfl fun t => by
    rw [execute_at, execute_at]
    rfl

/-- The `k`-th executed vector, in its output class. -/
def outVec (N : C → ℕ) (W : WIdx S N → ℝ) (k : ℕ) : Vec (N (S.outputClass k)) :=
  nextE S N W (execute S N W k)

/-- The `b`-th scalar moment `μ_b` of the execution. -/
def outMoment (N : C → ℕ) (W : WIdx S N → ℝ) (b : ℕ) : ℝ := moments S N (execute S N W b) b

/-- The `b`-th moment averages `ψ_b` over the history rows, reading the earlier moments. -/
theorem outMoment_eq (N : C → ℕ) (W : WIdx S N → ℝ) (b : ℕ) :
    outMoment S N W b = (∑ i : Fin (N (S.momentClass b)),
      S.ψ b (fun a : Fin b => outMoment S N W a) (history S (S.momentClass b) (execute S N W b) i)) /
        N (S.momentClass b) := by
  have h : (fun a : Fin b => moments S N (execute S N W b) a) = fun a : Fin b => outMoment S N W a :=
    funext fun a => moments_execute S N W a.isLt.le
  rw [outMoment, moments, dite_eq_left le_rfl, h]
  rfl

/-- The input of instruction `k` reads the scalar moments `μ_b`, `b < k`. -/
theorem input_execute (N : C → ℕ) (W : WIdx S N → ℝ) (k i : ℕ) :
    input S N (execute S N W k) i =
      S.σ k * S.φ k (fun b : Fin k => outMoment S N W b) (history S (S.inputClass k) (execute S N W k) i) := by
  have h : (fun b : Fin k => moments S N (execute S N W k) b) = fun b : Fin k => outMoment S N W b :=
    funext fun b => moments_execute S N W b.isLt.le
  rw [input, h]

/-- Empirical `q`-th absolute moment `(1/n) Σ_i |h_i^k|^q` of the `k`-th executed vector. -/
def empMoment (N : C → ℕ) (W : WIdx S N → ℝ) (k q : ℕ) : ℝ :=
  (∑ i, |outVec S N W k i| ^ q) / N (S.outputClass k)

/-- p7c §5's `e_k`: normalised `ℓ²` gap between the original and the `K`-clipped execution, same seed. -/
def clipGap (N : C → ℕ) (K : ℝ) (W : WIdx S N → ℝ) (k : ℕ) : ℝ :=
  ‖outVec S N W k - (show Vec (N (S.outputClass k)) from outVec (S.clipped K) N W k)‖ /
    Real.sqrt (N (S.outputClass k))

/-- A moment-free program executes as itself without its moment maps: both execute as their normalisation. -/
theorem execute_dropMoments {T : ℕ} (hmf : ∀ k < T, ∀ μ μ' u, S.φ k μ u = S.φ k μ' u) (n : C → ℕ)
    (W : WIdx S n → ℝ) {k : ℕ} (hk : k ≤ T) : execute S.dropMoments n W k = execute S n W k :=
  (execute_normalize S.dropMoments hmf n W k hk).symm.trans (execute_normalize S hmf n W k hk)

/-- A moment-free program's vectors are those without its moment maps. -/
theorem outVec_dropMoments {T : ℕ} (hmf : ∀ k < T, ∀ μ μ' u, S.φ k μ u = S.φ k μ' u) (N : C → ℕ)
    (W : WIdx S N → ℝ) {k : ℕ} (hk : k < T) : outVec S.dropMoments N W k = outVec S N W k := by
  have e1 := execute_at S.dropMoments N W (Fin.last k)
  have e2 := execute_at S N W (Fin.last k)
  rw [Fin.val_last] at e1 e2
  have h : next S.dropMoments N W (execute S.dropMoments N W k) = next S N W (execute S N W k) :=
    e1.symm.trans ((congrFun (execute_dropMoments S hmf N W hk) _).trans e2)
  unfold outVec nextE
  rw [h]
  rfl

/-- A moment-free program's empirical moments are those without its moment maps. -/
theorem empMoment_dropMoments {T : ℕ} (hmf : ∀ k < T, ∀ μ μ' u, S.φ k μ u = S.φ k μ' u) (N : C → ℕ)
    (W : WIdx S N → ℝ) {k : ℕ} (hk : k < T) (q : ℕ) :
    empMoment S.dropMoments N W k q = empMoment S N W k q := by
  unfold empMoment
  rw [outVec_dropMoments S hmf N W hk]
  rfl

end TensorEngine.VardimReal
