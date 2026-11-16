/- The square NETSOR⊤+ program `GenX.gvarsT … (xM σ φ ψ)` is the one-class VarDim program `sqSpec` at width n
   (`execute_eq`): same matrices, orientations, scales, nonlinearities and moments (`moments_eq`: the class average
   of the padded histories is `GenX.momF`). Hence the executed vectors are its G-vars (`outVec_eq`) and the VarDim
   empirical moments are the program's, in law (`integral_empMoment`). -/
import TensorEngine.Proofs.VardimPL.Defs
import TensorEngine.Proofs.VardimReal.OneClass

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.VardimReal

open Programs Programs.GenX

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- The square NETSOR⊤+ program as a one-class spec. -/
def sqSpec : Spec Unit where
  M := M
  source := fun _ => ()
  target := fun _ => ()
  mat := mat
  tr := tr
  σ := σ
  φ := φ
  ψ := ψ
  momentClass := fun _ => ()

/-- The one-class history at i is row i. -/
lemma history_sq {k : ℕ} (c : Unit) (G : Fin k → ℕ → ℝ) (i : ℕ) :
    history (sqSpec mat tr σ φ ψ) c G i = fun t => G t i :=
  funext fun _ => ite_eq_left (Subsingleton.elim _ _)

/-- The VarDim moments of an array whose coordinates are the rows of G are the program's moments of G. -/
lemma moments_eq (n : ℕ) {a : ℕ} (H : Fin a → ℕ → ℝ) (G : Fin n → Fin a → ℝ)
    (hHG : ∀ t (i : Fin n), H t i = G i t) :
    ∀ b, moments (sqSpec mat tr σ φ ψ) (wd n) H b = momF ψ G b := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
  rw [moments, momF_eq]
  by_cases h : b ≤ a
  · rw [dite_eq_left h, dite_eq_left h]
    refine congrArg (· / (n : ℝ)) (sum_congr rfl fun i _ => ?_)
    simp only [history_sq, hHG]
    exact congrArg₂ _ (funext fun c => ih c c.isLt) rfl
  · rw [dite_eq_right h, dite_eq_right h]

/-- **Execution equality**: the one-class execution at width n on any seed is the program on the relabelled seed. -/
theorem execute_eq (n : ℕ) (W : WIdx (sqSpec mat tr σ φ ψ) (wd n) → ℝ) :
    ∀ k (t : Fin k) (i : Fin n), execute (sqSpec mat tr σ φ ψ) (wd n) W k t i =
      gvarsT mat tr (xM σ φ ψ) n k (toIdx (sqSpec mat tr σ φ ψ) n W) i t := by
  intro k
  induction k with
  | zero => exact fun t => t.elim0
  | succ k ih =>
    intro t i
    refine Fin.lastCases ?_ (fun s => ?_) t
    · set G := gvarsT mat tr (xM σ φ ψ) n k (toIdx (sqSpec mat tr σ φ ψ) n W)
      have hm := moments_eq mat tr σ φ ψ n (execute (sqSpec mat tr σ φ ψ) (wd n) W k) G fun t j => ih t j
      have hin : (fun j : Fin n => input (sqSpec mat tr σ φ ψ) (wd n)
          (execute (sqSpec mat tr σ φ ψ) (wd n) W k) j) = xin (xM σ φ ψ) G k := by
        funext j
        rw [xin_xM σ φ ψ G le_rfl j]
        simp only [input, history_sq, ih, hm]
        rfl
      simp only [execute, Fin.snoc_last]
      refine Eq.trans ?_
        (gvarsT_col mat tr (xM σ φ ψ) (toIdx (sqSpec mat tr σ φ ψ) n W) (Nat.lt_succ_self k) i).symm
      unfold next
      rw [hin]
      by_cases htr : tr k
      · rw [ite_eq_left (show (sqSpec mat tr σ φ ψ).tr k = true from htr), ite_eq_left htr]
        exact dite_eq_left i.isLt
      · rw [ite_eq_right (show ¬(sqSpec mat tr σ φ ψ).tr k = true from htr), ite_eq_right htr]
        exact dite_eq_left i.isLt
    · simp only [VardimReal.execute, Fin.snoc_castSucc, GenX.gvarsT, ih]

/-- The empirical q-th absolute moment of G-var k. -/
def colMom (n K : ℕ) (Ws : Idx M n → ℝ) (k : Fin K) (q : ℕ) : ℝ :=
  (∑ i, |gvarsT mat tr (xM σ φ ψ) n K Ws i k| ^ q) / n

variable {mat tr σ φ ψ}

/-- The k-th executed vector is G-var k of the program run to any K > k. -/
theorem outVec_eq {n : ℕ} (W : WIdx (sqSpec mat tr σ φ ψ) (wd n) → ℝ) {k K : ℕ} (hk : k < K) (i : Fin n) :
    outVec (sqSpec mat tr σ φ ψ) (wd n) W k i =
      gvarsT mat tr (xM σ φ ψ) n K (toIdx (sqSpec mat tr σ φ ψ) n W) i ⟨k, hk⟩ := by
  have h := execute_eq mat tr σ φ ψ n W (k + 1) (Fin.last k) i
  simp only [execute, Fin.snoc_last] at h
  exact h.trans (congrFun (congrFun (gvarsT_restrict mat tr (xM σ φ ψ) _ (Nat.succ_le_of_lt hk)) i)
    (Fin.last k)).symm

variable (mat tr σ φ ψ) in
/-- The VarDim empirical moment of the k-th executed vector is the program's, in law. -/
theorem integral_empMoment (n : ℕ) {K : ℕ} (k : Fin K) (q : ℕ) :
    (Integrable (fun W => empMoment (sqSpec mat tr σ φ ψ) (wd n) W k q) (law (sqSpec mat tr σ φ ψ) (wd n)) ↔
      Integrable (fun Ws => colMom mat tr σ φ ψ n K Ws k q) (matsLaw M n)) ∧
    ∫ W, empMoment (sqSpec mat tr σ φ ψ) (wd n) W k q ∂law (sqSpec mat tr σ φ ψ) (wd n) =
      ∫ Ws, colMom mat tr σ φ ψ n K Ws k q ∂matsLaw M n := by
  have he : (fun W => empMoment (sqSpec mat tr σ φ ψ) (wd n) W k q) =
      (fun Ws => colMom mat tr σ φ ψ n K Ws k q) ∘
        toIdx (sqSpec mat tr σ φ ψ) n := by
    funext W
    show (∑ i : Fin n, |outVec (sqSpec mat tr σ φ ψ) (wd n) W k i| ^ q) / (n : ℝ) = _
    simp only [outVec_eq W k.isLt, Fin.eta]
    rfl
  have hT : MeasurePreserving (toIdx (sqSpec mat tr σ φ ψ) n) (law (sqSpec mat tr σ φ ψ) (wd n)) (matsLaw M n) :=
    toIdx_measurePreserving _ n
  rw [he]
  exact ⟨hT.integrable_comp_emb (toIdx_measurableEmbedding _ n),
    hT.integral_comp (toIdx_measurableEmbedding _ n)
      (fun Ws => colMom mat tr σ φ ψ n K Ws k q)⟩

variable (mat tr σ φ ψ) in
/-- The VarDim scalar moment μ_b is the program's moment m_b at stage b, in law. -/
theorem integral_outMoment (n b q : ℕ) :
    (Integrable (fun W => |outMoment (sqSpec mat tr σ φ ψ) (wd n) W b| ^ q) (law (sqSpec mat tr σ φ ψ) (wd n)) ↔
      Integrable (fun Ws => |momF ψ (gvarsT mat tr (xM σ φ ψ) n b Ws) b| ^ q) (matsLaw M n)) ∧
    ∫ W, |outMoment (sqSpec mat tr σ φ ψ) (wd n) W b| ^ q ∂law (sqSpec mat tr σ φ ψ) (wd n) =
      ∫ Ws, |momF ψ (gvarsT mat tr (xM σ φ ψ) n b Ws) b| ^ q ∂matsLaw M n := by
  have he : (fun W => |outMoment (sqSpec mat tr σ φ ψ) (wd n) W b| ^ q) =
      (fun Ws => |momF ψ (gvarsT mat tr (xM σ φ ψ) n b Ws) b| ^ q) ∘ toIdx (sqSpec mat tr σ φ ψ) n := by
    funext W
    simp only [outMoment, Function.comp_apply]
    rw [moments_eq mat tr σ φ ψ n _ _ fun t i => execute_eq mat tr σ φ ψ n W b t i]
    rfl
  have hT : MeasurePreserving (toIdx (sqSpec mat tr σ φ ψ) n) (law (sqSpec mat tr σ φ ψ) (wd n)) (matsLaw M n) :=
    toIdx_measurePreserving _ n
  rw [he]
  exact ⟨hT.integrable_comp_emb (toIdx_measurableEmbedding _ n),
    hT.integral_comp (toIdx_measurableEmbedding _ n)
      (fun Ws => |momF ψ (gvarsT mat tr (xM σ φ ψ) n b Ws) b| ^ q)⟩

#print axioms execute_eq
#print axioms integral_empMoment
#print axioms integral_outMoment

end TensorEngine.VardimReal
