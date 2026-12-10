/- Soundness of the tie decider (`Core/Ties.lean`).

   The model. Tensor values lie in `V`; each tensor id `t` has an action `σ t` of the copy permutation on its values,
   the identity off the axis; the parameters `Θ` have an action `τ` permuting the tied parameter's copies. `sem o θ e`
   is op `o`'s output at parameters `θ` and tensor values `e`; `eval` runs the ops in order, writing each output.
   Trusted per op of the graph (the primitives' facts): `sem o θ e` reads `e` only at `o.ins`; an op not touching the
   axis ignores `τ`; an equivariant op with no per-copy draw commutes with the permutation (`τ` on its parameter, `σ`
   on its tensors).

   Theorems: `tie_invariant` (a decided tie leaves every loss boundary invariant under `τ`), `fixed_gradient` (so at a
   `τ`-fixed point, the identical init copies the decider's `drawn = false` gives, the gradient is `τ`-fixed) and
   `pairing_zero` (its pairing with any copy-difference direction `v - τ v` is exactly zero); `swap_witness`: the
   hypotheses hold with a nonzero gradient. Not covered: that the traced graph and `equivariant_at` are the executed
   ones, the optimizer's equivariance (each step's update a `τ`-equivariant function of the gradients keeps the point
   fixed), rounding (`EXACT_COPIES`), and the text protocol. -/
import Mathlib
import TensorEngine.Core.Ties

namespace TensorEngine.Core.Ties

variable {V Θ : Type*}

/-- One op's write: its output at `o.out`, every other tensor unchanged. -/
def step (sem : Op → Θ → (ℕ → V) → V) (θ : Θ) (e : ℕ → V) (o : Op) : ℕ → V :=
  Function.update e o.out (sem o θ e)

/-- The ops run in order from the environment `e`. -/
def eval (sem : Op → Θ → (ℕ → V) → V) (ops : List Op) (θ : Θ) (e : ℕ → V) : ℕ → V :=
  ops.foldl (step sem θ) e

theorem tie_ops {ops : List Op} {on : ℕ → Bool} {inputs losses : List ℕ} (h : tie ops on inputs losses = true) :
    (∀ o ∈ ops, o.touches on = false ∨ (o.equivariant = true ∧ o.drawn = false)) ∧ (∀ t ∈ inputs, on t = false) ∧
      ∀ t ∈ losses, on t = false := by
  simp only [tie, Bool.and_eq_true, List.all_eq_true, List.any_eq_false, Bool.or_eq_true,
    Bool.not_eq_eq_eq_not, Bool.not_true] at h
  refine ⟨fun o ho => ?_, fun t ht => by simpa using h.1.2 t ht, fun t ht => by simpa using h.2 t ht⟩
  rcases h.1.1 o ho with h' | h'
  · exact Or.inl (by simpa using h')
  · exact Or.inr (by simpa using h')

theorem touches_false {on : ℕ → Bool} {o : Op} (h : o.touches on = false) :
    on o.out = false ∧ (∀ t ∈ o.ins, on t = false) ∧ o.param = false := by
  simp only [Op.touches, Bool.or_eq_false_iff, List.any_eq_false] at h
  exact ⟨h.1.1, fun t ht => by simpa using h.1.2 t ht, h.2⟩

/-- The run at `τ θ` is the run at `θ` acted on by `σ`, tensor by tensor, from any `σ`-related start. -/
theorem eval_equivariant (sem : Op → Θ → (ℕ → V) → V) (σ : ℕ → V → V) (τ : Θ → Θ) (on : ℕ → Bool) (ops : List Op)
    (local_ : ∀ o ∈ ops, ∀ θ e e', (∀ t ∈ o.ins, e t = e' t) → sem o θ e = sem o θ e')
    (off : ∀ t, on t = false → σ t = id)
    (untouched : ∀ o ∈ ops, ∀ θ e, o.touches on = false → sem o (τ θ) e = sem o θ e)
    (equivariant : ∀ o ∈ ops, ∀ θ e, o.equivariant = true → o.drawn = false →
      sem o (τ θ) (fun t => σ t (e t)) = σ o.out (sem o θ e))
    (allowed : ∀ o ∈ ops, o.touches on = false ∨ (o.equivariant = true ∧ o.drawn = false))
    (θ : Θ) (e e' : ℕ → V) (start : ∀ t, e' t = σ t (e t)) :
    ∀ t, eval sem ops (τ θ) e' t = σ t (eval sem ops θ e t) := by
  induction ops generalizing e e' with
  | nil => exact start
  | cons o ops ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at local_ untouched equivariant allowed
    have he' : e' = fun t => σ t (e t) := funext start
    refine ih local_.2 untouched.2 equivariant.2 allowed.2 _ _ fun t => ?_
    simp only [step]
    by_cases ht : t = o.out
    · subst ht
      simp only [Function.update_self]
      rcases allowed.1 with h | ⟨heq, hd⟩
      · obtain ⟨hout, hins, -⟩ := touches_false h
        rw [untouched.1 θ e' h, off _ hout, id]
        exact local_.1 θ e' e fun t ht => by rw [start, off t (hins t ht), id]
      · rw [he']
        exact equivariant.1 θ e heq hd
    · simp only [Function.update_of_ne ht]
      exact start t

/-- A decided tie: from a `σ`-fixed start (the graph inputs are off the axis, so `σ` fixes their values, and a slot an
    op writes before any read may be taken fixed), every loss boundary is invariant under permuting the tied copies. -/
theorem tie_invariant (sem : Op → Θ → (ℕ → V) → V) (σ : ℕ → V → V) (τ : Θ → Θ) (ops : List Op) (on : ℕ → Bool)
    (inputs losses : List ℕ)
    (local_ : ∀ o ∈ ops, ∀ θ e e', (∀ t ∈ o.ins, e t = e' t) → sem o θ e = sem o θ e')
    (off : ∀ t, on t = false → σ t = id)
    (untouched : ∀ o ∈ ops, ∀ θ e, o.touches on = false → sem o (τ θ) e = sem o θ e)
    (equivariant : ∀ o ∈ ops, ∀ θ e, o.equivariant = true → o.drawn = false →
      sem o (τ θ) (fun t => σ t (e t)) = σ o.out (sem o θ e))
    (h : tie ops on inputs losses = true) (e₀ : ℕ → V) (fixed : ∀ t, σ t (e₀ t) = e₀ t) (θ : Θ)
    {l : ℕ} (hl : l ∈ losses) :
    eval sem ops (τ θ) e₀ l = eval sem ops θ e₀ l := by
  obtain ⟨allowed, -, hlosses⟩ := tie_ops h
  rw [eval_equivariant sem σ τ on ops local_ off untouched equivariant allowed θ e₀ e₀ (fun t => (fixed t).symm) l,
    off l (hlosses l hl), id]

open InnerProductSpace

/-- A loss invariant under an isometry `τ` has a `τ`-fixed gradient at a `τ`-fixed point. -/
theorem fixed_gradient {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
    (τ : E ≃ₗᵢ[ℝ] E) (L : E → ℝ) (invariant : L ∘ τ = L) {p : E} (hp : τ p = p) (hL : DifferentiableAt ℝ L p) :
    τ (gradient L p) = gradient L p := by
  have chain : HasFDerivAt (L ∘ τ) ((fderiv ℝ L p).comp (τ : E →L[ℝ] E)) p := by
    have := hL.hasFDerivAt
    rw [← hp] at this
    simpa [hp] using this.comp p (τ.toContinuousLinearEquiv.hasFDerivAt (x := p))
  rw [invariant] at chain
  have same : fderiv ℝ L p = (fderiv ℝ L p).comp (τ : E →L[ℝ] E) := chain.fderiv
  have key : ∀ v, inner ℝ (gradient L p) v = inner ℝ (gradient L p) (τ v) := fun v => by
    simp only [gradient, toDual_symm_apply]
    exact congrArg (fun f : E →L[ℝ] ℝ => f v) same
  apply ext_inner_right ℝ
  intro w
  calc inner ℝ (τ (gradient L p)) w = inner ℝ (τ (gradient L p)) (τ (τ.symm w)) := by
        rw [LinearIsometryEquiv.apply_symm_apply]
    _ = inner ℝ (gradient L p) (τ.symm w) := τ.inner_map_map _ _
    _ = inner ℝ (gradient L p) w := by rw [key, LinearIsometryEquiv.apply_symm_apply]

/-- The update along any copy-difference direction `v - τ v` is zero: the gradient's pairing with it vanishes. -/
theorem pairing_zero {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
    (τ : E ≃ₗᵢ[ℝ] E) (L : E → ℝ) (invariant : L ∘ τ = L) {p : E} (hp : τ p = p) (hL : DifferentiableAt ℝ L p)
    (v : E) : inner ℝ (gradient L p) (v - τ v) = 0 := by
  have fixed := fixed_gradient τ L invariant hp hL
  rw [inner_sub_right, ← fixed, τ.inner_map_map, fixed, sub_self]
/-- The hypotheses of `fixed_gradient` hold nondegenerately: two copies swapped on ℝ², a swap-invariant loss
    `L x = ⟪(1, 1), x⟫` at the tied point `(1, 1)`, whose gradient `(1, 1)` is nonzero. -/
theorem swap_witness : ∃ (τ : EuclideanSpace ℝ (Fin 2) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin 2))
    (L : EuclideanSpace ℝ (Fin 2) → ℝ) (p : EuclideanSpace ℝ (Fin 2)),
    L ∘ τ = L ∧ τ p = p ∧ DifferentiableAt ℝ L p ∧ gradient L p ≠ 0 ∧ ∃ v, τ v ≠ v := by
  let u : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 fun _ => 1
  let τ : EuclideanSpace ℝ (Fin 2) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin 2) :=
    LinearIsometryEquiv.piLpCongrLeft 2 ℝ ℝ (Equiv.swap 0 1)
  have hτ : τ u = u := by
    ext i
    simp [τ, u, LinearIsometryEquiv.piLpCongrLeft_apply]
  have hL : HasFDerivAt (fun x => inner ℝ u x) (toDual ℝ _ u) u := by
    convert (innerSL ℝ u).hasFDerivAt (x := u) using 1 <;> ext v <;> simp
  refine ⟨τ, fun x => inner ℝ u x, u, ?_, hτ, hL.differentiableAt, ?_, WithLp.toLp 2 ![1, 0], ?_⟩
  · funext x
    simp only [Function.comp_apply]
    rw [← hτ, τ.inner_map_map, hτ]
  · rw [(hasGradientAt_iff_hasFDerivAt.mpr hL).gradient]
    intro h
    simpa [u] using congrArg (fun x : EuclideanSpace ℝ (Fin 2) => x 0) h
  · intro h
    simpa [τ, LinearIsometryEquiv.piLpCongrLeft_apply] using congrArg (fun x : EuclideanSpace ℝ (Fin 2) => x 0) h

end TensorEngine.Core.Ties
