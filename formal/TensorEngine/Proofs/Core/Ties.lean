/- Soundness of the tie decider (`Core/Ties.lean`).

   The model. Tensor values lie in `V`; each tensor id `t` has an action `σ t` of the copy permutation on its values,
   the identity off the axis; the parameters have an action `τ` permuting the tied parameter's copies. `sem o θ e` is
   op `o`'s output at parameters `θ` and tensor values `e`; `eval` runs the ops once in order, writing each output.
   Trusted (hypotheses, the primitives' and tracer's facts): `sem o θ e` reads `e` only at `o.ins`; an op not touching
   the axis ignores `τ`; an `equivariant` op commutes with the permutation (`τ` on its parameter, `σ` on its tensors,
   also where it mixes or reduces the axis: `Primitive.permutes`); the traced graph is the executed one, its
   ops written before read (`Ordered`), with one permutation per dim name (dims sharing a name are permuted together);
   the init law is `τ`-fixed where `differs_at_init` is false (`init`); each optimizer step, with its state (Adam
   moments, Muon, a sphere retraction, decay), is `τ`-equivariant (`hopt`). No fixed point of `σ` is needed: the start
   is read only at graph inputs, which a tie keeps off the axis.

   Theorems: `tie_invariant` (a decided tie leaves every loss boundary invariant under `τ`), `fixed_gradient` (an
   invariant loss has a `τ`-fixed gradient at a `τ`-fixed point), `no_copy_difference_component` (that gradient has
   no component along a parameter copy difference `v - τ v`), `tied_trajectory` (end to end: every optimizer step
   from a tied init stays `τ`-fixed, its gradient `τ`-fixed); `gain_witness`, `gain_trajectory` and `swap_witness`:
   the hypotheses hold together on a graph with a per-copy gain whose loss moves with `θ`, under SGD, and with a
   nonzero gradient.
   Not covered: rounding (`EXACT_COPIES`), the text protocol, stream feedback edges (`eval` runs each op once; the
   decision reads every op whatever its order), and the engine's reading of the tied update's pairing with a tested
   activation's copy deviation (read whole, `COPY_TIE_PAIRING`). -/
import Mathlib.Analysis.Calculus.FDeriv.Equiv
import Mathlib.Analysis.Calculus.Gradient.Basic
import TensorEngine.Core.Ties

namespace TensorEngine.Core.Ties

variable {V Θ : Type*}

/-- One op's write: its output at `o.out`, every other tensor unchanged. -/
def step (sem : Op → Θ → (ℕ → V) → V) (θ : Θ) (e : ℕ → V) (o : Op) : ℕ → V :=
  Function.update e o.out (sem o θ e)

/-- The ops run in order from the environment `e`. -/
def eval (sem : Op → Θ → (ℕ → V) → V) (ops : List Op) (θ : Θ) (e : ℕ → V) : ℕ → V :=
  ops.foldl (step sem θ) e

/-- Written before read: each op reads only the tensors `avail` (the graph inputs) or an earlier op wrote. -/
def Ordered : List ℕ → List Op → Prop
  | _, [] => True
  | avail, o :: ops => (∀ t ∈ o.ins, t ∈ avail) ∧ Ordered (o.out :: avail) ops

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

/-- The run at `τ θ` is the run at `θ` acted on by `σ` at every tensor available or written, from starts related by
    `σ` on the available ones. -/
theorem eval_equivariant (sem : Op → Θ → (ℕ → V) → V) (σ : ℕ → V → V) (τ : Θ → Θ) (on : ℕ → Bool) (ops : List Op)
    (local_ : ∀ o ∈ ops, ∀ θ e e', (∀ t ∈ o.ins, e t = e' t) → sem o θ e = sem o θ e')
    (off : ∀ t, on t = false → σ t = id)
    (untouched : ∀ o ∈ ops, ∀ θ e, o.touches on = false → sem o (τ θ) e = sem o θ e)
    (equivariant : ∀ o ∈ ops, ∀ θ e, o.equivariant = true →
      sem o (τ θ) (fun t => σ t (e t)) = σ o.out (sem o θ e))
    (allowed : ∀ o ∈ ops, o.touches on = false ∨ o.equivariant = true)
    (θ : Θ) (avail : List ℕ) (ordered : Ordered avail ops) (e e' : ℕ → V) (start : ∀ t ∈ avail, e' t = σ t (e t)) :
    ∀ t, t ∈ avail ∨ t ∈ ops.map Op.out → eval sem ops (τ θ) e' t = σ t (eval sem ops θ e t) := by
  induction ops generalizing avail e e' with
  | nil =>
    intro t ht
    exact start t (by simpa using ht)
  | cons o ops ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at local_ untouched equivariant allowed
    obtain ⟨hins, ordered⟩ := ordered
    have written : step sem (τ θ) e' o o.out = σ o.out (step sem θ e o o.out) := by
      simp only [step, Function.update_self]
      rcases allowed.1 with h | heq
      · obtain ⟨hout, hin, -⟩ := touches_false h
        rw [untouched.1 θ e' h, off _ hout, id]
        exact local_.1 θ e' e fun t ht => by rw [start t (hins t ht), off t (hin t ht), id]
      · rw [local_.1 (τ θ) e' (fun t => σ t (e t)) fun t ht => start t (hins t ht)]
        exact equivariant.1 θ e heq
    have next : ∀ t ∈ o.out :: avail, step sem (τ θ) e' o t = σ t (step sem θ e o t) := by
      intro t ht
      by_cases h : t = o.out
      · subst h
        exact written
      · simp only [step, Function.update_of_ne h]
        exact start t ((List.mem_cons.mp ht).resolve_left h)
    intro t ht
    refine ih local_.2 untouched.2 equivariant.2 allowed.2 (o.out :: avail) ordered _ _ next t ?_
    simp only [List.map_cons, List.mem_cons] at ht ⊢
    tauto

/-- A decided tie: from any graph input values, every loss boundary is invariant under permuting the tied copies. -/
theorem tie_invariant (sem : Op → Θ → (ℕ → V) → V) (σ : ℕ → V → V) (τ : Θ → Θ) (ops : List Op) (on : ℕ → Bool)
    (inputs losses : List ℕ)
    (local_ : ∀ o ∈ ops, ∀ θ e e', (∀ t ∈ o.ins, e t = e' t) → sem o θ e = sem o θ e')
    (off : ∀ t, on t = false → σ t = id)
    (untouched : ∀ o ∈ ops, ∀ θ e, o.touches on = false → sem o (τ θ) e = sem o θ e)
    (equivariant : ∀ o ∈ ops, ∀ θ e, o.equivariant = true →
      sem o (τ θ) (fun t => σ t (e t)) = σ o.out (sem o θ e))
    (ordered : Ordered inputs ops) (written : ∀ l ∈ losses, l ∈ inputs ∨ l ∈ ops.map Op.out)
    (h : tie ops on inputs losses = true) (e : ℕ → V) (θ : Θ) {l : ℕ} (hl : l ∈ losses) :
    eval sem ops (τ θ) e l = eval sem ops θ e l := by
  obtain ⟨allowed, hinputs, hlosses⟩ := tie_ops h
  rw [eval_equivariant sem σ τ on ops local_ off untouched equivariant
      (fun o ho => (allowed o ho).imp id And.left) θ inputs ordered e e
      (fun t ht => by rw [off t (hinputs t ht), id]) l (written l hl), off l (hlosses l hl), id]

open InnerProductSpace

/-- A loss invariant under an isometry `τ` has a `τ`-fixed gradient at a `τ`-fixed point. -/
theorem fixed_gradient {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
    (τ : E ≃ₗᵢ[ℝ] E) (L : E → ℝ) (invariant : L ∘ τ = L) {p : E} (hp : τ p = p) :
    τ (gradient L p) = gradient L p := by
  by_cases hL : DifferentiableAt ℝ L p
  · have chain : HasFDerivAt (L ∘ τ) ((fderiv ℝ L p).comp (τ : E →L[ℝ] E)) p := by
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
  · simp [gradient, fderiv_zero_of_not_differentiableAt hL]

/-- That gradient has no component along a parameter copy difference `v - τ v`. -/
theorem no_copy_difference_component {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
    (τ : E ≃ₗᵢ[ℝ] E) (L : E → ℝ) (invariant : L ∘ τ = L) {p : E} (hp : τ p = p) (v : E) :
    inner ℝ (gradient L p) (v - τ v) = 0 := by
  have fixed := fixed_gradient τ L invariant hp
  rw [inner_sub_right, ← fixed, τ.inner_map_map, fixed, sub_self]

/-- An optimizer's run from `(p₀, s₀)`: step `k` reads the gradient of the loss `L k` (its batch's) at its point. -/
noncomputable def trajectory {E S : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
    (opt : E → S → E → E × S) (L : ℕ → E → ℝ) (p₀ : E) (s₀ : S) : ℕ → E × S
  | 0 => (p₀, s₀)
  | k + 1 =>
    opt (trajectory opt L p₀ s₀ k).1 (trajectory opt L p₀ s₀ k).2 (gradient (L k) (trajectory opt L p₀ s₀ k).1)

/-- A `τ`-equivariant optimizer step (its state acted on by `ρ`) from a fixed point and state on invariant losses
    stays fixed at every step. -/
theorem trajectory_fixed {E S : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
    (τ : E ≃ₗᵢ[ℝ] E) (ρ : S → S) (L : ℕ → E → ℝ) (invariant : ∀ k, L k ∘ τ = L k) (opt : E → S → E → E × S)
    (hopt : ∀ p s g, opt (τ p) (ρ s) (τ g) = (τ (opt p s g).1, ρ (opt p s g).2))
    (p₀ : E) (s₀ : S) (hp₀ : τ p₀ = p₀) (hs₀ : ρ s₀ = s₀) (k : ℕ) :
    τ (trajectory opt L p₀ s₀ k).1 = (trajectory opt L p₀ s₀ k).1 ∧
      ρ (trajectory opt L p₀ s₀ k).2 = (trajectory opt L p₀ s₀ k).2 := by
  induction k with
  | zero => exact ⟨hp₀, hs₀⟩
  | succ k ih =>
    have moved := hopt (trajectory opt L p₀ s₀ k).1 (trajectory opt L p₀ s₀ k).2
      (gradient (L k) (trajectory opt L p₀ s₀ k).1)
    rw [ih.1, ih.2, fixed_gradient τ (L k) (invariant k) ih.1] at moved
    exact ⟨(congrArg Prod.fst moved).symm, (congrArg Prod.snd moved).symm⟩

/-- End to end: on a decided tie, an optimizer run from a tied init (`init`: `τ`-fixed wherever no parameter is drawn
    per copy, which the tie gives) keeps every step's point, state and gradient `τ`-fixed, whatever the batches. -/
theorem tied_trajectory {E S : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
    (sem : Op → E → (ℕ → V) → V) (σ : ℕ → V → V) (τ : E ≃ₗᵢ[ℝ] E) (ρ : S → S) (ops : List Op) (on : ℕ → Bool)
    (inputs losses : List ℕ)
    (local_ : ∀ o ∈ ops, ∀ θ e e', (∀ t ∈ o.ins, e t = e' t) → sem o θ e = sem o θ e')
    (off : ∀ t, on t = false → σ t = id)
    (untouched : ∀ o ∈ ops, ∀ θ e, o.touches on = false → sem o (τ θ) e = sem o θ e)
    (equivariant : ∀ o ∈ ops, ∀ θ e, o.equivariant = true →
      sem o (τ θ) (fun t => σ t (e t)) = σ o.out (sem o θ e))
    (ordered : Ordered inputs ops) (written : ∀ l ∈ losses, l ∈ inputs ∨ l ∈ ops.map Op.out)
    (h : tie ops on inputs losses = true)
    (ℓ : (ℕ → V) → ℝ) (reads : ∀ f g, (∀ l ∈ losses, f l = g l) → ℓ f = ℓ g) (batch : ℕ → ℕ → V)
    (p₀ : E) (init : (∀ o ∈ ops, o.param = true → o.drawn = false) → τ p₀ = p₀) (s₀ : S) (hs₀ : ρ s₀ = s₀)
    (opt : E → S → E → E × S) (hopt : ∀ p s g, opt (τ p) (ρ s) (τ g) = (τ (opt p s g).1, ρ (opt p s g).2))
    (k : ℕ) :
    let L := fun k θ => ℓ (eval sem ops θ (batch k))
    τ (trajectory opt L p₀ s₀ k).1 = (trajectory opt L p₀ s₀ k).1 ∧
      ρ (trajectory opt L p₀ s₀ k).2 = (trajectory opt L p₀ s₀ k).2 ∧
      τ (gradient (L k) (trajectory opt L p₀ s₀ k).1) = gradient (L k) (trajectory opt L p₀ s₀ k).1 := by
  intro L
  have invariant : ∀ k, L k ∘ τ = L k := fun k => funext fun θ =>
    reads _ _ fun l hl => tie_invariant sem σ τ ops on inputs losses local_ off untouched equivariant ordered written
      h (batch k) θ hl
  have undrawn : ∀ o ∈ ops, o.param = true → o.drawn = false := fun o ho hp =>
    ((tie_ops h).1 o ho).elim (fun t => by simp [Op.touches, hp] at t) And.right
  have fixed := trajectory_fixed τ ρ L invariant opt hopt p₀ s₀ (init undrawn) hs₀ k
  exact ⟨fixed.1, fixed.2, fixed_gradient τ (L k) (invariant k) fixed.1⟩

/-! ### Witnesses -/

/-- Two copies of input `0` (an off-axis scalar at entry 0) under a per-copy gain `θ` (tensor `1`, on the axis),
    summed into the loss boundary `2`. -/
def gainOps : List Op := [⟨1, [0], true, true, false⟩, ⟨2, [1], true, false, false⟩]

def gainOn (t : ℕ) : Bool := t == 1

def gainSem (o : Op) (θ : EuclideanSpace ℝ (Fin 2)) (e : ℕ → Fin 2 → ℝ) : Fin 2 → ℝ :=
  if o.out = 1 then fun i => θ i * e 0 0 else fun _ => e 1 0 + e 1 1

def gainσ (t : ℕ) (v : Fin 2 → ℝ) : Fin 2 → ℝ := if t = 1 then v ∘ Equiv.swap 0 1 else v

noncomputable def gainτ : EuclideanSpace ℝ (Fin 2) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin 2) :=
  LinearIsometryEquiv.piLpCongrLeft 2 ℝ ℝ (Equiv.swap 0 1)

theorem gainτ_apply (θ : EuclideanSpace ℝ (Fin 2)) (i : Fin 2) : gainτ θ i = θ (Equiv.swap 0 1 i) := by
  simp [gainτ, LinearIsometryEquiv.piLpCongrLeft_apply]

/-- `tied_trajectory`'s graph hypotheses hold nondegenerately: a tie, an op touching the axis through its parameter,
    a permutation `τ` that moves parameters, and a loss boundary that moves with `θ`. -/
theorem gain_witness :
    tie gainOps gainOn [0] [2] = true ∧ (∃ o ∈ gainOps, o.param = true) ∧
    (∀ o ∈ gainOps, ∀ θ e e', (∀ t ∈ o.ins, e t = e' t) → gainSem o θ e = gainSem o θ e') ∧
    (∀ t, gainOn t = false → gainσ t = id) ∧ (∀ o ∈ gainOps, o.touches gainOn = true) ∧
    (∀ o ∈ gainOps, ∀ θ e, o.equivariant = true →
      gainSem o (gainτ θ) (fun t => gainσ t (e t)) = gainσ o.out (gainSem o θ e)) ∧
    Ordered [0] gainOps ∧ (∀ l ∈ [2], l ∈ [0] ∨ l ∈ gainOps.map Op.out) ∧ (∃ θ, gainτ θ ≠ θ) ∧
    ∃ θ θ', eval gainSem gainOps θ (fun _ _ => 1) 2 0 ≠ eval gainSem gainOps θ' (fun _ _ => 1) 2 0 := by
  refine ⟨by decide, ⟨_, List.mem_cons_self .., rfl⟩, ?_, ?_, by decide, ?_, ?_, by simp [gainOps], ?_, ?_⟩
  · simp only [gainOps, List.mem_cons, List.not_mem_nil, or_false]
    rintro o (rfl | rfl) θ e e' he
    · simp [gainSem, he 0 (by simp)]
    · simp [gainSem, he 1 (by simp)]
  · intro t ht
    funext v
    simp [gainσ, show t ≠ 1 by simpa [gainOn] using ht]
  · simp only [gainOps, List.mem_cons, List.not_mem_nil, or_false]
    rintro o (rfl | rfl) θ e - <;> funext i
    · fin_cases i <;> simp [gainSem, gainσ, gainτ_apply]
    · simp [gainSem, gainσ, add_comm]
  · simp [Ordered, gainOps]
  · refine ⟨WithLp.toLp 2 ![1, 0], fun h => ?_⟩
    simpa [gainτ_apply] using congrArg (fun x : EuclideanSpace ℝ (Fin 2) => x 0) h
  · refine ⟨0, WithLp.toLp 2 ![1, 0], ?_⟩
    simp [eval, step, gainOps, gainSem]

/-- `tied_trajectory`'s hypotheses hold together on that graph, with SGD (no state) from the zero init. -/
theorem gain_trajectory (η : ℝ) (batch : ℕ → ℕ → Fin 2 → ℝ) (k : ℕ) :
    let L := fun k θ => eval gainSem gainOps θ (batch k) 2 0
    gainτ (trajectory (fun p (s : Unit) g => (p - η • g, s)) L 0 () k).1 =
      (trajectory (fun p (s : Unit) g => (p - η • g, s)) L 0 () k).1 := by
  obtain ⟨h, -, local_, off, touch, equivariant, ordered, written, -⟩ := gain_witness
  exact (tied_trajectory gainSem gainσ gainτ id gainOps gainOn [0] [2] local_ off
    (fun o ho _ _ hu => absurd (touch o ho) (by simp [hu])) equivariant ordered written h (fun f => f 2 0)
    (fun f g hfg => by simp [hfg 2 (by simp)]) batch 0 (fun _ => map_zero _) () rfl _
    (fun p s g => by simp [map_sub, map_smul]) k).1

/-- `fixed_gradient`'s hypotheses hold with a nonzero gradient: two copies swapped on ℝ², a swap-invariant loss
    `L x = ⟪(1, 1), x⟫` at the tied point `(1, 1)`, whose gradient `(1, 1)` is nonzero. -/
theorem swap_witness : ∃ (τ : EuclideanSpace ℝ (Fin 2) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin 2))
    (L : EuclideanSpace ℝ (Fin 2) → ℝ) (p : EuclideanSpace ℝ (Fin 2)),
    L ∘ τ = L ∧ τ p = p ∧ gradient L p ≠ 0 ∧ ∃ v, τ v ≠ v := by
  let u : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 fun _ => 1
  have hτ : gainτ u = u := by
    ext i
    simp [gainτ_apply, u]
  have hL : HasFDerivAt (fun x => inner ℝ u x) (toDual ℝ _ u) u := by
    convert (innerSL ℝ u).hasFDerivAt (x := u) using 1 <;> ext v <;> simp
  refine ⟨gainτ, fun x => inner ℝ u x, u, ?_, hτ, ?_, gain_witness.2.2.2.2.2.2.2.2.1⟩
  · funext x
    simp only [Function.comp_apply]
    rw [← hτ, gainτ.inner_map_map, hτ]
  · rw [(hasGradientAt_iff_hasFDerivAt.mpr hL).gradient]
    intro h
    simpa [u] using congrArg (fun x : EuclideanSpace ℝ (Fin 2) => x 0) h

end TensorEngine.Core.Ties
