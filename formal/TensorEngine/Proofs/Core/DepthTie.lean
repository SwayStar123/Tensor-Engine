/- `Core/DepthTie.lean`'s decision and reads. `decide_sound`: a stream update decided mean zero has, at each write, a
   slice (`Slices.Sliced`) of draws local to its block read through that slot alone (`Slices.Through`). The semantic
   step, trusted as in `Proofs/Core/Slices.lean`: unrolled over the layers, flipping layer x's copy of those draws is a
   measure-preserving involution that negates layer x's write and fixes every earlier layer's (`FlipsOver`, the copies
   fresh per layer: `Dependence.Independent`). `depth_sum_second_moment` and `flip_mean_zero` then give the hypotheses
   `residual_forward` reads (mean-zero, pairwise uncorrelated branches) and `residual_depth_sums`' orthogonal reading.
   `tieDecided_none` says what an accepted read rests on; `policy_tie_free` that a built channel's reading the same
   tied or not does not depend on the engine's `depth_tied` list. -/
import TensorEngine.Core.DepthTie
import TensorEngine.Proofs.Core.Orthogonal
import TensorEngine.Proofs.Core.Slices

namespace TensorEngine.Core.DepthTie

open Dependence Slices

universe u v

variable {ns : List Node} {cs : List Carry} {j : Nat}

theorem decide_sound (h : (decide ns cs)[j]? = some true) :
    ∃ n c, ns[j]? = some n ∧ c ∈ cs ∧ n.stream = some c.start ∧ n.out ≠ c.start ∧ writes ns c n ≠ [] ∧
      ∀ i ∈ writes ns c n, ∃ t k ps b, n.ins[i]? = some t ∧ Sliced.{u, v} ns cs t k ps b ∧ ps ≠ [] ∧
        (∀ p ∈ ps, p ∈ c.own) ∧ Through.{u, v} ns cs n i ps := by
  simp only [decide, List.getElem?_map, Option.map_eq_some_iff] at h
  obtain ⟨n, hn, hm⟩ := h
  unfold meanZeroAt at hm
  cases hc : carryOf cs n with
  | none => simp [hc] at hm
  | some c =>
    simp only [hc, Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff, List.all_eq_true] at hm
    obtain ⟨hne, hall⟩ := hm
    unfold carryOf at hc
    cases hs : n.stream with
    | none => simp [hs] at hc
    | some s =>
      simp only [hs, Option.bind_some] at hc
      split at hc
      · cases hc
      · rename_i hout
        have hfind := List.find?_some hc
        have hmem := List.mem_of_find?_eq_some hc
        have hstart : c.start = s := by simpa using hfind
        subst hstart
        refine ⟨n, c, hn, hmem, hs, fun he => hout (by simp [he]), hne, fun i hi => ?_⟩
        have hl := hall i hi
        simp only [localFlip, Option.any_eq_true] at hl
        obtain ⟨t, ht, hany⟩ := hl
        obtain ⟨⟨k, ps, b⟩, hf, hq⟩ := List.any_eq_true.mp hany
        simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff, List.all_eq_true,
          List.contains_iff_mem] at hq
        obtain ⟨⟨hps, hown⟩, hth⟩ := hq
        exact ⟨t, k, ps, b, ht, facts_sound hf, hps, hown, through_sound hth rfl⟩

open TensorEngine.Rules in
/-- In a built channel whose reading is the same tied or not, `depth_how` reads the same whatever the `depth_tied`
    list: the engine's decision is not read. -/
theorem policy_tie_free (op : OpInfo) (a : Assumptions) (ch : String) (tied : List String)
    (same : depthCoherencePolicy ch true a.depthCoherence = depthCoherencePolicy ch false a.depthCoherence) :
    opDepthCoherencePolicy op a ch = opDepthCoherencePolicy op { a with depthTied := tied } ch := by
  unfold opDepthCoherencePolicy
  cases a.depthTied.contains op.outputName <;> cases tied.contains op.outputName <;> simp_all

open TensorEngine.Rules in
/-- What an accepted depth tying read rests on: the core's mean-zero writes with the engine's flag untied, or a
    `depth_how` read in a built channel the same tied or not. -/
theorem tieDecided_none {env : Env} {own : Own} {how : Bool} (h : env.tieDecided own how = none) :
    (own.meanZero = true ∧ env.flag .depthTied = false) ∨
      (how = true ∧ builtChannels.contains env.ctx.channel = true ∧
        depthCoherencePolicy env.ctx.channel true env.ctx.assumptions.depthCoherence =
          depthCoherencePolicy env.ctx.channel false env.ctx.assumptions.depthCoherence) := by
  unfold Env.tieDecided at h
  dsimp only at h
  split at h
  · rename_i hc
    simp only [Bool.or_eq_true, Bool.and_eq_true, Bool.not_eq_true', beq_iff_eq] at hc
    rcases hc with ⟨h1, h2⟩ | ⟨⟨h1, h2⟩, h3⟩
    · exact Or.inl ⟨h1, h2⟩
    · exact Or.inr ⟨h1, h2, h3⟩
  · cases h

/-! ### Depth sums of writes that flip over the earlier layers -/

open MeasureTheory Orthogonal

variable {Ω ι : Type*} [MeasurableSpace Ω] {μ : Measure Ω}

/-- Layer `x`'s write flips over layer `y`'s: a measure-preserving involution negates `A x` and fixes `A y`. -/
def FlipsOver (μ : Measure Ω) (A : ι → Ω → ℝ) (x y : ι) : Prop :=
  ∃ σ : Ω → Ω, MeasurePreserving σ μ μ ∧ Function.Involutive σ ∧ (∀ ω, A x (σ ω) = -A x ω) ∧
    ∀ ω, A y (σ ω) = A y ω

theorem flipsOver_cross {A : ι → Ω → ℝ} {x y : ι} (h : FlipsOver μ A x y) :
    ∫ ω, A x ω * A y ω ∂μ = 0 := by
  obtain ⟨σ, hmp, hinv, hx, hy⟩ := h
  let B : Bool → Ω → ℝ := fun b => if b then A x else A y
  have hB : Negates μ B true := ⟨σ, hmp, hinv, fun ω => by simp [B, hx], fun z hz ω => by
    cases z
    · simp [B, hy]
    · exact absurd rfl hz⟩
  simpa [B] using cross_moment hB (y := false) (by decide)

/-- A write that flips (a measure-preserving involution negates it) has mean zero. -/
theorem flip_mean_zero {X : Ω → ℝ} {σ : Ω → Ω} (hmp : MeasurePreserving σ μ μ) (hinv : Function.Involutive σ)
    (hx : ∀ ω, X (σ ω) = -X ω) : ∫ ω, X ω ∂μ = 0 := by
  let e : Ω ≃ᵐ Ω := ⟨hinv.toPerm σ, hmp.measurable, hmp.measurable⟩
  have h1 : ∫ ω, X (σ ω) ∂μ = ∫ ω, X ω ∂μ := (hmp.integral_comp' (f := e) X :)
  have h2 : ∫ ω, X (σ ω) ∂μ = -∫ ω, X ω ∂μ := by
    simp only [hx]
    exact integral_neg _
  linarith

/-- Writes each flipping over every earlier layer's: the depth sum's second moment is the sum of the writes' (the
    orthogonal reading, `residual_depth_sums` (3)). -/
theorem depth_sum_second_moment [LinearOrder ι] {s : Finset ι} {A : ι → Ω → ℝ} (hL : ∀ x ∈ s, MemLp (A x) 2 μ)
    (hflip : ∀ x ∈ s, ∀ y ∈ s, y < x → FlipsOver μ A x y) :
    ∫ ω, (∑ x ∈ s, A x ω) ^ 2 ∂μ = ∑ x ∈ s, ∫ ω, A x ω ^ 2 ∂μ := by
  have hint : ∀ x ∈ s, ∀ y ∈ s, Integrable (fun ω => A x ω * A y ω) μ := fun x hx y hy =>
    (hL x hx).integrable_mul (hL y hy)
  have hexp : ∀ ω, (∑ x ∈ s, A x ω) ^ 2 = ∑ x ∈ s, ∑ y ∈ s, A x ω * A y ω := fun ω => by
    rw [sq, Finset.sum_mul_sum]
  simp_rw [hexp]
  rw [integral_finsetSum _ fun x hx => integrable_finsetSum _ fun y hy => hint x hx y hy]
  refine Finset.sum_congr rfl fun x hx => ?_
  rw [integral_finsetSum _ fun y hy => hint x hx y hy, Finset.sum_eq_single x]
  · simp only [sq]
  · intro y hy hne
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · exact flipsOver_cross (hflip x hx y hy hlt)
    · rw [show (fun ω => A x ω * A y ω) = fun ω => A y ω * A x ω from funext fun ω => mul_comm _ _]
      exact flipsOver_cross (hflip y hy x hx hgt)
  · intro hx'
    exact absurd hx hx'

end TensorEngine.Core.DepthTie
