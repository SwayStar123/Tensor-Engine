/- `Core/DepthTie.lean`'s decision and reads. `decide_sound`: a stream update decided mean zero has one stream slot
   and, at each other slot (a write), a slice (`Slices.Sliced`) of draws local to its block read through that slot
   alone (`Slices.Through`). The semantic step is trusted, as in `Proofs/Core/Slices.lean`, and no theorem here makes
   it: unrolled over the layers, flipping layer x's copy of those draws in an entry's class is a measure-preserving
   involution that negates that entry of layer x's write and fixes every earlier layer's (`FlipsOver`, entrywise).
   From `FlipsOver`, `flip_mean_zero` and `flipsOver_cross` give `residual_forward`'s hypotheses (mean-zero, pairwise
   uncorrelated branches) and `depth_sum_second_moment` the orthogonal reading of `residual_depth_sums`;
   `DepthTieClaims.lean` instantiates `residual_forward` and `residual_depth_bound` from it (`Flips`). `tieDecided_none` says what an accepted read rests on, `policy_tie_free` that a
   reading the same tied or not does not read the engine's `depth_tied` list, `readings_premised` that each depth
   reading key is claimless with a premise in `Generated.rests`. -/
import TensorEngine.Core.DepthTie
import TensorEngine.Generated.Rests
import TensorEngine.Proofs.Core.Orthogonal
import TensorEngine.Proofs.Core.Slices

namespace TensorEngine.Core.DepthTie

open Dependence Slices

universe u v

variable {ns : List Node} {cs : List Carry} {j : Nat}

theorem decide_sound (h : (decide ns cs)[j]? = some true) :
    ∃ n c, ns[j]? = some n ∧ c ∈ cs ∧ n.stream = some c.start ∧ n.out ≠ c.start ∧ writes ns c n ≠ [] ∧
      (writes ns c n).length + 1 = n.ins.length ∧ ∀ i ∈ writes ns c n, ∃ t k ps b, n.ins[i]? = some t ∧ Sliced.{u, v} ns cs t k ps b ∧ ps ≠ [] ∧
        (∀ p ∈ ps, p ∈ c.own) ∧ Through.{u, v} ns cs n i ps := by
  simp only [decide, List.getElem?_map, Option.map_eq_some_iff] at h
  obtain ⟨n, hn, hm⟩ := h
  unfold meanZeroAt at hm
  cases hc : carryOf cs n with
  | none => simp [hc] at hm
  | some c =>
    simp only [hc, Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff, List.all_eq_true] at hm
    obtain ⟨⟨hne, hlen⟩, hall⟩ := hm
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
        refine ⟨n, c, hn, hmem, hs, fun he => hout (by simp [he]), hne, by simpa using hlen, fun i hi => ?_⟩
        have hl := hall i hi
        simp only [localFlip, Option.any_eq_true] at hl
        obtain ⟨t, ht, hany⟩ := hl
        obtain ⟨⟨k, ps, b⟩, hf, hq⟩ := List.any_eq_true.mp hany
        simp only [Bool.and_eq_true, Bool.not_eq_true', List.isEmpty_eq_false_iff, List.all_eq_true,
          List.contains_iff_mem] at hq
        obtain ⟨⟨hps, hown⟩, hth⟩ := hq
        exact ⟨t, k, ps, b, ht, facts_sound hf, hps, hown, through_sound hth rfl⟩

open TensorEngine.Rules in
/-- Where the reading is the same tied or not, `depth_how` reads the same whatever the `depth_tied` list: the
    engine's decision is not read. -/
theorem policy_tie_free (op : OpInfo) (a : Assumptions) (ch : String) (tied : List String)
    (same : depthCoherencePolicy ch true a.depthCoherence = depthCoherencePolicy ch false a.depthCoherence) :
    opDepthCoherencePolicy op a ch = opDepthCoherencePolicy op { a with depthTied := tied } ch := by
  unfold opDepthCoherencePolicy
  cases a.depthTied.contains op.outputName <;> cases tied.contains op.outputName <;> simp_all

open TensorEngine.Rules in
/-- What an accepted depth tying read rests on: the core's mean-zero writes with the engine's flag untied, or a
    `depth_how` read in a built channel the same tied or not; a `depth_how` read only in a built channel or `prop`. -/
theorem tieDecided_none {env : Env} {own : Own} {how : Bool} (h : env.tieDecided own how = none) :
    (how = true → builtChannels.contains env.ctx.channel = true ∨ env.ctx.channel = "prop") ∧
      ((own.meanZero = true ∧ env.flag .depthTied = false) ∨
        (how = true ∧ builtChannels.contains env.ctx.channel = true ∧
          depthCoherencePolicy env.ctx.channel true env.ctx.assumptions.depthCoherence =
            depthCoherencePolicy env.ctx.channel false env.ctx.assumptions.depthCoherence)) := by
  unfold Env.tieDecided at h
  dsimp only at h
  split at h
  · rename_i hc
    cases how <;> simp_all
  · cases h

/-- Each depth reading key is claimless and rests on a premise in `Generated.rests`. -/
theorem readings_premised : ∀ r ∈ [builtAligned, builtAsserted, propIndependent],
    Generated.claimlessReadings.contains r = true ∧ Generated.rests.any (·.1 == r) = true := by
  decide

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
    ∫ ω, (∑ x ∈ s, A x ω) ^ 2 ∂μ = ∑ x ∈ s, ∫ ω, A x ω ^ 2 ∂μ :=
  sum_second_moment_of_cross hL fun x hx y hy hne => by
    rcases lt_or_gt_of_ne hne with hlt | hgt
    · exact flipsOver_cross (hflip x hx y hy hlt)
    · rw [show (fun ω => A x ω * A y ω) = fun ω => A y ω * A x ω from funext fun ω => mul_comm _ _]
      exact flipsOver_cross (hflip y hy x hx hgt)

end TensorEngine.Core.DepthTie
