/- Local soundness of the convex reads at init under `Pre/Mix.lean` (`pool`, `depth_read`, `attend` over sizes of
   scale N^0). Each executed `Ops` op is a convex read (`convexExec`): pool's and depth_read's own softmax weights over
   slots reading distinct entries (load: the inputs' size over the output's), attend's probabilities over its values
   (each read once per query: load K), row-stochastic by their certificate. Jensen per output entry
   (`depthmix_convex_bound_identity_holds`) and the slots' load give E ms(out) ≤ Σ_a load_a E ms(x_a), at the rule's
   exponent, which dominates every loaded input's. -/
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Data.List.GetD
import TensorEngine.AbsInt.Kinds.Softmax
import TensorEngine.AbsInt.Moments
import TensorEngine.AbsInt.Pre.Mix
import TensorEngine.AbsInt.Terms
import TensorEngine.OpsReal.ConvexRead
import TensorEngine.Proofs.DepthMix

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory Pre

variable {Ω : Type*} [MeasurableSpace Ω] {A : Finset String} {r : String → ℝ} {asm : String → Prop}
  {S : String → ℝ → MeasurableSpace Ω}

/-! ## The executed reads are convex reads -/

omit [MeasurableSpace Ω] in
/-- An input's entries at `N`, `ω` as the executed op reads them. -/
theorem inputs_getD_vals (ins : Inputs Ω) (N : ℝ) (ω : Ω) (a : ℕ) :
    (ins.vals.map (· N ω)).getD a 0 = (ins.vals.getD a 0) N ω := by
  simpa using List.getD_map ins.vals (0 : ℝ → Ω → ℕ → ℝ) (n := a) (fun v => v N ω)

omit [MeasurableSpace Ω] in
/-- An entry index below input `a`'s size names an input. -/
theorem lt_length_of_lt_dims {ins : Inputs Ω} {N : ℝ} {a j : ℕ} (h : j < (ins.dims.getD a 0) N) :
    a < ins.dims.length := by
  by_contra ha
  rw [List.getD_eq_default _ _ (not_lt.mp ha)] at h
  exact Nat.not_lt_zero _ h

omit [MeasurableSpace Ω] in
/-- An entry of input `a` is measurable where the inputs are. -/
theorem measurable_inputEntry {m : MeasurableSpace Ω} {ins : Inputs Ω} {N : ℝ} {a j : ℕ}
    (hj : j < (ins.dims.getD a 0) N)
    (hx : ∀ a < ins.dims.length, Measurable[m] fun ω (j : Fin ((ins.dims.getD a 0) N)) => (ins.vals.getD a 0) N ω j)
        :
    Measurable[m] fun ω => (ins.vals.map (· N ω)).getD a 0 j := by
  simp only [inputs_getD_vals]
  exact measurable_entry (hx a (lt_length_of_lt_dims hj)) hj

/-! ### Reads of distinct entries -/

omit [MeasurableSpace Ω] in
open Classical in
/-- Slots reading distinct input entries load each input `a` they read by its size over the output's: if then
    `d_a ≤ load_a od`, the reads' squares average to at most `Σ_a load_a ms(x_a)`. -/
theorem slotLoad_of_inj {od K : ℝ → ℕ} {slot : ℝ → ℕ → ℕ → Option (ℕ × ℕ)} {load : ℕ → ℝ}
    {ins : Inputs Ω}
    (hload : ∀ a, 0 ≤ load a)
    (hval : ∀ N : ℝ, 1 ≤ N → ∀ i < od N, ∀ k < K N, ∀ a j, slot N i k = some (a, j) →
      j < (ins.dims.getD a 0) N ∧ ((ins.dims.getD a 0) N : ℝ) ≤ load a * od N)
    (hinj : ∀ N : ℝ, 1 ≤ N → ∀ i < od N, ∀ k < K N, ∀ i' < od N, ∀ k' < K N, ∀ x,
      slot N i k = some x → slot N i' k' = some x → i = i' ∧ k = k') :
    SlotLoad od K slot load ins := by
  intro N hN
  refine ⟨fun i hi k hk a j h => ⟨lt_length_of_lt_dims (hval N hN i hi k hk a j h).1,
    (hval N hN i hi k hk a j h).1⟩, fun xs => ?_⟩
  set g : Option (ℕ × ℕ) → ℝ := fun o => slotVal xs o ^ 2
  set f : Fin (od N) × Fin (K N) → Option (ℕ × ℕ) := fun p => slot N p.1 p.2
  set U := (Finset.univ : Finset (Fin (od N) × Fin (K N))).filter fun p => f p ≠ none
  set A := (Finset.range ins.dims.length).filter fun a => ((ins.dims.getD a 0) N : ℝ) ≤ load a * od N
  set E := A.biUnion fun a => (Finset.range ((ins.dims.getD a 0) N)).image fun j => some (a, j)
  have hsum : ∑ i : Fin (od N), ∑ k : Fin (K N), g (slot N i k) ≤
      ∑ a ∈ A, ∑ j ∈ Finset.range ((ins.dims.getD a 0) N), xs.getD a 0 j ^ 2 := by
    rw [← Fintype.sum_prod_type']
    calc ∑ p, g (f p) = ∑ p ∈ U, g (f p) :=
          (Finset.sum_filter_of_ne (p := fun p => f p ≠ none) fun p _ h hp => h (by simp [g, hp, slotVal])).symm
      _ = ∑ o ∈ U.image f, g o := (Finset.sum_image fun p hp p' _ h => by
          obtain ⟨x, hx⟩ := Option.ne_none_iff_exists'.mp (Finset.mem_filter.mp hp).2
          obtain ⟨h1, h2⟩ := hinj N hN _ p.1.2 _ p.2.2 _ p'.1.2 _ p'.2.2 x hx (h.symm.trans hx)
          exact Prod.ext (Fin.ext h1) (Fin.ext h2)).symm
      _ ≤ ∑ o ∈ E, g o := Finset.sum_le_sum_of_subset_of_nonneg (fun o ho => by
          obtain ⟨p, hp, rfl⟩ := Finset.mem_image.mp ho
          obtain ⟨⟨a, j⟩, hx⟩ := Option.ne_none_iff_exists'.mp (Finset.mem_filter.mp hp).2
          obtain ⟨hj, hdl⟩ := hval N hN _ p.1.2 _ p.2.2 a j hx
          exact Finset.mem_biUnion.mpr ⟨a, Finset.mem_filter.mpr ⟨Finset.mem_range.mpr (lt_length_of_lt_dims hj),
            hdl⟩, Finset.mem_image.mpr ⟨j, Finset.mem_range.mpr hj, hx.symm⟩⟩) fun _ _ _ => sq_nonneg _
      _ = _ := by
          rw [Finset.sum_biUnion fun a _ b _ hab => Finset.disjoint_left.mpr fun o ha hb => by
            obtain ⟨j, -, rfl⟩ := Finset.mem_image.mp ha
            obtain ⟨j', -, h⟩ := Finset.mem_image.mp hb
            exact hab (Prod.mk.inj (Option.some.inj h)).1.symm]
          refine Finset.sum_congr rfl fun a _ => ?_
          rw [Finset.sum_image fun j _ j' _ h => (Prod.mk.inj (Option.some.inj h)).2]
          rfl
  refine (div_le_div_of_nonneg_right hsum (Nat.cast_nonneg _)).trans ?_
  rw [Finset.sum_div]
  refine le_trans (Finset.sum_le_sum fun a ha => ?_) (Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _)
    fun a _ _ => mul_nonneg (hload a) (ms_nonneg _ _))
  have hRHS : 0 ≤ load a * ms ((ins.dims.getD a 0) N) (xs.getD a 0) := mul_nonneg (hload a) (ms_nonneg _ _)
  rcases Nat.eq_zero_or_pos (od N) with h0 | hod
  · simpa [h0] using hRHS
  rcases Nat.eq_zero_or_pos ((ins.dims.getD a 0) N) with hd0 | hdp
  · simpa [hd0] using hRHS
  have hodr : (0 : ℝ) < od N := Nat.cast_pos.mpr hod
  have hdr : (0 : ℝ) < (ins.dims.getD a 0) N := Nat.cast_pos.mpr hdp
  have hS : 0 ≤ ∑ j ∈ Finset.range ((ins.dims.getD a 0) N), xs.getD a 0 j ^ 2 :=
    Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hdl := (Finset.mem_filter.mp ha).2
  rw [ms, div_le_iff₀ hodr, mul_div_assoc', div_mul_eq_mul_div, le_div_iff₀ hdr]
  nlinarith

/-- An executed read is a convex read with loads `load` by sub-probability weights, once its exec is `convexExec` of
    weights measurable in the inputs and own draws over slots reading distinct entries of inputs of size
    `≤ load_a od`. -/
theorem convexRead_of_inj {load : ℕ → ℝ} {K : ℝ → ℕ} {slot : ℝ → ℕ → ℕ → Option (ℕ × ℕ)}
    {wt : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℕ → ℝ} {n : Node Ω} {ins : Inputs Ω} {od : ℝ → ℕ}
    (hng : pretrainedShape n.op.p = false) (hlen : ins.dims.length = ins.vals.length) (hload : ∀ a, 0 ≤ load a)
    (hκ : n.κ = convexκ load) (hlaw : n.law = fun _ => {}) (hexec : n.exec = convexExec od K slot wt)
    (hval : ∀ N : ℝ, 1 ≤ N → ∀ i < od N, ∀ k < K N, ∀ a j, slot N i k = some (a, j) →
      j < (ins.dims.getD a 0) N ∧ ((ins.dims.getD a 0) N : ℝ) ≤ load a * od N)
    (hinj : ∀ N : ℝ, 1 ≤ N → ∀ i < od N, ∀ k < K N, ∀ i' < od N, ∀ k' < K N, ∀ x,
      slot N i k = some x → slot N i' k' = some x → i = i' ∧ k = k')
    (hW : WeightsMeas S n wt ins) (hsub : SubProb od K wt ins) :
    ∃ K slot wt, ConvexRead load K slot wt S n ins od ∧ SubProb od K wt ins :=
  ⟨K, slot, wt, ⟨hng, hlen, hload, hexec, hκ, hlaw, slotLoad_of_inj hload hval hinj, hW⟩, hsub⟩

/-! ### Pool -/

section pool

variable {L T R D d od : ℝ → ℕ}

/-- The value entry slot `s` of `poolExec`'s output `o` reads: position `blockPos i s` of its lane, channel `j`. -/
noncomputable def poolSlot (vix : ∀ N, Fin (L N) × Fin (T N) × Fin (D N) ≃ Fin (d N))
    (oix : ∀ N, Fin (L N) × Fin (T N / R N) × Fin (D N) ≃ Fin (od N)) : ℝ → ℕ → ℕ →
        Option (ℕ × ℕ) := fun N o s =>
  if h : o < od N ∧ s < R N then
    let t := (oix N).symm ⟨o, h.1⟩
    some (0, vix N (t.1, Ops.blockPos t.2.1 ⟨s, h.2⟩, t.2.2))
  else none

/-- `poolExec`'s weights: its block softmax of the biased logits. -/
noncomputable def poolWt (vix : ∀ N, Fin (L N) × Fin (T N) × Fin (D N) ≃ Fin (d N))
    (oix : ∀ N, Fin (L N) × Fin (T N / R N) × Fin (D N) ≃ Fin (od N))
    (bias : ∀ N, Ω → Fin (L N) × Fin (R N) × Fin (D N) → ℝ) : ℝ → Ω → List (ℕ → ℝ) → ℕ →
        ℕ → ℝ :=
  fun N ω xs o s =>
    if h : o < od N ∧ s < R N then
      let t := (oix N).symm ⟨o, h.1⟩
      Ops.softmaxRow (fun s' => xs.getD 1 0 (vix N (t.1, Ops.blockPos t.2.1 s', t.2.2)) + bias N ω (t.1, s', t.2.2))
        ⟨s, h.2⟩
    else 0

omit [MeasurableSpace Ω] in
theorem poolExec_eq (vix : ∀ N, Fin (L N) × Fin (T N) × Fin (D N) ≃ Fin (d N))
    (oix : ∀ N, Fin (L N) × Fin (T N / R N) × Fin (D N) ≃ Fin (od N))
    (bias : ∀ N, Ω → Fin (L N) × Fin (R N) × Fin (D N) → ℝ) :
    poolExec L T R D d od vix oix bias = convexExec od R (poolSlot vix oix) (poolWt vix oix bias) := by
  funext N ω xs o
  by_cases h : o < od N
  · simp only [poolExec, convexExec, poolSlot, poolWt, Ops.pool, h, ↓reduceDIte, ↓reduceIte, true_and, Fin.is_lt,
      slotVal,
      Fin.eta]
  · simp only [poolExec, convexExec, h, ↓reduceDIte, ↓reduceIte]

theorem pool_convexRead {load : ℕ → ℝ} {n : Node Ω} {ins : Inputs Ω}
    (vix : ∀ N, Fin (L N) × Fin (T N) × Fin (D N) ≃ Fin (d N))
    (oix : ∀ N, Fin (L N) × Fin (T N / R N) × Fin (D N) ≃ Fin (od N))
    (bias : ∀ N, Ω → Fin (L N) × Fin (R N) × Fin (D N) → ℝ)
    (hng : pretrainedShape n.op.p = false) (hload : ∀ a, 0 ≤ load a)
    (hκ : n.κ = convexκ load) (hlaw : n.law = fun _ => {}) (hdims : ins.dims = [d, d]) (hvals : ins.vals.length = 2)
    (hd : ∀ N : ℝ, 1 ≤ N → (d N : ℝ) ≤ load 0 * od N) (hb : OwnMeas S n bias)
    (hexec : n.exec = poolExec L T R D d od vix oix bias) :
    ∃ K slot wt, ConvexRead load K slot wt S n ins od ∧ SubProb od K wt ins := by
  refine convexRead_of_inj hng (by simp [hdims, hvals]) hload hκ hlaw (hexec.trans (poolExec_eq vix oix bias))
    (fun N hN i hi k hk a j h => ?_) (fun N _ i hi k hk i' hi' k' hk' x h h' => ?_)
    ⟨hb.1, fun N m _ hin hsrc i k => ?_⟩ fun N _ ω i hi => ?_
  · simp only [poolSlot, hi, hk, and_self, ↓reduceDIte, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨by simp [hdims], by simpa [hdims] using hd N hN⟩
  · simp only [poolSlot, hi, hk, hi', hk', and_self, ↓reduceDIte] at h h'
    obtain ⟨-, h2⟩ := Prod.mk.inj (Option.some.inj (h.trans h'.symm))
    obtain ⟨hl, hp⟩ := Prod.mk.inj ((vix N).injective (Fin.ext h2))
    obtain ⟨hp, hc⟩ := Prod.mk.inj hp
    obtain ⟨hi2, hs⟩ := Ops.blockPos_inj hp
    have h1 := congrArg Fin.val ((oix N).symm.injective (Prod.ext hl (Prod.ext hi2 hc)))
    have h3 := congrArg Fin.val hs
    simp only at h1 h3
    exact ⟨h1, h3⟩
  · by_cases h : i < od N ∧ k < R N
    · simp only [poolWt, h, and_self, ↓reduceDIte]
      refine measurable_softmaxRow (measurable_pi_iff.mpr fun s' => ?_) _
      exact (measurable_inputEntry (by simp [hdims]) hin).add (hb.2 N m hsrc _)
    · simp only [poolWt, h, ↓reduceDIte]
      exact @measurable_const _ _ _ m _
  · refine ⟨fun k hk => ?_, ?_⟩
    · simp only [poolWt, hi, hk, and_self, ↓reduceDIte]
      exact (Ops.softmaxRow_subProb _).1 _
    · simp only [poolWt, hi, true_and, Fin.is_lt, ↓reduceDIte, Fin.eta]
      exact (Ops.softmaxRow_subProb _).2

end pool

/-! ### Pool with overlap -/

section overlap

variable {L T R H d od : ℝ → ℕ}

/-- The value entry slot `s` of `poolOverlapExec`'s output `o` reads (`Ops.overlapSlot`; none for block 0's previous
    slots). -/
noncomputable def overlapSlotOf (vix : ∀ N, Fin (L N) × Fin (T N) × Fin (H N + H N) ≃ Fin (d N))
    (oix : ∀ N, Fin (L N) × Fin (T N / R N) × Fin (H N) ≃ Fin (od N)) : ℝ → ℕ → ℕ →
        Option (ℕ × ℕ) := fun N o s =>
  if h : o < od N ∧ s < R N + R N then
    let t := (oix N).symm ⟨o, h.1⟩
    (Ops.overlapSlot t.2.1 t.2.2 ⟨s, h.2⟩).map fun x => (0, vix N (t.1, x.1, x.2.2))
  else none

/-- `poolOverlapExec`'s weights: its masked block softmax of the biased logits. -/
noncomputable def overlapWt (vix : ∀ N, Fin (L N) × Fin (T N) × Fin (H N + H N) ≃ Fin (d N))
    (oix : ∀ N, Fin (L N) × Fin (T N / R N) × Fin (H N) ≃ Fin (od N))
    (bias : ∀ N, Ω → Fin (L N) × Fin (R N) × Fin (H N + H N) → ℝ) : ℝ → Ω → List (ℕ → ℝ) →
        ℕ → ℕ → ℝ :=
  fun N ω xs o s =>
    if h : o < od N ∧ s < R N + R N then
      let t := (oix N).symm ⟨o, h.1⟩
      Ops.causalSoftmaxRow (Ops.overlapLast t.2.1) (Ops.overlapLogit (fun p c => xs.getD 1 0 (vix N (t.1, p, c)))
        (fun b c => bias N ω (t.1, b, c)) t.2.1 t.2.2) ⟨s, h.2⟩
    else 0

omit [MeasurableSpace Ω] in
theorem poolOverlapExec_eq (vix : ∀ N, Fin (L N) × Fin (T N) × Fin (H N + H N) ≃ Fin (d N))
    (oix : ∀ N, Fin (L N) × Fin (T N / R N) × Fin (H N) ≃ Fin (od N))
    (bias : ∀ N, Ω → Fin (L N) × Fin (R N) × Fin (H N + H N) → ℝ) :
    poolOverlapExec L T R H d od vix oix bias =
      convexExec od (fun N => R N + R N) (overlapSlotOf vix oix) (overlapWt vix oix bias) := by
  funext N ω xs o
  by_cases h : o < od N
  · simp only [poolOverlapExec, convexExec, overlapSlotOf, overlapWt, Ops.poolOverlap, h, ↓reduceDIte, ↓reduceIte,
      true_and,
      Fin.is_lt, Fin.eta]
    congr 1
    funext s
    unfold Ops.overlapValue
    rcases Ops.overlapSlot ((oix N).symm ⟨o, h⟩).2.1 ((oix N).symm ⟨o, h⟩).2.2 s with _ | ⟨p, b, c⟩ <;> rfl
  · simp only [poolOverlapExec, convexExec, h, ↓reduceDIte, ↓reduceIte]

theorem poolOverlap_convexRead {load : ℕ → ℝ} {n : Node Ω} {ins : Inputs Ω}
    (vix : ∀ N, Fin (L N) × Fin (T N) × Fin (H N + H N) ≃ Fin (d N))
    (oix : ∀ N, Fin (L N) × Fin (T N / R N) × Fin (H N) ≃ Fin (od N))
    (bias : ∀ N, Ω → Fin (L N) × Fin (R N) × Fin (H N + H N) → ℝ)
    (hng : pretrainedShape n.op.p = false) (hload : ∀ a, 0 ≤ load a)
    (hκ : n.κ = convexκ load) (hlaw : n.law = fun _ => {}) (hdims : ins.dims = [d, d]) (hvals : ins.vals.length = 2)
    (hd : ∀ N : ℝ, 1 ≤ N → (d N : ℝ) ≤ load 0 * od N) (hb : OwnMeas S n bias)
    (hexec : n.exec = poolOverlapExec L T R H d od vix oix bias) :
    ∃ K slot wt, ConvexRead load K slot wt S n ins od ∧ SubProb od K wt ins := by
  refine convexRead_of_inj hng (by simp [hdims, hvals]) hload hκ hlaw
    (hexec.trans (poolOverlapExec_eq vix oix bias)) (fun N hN i hi k hk a j h => ?_)
    (fun N _ i hi k hk i' hi' k' hk' x h h' => ?_) ⟨hb.1, fun N m _ hin hsrc i k => ?_⟩ fun N _ ω i hi => ?_
  · simp only [overlapSlotOf, hi, hk, and_self, ↓reduceDIte, Option.map_eq_some_iff, Prod.mk.injEq] at h
    obtain ⟨_, -, rfl, rfl⟩ := h
    exact ⟨by simp [hdims], by simpa [hdims] using hd N hN⟩
  · simp only [overlapSlotOf, hi, hk, hi', hk', and_self, ↓reduceDIte, Option.map_eq_some_iff] at h h'
    obtain ⟨⟨p, b, c⟩, hx, rfl⟩ := h
    obtain ⟨⟨p', b', c'⟩, hx', he⟩ := h'
    obtain ⟨hl, hp⟩ := Prod.mk.inj ((vix N).injective (Fin.ext (Prod.mk.inj he).2))
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj hp
    obtain ⟨hi2, hj, hs⟩ := Ops.overlapSlot_inj hx' hx
    have h1 := congrArg Fin.val ((oix N).symm.injective (Prod.ext hl (Prod.ext hi2 hj)))
    have h3 := congrArg Fin.val hs
    simp only at h1 h3
    exact ⟨h1.symm, h3.symm⟩
  · by_cases h : i < od N ∧ k < R N + R N
    · simp only [overlapWt, h, and_self, ↓reduceDIte]
      refine @measurable_causalSoftmaxRow Ω m _ _ _ (fun s' => ?_) _
      unfold Ops.overlapLogit
      split
      · exact (measurable_inputEntry (by simp [hdims]) hin).add (hb.2 N m hsrc _)
      · exact @measurable_const _ _ _ m _
    · simp only [overlapWt, h, ↓reduceDIte]
      exact @measurable_const _ _ _ m _
  · refine ⟨fun k hk => ?_, ?_⟩
    · simp only [overlapWt, hi, hk, and_self, ↓reduceDIte]
      exact (Ops.causalSoftmaxRow_prob' _ _).1 _
    · simp only [overlapWt, hi, true_and, Fin.is_lt, ↓reduceDIte, Fin.eta]
      have := Ops.causalSoftmaxRow_sum (Ops.overlapLast ((oix N).symm ⟨i, hi⟩).2.1) (Ops.overlapLogit
        (fun p c => (List.map (fun x => x N ω) ins.vals).getD 1 0 ↑((vix N) (((oix N).symm ⟨i, hi⟩).1, p, c)))
        (fun b c => bias N ω (((oix N).symm ⟨i, hi⟩).1, b, c)) ((oix N).symm ⟨i, hi⟩).2.1
            ((oix N).symm ⟨i, hi⟩).2.2)
      exact this.le

end overlap

/-! ### Depth read -/

section depthRead

variable {L Sd P F d0 d1 od : ℝ → ℕ}

/-- The source entry slot `s` of `depthReadExec`'s output `o` reads: the stack's entry `s` (input 0), or the partial
    sum `s − Sd` (input 1), at its position and feature. -/
noncomputable def depthSlot (six : ∀ N, Fin (L N) × Fin (Sd N) × Fin (F N) ≃ Fin (d0 N))
    (pix : ∀ N, Fin (L N) × Fin (P N) × Fin (F N) ≃ Fin (d1 N))
        (oix : ∀ N, Fin (L N) × Fin (F N) ≃ Fin (od N)) :
    ℝ → ℕ → ℕ → Option (ℕ × ℕ) := fun N o s =>
  if h : o < od N ∧ s < Sd N + P N then
    let t := (oix N).symm ⟨o, h.1⟩
    if hs : s < Sd N then some (0, six N (t.1, ⟨s, hs⟩, t.2)) else some
        (1, pix N (t.1, ⟨s - Sd N, by omega⟩, t.2))
  else none

/-- `depthReadExec`'s weights: the softmax over the sources of the query on their keys. -/
noncomputable def depthWt (eps : ℝ) (six : ∀ N, Fin (L N) × Fin (Sd N) × Fin (F N) ≃ Fin (d0 N))
    (pix : ∀ N, Fin (L N) × Fin (P N) × Fin (F N) ≃ Fin (d1 N))
        (oix : ∀ N, Fin (L N) × Fin (F N) ≃ Fin (od N))
    (query : ∀ N, Ω → Fin (F N) → ℝ) : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℕ → ℝ :=
        fun N ω xs o s =>
  if h : o < od N ∧ s < Sd N + P N then
    let t := (oix N).symm ⟨o, h.1⟩
    let v := Ops.depthSources (fun s f => xs.getD 0 0 (six N (t.1, s, f))) fun p f => xs.getD 1 0 (pix N (t.1, p, f))
    Ops.softmaxRow (fun s' => Ops.dot (F N) (Ops.rmsnorm eps (v s')) (query N ω)) ⟨s, h.2⟩
  else 0

omit [MeasurableSpace Ω] in
theorem depthReadExec_eq (eps : ℝ) (six : ∀ N, Fin (L N) × Fin (Sd N) × Fin (F N) ≃ Fin (d0 N))
    (pix : ∀ N, Fin (L N) × Fin (P N) × Fin (F N) ≃ Fin (d1 N))
        (oix : ∀ N, Fin (L N) × Fin (F N) ≃ Fin (od N))
    (query : ∀ N, Ω → Fin (F N) → ℝ) :
    depthReadExec eps L Sd P F d0 d1 od six pix oix query =
      convexExec od (fun N => Sd N + P N) (depthSlot six pix oix) (depthWt eps six pix oix query) := by
  funext N ω xs o
  by_cases h : o < od N
  · simp only [depthReadExec, convexExec, depthSlot, depthWt, Ops.depthRead, h, ↓reduceDIte, ↓reduceIte, true_and,
      Fin.is_lt, Fin.eta]
    congr 1
    funext s
    by_cases hs : s.val < Sd N <;> simp [Ops.depthSources, hs, slotVal]
  · simp only [depthReadExec, convexExec, h, ↓reduceDIte, ↓reduceIte]

theorem depthRead_convexRead {load : ℕ → ℝ} {n : Node Ω} {ins : Inputs Ω} (eps : ℝ)
    (six : ∀ N, Fin (L N) × Fin (Sd N) × Fin (F N) ≃ Fin ((ins.dims.getD 0 0) N))
    (pix : ∀ N, Fin (L N) × Fin (P N) × Fin (F N) ≃ Fin ((ins.dims.getD 1 0) N))
    (oix : ∀ N, Fin (L N) × Fin (F N) ≃ Fin (od N)) (query : ∀ N, Ω → Fin (F N) → ℝ)
    (hng : pretrainedShape n.op.p = false) (hload : ∀ a, 0 ≤ load a) (hκ : n.κ = convexκ load)
    (hlaw : n.law = fun _ => {}) (hlen : ins.dims.length = ins.vals.length)
    (hd : ∀ N : ℝ, 1 ≤ N → ∀ a < ins.dims.length, ((ins.dims.getD a 0) N : ℝ) ≤ load a * od N)
    (hq : OwnMeas S n query)
    (hexec : n.exec = depthReadExec eps L Sd P F (ins.dims.getD 0 0) (ins.dims.getD 1 0) od six pix oix query) :
    ∃ K slot wt, ConvexRead load K slot wt S n ins od ∧ SubProb od K wt ins := by
  refine convexRead_of_inj hng hlen hload hκ hlaw (hexec.trans (depthReadExec_eq eps six pix oix query))
    (fun N hN i hi k hk a j h => ?_) (fun N _ i hi k hk i' hi' k' hk' x h h' => ?_)
    ⟨hq.1, fun N m _ hin hsrc i k => ?_⟩ fun N _ ω i hi => ?_
  · have hj : j < (ins.dims.getD a 0) N := by
      simp only [depthSlot, hi, hk, and_self, ↓reduceDIte] at h
      split_ifs at h <;> obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h) <;> exact Fin.is_lt _
    exact ⟨hj, hd N hN a (lt_length_of_lt_dims hj)⟩
  · simp only [depthSlot, hi, hk, hi', hk', and_self, ↓reduceDIte] at h h'
    split_ifs at h h' with hs hs' hs' <;> obtain rfl := Option.some.inj h <;>
      obtain ⟨ha, he⟩ := Prod.mk.inj (Option.some.inj h') <;> try simp at ha
    · obtain ⟨hl, hp⟩ := Prod.mk.inj ((six N).injective (Fin.ext he))
      obtain ⟨hs2, hf⟩ := Prod.mk.inj hp
      have h1 := congrArg Fin.val ((oix N).symm.injective (Prod.ext hl hf))
      have h3 := congrArg Fin.val hs2
      simp only at h1 h3
      exact ⟨h1.symm, h3.symm⟩
    · obtain ⟨hl, hp⟩ := Prod.mk.inj ((pix N).injective (Fin.ext he))
      obtain ⟨hs2, hf⟩ := Prod.mk.inj hp
      have h1 := congrArg Fin.val ((oix N).symm.injective (Prod.ext hl hf))
      have h3 := congrArg Fin.val hs2
      simp only at h1 h3
      exact ⟨h1.symm, by omega⟩
  · by_cases h : i < od N ∧ k < Sd N + P N
    · simp only [depthWt, h, and_self, ↓reduceDIte]
      refine measurable_softmaxRow (measurable_pi_iff.mpr fun s' => ?_) _
      simp only [Ops.dot_eq]
      refine Finset.measurable_sum _ fun f _ => (Ops.measurable_rmsnorm eps (fun f' => ?_) f).mul (hq.2 N m hsrc f)
      unfold Ops.depthSources
      split
      · exact measurable_inputEntry (Fin.is_lt _) hin
      · exact measurable_inputEntry (Fin.is_lt _) hin
    · simp only [depthWt, h, ↓reduceDIte]
      exact @measurable_const _ _ _ m _
  · refine ⟨fun k hk => ?_, ?_⟩
    · simp only [depthWt, hi, hk, and_self, ↓reduceDIte]
      exact (Ops.softmaxRow_subProb _).1 _
    · simp only [depthWt, hi, true_and, Fin.is_lt, ↓reduceDIte, Fin.eta]
      exact (Ops.softmaxRow_subProb _).2

end depthRead

/-! ### Attend -/

section attend

variable {L Q K C dp dv od : ℝ → ℕ}

/-- The value entry slot `k` of `attendExec`'s output `o = oix (l, q, c)` reads: `vix (l, k, c)` (input 1). -/
noncomputable def attendSlot (vix : ∀ N, Fin (L N) × Fin (K N) × Fin (C N) ≃ Fin (dv N))
    (oix : ∀ N, Fin (L N) × Fin (Q N) × Fin (C N) ≃ Fin (od N)) : ℝ → ℕ → ℕ → Option (ℕ × ℕ) :=
        fun N o k =>
  if h : o < od N ∧ k < K N then
    let t := (oix N).symm ⟨o, h.1⟩
    some (1, vix N (t.1, ⟨k, h.2⟩, t.2.2))
  else none

/-- Attend's weights: the probability (input 0) at `wslot`, on the output's keys. -/
noncomputable def attendWt (od K : ℝ → ℕ) (wslot : ℝ → ℕ → ℕ → ℕ) : ℝ → Ω →
    List (ℕ → ℝ) → ℕ → ℕ → ℝ :=
  fun N _ xs o k => if o < od N ∧ k < K N then xs.getD 0 0 (wslot N o k) else 0

omit [MeasurableSpace Ω] in
theorem attendExec_eq (pix : ∀ N, Fin (L N) × Fin (Q N) × Fin (K N) ≃ Fin (dp N))
    (vix : ∀ N, Fin (L N) × Fin (K N) × Fin (C N) ≃ Fin (dv N))
    (oix : ∀ N, Fin (L N) × Fin (Q N) × Fin (C N) ≃ Fin (od N)) :
    attendExec (Ω := Ω) L Q K C dp dv od pix vix oix =
      convexExec od K (attendSlot vix oix) (attendWt od K (attendWslot Q K pix oix)) := by
  funext N ω xs o
  by_cases h : o < od N
  · simp only [attendExec, convexExec, attendSlot, attendWt, attendWslot, Ops.attendMap, h, ↓reduceDIte,
      ↓reduceIte,
      true_and, Fin.is_lt, Fin.eta, slotVal]
  · simp only [attendExec, convexExec, h, ↓reduceDIte, ↓reduceIte]

omit [MeasurableSpace Ω] in
/-- A sum over the output entries `oix (l, q, c)` of a function of `(l, q, c)`. -/
theorem sum_oix {X : Type*} [Fintype X] {od : ℕ} (e : X ≃ Fin od) (g : X → ℝ) :
    ∑ o : Fin od, g (e.symm ⟨o.val, o.isLt⟩) = ∑ x, g x := by
  simp only [Fin.eta]
  exact Equiv.sum_comp e.symm g

omit [MeasurableSpace Ω] in
/-- A sum over the entries `ix x` of an input, as its `range` sum. -/
theorem sum_ix {X : Type*} [Fintype X] {d : ℕ} (e : X ≃ Fin d) (x : ℕ → ℝ) :
    ∑ y, x (e y) = ∑ j ∈ Finset.range d, x j := by
  rw [Equiv.sum_comp e (fun j : Fin d => x j), Fin.sum_univ_eq_sum_range]

omit [MeasurableSpace Ω] in
/-- A read of each of `L K n` entries `m` times each by `L m n` outputs over `K ≤ CK` keys averages to at most `CK`
    times their mean square. -/
theorem mult_read_le {Sm CK : ℝ} {L m n K : ℕ} (hS : 0 ≤ Sm) (hK : (K : ℝ) ≤ CK) (hK0 : K = 0 → Sm = 0) :
    m * Sm / (L * (m * n) : ℕ) ≤ CK * (Sm / (L * (K * n) : ℕ)) := by
  have hCK : 0 ≤ CK := (Nat.cast_nonneg K).trans hK
  rcases Nat.eq_zero_or_pos (L * (m * n)) with h0 | hpos
  · rw [h0, Nat.cast_zero, div_zero]
    exact mul_nonneg hCK (div_nonneg hS (Nat.cast_nonneg _))
  rcases Nat.eq_zero_or_pos K with rfl | hKp
  · simp [hK0 rfl]
  obtain ⟨hL, hm, hn⟩ : 0 < L ∧ 0 < m ∧ 0 < n := ⟨Nat.pos_of_mul_pos_right hpos,
    Nat.pos_of_mul_pos_right (Nat.pos_of_mul_pos_left hpos), Nat.pos_of_mul_pos_left (Nat.pos_of_mul_pos_left hpos)⟩
  have hL' : (0 : ℝ) < L := Nat.cast_pos.mpr hL
  have hm' : (0 : ℝ) < m := Nat.cast_pos.mpr hm
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hK' : (0 : ℝ) < K := Nat.cast_pos.mpr hKp
  push_cast
  rw [show (m : ℝ) * Sm / (L * (m * n)) = K * (Sm / (L * (K * n))) by field_simp]
  exact mul_le_mul_of_nonneg_right hK (div_nonneg hS (by positivity))

omit [MeasurableSpace Ω] in
/-- Attend's reads of the values load them by its keys `K`: their squares average to `K ms(v)` (each value read by
    every query). -/
theorem attend_values_load (vix : ∀ N, Fin (L N) × Fin (K N) × Fin (C N) ≃ Fin (dv N))
    (oix : ∀ N, Fin (L N) × Fin (Q N) × Fin (C N) ≃ Fin (od N)) {CK N : ℝ} (hK : (K N : ℝ) ≤ CK)
    (xs : List (ℕ → ℝ)) :
        (∑ o : Fin (od N), ∑ k : Fin (K N), slotVal xs (attendSlot vix oix N o k) ^ 2) / od N ≤
      CK * ms (dv N) (xs.getD 1 0) := by
  have hsum : ∑ o : Fin (od N), ∑ k : Fin (K N), slotVal xs (attendSlot vix oix N o k) ^ 2 =
      Q N * ∑ j ∈ Finset.range (dv N), xs.getD 1 0 j ^ 2 := by
    simp only [attendSlot, Fin.is_lt, true_and, ↓reduceDIte, slotVal]
    rw [sum_oix (oix N) fun t => ∑ k : Fin (K N), xs.getD 1 0 (vix N (t.1, ⟨k, k.2⟩, t.2.2)) ^ 2,
      ← sum_ix (vix N) fun j => xs.getD 1 0 j ^ 2]
    simp only [Fin.eta, Fintype.sum_prod_type, Finset.mul_sum]
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [Finset.sum_comm]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, Finset.mul_sum]
    exact Finset.sum_comm
  have hod : od N = L N * (Q N * C N) := by simpa using (Fintype.card_congr (oix N)).symm
  have hdv : dv N = L N * (K N * C N) := by simpa using (Fintype.card_congr (vix N)).symm
  rw [hsum, ms, hod, hdv]
  exact mult_read_le (Finset.sum_nonneg fun _ _ => sq_nonneg _) hK fun h => by simp [h]

omit [MeasurableSpace Ω] in
/-- Attend's reads of the probabilities load them by its keys `K`: each read once per value channel, their squares
    average to `K ms(p)`. -/
theorem attend_weights_load (pix : ∀ N, Fin (L N) × Fin (Q N) × Fin (K N) ≃ Fin (dp N))
    (oix : ∀ N, Fin (L N) × Fin (Q N) × Fin (C N) ≃ Fin (od N)) {CK N : ℝ} (hK : (K N : ℝ) ≤ CK)
        (x : ℕ → ℝ) :
    (∑ o : Fin (od N), ∑ k : Fin (K N), x (attendWslot Q K pix oix N o k) ^ 2) / od N ≤ CK * ms (dp N) x := by
  have hsum : ∑ o : Fin (od N), ∑ k : Fin (K N), x (attendWslot Q K pix oix N o k) ^ 2 =
      C N * ∑ j ∈ Finset.range (dp N), x j ^ 2 := by
    simp only [attendWslot, Fin.is_lt, true_and, ↓reduceDIte]
    rw [sum_oix (oix N) fun t => ∑ k : Fin (K N), x (pix N (t.1, t.2.1, ⟨k, k.2⟩)) ^ 2,
      ← sum_ix (pix N) fun j => x j ^ 2]
    simp only [Fin.eta, Fintype.sum_prod_type, Finset.mul_sum]
    refine Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun q _ => ?_
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, Finset.mul_sum]
  have hod : od N = L N * (C N * Q N) := by
    rw [Nat.mul_comm (C N)]
    simpa using (Fintype.card_congr (oix N)).symm
  have hdp : dp N = L N * (K N * Q N) := by
    rw [Nat.mul_comm (K N)]
    simpa using (Fintype.card_congr (pix N)).symm
  rw [hsum, ms, hod, hdp]
  exact mult_read_le (Finset.sum_nonneg fun _ _ => sq_nonneg _) hK fun h => by simp [h]

/-- `attendFixed` executes a convex read of the values (load `CK`) by its probabilities read at `attendWslot`, each
    read by at most `CK od / d_p` slots. -/
theorem attend_convexRead {CK : ℝ} {A : Finset String} {r : String → ℝ} {asm : String → Prop} {n : Node Ω}
    {μ : Measure Ω} {ins : Inputs Ω} {od : ℝ → ℕ} (h : attendFixed CK A r asm S n μ ins od) :
    ∃ K slot, ∃ wslot : ℝ → ℕ → ℕ → ℕ,
      ConvexRead (fun a => if a = 1 then CK else 0) K slot (attendWt od K wslot) S n ins od ∧
      ins.dims.length = 2 ∧ IsProbabilityMeasure μ ∧ n.missingFact = rowsMissing od K wslot ∧
      ∃ kx, n.op.op.keys = some kx ∧ Exp.val A r kx = 0 ∧ ∀ N : ℝ, 1 ≤ N → 0 < od N ∧
          (K N : ℝ) ≤ CK ∧
        ∀ x : ℕ → ℝ, (∑ i : Fin (od N), ∑ k : Fin (K N), x (wslot N i k) ^ 2) / od N ≤
          CK * ms ((ins.dims.getD 0 0) N) x := by
  obtain ⟨-, hng, hκ, hlaw, hμ, hsrc, L, Q, K, C, dp, dv, pix, vix, oix, hdims, hvals, hexec, hmiss, kx, hkx, hkx0,
    hb⟩ := h
  have hCK : ∀ a, 0 ≤ (if a = 1 then CK else 0) := fun a => by
    split_ifs
    · exact (Nat.cast_nonneg _).trans (hb 1 le_rfl).2
    · exact le_rfl
  refine ⟨K, attendSlot vix oix, attendWslot Q K pix oix, ⟨hng, by simp [hdims, hvals], hCK,
    hexec.trans (attendExec_eq pix vix oix), hκ, hlaw, fun N hN => ⟨fun i hi k hk a j hs => ?_, fun xs => ?_⟩,
    hsrc, fun N m _ hin _ i k => ?_⟩, by simp [hdims], hμ, hmiss, kx, hkx, hkx0, fun N hN =>
    ⟨(hb N hN).1, (hb N hN).2, fun x => by simpa [hdims] using attend_weights_load pix oix (hb N hN).2 x⟩⟩
  · simp only [attendSlot, hi, hk, and_self, ↓reduceDIte, Option.some.injEq, Prod.mk.injEq] at hs
    obtain ⟨rfl, rfl⟩ := hs
    exact ⟨by simp [hdims], by simp [hdims]⟩
  · simpa [hdims, Finset.sum_range_succ] using attend_values_load vix oix (hb N hN).2 xs
  · by_cases h : i < od N ∧ k < K N
    · simp only [attendWt, h, and_self, ↓reduceIte, attendWslot, ↓reduceDIte]
      exact measurable_inputEntry (by simp [hdims]) hin
    · simp only [attendWt, h, ↓reduceIte]
      exact @measurable_const _ _ _ m _

end attend

/-! ### Reading the rules -/

section rules

/-- `pool`'s forward exponent dominates its values' when the block size is of scale `N^0` (the noise term
    `x − size/2` of claims.CONVEX_MEAN_PLUS_NOISE). -/
theorem pool_rule_val (hr : ∀ a, 0 ≤ r a) {op : OpInfo} (hk : op.kind = "pool") {p : Option ParamScales}
    (hng : pretrainedShape p = false) {inputs : List ℕ} {ctx : Ctx} {b x z e : Exp} (hb : op.block = some b)
    (hb0 : val A r b = 0) (h : (forwardNode op inputs p ctx).rule [x, z] = some e) : val A r x ≤ val A r e := by
  obtain ⟨ts, eff, hrun, -, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  simp only [forwardPrim, hk, Gen.forwardRules, RuleSet.runForward] at hrun
  obtain ⟨_, s1, -, h1⟩ := eval_seq_run hrun
  obtain ⟨_, s2, -, h2⟩ := eval_seq_run h1
  obtain ⟨ts0, h3, rfl⟩ := eval_prune_run h2
  obtain ⟨vals, s3, h4, h5⟩ := eval_claim_run h3
  obtain ⟨ks, s4, vs, h6, h7, rfl⟩ := evalArgs_cons h4
  obtain ⟨xs, s5, ws, h8, h9, rfl⟩ := evalArgs_cons h7
  obtain ⟨ms, s6, us, -, h11, rfl⟩ := evalArgs_cons h9
  obtain rfl := evalArgs_nil h11
  obtain rfl := eval_pure_run (fun s => by simp [eval, Env.var, need, hb]; rfl) h6
  obtain rfl := eval_pure_run (fun s => by simp [eval, nth, need]; rfl) h8
  set t := (Exp.one.add x).add (b.smul (-1 / 2))
  have ht : [("noise", (1 : Rat)), ("size", -1 / 2)] ∈ Claims.CONVEX_MEAN_PLUS_NOISE.terms := by
    simp [Claims.CONVEX_MEAN_PLUS_NOISE]
  have hmem : t ∈ ts0 := by
    cases ms with
    | nil =>
      exact mem_claimTerms (e := [("size", b), ("noise", x)]) h5 (by simp [combinations]) ht
        (by norm_num [Claim.termValue, t]; rfl)
    | cons m ms =>
      exact mem_claimTerms (e := [("size", b), ("noise", x), ("mean", m)]) h5 (by simp [combinations]) ht
        (by norm_num [Claim.termValue, t]; rfl)
  simpa [t, hb0] using val_le_of_prune (A := A) hr hmem hm

/-- `attend`'s forward exponent dominates its noise term `keys/2 + weight + noise` (claims.ATTEND_MEAN_PLUS_NOISE,
    in either branch of its mean). -/
theorem attend_rule_val (hr : ∀ a, 0 ≤ r a) {op : OpInfo} (hk : op.kind = "attend") {p : Option ParamScales}
    (hng : pretrainedShape p = false) {inputs : List ℕ} {ctx : Ctx} {kx w v e : Exp} (hkx : op.keys = some kx)
    (h : (forwardNode op inputs p ctx).rule [w, v] = some e) :
    val A r kx / 2 + val A r w + val A r v ≤ val A r e := by
  obtain ⟨ts, eff, hrun, -, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  simp only [forwardPrim, hk, Gen.forwardRules, RuleSet.runForward] at hrun
  obtain ⟨ts0, h3, rfl⟩ := eval_prune_run hrun
  obtain ⟨vals, s3, h4, h5⟩ := eval_claim_run h3
  obtain ⟨ks, s4, vs, h6, h7, rfl⟩ := evalArgs_cons h4
  obtain ⟨ws, s5, vs, h8, h9, rfl⟩ := evalArgs_cons h7
  obtain ⟨xs, s6, vs, h10, h11, rfl⟩ := evalArgs_cons h9
  obtain ⟨ms, s7, us, -, h13, rfl⟩ := evalArgs_cons h11
  obtain rfl := evalArgs_nil h13
  obtain rfl := eval_pure_run (fun s => by simp [eval, Env.attr, Gen.softmaxVisible, hkx]; rfl) h6
  obtain rfl := eval_pure_run (fun s => by simp [eval, nth, need]; rfl) h8
  obtain rfl := eval_pure_run (fun s => by simp [eval, nth, need]; rfl) h10
  set t := ((Exp.one.add (kx.smul (1 / 2))).add w).add v
  have ht : [("size", (1 / 2 : Rat)), ("weight", 1), ("noise", 1)] ∈ Claims.ATTEND_MEAN_PLUS_NOISE.terms := by
    simp [Claims.ATTEND_MEAN_PLUS_NOISE]
  have hmem : t ∈ ts0 := by
    cases ms with
    | nil =>
      exact mem_claimTerms (e := [("size", kx), ("weight", w), ("noise", v)]) h5 (by simp [combinations]) ht
        (by norm_num [Claim.termValue, t]; rfl)
    | cons m ms =>
      exact mem_claimTerms (e := [("size", kx), ("weight", w), ("noise", v), ("mean", m)]) h5
        (by simp [combinations]) ht (by norm_num [Claim.termValue, t]; rfl)
  have := val_le_of_prune (A := A) hr hmem hm
  simp only [t, val_add, val_smul, val_one] at this
  push_cast at this
  linarith

set_option linter.unusedSimpArgs false in
/-- `depth_read`'s forward exponent dominates each input's (its stack and partial) when the stack depth is of scale
    `N^0`, in every branch of its rule. -/
theorem depthRead_rule_val (hr : ∀ a, 0 ≤ r a) {op : OpInfo} (hk : op.kind = "depth_read") {p : Option ParamScales}
    (hng : pretrainedShape p = false) {inputs : List ℕ} {ctx : Ctx} {δ e : Exp} {xs : List Exp}
    (hδ : op.stackDepth = some δ) (hδ0 : val A r δ = 0) (hL : op.inputSizes.length = xs.length)
    (hL2 : xs.length ≤ 2) (h : (forwardNode op inputs p ctx).rule xs = some e) : ∀ t ∈ xs,
        val A r t ≤ val A r e := by
  obtain ⟨ts, eff, hrun, -, hm⟩ := forwardNode_ok h
  rw [forward_of_noGrown hng] at hrun
  have key : ∀ t ∈ xs, ∃ u ∈ ts, val A r u = val A r t := by
    obtain rfl | ⟨x, rfl⟩ | ⟨x, z, rfl⟩ : xs = [] ∨ (∃ x, xs = [x]) ∨ ∃ x z, xs = [x, z] := by
      match xs, hL2 with
      | [], _ => exact Or.inl rfl
      | [x], _ => exact Or.inr (Or.inl ⟨x, rfl⟩)
      | [x, z], _ => exact Or.inr (Or.inr ⟨x, z, rfl⟩)
    · simp
    all_goals
      simp [forwardPrim, hk, Gen.forwardRules, RuleSet.runForward, eval, hδ, nth, need, Env.var, holds,
        Gen.depthReadForward, Gen.depthReadWeight, Gen.depthReadSources, Gen.depthReadPartial, Gen.depthReadConvex,
        hL, Env.currentItem, Env.itemRead, claimTerms, combinations, Claim.present, Claim.exponent, Claim.termValue,
        Claims.DEPTHMIX_MEAN, Claims.DEPTHMIX_CONVEX_BOUND, Claims.DEPTHMIX_UNIFORM_WEIGHTS, List.range'] at hrun
      cases p with
      | none => simp at hrun; cases hrun
      | some q =>
        norm_num at hrun
        split_ifs at hrun
        · obtain ⟨rfl, -⟩ := Prod.mk.inj (Except.ok.inj hrun)
          norm_num [hδ0]
        · obtain ⟨rfl, -⟩ := Prod.mk.inj (Except.ok.inj hrun)
          norm_num [hδ0]
        · -- a random pseudo-query: its logits' requirement, then one convex bound per input
          obtain ⟨_, _, -, hrun⟩ := run_bind_ok' _ _ _ _ _ hrun
          obtain ⟨_, _, -, hrun⟩ := run_bind_ok' _ _ _ _ _ hrun
          rw [StateT.run_map] at hrun
          obtain ⟨_, -, hv⟩ := except_map_ok hrun
          obtain ⟨rfl, -⟩ := Prod.mk.inj hv
          norm_num
  intro t ht
  obtain ⟨u, hu, hv⟩ := key t ht
  exact hv ▸ val_le_maxList A r hr hm u hu

end rules

/-! ### Convex reads -/

section convex

/-- Jensen for sub-probability weights (`depthmix_convex_bound_identity_holds` on one feature): the executed
    `Ops.attend`'s square is at most the sum of the values' squares. -/
theorem attend_sq_le_sum_sq {K : ℕ} {w y : Fin K → ℝ} (hw : ∀ k, 0 ≤ w k) (hs : ∑ k, w k ≤ 1) :
    Ops.attend w y ^ 2 ≤ ∑ k, y k ^ 2 := by
  have hx : ∀ s, ∑ _j : Fin 1, y s ^ 2 ≤ ∑ s, y s ^ 2 := fun s => by
    simpa using Finset.single_le_sum (f := fun s => y s ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ s)
  have h := (depthmix_convex_bound_identity_holds K 1 w (fun s _ => y s) (∑ s, y s ^ 2) hw hs hx
    (Finset.sum_nonneg fun _ _ => sq_nonneg _)).1
  simp only [Finset.univ_unique, Finset.sum_singleton] at h
  rw [Ops.attend_eq]
  refine h.trans (Finset.sum_le_sum fun k _ => ?_)
  have hk : w k ≤ 1 := (Finset.single_le_sum (fun j _ => hw j) (Finset.mem_univ k)).trans hs
  nlinarith [sq_nonneg (y k)]

omit [MeasurableSpace Ω] in
/-- A convex read's output mean square is at most `Σ_a load_a ms(x_a)`, every draw. -/
theorem convexExec_ms_le {od K : ℝ → ℕ} {slot : ℝ → ℕ → ℕ → Option (ℕ × ℕ)}
    {wt : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℕ → ℝ} {load : ℕ → ℝ} {ins : Inputs Ω} {N : ℝ}
    (hw : SubProbAt od K wt ins N) (hL : SlotLoad od K slot load ins) (hN : 1 ≤ N) (ω : Ω) :
    ms (od N) (convexExec od K slot wt N ω (ins.vals.map (· N ω))) ≤
      ∑ a ∈ Finset.range ins.dims.length, load a * ms ((ins.dims.getD a 0) N) ((ins.vals.getD a 0) N ω) := by
  have h := (hL N hN).2 (ins.vals.map (· N ω))
  simp only [inputs_getD_vals] at h
  refine le_trans ?_ h
  rw [ms, Finset.sum_range]
  refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg _)
  simp only [convexExec, i.2, ite_true]
  obtain ⟨h0, h1⟩ := hw ω i i.2
  exact attend_sq_le_sum_sq (fun k => h0 k k.2) h1

omit [MeasurableSpace Ω] in
/-- A slot reading an input entry (or nothing) is measurable where the inputs are. -/
theorem measurable_slotVal {m : MeasurableSpace Ω} {ins : Inputs Ω} {N : ℝ} {o : Option (ℕ × ℕ)}
    (ho : ∀ a j, o = some (a, j) → a < ins.dims.length ∧ j < (ins.dims.getD a 0) N)
    (hx : ∀ a < ins.dims.length, Measurable[m] fun ω (j : Fin ((ins.dims.getD a 0) N)) => (ins.vals.getD a 0) N ω j)
        :
    Measurable[m] fun ω => slotVal (ins.vals.map (· N ω)) o := by
  rcases o with _ | ⟨a, j⟩
  · exact measurable_const
  · obtain ⟨ha, hj⟩ := ho a j rfl
    simp only [slotVal, inputs_getD_vals]
    exact (measurable_pi_apply (⟨j, hj⟩ : Fin _)).comp (hx a ha)

omit [MeasurableSpace Ω] in
/-- A convex read's output is measurable where its weights and its inputs are. -/
theorem measurable_convexExec {m : MeasurableSpace Ω} {od K : ℝ → ℕ}
    {slot : ℝ → ℕ → ℕ → Option (ℕ × ℕ)}
    {wt : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℕ → ℝ} {load : ℕ → ℝ} {ins : Inputs Ω}
        (hL : SlotLoad od K slot load ins)
    {N : ℝ} (hN : 1 ≤ N) (hW : ∀ i k, Measurable[m] fun ω => wt N ω (ins.vals.map (· N ω)) i k)
    (hx : ∀ a < ins.dims.length, Measurable[m] fun ω (j : Fin ((ins.dims.getD a 0) N)) => (ins.vals.getD a 0) N ω j)
        :
    Measurable[m] fun ω (i : Fin (od N)) => convexExec od K slot wt N ω (ins.vals.map (· N ω)) i := by
  refine measurable_pi_iff.mpr fun i => ?_
  simp only [convexExec, i.2, ite_true, Ops.attend_eq]
  exact Finset.measurable_sum _ fun k _ => (hW i k).mul
    (measurable_slotVal (fun a j h => (hL N hN).1 i i.2 k k.2 a j h) hx)

/-- Inputs within certificates, entry by entry. -/
theorem concF_getD {μ : Measure Ω} {ins : Inputs Ω} {cs : List Cert} (hlen : ins.dims.length = ins.vals.length)
    (h : List.Forall₂ (fun t c => ConcF A r asm S μ t.1 t.2 c) (ins.dims.zip ins.vals) cs) :
    cs.length = ins.dims.length ∧
      ∀ a (ha : a < cs.length), ConcF A r asm S μ (ins.dims.getD a 0) (ins.vals.getD a 0) cs[a] := by
  obtain ⟨hl, hg⟩ := List.forall₂_iff_get.mp h
  have hlc : cs.length = ins.dims.length := by simpa [List.length_zip, hlen] using hl.symm
  refine ⟨hlc, fun a ha => ?_⟩
  have hd : a < ins.dims.length := hlc ▸ ha
  have := hg a (by simpa [List.length_zip, ← hlen] using hd) ha
  rw [List.getD_eq_getElem _ _ hd, List.getD_eq_getElem _ _ (hlen ▸ hd)]
  simpa using this

/-- **A convex read is locally sound** wherever its weights are sub-probability beyond the inputs' thresholds (`hw`)
    and the rule's exponent dominates every loaded input's: E ms(out) ≤ Σ_a load_a E ms(x_a) ≤ (Σ_a load_a hi_a)
    N^(2 val e) beyond the inputs' thresholds (upper only, any joint law); no law fact, the sources the node's own
    draws and its inputs'. -/
theorem convexRead_localSound {load : ℕ → ℝ} {K : ℝ → ℕ}
    {slot : ℝ → ℕ → ℕ → Option (ℕ × ℕ)}
    {wt : ℝ → Ω → List (ℕ → ℝ) → ℕ → ℕ → ℝ} {n : Node Ω} {μ : Measure Ω} {ins : Inputs Ω}
        {od : ℝ → ℕ}
    (hcr : ConvexRead load K slot wt S n ins od)
    (hw : ∀ cs, List.Forall₂ (fun t c => ConcF A r asm S μ t.1 t.2 c) (ins.dims.zip ins.vals) cs →
      n.missingFact cs = none → (∀ c ∈ cs, ∀ s ∈ c.stated, asm s) → ∀ N : ℝ, 1 ≤ N →
      cs.foldr (fun (c : Cert) (t : ℝ) => max c.N0 t) 0 ≤ N → SubProbAt od K wt ins N)
    (hdom : ∀ cs e, List.Forall₂ (fun t c => ConcF A r asm S μ t.1 t.2 c) (ins.dims.zip ins.vals) cs →
      n.missingFact cs = none → (∀ c ∈ cs, ∀ s ∈ c.stated, asm s) →
          n.rule.rule (cs.map (·.exp)) = some e →
      ∀ a (ha : a < cs.length), load a ≠ 0 → val A r cs[a].exp ≤ val A r e) :
    n.LocalSound A r asm S μ ins od := by
  obtain ⟨-, hlen, hload, hexec, hκ, hlaw, hL, hWsrc, hWm⟩ := hcr
  intro cs c hcs hmiss hc
  obtain ⟨hlc, hin⟩ := concF_getD hlen hcs
  unfold Node.certify at hc
  split at hc
  swap
  · simp at hc
  obtain ⟨e, hrule, rfl⟩ := Option.map_eq_some_iff.mp hc
  have hst : (∀ s ∈ (Cert.of e (n.κ cs) (n.stated ++ cs.flatMap (·.stated)).eraseDups (n.law cs)
      (n.deps cs)).stated, asm s) → ∀ c ∈ cs, ∀ s ∈ c.stated, asm s := fun hasm c hc s hs => hasm s (by
    simp only [Cert.of, List.mem_eraseDups, List.mem_append, List.mem_flatMap]
    exact Or.inr ⟨c, hc, hs⟩)
  have hexec' : (fun N ω => n.exec N ω (ins.vals.map (· N ω))) =
      fun N ω => convexExec od K slot wt N ω (ins.vals.map (· N ω)) := by rw [hexec]
  rw [hexec']
  -- the inputs' facts, by index
  have hfa : (∀ c ∈ cs, ∀ s ∈ c.stated, asm s) → ∀ a < ins.dims.length,
      (∀ N : ℝ, 1 ≤ N → cs.foldr (fun (c : Cert) (t : ℝ) => max c.N0 t) 0 ≤ N →
        Integrable (fun ω => ms ((ins.dims.getD a 0) N) ((ins.vals.getD a 0) N ω)) μ) ∧
      (∃ ha : a < cs.length, Holds A r (ems μ (ins.dims.getD a 0) (ins.vals.getD a 0)) cs[a] ∧
        DepsHold S (ins.dims.getD a 0) (ins.vals.getD a 0) cs[a].deps) ∧
      VecMeas (fun _ => ‹_›) (ins.dims.getD a 0) (ins.vals.getD a 0) := fun hasm a ha => by
    have hac : a < cs.length := hlc ▸ ha
    have hs := hasm _ (List.getElem_mem hac)
    obtain ⟨hi, hh⟩ := (hin a hac).1 hs
    obtain ⟨-, hd, hm⟩ := (hin a hac).2 hs
    exact ⟨fun N hN hN0 => hi N hN (((le_foldr_max cs 0).2 _ (List.getElem_mem hac)).trans hN0), ⟨hac, hh, hd⟩,
      hm⟩
  have hmeas : (∀ c ∈ cs, ∀ s ∈ c.stated, asm s) → ∀ N : ℝ, 1 ≤ N →
      Measurable fun ω (i : Fin (od N)) => convexExec od K slot wt N ω (ins.vals.map (· N ω)) i :=
    fun hasm N hN => measurable_convexExec hL hN (hWm N _ hN (fun a ha => (hfa hasm a ha).2.2 N hN)
      fun l hl => hWsrc l hl N) fun a ha => (hfa hasm a ha).2.2 N hN
  refine ⟨fun hasm => ?_, fun hasm => ?_⟩
  · have hs := hst hasm
    have hI : ∀ N : ℝ, 1 ≤ N → cs.foldr (fun (c : Cert) (t : ℝ) => max c.N0 t) 0 ≤ N →
        Integrable (fun ω => ∑ a ∈ Finset.range ins.dims.length,
          load a * ms ((ins.dims.getD a 0) N) ((ins.vals.getD a 0) N ω)) μ := fun N hN hN0 =>
      integrable_finsetSum _ fun a ha => ((hfa hs a (Finset.mem_range.mp ha)).1 N hN hN0).const_mul _
    have hle : ∀ N : ℝ, 1 ≤ N → cs.foldr (fun (c : Cert) (t : ℝ) => max c.N0 t) 0 ≤ N → ∀ ω,
        ms (od N) (convexExec od K slot wt N ω (ins.vals.map (· N ω))) ≤
          ∑ a ∈ Finset.range ins.dims.length, load a * ms ((ins.dims.getD a 0) N) ((ins.vals.getD a 0) N ω) :=
      fun N hN hN0 ω => convexExec_ms_le (hw cs hcs hmiss hs N hN hN0) hL hN ω
    have hint : ∀ N : ℝ, 1 ≤ N → cs.foldr (fun (c : Cert) (t : ℝ) => max c.N0 t) 0 ≤ N →
        Integrable (fun ω => ms (od N) (convexExec od K slot wt N ω (ins.vals.map (· N ω)))) μ := fun N hN hN0 =>
      (hI N hN hN0).mono' (measurable_ms (hmeas hs N hN)).aestronglyMeasurable
        (Filter.Eventually.of_forall fun ω => by rw [Real.norm_of_nonneg (ms_nonneg _ _)]; exact hle N hN hN0 ω)
    have hM : ∀ N, (n.κ cs).2.2 ≤ N → cs.foldr (fun (c : Cert) (t : ℝ) => max c.N0 t) 0 ≤ N := fun N h => by
      rw [hκ] at h
      exact h
    refine ⟨fun N hN hN0 => hint N hN (hM N hN0), fun l hl => by simp [Cert.of, hκ, convexκ] at hl,
      fun N hN hN0 => ⟨?_, fun l hl => by
      simp [Cert.of, hκ, convexκ] at hl⟩⟩
    simp only [Cert.of, hκ, convexκ] at hN0 ⊢
    calc ems μ od (fun N ω => convexExec od K slot wt N ω (ins.vals.map (· N ω))) N
        ≤ ∫ ω, ∑ a ∈ Finset.range ins.dims.length,
            load a * ms ((ins.dims.getD a 0) N) ((ins.vals.getD a 0) N ω) ∂μ :=
          integral_mono (hint N hN hN0) (hI N hN hN0) (hle N hN hN0)
      _ = ∑ a ∈ Finset.range ins.dims.length, load a * ems μ (ins.dims.getD a 0) (ins.vals.getD a 0) N := by
          rw [integral_finsetSum _ fun a ha => ((hfa hs a (Finset.mem_range.mp ha)).1 N hN hN0).const_mul _]
          exact Finset.sum_congr rfl fun a _ => integral_const_mul _ _
      _ ≤ ∑ a ∈ Finset.range cs.length, load a * ((cs[a]?).map (·.hi)).getD 0 * N ^ (2 * val A r e) := by
          rw [hlc]
          refine Finset.sum_le_sum fun a ha => ?_
          obtain ⟨hac, hh, -⟩ := (hfa hs a (Finset.mem_range.mp ha)).2.1
          rcases eq_or_ne (load a) 0 with h0 | h0
          · simp [h0]
          rw [List.getElem?_eq_getElem hac, Option.map_some, Option.getD_some, mul_assoc]
          exact mul_le_mul_of_nonneg_left
            ((hh.2 N hN (((le_foldr_max cs 0).2 _ (List.getElem_mem hac)).trans hN0)).1.trans
            (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_le hN (by
              linarith [hdom cs e hcs hmiss hs hrule a hac h0])) (hh.hi_nonneg (ems_nonneg _ _ _)))) (hload a)
      _ = _ := by rw [Finset.sum_mul]
  · have hs := hst hasm
    refine ⟨by simp only [Cert.of, hlaw]; exact lawHolds_unknown _ _ _ _ _, ?_, fun N hN => hmeas hs N hN⟩
    simp only [Cert.of]
    cases hX : n.deps cs with
    | none => trivial
    | some X =>
      intro N hN
      have hsub := Node.deps_sub hX
      refine measurable_convexExec hL hN (hWm N _ hN (fun a ha => ?_) fun l hl =>
        le_iSup₂ (f := fun l (_ : l ∈ X) => S l N) l (src_sub_deps hX l hl)) fun a ha => ?_
      all_goals
        obtain ⟨hac, -, hd⟩ := (hfa hs a ha).2.1
        obtain ⟨D, hD, hDX⟩ := hsub _ (List.getElem_mem hac)
        rw [hD] at hd
        exact measurable_deps_mono hDX (hd N hN)

/-- **`pool` over blocks of scale `N^0` is sound at init** (`Pre.poolFixed load`): the executed `Ops.pool` /
    `Ops.poolOverlap`, a convex read of its values by its block softmax, at the rule's exponent
    (claims.CONVEX_MEAN_PLUS_NOISE, which dominates the values' for a block of value 0, in every branch), upper
    constant `load_0 hi_x`, any joint law of logits and values. -/
theorem pool_kindSound (load : ℕ → ℝ) : KindSound "pool" (Pre.poolFixed (Ω := Ω) load) := by
  intro A r hr asm S n μ ins od hk ⟨hng, hload, hz, hκ, hlaw, d, hdims, hvals, hd, hex, b, hb, hb0⟩
  obtain ⟨K, slot, wt, hcr, hsub⟩ : ∃ K slot wt, ConvexRead load K slot wt S n ins od ∧ SubProb od K wt ins :=
      by
    rcases hex with ⟨_, _, _, _, vix, oix, bias, hbm, he⟩ | ⟨_, _, _, _, vix, oix, bias, hbm, he⟩
    · exact pool_convexRead vix oix bias hng hload hκ hlaw hdims hvals hd hbm he
    · exact poolOverlap_convexRead vix oix bias hng hload hκ hlaw hdims hvals hd hbm he
  refine convexRead_localSound hcr (fun _ _ _ _ N hN _ => hsub N hN) fun cs e hcs _ _ hrule a ha hla => ?_
  obtain ⟨hlc, -⟩ := concF_getD hcr.2.1 hcs
  obtain rfl : a = 0 := by_contra fun h => hla (hz a h)
  obtain ⟨x, z, rfl⟩ : ∃ x z, cs = [x, z] := by
    match cs, hlc.trans (show ins.dims.length = 2 by simp [hdims]) with
    | [x, z], _ => exact ⟨x, z, rfl⟩
  exact pool_rule_val hr hk hng hb hb0 hrule

/-- **`depth_read` over a stack of scale `N^0` is sound at init** (`Pre.depthReadFixed load`): the executed
    `Ops.depthRead`, a convex read of its stack and partial sums by its softmax, at the rule's exponent (it dominates
    every input's for a depth of value 0, in every branch: a coherent average, a uniform or a random pseudo-query),
    upper constant `Σ_a load_a hi_a`. -/
theorem depthRead_kindSound (load : ℕ → ℝ) : KindSound "depth_read" (Pre.depthReadFixed (Ω := Ω) load) := by
  intro A r hr asm S n μ ins od hk ⟨hng, hload, hκ, hlaw, hlen, hsizes, hlen2, hd,
    ⟨eps, _, _, _, _, six, pix, oix, query, hq, he⟩, δ, hδ, hδ0⟩
  obtain ⟨K, slot, wt, hcr, hsub⟩ :=
    depthRead_convexRead eps six pix oix query hng hload hκ hlaw hlen hd hq he
  refine convexRead_localSound hcr (fun _ _ _ _ N hN _ => hsub N hN) fun cs e hcs _ _ hrule a ha _ => ?_
  obtain ⟨hlc, -⟩ := concF_getD hcr.2.1 hcs
  exact depthRead_rule_val hr hk hng hδ hδ0 (by simp [hsizes, hlc]) (by simp [hlc, hlen2]) hrule _
    (List.mem_map_of_mem (List.getElem_mem ha))

omit [MeasurableSpace Ω] in
/-- Rows summing to 1 over the output's (nonempty) entries have a key. -/
theorem attend_keys_pos {od K : ℝ → ℕ} {wslot : ℝ → ℕ → ℕ → ℕ} {w : ℝ → Ω → ℕ → ℝ}
    {N : ℝ} (hod : 0 < od N)
    (hsum : ∀ ω, ∀ i < od N, ∑ k : Fin (K N), w N ω (wslot N i k) = 1) (ω : Ω) : 0 < K N := by
  by_contra h0
  have := hsum ω 0 hod
  simp [Nat.eq_zero_of_not_pos h0] at this

omit [MeasurableSpace Ω] in
/-- The probabilities of `Pre.attendFixed`, rows summing to 1 over `K ≤ CK` keys, each read at most `Cw od / d_w`
    times: `1/CK ≤ Cw ms(w)` every draw. -/
theorem attend_weights_lower {od K : ℝ → ℕ} {wslot : ℝ → ℕ → ℕ → ℕ} {dw : ℝ → ℕ}
    {w : ℝ → Ω → ℕ → ℝ} {CK Cw : ℝ}
    {N : ℝ} (hod : 0 < od N) (hK : (K N : ℝ) ≤ CK)
    (hsum : ∀ ω, ∀ i < od N, ∑ k : Fin (K N), w N ω (wslot N i k) = 1)
    (hload : ∀ x : ℕ → ℝ,
        (∑ i : Fin (od N), ∑ k : Fin (K N), x (wslot N i k) ^ 2) / od N ≤ Cw * ms (dw N) x)
    (ω : Ω) : 1 / CK ≤ Cw * ms (dw N) (w N ω) := by
  have hKp : (0 : ℝ) < K N := Nat.cast_pos.mpr (attend_keys_pos hod hsum ω)
  have hrow : ∀ i < od N, 1 / (K N : ℝ) ≤ ∑ k : Fin (K N), w N ω (wslot N i k) ^ 2 := fun i hi => by
    have := sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := fun k : Fin (K N) => w N ω (wslot N i k))
    rw [hsum ω i hi, Finset.card_univ, Fintype.card_fin] at this
    rw [div_le_iff₀ hKp]
    linarith
  have hodp : (0 : ℝ) < od N := Nat.cast_pos.mpr hod
  refine le_trans ?_ (hload (w N ω))
  rw [le_div_iff₀ hodp]
  calc 1 / CK * od N ≤ ∑ _i : Fin (od N), 1 / (K N : ℝ) := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm]
        exact mul_le_mul_of_nonneg_left (one_div_le_one_div_of_le hKp hK) hodp.le
    _ ≤ _ := Finset.sum_le_sum fun i _ => hrow i i.2

/-- Probabilities certified row-stochastic as attend reads them (`RowsTie`, `Law.rows`), beyond their threshold:
    each output entry's weights are nonnegative and sum to 1, every draw. -/
theorem rowsTie_sum {od K : ℝ → ℕ} {wslot : ℝ → ℕ → ℕ → ℕ} {cw : Cert} {cs : List Cert}
    (hcs : cs.head? = some cw)
    (ht : RowsTie od K wslot cs) {μ : Measure Ω} {d : ℝ → ℕ} {p : ℝ → Ω → ℕ → ℝ} {e : ℝ}
    (hl : LawHolds μ d p e cw.N0 cw.law) {N : ℝ} (hN : 1 ≤ N) (hN0 : cw.N0 ≤ N) (ω : Ω) :
    ∀ i < od N, (∀ k < K N, 0 ≤ p N ω (wslot N i k)) ∧ ∑ k : Fin (K N), p N ω (wslot N i k) = 1 := by
  obtain ⟨c, w, hc, hw, htie⟩ := ht
  obtain rfl : c = cw := Option.some.inj (hc.symm.trans hcs)
  obtain ⟨hK, hrow⟩ := htie N hN
  intro i hi
  obtain ⟨ρ, hρ, hslot⟩ := hrow i hi
  obtain ⟨hnn, hsum⟩ := hl.2.2 w hw N hN hN0 ω ρ hρ
  refine ⟨fun k hk => by rw [hslot k hk]; exact (hnn k (hK ▸ hk)).2, ?_⟩
  rw [Finset.sum_congr rfl fun (k : Fin (K N)) _ => congrArg (p N ω) (hslot k k.2),
    ← Finset.sum_range fun k => p N ω (w.pos N ρ k), ← hK]
  exact hsum

/-- **`attend` over keys of scale `N^0` is sound at init** (`Pre.attendFixed CK`): the executed `Ops.attendMap`, a
    convex read of the values by the probabilities (any joint law of the two), row-stochastic by their certificate,
    upper constant `CK hi_v`,
    at the rule's exponent (claims.ATTEND_MEAN_PLUS_NOISE in either branch: its noise term `keys/2 + weight + noise`
    dominates the values' since the keys' value is 0 and the probabilities' exponent is ≥ 0, their mean square being
    ≥ 1/CK², each read `od/d_p` times per key). -/
theorem attend_kindSound (CK : ℝ) : KindSound "attend" (Pre.attendFixed (Ω := Ω) CK) := by
  intro A r hr asm S n μ ins od hk hpre
  obtain ⟨K, slot, wslot, hcr, hlen, hμ, hmiss, kx, hkx, hkx0, hb⟩ := attend_convexRead hpre
  -- the probabilities' rows, from their certificate, beyond its threshold
  have hrows : ∀ cs, List.Forall₂ (fun t c => ConcF A r asm S μ t.1 t.2 c) (ins.dims.zip ins.vals) cs →
      n.missingFact cs = none → (∀ c ∈ cs, ∀ s ∈ c.stated, asm s) → ∃ cw cv, cs = [cw, cv] ∧
        ∀ N : ℝ, 1 ≤ N → cw.N0 ≤ N →
            ∀ ω, ∀ i < od N, (∀ k < K N, 0 ≤ (ins.vals.getD 0 0) N ω (wslot N i k)) ∧
          ∑ k : Fin (K N), (ins.vals.getD 0 0) N ω (wslot N i k) = 1 := fun cs hcs hm hasm => by
    obtain ⟨hlc, hin⟩ := concF_getD hcr.2.1 hcs
    obtain ⟨cw, cv, rfl⟩ : ∃ cw cv, cs = [cw, cv] := by
      match cs, hlc.trans hlen with
      | [x, z], _ => exact ⟨x, z, rfl⟩
    have ht : RowsTie od K wslot [cw, cv] := by
      rw [hmiss, rowsMissing] at hm
      by_contra h
      simp [h] at hm
    exact ⟨cw, cv, rfl, fun N hN hN0 ω => rowsTie_sum rfl ht ((hin 0 (by simp)).2 (hasm cw (by simp))).1 hN hN0 ω⟩
  refine convexRead_localSound hcr (fun cs hcs hm hasm N hN hN0 ω i hi => ?_)
    fun cs e hcs hm hasm hrule a ha hla => ?_
  · obtain ⟨cw, cv, rfl, hsum⟩ := hrows cs hcs hm hasm
    obtain ⟨h0, h1⟩ := hsum N hN (le_max_left _ _ |>.trans hN0) ω i hi
    refine ⟨fun k hk => ?_, ?_⟩
    · simp only [attendWt, hi, hk, and_self, ↓reduceIte, inputs_getD_vals]
      exact h0 k hk
    · simp only [attendWt, hi, true_and, Fin.is_lt, ↓reduceIte, inputs_getD_vals]
      exact h1.le
  obtain ⟨cw, cv, rfl, hsum⟩ := hrows cs hcs hm hasm
  obtain ⟨hlc, hin⟩ := concF_getD hcr.2.1 hcs
  obtain rfl : a = 1 := by_contra fun h => hla (ite_eq_right_iff.mpr fun h1 => absurd h1 h)
  have hv := attend_rule_val (A := A) hr hk hcr.1 hkx hrule
  obtain ⟨hint, hh⟩ := (hin 0 (by simp)).1 (hasm cw (by simp))
  have hCK : 0 < 1 / CK := by
    obtain ⟨hod, hK, -⟩ := hb (max 1 cw.N0) (le_max_left _ _)
    obtain ⟨ω⟩ : Nonempty Ω := nonempty_of_isProbabilityMeasure μ
    exact one_div_pos.mpr (lt_of_lt_of_le (Nat.cast_pos.mpr (attend_keys_pos hod
      (fun ω i hi => (hsum _ (le_max_left _ _) (le_max_right _ _) ω i hi).2) ω)) hK)
  have hw0 : 0 ≤ val A r cw.exp := by
    refine exp_nonneg_of_lower (C := CK * cw.hi) (N0 := cw.N0) hCK fun N hN hN0 => ?_
    obtain ⟨hod, hK, hload⟩ := hb N hN
    have hlow := attend_weights_lower hod hK (fun ω i hi => (hsum N hN hN0 ω i hi).2) hload
    have hE : 1 / CK ≤ CK * ems μ (ins.dims.getD 0 0) (ins.vals.getD 0 0) N := by
      rw [ems, ← integral_const_mul]
      calc 1 / CK = ∫ _ω, 1 / CK ∂μ := by simp
        _ ≤ _ := integral_mono (integrable_const _) ((hint N hN hN0).const_mul _) hlow
    exact hE.trans ((mul_le_mul_of_nonneg_left (hh.2 N hN hN0).1 (one_div_pos.mp hCK).le).trans_eq (by simp; ring))
  simp only [List.getElem_cons_succ, List.getElem_cons_zero, hkx0, zero_div, zero_add] at hv ⊢
  linarith

end convex

end TensorEngine.AbsInt
