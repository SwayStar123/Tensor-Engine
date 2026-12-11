/- Kinks in the reverse-mode gradient theorem of a forward network (`FNet.hasDerivAt_lossW`).

   `FNet.Kinks K`: every activation is locally Lipschitz with its stated derivative off the set K, every moment map is
   differentiable within a set its moments never leave (the RMS scale 1/√(m + ε) on m ≥ 0), the loss is smooth.
   Along a line, the formula then holds at s unless some activation's input lies in K at s, is differentiable there
   and has a nonzero tangent: an input with tangent 0 passes the kink (`hasDerivAt_lip`), and a nonzero tangent meets
   each level k at isolated times, so countably many when K is countable (`hasDerivAt_lossW_ae`). -/
import TensorEngine.Proofs.AdamNet.FwdGrad

open Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.AdamNet

open GenX

variable {Tag Mat Vec : Type}

/-- The line re-centred at s. -/
def Line.shift {n : ℕ} (L : Line Mat Vec n) (s : ℝ) : Line Mat Vec n :=
  ⟨L.W + s • L.dW, L.dW, L.w + s • L.dw, L.dw⟩

/-- The times at which φ meets K with a nonzero derivative. -/
def kinkTimes (K : Set ℝ) (φ : ℝ → ℝ) : Set ℝ := {s | φ s ∈ K ∧ DifferentiableAt ℝ φ s ∧ deriv φ s ≠ 0}

lemma LocallyLipschitz.lipAt {g : ℝ → ℝ} (h : LocallyLipschitz g) (u : ℝ) : LipAt g u := by
  obtain ⟨C, t, ht, hl⟩ := h u
  refine ⟨C, ?_⟩
  filter_upwards [ht] with x hx
  simpa [Real.dist_eq] using hl.dist_le_mul x hx u (mem_of_mem_nhds ht)

lemma countable_of_isolated {S : Set ℝ} (h : ∀ s ∈ S, ∀ᶠ z in 𝓝[≠] s, z ∉ S) : S.Countable := by
  have key : ∀ s ∈ S, 𝓝[S ∩ Set.Ioi s] s = ⊥ := fun s hs => by
    have h1 : ∀ᶠ z in 𝓝[S ∩ Set.Ioi s] s, z ∉ S :=
      nhdsWithin_mono s (fun z hz => (Set.mem_Ioi.1 hz.2).ne') (h s hs)
    have h2 : ∀ᶠ z in 𝓝[S ∩ Set.Ioi s] s, z ∈ S := eventually_mem_nhdsWithin.mono fun z hz => hz.1
    exact eventually_false_iff_eq_bot.1 ((h1.and h2).mono fun z hz => hz.1 hz.2)
  have hsub : S ⊆ {x ∈ S | 𝓝[S ∩ Set.Ioi x] x = ⊥} := fun s hs => ⟨hs, key s hs⟩
  exact (countable_setOfPred_isolated_right_within (s := S)).mono hsub

lemma countable_kinkTimes {K : Set ℝ} (hK : K.Countable) (φ : ℝ → ℝ) : (kinkTimes K φ).Countable := by
  have hsub : kinkTimes K φ ⊆ ⋃ k ∈ K, {s | φ s = k ∧ DifferentiableAt ℝ φ s ∧ deriv φ s ≠ 0} :=
    fun s hs => Set.mem_iUnion₂.2 ⟨φ s, hs.1, rfl, hs.2⟩
  refine (hK.biUnion fun k _ => countable_of_isolated fun s hs => ?_).mono hsub
  filter_upwards [hs.2.1.hasDerivAt.eventually_ne hs.2.2 (c := k)] with z hz hzS
  exact hz hzS.1

lemma hasDerivAt_of_shift {φ : ℝ → ℝ} {d s : ℝ} (h : HasDerivAt (fun t => φ (s + t)) d 0) : HasDerivAt φ d s := by
  have h' : HasDerivAt (fun t => φ (s + t)) d (s - s) := by rwa [sub_self]
  simpa using h'.comp_sub_const s s

section

variable [Fintype Tag] [DecidableEq Tag] [DecidableEq Vec] [DecidableEq Mat] (F : FNet Tag Mat Vec) {n : ℕ}

namespace FE

variable (K : Set ℝ)

/-- The maps are locally Lipschitz with the stated derivatives off K, the moment maps differentiable within sets the
    moments never leave. -/
def Kinks : FE Tag Vec → Prop
  | row _ => True
  | vpar _ => True
  | cst _ => True
  | sum es => ∀ i, (es i).Kinks
  | scl σ dσ ms e =>
      (∃ D, (∀ {n : ℕ} (W : Mat → Fin n → Fin n → ℝ) (w : Vec → Fin n → ℝ),
        (fun j => F.net.momW W w (F.fw (ms j))) ∈ D) ∧
        ∀ u ∈ D, HasFDerivWithinAt σ (∑ j, dσ j u • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ) j) D u) ∧
        e.Kinks
  | lip g g' e => (LocallyLipschitz g ∧ ∀ u ∉ K, HasDerivAt g (g' u) u) ∧ e.Kinks
  | vmul _ e => e.Kinks

section Hit

variable (W : Mat → Fin n → Fin n → ℝ) (w : Vec → Fin n → ℝ)

/-- Some activation's evaluated input coordinate lies in K, where the activation lacks its stated derivative. -/
def Hit : FE Tag Vec → Prop
  | row _ => False
  | vpar _ => False
  | cst _ => False
  | sum es => ∃ i, (es i).Hit
  | scl _ _ _ e => e.Hit
  | lip g g' e => (∃ i, F.net.reW W w (e.toRE F.fw) i ∈ K ∧
      ¬ HasDerivAt g (g' (F.net.reW W w (e.toRE F.fw) i)) (F.net.reW W w (e.toRE F.fw) i)) ∨ e.Hit
  | vmul _ e => e.Hit

end Hit

variable (L : Line Mat Vec n)

/-- The times s at which an activation's input meets K with a nonzero tangent, where it lacks its stated derivative. -/
def Fail : FE Tag Vec → Set ℝ
  | row _ => ∅
  | vpar _ => ∅
  | cst _ => ∅
  | sum es => ⋃ i, (es i).Fail
  | scl _ _ _ e => e.Fail
  | lip g g' e => (⋃ i, {s | ¬ HasDerivAt g (g' (F.val L (e.toRE F.fw) i s)) (F.val L (e.toRE F.fw) i s)} ∩
      kinkTimes K (F.val L (e.toRE F.fw) i)) ∪ e.Fail
  | vmul _ e => e.Fail

lemma val_shift (e : RE F.GTag Vec) (i : Fin n) (s t : ℝ) :
    F.val (L.shift s) e i t = F.val L e i (s + t) := by
  simp only [FNet.val, Line.shift, add_assoc, ← add_smul]

/-- Off the failure times the line, re-centred at s, is differentiable. -/
lemma diffAt_shift {K : Set ℝ} {s : ℝ} : ∀ e : FE Tag Vec, e.Kinks F K → s ∉ e.Fail F K L → e.DiffAt F (L.shift s)
  | .row _, _, _ => trivial
  | .vpar _, _, _ => trivial
  | .cst _, _, _ => trivial
  | .sum es, hk, hs => fun i => diffAt_shift (es i) (hk i) fun h => hs (Set.mem_iUnion.2 ⟨i, h⟩)
  | .scl σ dσ ms e, hk, hs => by
      obtain ⟨⟨D, hD, hσ⟩, hke⟩ := hk
      exact ⟨⟨D, fun t => hD _ _, hσ _ (hD _ _)⟩, diffAt_shift e hke hs⟩
  | .vmul _ e, hk, hs => diffAt_shift e hk hs
  | .lip g g' e, hk, hs => by
      obtain ⟨⟨hl, hd⟩, hke⟩ := hk
      refine ⟨fun i => ?_, diffAt_shift e hke fun h => hs (Or.inr h)⟩
      by_cases hnd : HasDerivAt g (g' (F.val (L.shift s) (e.toRE F.fw) i 0)) (F.val (L.shift s) (e.toRE F.fw) i 0)
      · exact Or.inl hnd
      · have hu : F.val (L.shift s) (e.toRE F.fw) i 0 ∈ K := by_contra fun h => hnd (hd _ h)
        refine Or.inr ⟨LocallyLipschitz.lipAt hl _, fun hdiff => ?_⟩
        by_contra hne
        have hφ : F.val (L.shift s) (e.toRE F.fw) i = fun t => F.val L (e.toRE F.fw) i (s + t) :=
          funext (val_shift F L _ i s)
        rw [hφ] at hdiff hne
        refine hs (Or.inl (Set.mem_iUnion.2 ⟨i, ?_, ?_, ?_, ?_⟩))
        · simpa [hφ] using hnd
        · simpa [hφ] using hu
        · exact (hasDerivAt_of_shift hdiff.hasDerivAt).differentiableAt
        · rwa [deriv_comp_const_add, add_zero] at hne

lemma fail_hit {K : Set ℝ} {s : ℝ} : ∀ e : FE Tag Vec, s ∈ e.Fail F K L → e.Hit F K (L.W + s • L.dW) (L.w + s • L.dw)
  | .row _, h => h
  | .vpar _, h => h
  | .cst _, h => h
  | .sum es, h => by
      obtain ⟨i, hi⟩ := Set.mem_iUnion.1 h
      exact ⟨i, fail_hit (es i) hi⟩
  | .scl _ _ _ e, h => fail_hit e h
  | .lip _ _ e, h => by
      rcases h with h | h
      · obtain ⟨i, hi⟩ := Set.mem_iUnion.1 h
        exact Or.inl ⟨i, hi.2.1, hi.1⟩
      · exact Or.inr (fail_hit e h)
  | .vmul _ e, h => fail_hit e h

lemma countable_fail {K : Set ℝ} (hK : K.Countable) : ∀ e : FE Tag Vec, (e.Fail F K L).Countable
  | .row _ => Set.countable_empty
  | .vpar _ => Set.countable_empty
  | .cst _ => Set.countable_empty
  | .sum es => Set.countable_iUnion fun i => countable_fail hK (es i)
  | .scl _ _ _ e => countable_fail hK e
  | .lip _ _ e =>
    (Set.countable_iUnion fun _ => (countable_kinkTimes hK _).mono Set.inter_subset_right).union (countable_fail hK e)
  | .vmul _ e => countable_fail hK e

end FE

/-- The expressions of instruction a. -/
def FNet.exprs (a : Tag) : List (FE Tag Vec) :=
  match F.ins a with
  | .fwd _ e => [e]
  | .row e => [e]
  | .mom e e' => [e, e']

/-- The kink hypothesis: every expression's maps as in `FE.Kinks`, the loss smooth. -/
def FNet.Kinks (K : Set ℝ) : Prop :=
  (∀ a, ∀ e ∈ F.exprs a, e.Kinks F K) ∧
    ∀ m, HasFDerivAt F.ℓ (∑ i, F.dℓ i m • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ => ℝ) i) m

/-- Some activation's evaluated input coordinate lies in K, where the activation lacks its stated derivative. -/
def FNet.Hit (K : Set ℝ) (W : Mat → Fin n → Fin n → ℝ) (w : Vec → Fin n → ℝ) : Prop :=
  ∃ a, ∃ e ∈ F.exprs a, e.Hit F K W w

/-- The times s at which the line meets a kink of an activation with a nonzero tangent. -/
def FNet.Fail (L : Line Mat Vec n) (K : Set ℝ) : Set ℝ := ⋃ a, ⋃ e ∈ F.exprs a, e.Fail F K L

lemma FNet.diffAt_shift {K : Set ℝ} (hk : F.Kinks K) (L : Line Mat Vec n) {s : ℝ} (hs : s ∉ F.Fail L K) :
    F.DiffAt (L.shift s) := by
  refine ⟨fun a => ?_, hk.2 _⟩
  have h : ∀ e ∈ F.exprs a, e.DiffAt F (L.shift s) := fun e he =>
    FE.diffAt_shift F L e (hk.1 a e he) fun h => hs (Set.mem_iUnion.2 ⟨a, Set.mem_iUnion₂.2 ⟨e, he, h⟩⟩)
  rcases hi : F.ins a with ⟨k, e⟩ | e | ⟨e, e'⟩ <;> simp only [exprs, hi] at h
  · exact h e (by simp)
  · exact h e (by simp)
  · exact ⟨h e (by simp), h e' (by simp)⟩

end

section

variable [Fintype Tag] [DecidableEq Tag] [DecidableEq Vec] [DecidableEq Mat] [Fintype Vec] [Fintype Mat]
  (F : FNet Tag Mat Vec)

/-- The times s at which the formula of `hasDerivAt_lossW`, at the moving point, is not the loss's derivative. -/
def FNet.badTimes {n : ℕ} (W dW : Mat → Fin n → Fin n → ℝ) (w dw : Vec → Fin n → ℝ) : Set ℝ :=
  {s | ¬ HasDerivAt (fun s : ℝ => F.lossW (W + s • dW) (w + s • dw))
    ((∑ k, ∑ i, ∑ j, F.net.mOuterW (W + s • dW) (w + s • dw) k i j / (n * Real.sqrt n) * dW k i j) +
      ∑ v, ∑ i, F.net.vOuterW (W + s • dW) (w + s • dw) v i / n * dw v i) s}

/-- The generated gradients are the loss gradients at every point of a line off the kinks: where no activation's
    input is at a point of K lacking the stated derivative, and (K countable) off a countable set of times. -/
theorem FNet.hasDerivAt_lossW_ae {K : Set ℝ} (hwf : F.WF) {n : ℕ} (hn : 0 < n) (hk : F.Kinks K)
    (W dW : Mat → Fin n → Fin n → ℝ) (w dw : Vec → Fin n → ℝ) :
    F.badTimes W dW w dw ⊆ {s | F.Hit K (W + s • dW) (w + s • dw)} ∧
      (K.Countable → (F.badTimes W dW w dw).Countable) := by
  let L : Line Mat Vec n := ⟨W, dW, w, dw⟩
  have hbad : F.badTimes W dW w dw ⊆ F.Fail L K := fun s hs => by
    by_contra hf
    refine hs ?_
    have h := hasDerivAt_lossW hwf hn (W + s • dW) dW (w + s • dw) dw (F.diffAt_shift hk L hf)
    refine hasDerivAt_of_shift ?_
    simpa only [add_assoc, ← add_smul] using h
  refine ⟨fun s hs => ?_, fun hK => (?_ : (F.Fail L K).Countable).mono hbad⟩
  · obtain ⟨a, ha⟩ := Set.mem_iUnion.1 (hbad hs)
    obtain ⟨e, he, hse⟩ := Set.mem_iUnion₂.1 ha
    exact ⟨a, e, he, FE.fail_hit F L e hse⟩
  · exact Set.countable_iUnion fun a => (List.finite_toSet (F.exprs a)).countable.biUnion fun e _ =>
      FE.countable_fail F L hK e

end

end TensorEngine.Programs.AdamNet
