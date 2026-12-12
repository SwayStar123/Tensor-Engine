import TensorEngine.Proofs.BorelFeedback.VarDim.SquareSemantics
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowStep
import TensorEngine.Proofs.BorelFeedback.RankUpgrades

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward

universe u

variable {M L K k : ℕ} (P : BorelFeedback.Program M L)

lemma square_active_width (n : PosProfile Unit) : n.1 () = Width n := by
  simp [Width, outerWidth, Finset.univ_unique]

lemma square_scalars (n : PosProfile Unit) (G : Fin (Width n) → Row k) :
    (squareInstance P).scalars n G = P.evalScalars G := by
  have hm : (fun j => (squareInstance P).mask ((squareInstance P).momentClass j) (k := k)) =
      (fun _ : Fin L => id) := funext fun _ => funext (square_mask P)
  unfold Program.scalars Program.scalarsWith
  rw [hm]
  simp only [square_momentClass,square_active_width]
  rfl

lemma square_xin (n : PosProfile Unit) (G : Fin (Width n) → Row k) :
    GenX.xin ((squareInstance P).paddedWith .source n (fun _ => none)) G = GenX.xin P.X G := by
  funext a i
  by_cases ha : a ≤ k
  · simp only [GenX.xin, ha, dite_true, Program.paddedWith, BorelFeedback.Program.X]
    have hw (c : Unit) : n.1 c = Width n := by cases c; exact square_active_width n
    have hW : (Width n : ℝ) ≠ 0 := by
      rw [← square_active_width]
      exact Nat.cast_ne_zero.2 (n.2 ()).ne'
    simp only [hw, i.isLt, ite_true, div_self hW, Real.sqrt_one, one_mul, square_gate, square_scalars]
  · simp [GenX.xin, ha]

lemma square_run_same (n : PosProfile Unit) (k : ℕ) :
    (squareInstance P).run .source n k = P.run (Width n) k := by
  exact execution_of_xin_eq P.mat P.tr ((squareInstance P).paddedWith .source n (fun _ => none))
    P.X k (Width n) k le_rfl (fun _ _ => square_xin P n)

lemma square_run (n : {n : ℕ // 0 < n}) (k : ℕ) (W : Idx M n.val → ℝ) :
    (squareInstance P).run .source (squareProfile n) k (squareDraw n W) =
      squareRows n (P.run n.val k W) := by
  rw [square_run_same]
  have transport (m : ℕ) (e : m = n.val) :
      P.run m k (fun i => W (i.1, Fin.cast e i.2.1, Fin.cast e i.2.2)) =
        fun i => P.run n.val k W (Fin.cast e i) := by
    subst m
    rfl
  exact transport _ (square_width n)

private lemma square_e_rankRows (n : PosProfile Unit) (G : Fin (Width n) → Row k) :
    rankRows (squareInstance P) .source unitScales n G ↔ G ∈ P.rankEvent := by
  simp only [rankRows, Program.rowRankWith, rowRank, BorelFeedback.Program.rankEvent, Set.mem_ofPred_eq,
    square_pivot, square_xin,
    square_keep, BorelFeedback.Program.inSpan, square_mat, square_tr]

lemma square_rankEvent_same (n : PosProfile Unit) (W : Idx M (Width n) → ℝ) :
    W ∈ (squareInstance P).rankEvent unitScales .source n k ↔ P.run (Width n) k W ∈ P.rankEvent := by
  change rankRows (squareInstance P) .source unitScales n ((squareInstance P).run .source n k W) ↔ _
  rw [square_run_same, square_e_rankRows]

lemma square_rankEvent (n : {n : ℕ // 0 < n}) (W : Idx M n.val → ℝ) :
    squareDraw n W ∈ (squareInstance P).rankEvent unitScales .source (squareProfile n) k ↔
      P.run n.val k W ∈ P.rankEvent := by
  rw [square_rankEvent_same]
  have transport (m : ℕ) (e : m = n.val) :
      P.run m k (fun i => W (i.1,Fin.cast e i.2.1,Fin.cast e i.2.2)) ∈ P.rankEvent ↔
        P.run n.val k W ∈ P.rankEvent := by
    subst m
    rfl
  exact transport _ (square_width n)

lemma square_rate (b : ℕ → ℝ≥0∞) :
    Rate (C := Unit) ⊤ (fun n => b (Width n)) ↔ TensorEngine.Rate.FastRate b := by
  constructor
  · intro h s
    obtain ⟨B,hB,h⟩ := h s
    refine ⟨B,hB,fun n hn => ?_⟩
    have hh := Filter.eventually_top.1 h (squareProfile ⟨n,hn⟩)
    dsimp only at hh
    rw [square_minDim, square_width] at hh
    exact hh
  · intro h s
    obtain ⟨B,hB,h⟩ := h s
    refine ⟨B,hB,Filter.Eventually.of_forall fun n => ?_⟩
    rw [square_minDim]
    exact h (Width n) ((square_minDim n) ▸ minDim_pos n.2)

lemma square_track_same (n : PosProfile Unit) (f : Row K × Row L → ℝ) (W : Idx M (Width n) → ℝ) :
    (squareInstance P).average .source n () f W = P.stat f (P.run (Width n) K W) ∧
    (squareInstance P).parameters .source n K W = P.evalScalars (P.run (Width n) K W) := by
  simp only [Program.average, Program.parameters, square_run_same, square_scalars, square_mask,
    square_active_width, BorelFeedback.Program.stat, avg, and_self]

lemma square_active_limits : ActiveLimits (squareInstance P) .source unitScales ⊤ K := by
  refine ⟨fun _ _ => one_pos, fun _ _ _ _ _ => rfl, ?_, ?_⟩
  · intro j hj
    have h (n : PosProfile Unit) : gramScale (squareInstance P) .source unitScales n j = 1 := by
      have hn : (n.1 () : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (n.2 ()).ne'
      change (n.1 () : ℝ) / (n.1 () * 1 ^ 2) = 1
      simp [hn]
    simpa only [h] using (tendsto_const_nhds :
      Tendsto (fun _ : PosProfile Unit => (1 : ℝ)) ⊤ (𝓝 1))
  · intro j hj a ha hc
    have h (n : PosProfile Unit) : crossWeight (squareInstance P) .source unitScales n j a = 1 := by
      have hn : (0 : ℝ) < n.1 () := Nat.cast_pos.mpr (n.2 ())
      change (n.1 () : ℝ) / (√(n.1 () : ℝ) * √(n.1 () : ℝ) * 1 * 1) = 1
      simp [Real.mul_self_sqrt hn.le, hn.ne']
    change Tendsto (fun n => crossWeight (squareInstance P) .source unitScales n j a) ⊤ (𝓝 1)
    simpa only [h] using (tendsto_const_nhds :
      Tendsto (fun _ : PosProfile Unit => (1 : ℝ)) ⊤ (𝓝 1))

lemma square_tails (q : StagePolicy L) (f : Row K × Row L → ℝ) :
    (squareInstance P).Tails ⊤ .source K () f (fun _ => unitScales) (squarePolicy (K := K) P q) ↔
    TestRate P (fun _ => q.event P) f ∧ ScalarRate (k := K) P (fun _ => q.event P) := by
  let A (n : ℕ) : Set (Idx M n → ℝ) := P.run n K ⁻¹' q.event P
  let R (n : ℕ) (ε : ℝ) := {W | ε ≤ |P.stat f (P.run n K W) - P.center f|}
  let S (n : ℕ) (ε : ℝ) := {W | ε ≤ ‖P.evalScalars (P.run n K W) - (P.pop K).θ‖}
  have hU (n : PosProfile Unit) (ε : ℝ) :
      squarePolicy (K := K) P q n ∩ {W | ε ≤
        |(squareInstance P).average .source n () f W - (squareInstance P).realLimit unitScales () f| ∨
        ε ≤ ‖(squareInstance P).parameters .source n K W - ((squareInstance P).pop unitScales K).θ‖} =
      (A (Width n) ∩ R (Width n) ε) ∪ (A (Width n) ∩ S (Width n) ε) := by
    ext W
    simp only [squarePolicy, Program.average, Program.parameters, Program.realLimit, square_run_same,
      square_scalars, square_population, square_mask, square_active_width, A, R, S,
      BorelFeedback.Program.stat, BorelFeedback.Program.center, avg, Set.mem_inter_iff, Set.mem_union,
      Set.mem_ofPred_eq, Set.mem_preimage, and_or_left]
  let bad (ε : ℝ) (n : ℕ) := (A n ∩ R n ε) ∪ (A n ∩ S n ε)
  have hRate (ε : ℝ) := square_rate (fun n => matsLaw M n (bad ε n))
  constructor
  · intro h
    have h' (ε : ℝ) (hε : 0 < ε) := (hRate ε).1 (by
      simpa only [Program.Tails, hU] using h ε hε)
    constructor
    · intro ε hε
      apply TensorEngine.Rate.FastRate.mono _ (h' ε hε)
      intro n _
      exact measure_mono Set.subset_union_left
    · intro ε hε
      apply TensorEngine.Rate.FastRate.mono _ (h' ε hε)
      intro n _
      exact measure_mono Set.subset_union_right
  · rintro ⟨ht,hs⟩ ε hε
    simp only [hU]
    apply (hRate ε).2
    apply TensorEngine.Rate.FastRate.mono _ (TensorEngine.Rate.FastRate.add (ht ε hε) (hs ε hε))
    intro n _
    exact measure_union_le _ _

lemma square_terminal_from_active (q : StagePolicy L) (h : Standing P K) (hv : q.Valid P K)
    (f : Row K × Row L → ℝ) (hf : Admitted (squareInstance P) unitScales q
      ((squareInstance P).classTest () f)) :
    TestRate P (fun _ => q.event P) f ∧ ScalarRate (k := K) P (fun _ => q.event P) := by
  have hR : restrictDraw (squareInstance P) .source unitScales q K = squarePolicy (K := K) P q := by
    funext n
    ext W
    cases q with
    | restricted =>
      exact (square_rankEvent_same P n W).trans (by simp [squarePolicy, square_run_same]; rfl)
    | hybrid _ _ => simp [restrictDraw, squarePolicy, StagePolicy.event]
  rw [← square_tails P q f, ← hR]
  exact active_master ((square_valid P h q).2 hv) (square_active_limits P) () hf

lemma square_hybrid_from_active {dead : Set ℕ} {b : Coefficients L}
    (h : BorelFeedback.HybridHyp P K dead b) (f : Row K × Row L → ℝ) (hm : Measurable f)
    (hf : P.deadOsc dead b f) :
    TestRate P (fun _ => Set.univ) f ∧ ScalarRate (k := K) P (fun _ => Set.univ) ∧ ASLimit.{u} P f := by
  have hT : Admitted (squareInstance P) unitScales (.hybrid dead b) ((squareInstance P).classTest () f) := by
    have hm' : (squareInstance P).classTest () f = f := by
      funext x
      simp [Program.classTest, square_mask]
    rw [hm']
    exact (square_deadOsc P dead b f).2 ⟨hm,hf⟩
  have ht := square_terminal_from_active P (.hybrid dead b) h.standing h f hT
  exact ⟨ht.1, ht.2, as_of_test_and_scalar_rate h.standing hm ht.1 ht.2⟩

/-- Square Thm 1.1B, with the terminal embedding condition transported to the exact policy. -/
lemma square_exact_from_active {b : Coefficients L} (h : BorelFeedback.HybridHyp P K ∅ b)
    (f : Row K × Row L → ℝ) (hm : Measurable f)
    (hf : H1 (P.reducedLaw K) (P.pop K).θ (P.comp b f)) :
    TestRate P (fun _ => Set.univ) f ∧ ScalarRate (k := K) P (fun _ => Set.univ) ∧ ASLimit.{u} P f :=
  square_hybrid_from_active P h f hm ((deadOsc_empty_iff P b f).2 hf)

/-- Square Corollary 1.1A, using the constant-coefficient policy. -/
lemma square_constant_from_active (h : BorelFeedback.ConstantHyp P K) (f : Row K × Row L → ℝ)
    (hf : H1 (P.pop K).law (P.pop K).θ f) :
    TestRate P (fun _ => Set.univ) f ∧ ScalarRate (k := K) P (fun _ => Set.univ) ∧ ASLimit.{u} P f :=
  square_exact_from_active P (constant_hyp_to_hyp h) f hf.1.1 (fixed_h1_comp h.standing le_rfl hf)

/-- Square Thm 1.3, where the rank event is not assumed probable. -/
lemma square_restricted_from_active (h : Standing P K) (hi : P.integrands K (fun _ F => P.osc F))
    (f : Row K × Row L → ℝ) (hm : Measurable f) (hf : P.osc f) :
    TestRate P (fun _ => P.rankEvent) f ∧ ScalarRate (k := K) P (fun _ => P.rankEvent) ∧
      RankUpgrades.{u} P f := by
  have hT : Admitted (squareInstance P) unitScales .restricted ((squareInstance P).classTest () f) := by
    have hm' : (squareInstance P).classTest () f = f := by
      funext x
      simp [Program.classTest, square_mask]
    rw [hm']
    exact (square_osc P f hm).2 hf
  have ht := square_terminal_from_active P .restricted h ⟨h,hi⟩ f hT
  exact ⟨ht.1, ht.2, prefix_rank_upgrades h hm ht.1 ht.2⟩

end TensorEngine.BorelFeedback.VarDim
