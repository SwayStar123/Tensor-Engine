import TensorEngine.Proofs.BorelFeedback.VarDim.ForwardGaussian
import TensorEngine.Proofs.VardimRate.Summability
import TensorEngine.Proofs.BorelFeedback.VarDim.RankFreeFrozen
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowEnvelope
import TensorEngine.Proofs.BorelFeedback.VarDim.BalancedLocal
import TensorEngine.Proofs.Programs.Measurable.Controlled

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

universe u

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable (P : Program C M L) (c : C) (f : Row K × Row L → ℝ)

/-- Controlled feedback uses exact reduction and never mixes orientations of a matrix. -/
def CtrlHyp (p : Scales) : Prop :=
  ∃ b, ExactCore P p K ∅ b ∧
    let admitted := fun k (g : Row k × Row L → ℝ) => Measurable g ∧
      HCtrl (P.reducedLaw p k) (P.pop p k).θ (fun x => g (P.embed p ∅ b k x.2 x.1 0, x.2))
    P.integrands admitted K ∧ admitted K (P.classTest c f)

/-- One orientation per matrix, restricted to the executed prefix. -/
def OneOrientation (K : ℕ) : Prop := ∀ a < K, ∀ b < K, P.mat a = P.mat b → P.tr a = P.tr b

/-- Polynomial-ratio sublattices have only polynomially many profiles of each minimum width. -/
def lattice (D : ℝ) : Set (PosProfile C) := {n | ∀ b, (n.1 b : ℝ) ≤ (minDim n.1 : ℝ) ^ D}

/-- One draw per profile on a common probability space: uniform tracking above a random cutoff. -/
def LatticeAS (v : Convention) (B : Set (PosProfile C)) (p : PosProfile C → Scales) : Prop :=
  ∀ D ≥ (1 : ℝ), ∀ {Ω : Type u} [MeasurableSpace Ω] (μ : Measure Ω)
    (W : ∀ n : PosProfile C, Ω → Draw M n),
    (∀ n, Measurable (W n)) → (∀ n, μ.map (W n) = matsLaw M (Width n)) →
    ∀ᵐ ω ∂μ, ∀ ε > (0 : ℝ), ∃ m : ℕ, ∀ n ∈ B ∩ lattice D, m ≤ minDim n.1 →
      |P.average v n c f (W n ω) - P.realLimit (p n) c f| < ε ∧
      ‖P.parameters v n K (W n ω) - (P.pop (p n) K).θ‖ < ε

/-- Polynomial counting and the first Borel–Cantelli lemma lift profile tails to uniform lattice tracking. -/
lemma lattice_as_of_tails {v : Convention} {B : Set (PosProfile C)} {p : PosProfile C → Scales}
    (h : P.Tails (Filter.principal B) v K c f p (allDraws M)) : LatticeAS.{u} P c f v B p := by
  intro D hD Ω _ μ W hW hLaw
  classical
  obtain ⟨d, hd⟩ := exists_nat_gt D
  have hd1 : 1 ≤ d := by exact_mod_cast (hD.trans hd.le)
  let Q (n : C → ℕ) : Prop := ∃ hn : ∀ a, 0 < n a, (⟨n, hn⟩ : PosProfile C) ∈ B ∩ lattice D
  let prof (n : {n // Q n}) : PosProfile C := ⟨n.val, n.property.choose⟩
  let s := d * (Fintype.card C - 1) + 2
  have hsum := profile_sum_of_pow_bound Q one_lt_two hd1 (s := s) (fun n hn => by
    obtain ⟨hn, hh⟩ := hn
    have hpos := minDim_pos hn
    refine ⟨hpos, fun b => ?_⟩
    have hbase : (1 : ℝ) ≤ minDim n := by exact_mod_cast hpos
    have hb : (n b : ℝ) ≤ (minDim n : ℝ) ^ D := hh.2 b
    have hbd : n b ≤ minDim n ^ d := by
      exact_mod_cast hb.trans ((Real.rpow_le_rpow_of_exponent_le hbase hd.le).trans_eq (Real.rpow_natCast _ _))
    have hpow : 0 < minDim n ^ d := Nat.pow_pos hpos
    omega) le_rfl
  let err (n : PosProfile C) (w : Draw M n) : ℝ :=
    max |P.average v n c f w - P.realLimit (p n) c f|
      ‖P.parameters v n K w - (P.pop (p n) K).θ‖
  have hU := ae_uniform_of_profile_tails hsum μ (fun n ω => err (prof n) (W (prof n) ω)) (by
    intro ε hε
    obtain ⟨A,hA,hRate⟩ := h ε hε s
    refine ⟨A,hA,fun n => ?_⟩
    have hnB : prof n ∈ B := n.property.choose_spec.1
    have hRn := Filter.eventually_principal.1 hRate (prof n) hnB
    have hE := Measure.le_map_apply (μ := μ) (hW (prof n)).aemeasurable {w | ε ≤ err (prof n) w}
    rw [hLaw] at hE
    refine hE.trans ?_
    rw [← ENNReal.inv_pow, ← div_eq_mul_inv]
    simp only [err, le_max_iff]
    simpa only [allDraws, Set.univ_inter] using hRn)
  filter_upwards [hU] with ω hω
  intro ε hε
  obtain ⟨m,hm⟩ := hω ε hε
  refine ⟨m, fun n hn hnmin => ?_⟩
  let n' : {n // Q n} := ⟨n.val, ⟨n.property, hn⟩⟩
  have hprof : prof n' = n := Subtype.ext rfl
  have hE := hm n' hnmin
  change err (prof n') (W (prof n') ω) < ε at hE
  rw [hprof] at hE
  exact max_lt_iff.1 hE

/-- Active-window tails in the controlled policy. -/
lemma controlled_window_tails {v : Convention} (h : CtrlHyp P c f unitScales)
    (hone : OneOrientation P K) (hfan : ∀ k < K, P.normalizer v k = P.inputClass k) :
    P.Tails ⊤ v K c f (fun _ => unitScales) (allDraws M) := by
  sorry

/-- Controlled forward mode: the population and fluctuation arguments are separate. -/
lemma controlled_window_rate {v : Convention} (h : CtrlHyp P c f unitScales)
    (hone : OneOrientation P K) (hfan : ∀ k < K, P.normalizer v k = P.inputClass k) :
    (∀ k ≤ K, IsGaussian (Measure.map (WithLp.toLp 2) (P.pop unitScales k).law) ∧
      ∀ j : Fin k, ∫ u, u j ∂(P.pop unitScales k).law = 0) ∧
    P.Tails ⊤ v K c f (fun _ => unitScales) (allDraws M) := by
  refine ⟨forward_pop_euclidean_centered P unitScales K ?_, controlled_window_tails P c f h hone hfan⟩
  intro k hk j hj h
  obtain ⟨hm,ht⟩ := (cls_eq_opp_iff P.mat P.tr).1 h
  exact ht (hone j (hj.trans hk) k hk hm)

/-- P446 4.1: unbalanced Convention I is forward-only, with ratio-free centred Gaussian population. -/
theorem vardim_controlled_forward (h : CtrlHyp P c f unitScales) (hf : ∀ k < K, P.tr k = false) :
    (∀ k ≤ K, IsGaussian (Measure.map (WithLp.toLp 2) (P.pop unitScales k).law) ∧
      ∀ j : Fin k, ∫ u, u j ∂(P.pop unitScales k).law = 0) ∧
    P.Tails ⊤ .source K c f (fun _ => unitScales) (allDraws M) ∧
    LatticeAS.{u} P c f .source Set.univ (fun _ => unitScales) := by
  have ⟨hg,ht⟩ := controlled_window_rate P c f (v := .source) h
    (fun a ha b hb _ => (hf a ha).trans (hf b hb).symm)
    (fun j hj => by simp [Program.normalizer, Program.inputClass, hf j hj])
  exact ⟨hg, ht, lattice_as_of_tails.{u} P c f (by simpa only [Filter.principal_univ] using ht)⟩

/-- On small empirical squared discrepancies, H-cont permits comparison with a frozen-law sample. -/
lemma rankfree_window_transfer {p : Scales} {v : Convention} {F : Filter (PosProfile C)}
    (g : Row k × Row L → ℝ) (hg : HCont 2 (P.pop p k).law (P.pop p k).θ (P.classTest c g))
    (G : ∀ n : PosProfile C, Draw M n → Fin (Width n) → Row k) (θ : ∀ n : PosProfile C, Draw M n → Row L)
    (hnull : ∀ N : Set (Row k), MeasurableSet N → (P.classLaw p k c) N = 0 →
      Rate F (fun n => matsLaw M (Width n) {W | ∃ i : Fin (Width n), i.val < n.1 c ∧
        P.mask c (G n W i) ∈ N}))
    (hmom : ∀ Y : Row k → ℝ, Measurable Y → PolyBounded Y → ∀ ε > (0 : ℝ),
      Rate F (fun n => matsLaw M (Width n) {W | ε ≤
        |winAvg (n.1 c) (fun i => Y (P.mask c (G n W i))) - ∫ u, Y u ∂P.classLaw p k c|}))
    (hθ : ∀ ε > (0 : ℝ), Rate F (fun n => matsLaw M (Width n) {W | ε ≤ ‖θ n W - (P.pop p k).θ‖}))
    (hG : ∀ ε > (0 : ℝ), Rate F (fun n => matsLaw M (Width n) {W | ε ≤ winAvg (n.1 c) (fun i =>
        ‖P.mask c (P.run v n k W i) - P.mask c (G n W i)‖ ^ 2)})) :
    ∀ ε > (0 : ℝ), Rate F (fun n => matsLaw M (Width n) {W | ε ≤ winAvg (n.1 c) (fun i =>
      |g (P.mask c (P.run v n k W i), θ n W) - g (P.mask c (G n W i), (P.pop p k).θ)|)}) := by
  sorry

/-- Frozen coupling at a single positive ratio uses the local operator norm and moment-free support bounds. -/
lemma balanced_frozen_coupling {ρ : C → ℝ} (hρ : ∀ a, 0 < ρ a) (h : RankFreeHyp P (P.balanced ρ) K c f) :
    LocalTails P ρ c f (allDraws M) := by
  sorry

/-- P446 4.2: rank-free balanced-box feedback, no H2; linear gates and quadratic moment/test growth. -/
theorem vardim_rankfree_box {R : ℝ} (h : ∀ r ∈ ratioBox R, RankFreeHyp P (P.balanced r) K c f) :
    CentersContinuous P (ratioBox R) P.balanced c f ∧ BoxTails P R c f (allDraws M) := by
  obtain ⟨hc, ht, _⟩ := unconditional_box.{0} P c f fun r hr =>
    balanced_frozen_coupling P c f (fun b => zero_lt_one.trans_le (hr.1 b).1) (h r hr)
  exact ⟨hc, ht⟩

end TensorEngine.BorelFeedback.VarDim
