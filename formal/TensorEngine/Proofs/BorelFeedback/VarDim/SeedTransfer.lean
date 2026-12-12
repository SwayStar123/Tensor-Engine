import TensorEngine.Proofs.BorelFeedback.VarDim.BalancedLocal
import TensorEngine.Proofs.BorelFeedback.VarDim.CompanionModel
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowStep

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (c : C) (f : Row K × Row L → ℝ)

/-- Overriding the same slots as the reference gives exactly the re-seeded scalar fold. -/
private lemma scalar_override {η₀ η : Fin L → Option ℝ}
    (hs : ∀ j, (η j).isSome = (η₀ j).isSome) (n : PosProfile C)
    {k N : ℕ} (G : Fin N → Row k) :
    (P.seeded η₀).scalarsWith n η G = (P.seeded η).scalarsWith n (fun _ => none) G := by
  unfold Program.scalarsWith
  congr 1
  funext t j
  have he := hs j
  have hm (s : Fin L → Option ℝ) (i : Fin N) :
      (P.seeded s).mask (P.momentClass j) (G i) = P.mask (P.momentClass j) (G i) := rfl
  have ht (s : Fin L → Option ℝ) : (P.seeded s).time = P.time := rfl
  have hc (s : Fin L → Option ℝ) : (P.seeded s).momentClass = P.momentClass := rfl
  have ho (s : Fin L → Option ℝ) : (P.seeded s).scalar j = P.seededScalar s j := rfl
  simp only [ht,hc,hm,ho]
  by_cases hjt : P.time j ≤ k
  · simp only [dite_eq_left hjt]
    cases h₀ : η₀ j <;> cases hj : η j <;>
      simp [Program.seededScalar,h₀,hj] at he ⊢
    all_goals cases P.scalar j <;> rfl
  · simp only [dite_eq_right hjt]

/-- The window family varies only input scalars, leaving all Gaussian draws coupled. -/
private lemma run_override {η₀ η : Fin L → Option ℝ}
    (hs : ∀ j, (η j).isSome = (η₀ j).isSome) (n : PosProfile C) (v : Convention) :
    GenX.gvarsT P.mat P.tr ((P.seeded η₀).paddedWith v n η) (Width n) K =
      (P.seeded η).run v n K := by
  have he : @Eq GenX.InMap ((P.seeded η₀).paddedWith v n η)
      ((P.seeded η).paddedWith v n (fun _ => none)) := by
    funext N k G i
    unfold Program.paddedWith
    rw [scalar_override P hs]
    rfl
  exact congrArg (fun X : GenX.InMap => GenX.gvarsT P.mat P.tr X (Width n) K) he

/-- Deterministic seed insertion in the active-window scalar-block induction. -/
lemma seeded_window_transfer {η : PosProfile C → Fin L → Option ℝ} {η₀ : Fin L → Option ℝ}
    {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
    (hη : InitialScalars P η η₀ F)
    (hs : ∀ ε > (0 : ℝ), ∀ᶠ n in F, ‖(fun j => (η n j).getD 0) - (fun j => (η₀ j).getD 0)‖ < ε)
    (hl : ActiveLimits P v p F K)
    (h : ExactHyp (P.seeded η₀) p K c f ∨ HybridHyp (P.seeded η₀) p K c f) :
    ∀ ε > (0 : ℝ), Rate F fun n => matsLaw M (Width n) {W |
      ε ≤ |(P.seeded (η n)).average v n c f W - (P.seeded η₀).realLimit p c f| ∨
      ε ≤ ‖(P.seeded (η n)).parameters v n K W - ((P.seeded η₀).pop p K).θ‖} := by
  let J := Finset.univ.filter (fun j => (η₀ j).isSome = true)
  let x₀ : Row L := fun j => (η₀ j).getD 0
  let x (n : PosProfile C) : Row L := fun j => (η n j).getD 0
  let D := WindowFamily.seeded F J (Metric.closedBall x₀ 1) x₀
  let Q := P.seeded η₀
  have hslots : InitialSeedSlots Q J x₀ := by
    intro j hj
    have h₀ := (Finset.mem_filter.1 hj).2
    refine ⟨hη.1 j h₀,?_⟩
    cases he : η₀ j <;> simp [Q,x₀,Program.seeded,Program.seededScalar,he] at h₀ ⊢
  have hlim : ActiveLimits Q v p F K := ⟨hl.positive,hl.sameScale,hl.gram,hl.cross⟩
  have hseed (n : PosProfile C) : D.seed (n,x n) = η n := by
    funext j
    have he := hη.2.1 n j
    cases h₀ : η₀ j <;> cases hj : η n j <;>
      simp [D,WindowFamily.seeded,J,x,h₀,hj] at he ⊢
  obtain ⟨dead,b,he,hi,hf⟩ := h.elim comp_to_hybrid id
  have hU := active_master_uniform (q := .hybrid dead b) (isCompact_closedBall x₀ 1)
    (Metric.mem_closedBall_self zero_le_one) hslots ⟨he,hi⟩ hlim c hf
  intro ε hε
  have ht := uniformSeedRate_schedule_closedBall (x := x) (hU ε hε) hs
  intro s
  obtain ⟨A,hA,hT⟩ := ht s
  refine ⟨A,hA,hT.mono fun n hn => ?_⟩
  have hr : familyRun (P := Q) (v := v) D (n,x n) K = (P.seeded (η n)).run v n K := by
    change GenX.gvarsT P.mat P.tr (Q.paddedWith v n (D.seed (n,x n))) (Width n) K = _
    rw [hseed]
    exact run_override P (hη.2.1 n) n v
  refine (measure_mono ?_).trans hn
  intro W hW
  refine ⟨trivial,?_⟩
  let G := familyRun (P := Q) (v := v) D (n,x n) K W
  let t := Q.scalarsWith n (D.seed (n,x n)) G
  change ε ≤ |winAvg (n.1 c) (fun i => f (Q.mask c (G i),t)) - Q.realLimit p c f| ∨
    ε ≤ ‖t - (Q.pop p K).θ‖
  dsimp only [t,G]
  rw [hr,hseed]
  unfold Q
  have ht := scalar_override P (hη.2.1 n) n ((P.seeded (η n)).run v n K W)
  erw [ht]
  exact hW

end TensorEngine.BorelFeedback.VarDim
