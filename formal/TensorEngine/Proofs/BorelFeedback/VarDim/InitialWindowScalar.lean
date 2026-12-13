import TensorEngine.Proofs.BorelFeedback.VarDim.UniformRates
import TensorEngine.Proofs.BorelFeedback.VarDim.ScalarEvaluation

open Set Filter Finset MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable {P : Program C M L} {p : Scales} {F : Filter (PosProfile C)} {q : StagePolicy L}

/-- The deterministic time-zero block, with no profile or empirical row dependence. -/
def stageZeroScalar (P : Program C M L) (J : Finset (Fin L)) (x : Row L) : Row L :=
  Fin.foldl L (fun t j =>
    if h : P.time j = 0 then
      Function.update t j (if j ∈ J then x j else match P.scalar j with
        | .map Φ => Φ (prior j t)
        | .moment ψ => ψ (GenX.restrRow h.le (Fin.elim0 : Row 0), prior j t))
    else t) 0

lemma empirical_stageZero (n : PosProfile C) (J : Finset (Fin L)) (x : Row L)
    (G : Fin (Width n) → Row 0) :
    P.scalarsWith n (fun j => if j ∈ J then some (x j) else none) G = stageZeroScalar P J x := by
  unfold Program.scalarsWith BorelFeedback.Program.sampleFold stageZeroScalar
  congr 1
  funext t j
  by_cases ht : P.time j = 0
  · have h := ht.le
    simp only [ht,h,dite_true]
    by_cases hJ : j ∈ J
    · simp [hJ]
    · simp only [hJ,if_false]
      cases P.scalar j with
      | map Φ => rfl
      | moment ψ =>
        have hG (i : Fin (Width n)) : P.mask (P.momentClass j) (G i) = Fin.elim0 :=
          Subsingleton.elim _ _
        simp [hG, winAvg_const (n.2 (P.momentClass j)) (le_outerWidth n.1 (P.momentClass j))]
  · have ht' : ¬ P.time j ≤ 0 := fun h => ht (Nat.le_zero.mp h)
    simp [ht,ht']

lemma stageZero_at_reference {J : Finset (Fin L)} {x₀ : Row L} (h : InitialSeedSlots P J x₀) :
    stageZeroScalar P J x₀ = (P.pop p 0).θ := by
  simp only [stageZeroScalar, Program.pop, Program.popWith, BorelFeedback.Program.evolve,
    Program.momentBlock, BorelFeedback.Program.lawFold]
  congr 1
  funext t j
  by_cases hj : P.time j = 0
  · simp only [hj,dite_true]
    by_cases hJ : j ∈ J
    · rw [if_pos hJ,(h j hJ).2]
    · simp only [hJ,if_false]
      cases P.scalar j with
      | map Φ => rfl
      | moment ψ =>
        have he : P.mask (P.momentClass j) (Fin.elim0 : Row 0) = Fin.elim0 :=
          Subsingleton.elim _ _
        simp [integral_dirac,he]
  · simp [hj]

private lemma stageZero_future (J : Finset (Fin L)) (x : Row L) (j : Fin L) (h : 0 < P.time j) :
    stageZeroScalar P J x j = 0 := by
  let n : PosProfile C := ⟨1,fun _ => Nat.zero_lt_one⟩
  let G : Fin (Width n) → Row 0 := fun _ => Fin.elim0
  rw [← empirical_stageZero n J x G]
  exact windowScalars_future_zero n _ G j h

private lemma stageZero_instruction (J : Finset (Fin L)) (x : Row L) (j : Fin L) (h : P.time j = 0) :
    stageZeroScalar P J x j =
      (if j ∈ J then x j else match P.scalar j with
        | .map Φ => Φ (prior j (stageZeroScalar P J x))
        | .moment ψ => ψ (GenX.restrRow h.le (Fin.elim0 : Row 0), prior j (stageZeroScalar P J x))) := by
  let n : PosProfile C := ⟨1,fun _ => Nat.zero_lt_one⟩
  let G : Fin (Width n) → Row 0 := fun _ => Fin.elim0
  rw [← empirical_stageZero n J x G]
  rw [windowScalars_instruction n _ G j h.le]
  by_cases hj : j ∈ J
  · simp [hj]
  · simp only [hj,if_false]
    cases P.scalar j with
    | map Φ => rfl
    | moment ψ =>
      have he (i : Fin (Width n)) : P.mask (P.momentClass j) (G i) = Fin.elim0 :=
        Subsingleton.elim _ _
      simp [he, winAvg_const (n.2 (P.momentClass j)) (le_outerWidth n.1 (P.momentClass j))]

private lemma continuousAt_emptyOsc {d e : ℕ} {μ : Measure (Row d)} {u : Row d}
    {A : Row d →L[ℝ] Row e} {θ : Row L} {g : (Row d × Row e) × Row L → ℝ}
    {r₀ B : ℝ} {p₀ : ℕ} {N : Set (Row d)} {D : ℝ → Row d → ℝ}
    (h : Oscillation μ A θ g r₀ B p₀ N D) (hμ : μ = Measure.dirac u) :
    ContinuousAt (fun t => g ((u,A u),t)) θ := by
  have hN : u ∉ N := by
    intro hu
    have hz := h.null
    rw [hμ, Measure.dirac_apply' _ h.nullMeas, Set.indicator_of_mem hu, Pi.one_apply] at hz
    exact one_ne_zero hz
  apply Metric.continuousAt_iff.2
  intro ε hε
  have hpos : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, 0 < r := self_mem_nhdsWithin
  have hle : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, r ≤ r₀ :=
    nhdsWithin_le_nhds (Iic_mem_nhds h.envelope.positive)
  obtain ⟨r,⟨hr,hr₀⟩,hsmall⟩ := ((hpos.and hle).and ((tendsto_order.1 h.envelope.vanishes).2 ε hε)).exists
  have hD : D r u < ε := by simpa only [hμ,integral_dirac] using hsmall
  refine ⟨r,hr,fun t ht => ?_⟩
  rw [dist_eq_norm] at ht ⊢
  rw [Real.norm_eq_abs]
  exact (h.osc r hr hr₀ _ hN _ _ (by simpa using hr.le) ht.le).trans_lt hD

/-- With no live or dead row coordinates, the H2(b) modulus is pointwise parameter continuity. -/
lemma stageZero_moment_continuous (h : Valid P p q K) (j : Fin L) (hj : P.time j = 0)
    (ψ : Row (P.time j) × Row j.val → ℝ) (hψ : P.scalar j = .moment ψ) :
    ContinuousAt (fun t : Row L => ψ (GenX.restrRow hj.le (Fin.elim0 : Row 0), prior j t)) (P.pop p 0).θ := by
  let w := GenX.restrRow hj.le (Fin.elim0 : Row 0)
  let g : Row (P.time j) × Row L → ℝ := P.classTest (P.momentClass j) (momentTest j ψ)
  let u := pick (P.pos p (P.time j)) w
  have hδ (k : ℕ) (hk : k = 0) :
      (P.pop p k).law = Measure.dirac (GenX.restrRow hk.le (Fin.elim0 : Row 0)) := by
    subst k
    rfl
  have hμ : P.reducedLaw p (P.time j) = Measure.dirac u := by
    unfold Program.reducedLaw
    rw [hδ _ hj, Measure.map_dirac]
  have hw (v : Row (P.time j)) : v = w := by
    funext i
    exact (Nat.not_lt_zero _ (by simpa only [hj] using i.isLt)).elim
  have hcommon (dead : Set ℕ) (b : Coefficients L) (hF : P.osc p dead b g) :
      ContinuousAt (fun t : Row L => ψ (w, prior j t)) (P.pop p 0).θ := by
    obtain ⟨r₀,B,d,N,D,hO⟩ := hF.2
    have hc := continuousAt_emptyOsc hO hμ
    have he : (fun t : Row L => g
         (P.embed p dead b (P.time j) t u (P.surrogate p dead (P.time j) u),t)) =
        fun t => ψ (w, prior j t) := by
      funext t
      exact congrArg (fun v => ψ (v,prior j t)) (hw _)
    rw [he,show (P.pop p (P.time j)).θ = (P.pop p 0).θ by rw [hj]] at hc
    exact hc
  cases q with
  | restricted =>
    have hJ := h.2.2 j
    rw [hψ] at hJ
    exact hcommon Set.univ (fun j _ => P.coef p j) hJ
  | hybrid dead b =>
    have hJ := h.2.2 j
    rw [hψ] at hJ
    exact hcommon dead b hJ

/-- Continuity of the deterministic initial block follows by induction only on scalar instruction order. -/
lemma stageZero_continuous (h : Valid P p q K) {J : Finset (Fin L)} {x₀ : Row L}
    (hseed : InitialSeedSlots P J x₀) : ContinuousAt (stageZeroScalar P J) x₀ := by
  let G := stageZeroScalar P J
  let θ := (P.pop p 0).θ
  have hθ : G x₀ = θ := stageZero_at_reference hseed
  have hReg : P.scalarRegular p K := by
    cases q with
    | restricted => exact h.1
    | hybrid _ _ => exact h.1.scalar
  apply continuousAt_pi.2
  intro j
  induction j using WellFoundedLT.induction with
  | ind j ih =>
    by_cases hj : P.time j = 0
    · by_cases hJ : j ∈ J
      · have hh (x : Row L) : G x j = x j := by
          simpa only [hJ,if_true] using stageZero_instruction J x j hj
        change ContinuousAt (fun x : Row L => G x j) x₀
        rw [show (fun x : Row L => G x j) = (fun x => x j) from funext hh]
        exact (continuous_apply j).continuousAt
      · cases hJ' : P.scalar j with
        | map Φ =>
          have hΦ := hReg.2 j
          rw [hJ'] at hΦ
          have hP : ContinuousAt (fun x => prior j (G x)) x₀ := by
            apply continuousAt_pi.2
            intro i
            exact ih (Fin.castLT i (i.isLt.trans j.isLt)) i.isLt
          have hu : ContinuousAt Φ (prior j (G x₀)) := by
            have he : (P.pop p (P.time j)).θ = G x₀ := by rw [hθ]; dsimp only [θ]; rw [hj]
            exact he ▸ hΦ.2
          have he (x : Row L) : G x j = Φ (prior j (G x)) := by
            simpa only [hJ,if_false,hJ'] using stageZero_instruction J x j hj
          change ContinuousAt (fun x : Row L => G x j) x₀
          rw [show (fun x : Row L => G x j) = (fun x => Φ (prior j (G x))) from funext he]
          exact ContinuousAt.comp' (f := fun x => prior j (G x)) hu hP
        | moment ψ =>
          let t (x : Row L) (i : Fin L) := if i < j then G x i else θ i
          have ht₀ : t x₀ = θ := by funext i; simp [t,hθ]
          have ht : ContinuousAt t x₀ := by
            apply continuousAt_pi.2
            intro i
            by_cases hi : i < j
            · simpa only [t,hi,if_true] using ih i hi
            · simpa only [t,hi,if_false] using (continuousAt_const : ContinuousAt (fun _ : Row L => θ i) x₀)
          have hψ := stageZero_moment_continuous h j hj ψ hJ'
          have hu : ContinuousAt (fun t => ψ (GenX.restrRow hj.le (Fin.elim0 : Row 0),prior j t)) (t x₀) := by
            simpa only [ht₀,θ] using hψ
          have he (x : Row L) : G x j = ψ (GenX.restrRow hj.le (Fin.elim0 : Row 0),prior j (t x)) := by
            have hp : prior j (t x) = prior j (G x) := by
              funext i
              have hi : (Fin.castLT i (i.isLt.trans j.isLt) : Fin L) < j := i.isLt
              exact if_pos hi
            simpa only [hJ,if_false,hJ',hp] using stageZero_instruction J x j hj
          change ContinuousAt (fun x : Row L => G x j) x₀
          rw [show (fun x : Row L => G x j) =
            (fun x => ψ (GenX.restrRow hj.le (Fin.elim0 : Row 0),prior j (t x))) from funext he]
          exact ContinuousAt.comp' (f := t) hu ht
    · have he (x : Row L) : G x j = 0 := stageZero_future J x j (Nat.pos_of_ne_zero hj)
      change ContinuousAt (fun x : Row L => G x j) x₀
      rw [show (fun x : Row L => G x j) = (fun _ => 0) from funext he]
      exact continuousAt_const

/-- Every-order scalar rates at the empty prefix follow from deterministic continuity of the initial block. -/
lemma uniform_stageZero_scalar_rates (h : Valid P p q K) {J : Finset (Fin L)} {B : Set (Row L)}
    {x₀ : Row L} (hseed : InitialSeedSlots P J x₀) :
    FamilyScalarRates (D := WindowFamily.seeded F J B x₀) (P := P) (v := v) (p := p) q 0 := by
  intro ε hε
  have hG := uniformSeedRate_initial (F := F) (B := B) (stageZero_continuous h hseed) hε
  let D := WindowFamily.seeded F J B x₀
  change UniformSeedRate F B x₀ (fun (z : PosProfile C × Row L) =>
    Limits.weightLaw (Width z.1) 0 (familyRestrict (P := P) (v := v) (p := p) D q z 0 ∩
      {E | ε ≤ ‖P.scalarsWith z.1 (D.seed z) (familyResampled (P := P) (v := v) D z E) -
        (P.pop p 0).θ‖}))
  apply (rateClosed_uniformSeed F B x₀).mono _ hG
  intro z
  obtain ⟨n,x⟩ := z
  by_cases hx : ε ≤ ‖stageZeroScalar P J x - stageZeroScalar P J x₀‖
  · rw [if_pos hx]
    exact prob_le_one
  · rw [if_neg hx]
    apply le_of_eq
    apply measure_mono_null _ measure_empty
    rintro E ⟨_,hE⟩
    change ε ≤ ‖P.scalarsWith n (fun j => if j ∈ J then some (x j) else none)
      (familyResampled (P := P) (v := v) (WindowFamily.seeded F J B x₀) (n,x) E) - (P.pop p 0).θ‖ at hE
    let G : Fin (Width n) → Row 0 := familyResampled (P := P) (v := v) (WindowFamily.seeded F J B x₀) (n,x) E
    have hG := empirical_stageZero (P := P) n J x G
    have hθ : (P.pop p 0).θ = stageZeroScalar P J x₀ := (stageZero_at_reference hseed).symm
    have he : ε ≤ ‖P.scalarsWith n (fun j => if j ∈ J then some (x j) else none) G - (P.pop p 0).θ‖ := hE
    rw [hG,hθ] at he
    exact (hx he).elim

end TensorEngine.BorelFeedback.VarDim
