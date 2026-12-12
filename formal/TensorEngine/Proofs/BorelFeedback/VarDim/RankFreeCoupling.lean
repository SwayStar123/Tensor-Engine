import TensorEngine.Proofs.BorelFeedback.VarDim.RankFreeReferenceRates
import TensorEngine.Proofs.BorelFeedback.VarDim.RankFreeOperators
import TensorEngine.Proofs.BorelFeedback.VarDim.PrefixInitial

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimRate VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
  {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}

/-- A single rate for a profile-indexed matrix event. -/
abbrev MatrixRate (F : Filter (PosProfile C)) (A : ∀ n : PosProfile C, Set (Draw M n)) :=
  Rate F (fun n => matsLaw M (Width n) (A n))

lemma matrixRate_subset {A B : ∀ n : PosProfile C, Set (Draw M n)}
    (h : ∀ n, A n ⊆ B n) (hB : MatrixRate F B) : MatrixRate F A := by
  intro s
  obtain ⟨A,hA,ht⟩ := hB s
  exact ⟨A,hA,ht.mono fun n hn => (measure_mono (h n)).trans hn⟩

lemma matrixRate_union {A B : ∀ n : PosProfile C, Set (Draw M n)}
    (hA : MatrixRate F A) (hB : MatrixRate F B) : MatrixRate F (fun n => A n ∪ B n) := by
  intro s
  obtain ⟨a,ha,hA⟩ := hA s
  obtain ⟨b,hb,hB⟩ := hB s
  refine ⟨a+b,ENNReal.add_ne_top.2 ⟨ha,hb⟩,?_⟩
  filter_upwards [hA,hB] with n h₁ h₂
  exact (measure_union_le _ _).trans ((add_le_add h₁ h₂).trans_eq ENNReal.add_div.symm)

lemma matrixRate_biUnion {ι : Type*} (I : Finset ι)
    (A : ι → ∀ n : PosProfile C, Set (Draw M n))
    (h : ∀ i ∈ I, MatrixRate F (A i)) : MatrixRate F (fun n => ⋃ i ∈ I, A i n) := by
  induction I using Finset.induction_on with
  | empty => exact fun _ => ⟨0,by simp,Eventually.of_forall fun _ => by simp⟩
  | @insert i I hi ih =>
    simpa only [Finset.set_biUnion_insert] using matrixRate_union (h i (mem_insert_self _ _))
      (ih fun a ha => h a (mem_insert_of_mem ha))

/-- Outside an eventual deterministic profile condition, the event costs zero asymptotically. -/
lemma matrixRate_profile_exception (S : Set (PosProfile C)) (hS : S ∈ F) :
    MatrixRate (M := M) F (fun n => {W | n ∉ S}) := by
  intro s
  have hS' : ∀ᶠ n in F, n ∈ S := hS
  exact ⟨0,by simp,hS'.mono fun n hn => by simp [hn]⟩

/-- Two width quotients are the complete normalization budget for the RMS comparison. -/
def RMSProfileBounds (P : Program C M L) (v : Convention) (F : Filter (PosProfile C)) (K : ℕ) : Prop :=
  ∃ R Q : ℝ, 0 ≤ R ∧ 0 ≤ Q ∧ ∀ᶠ n in F, ∀ j < K,
    (n.1 (P.inputClass j) : ℝ)/n.1 (P.outputClass j) ≤ R ∧
    (n.1 (P.inputClass j) : ℝ)/n.1 (P.normalizer v j) ≤ Q

/-- Coupling error on a class remains an average of squared displacements. -/
def coupledRowError (P : Program C M L) (p : Scales) (v : Convention) (k : ℕ) (c : C)
    (n : PosProfile C) (W : Draw M n) :=
  winAvg (n.1 c) (fun i => ‖P.mask c (P.run v n k W i)-P.mask c ((P.frozen p).run v n k W i)‖^2)

def CoupledRowRates (P : Program C M L) (p : Scales) (v : Convention)
    (F : Filter (PosProfile C)) (k : ℕ) : Prop :=
  ∀ c : C, ∀ ε > (0 : ℝ), MatrixRate F (fun n => {W | ε ≤ coupledRowError P p v k c n W})

def CoupledScalarRates (P : Program C M L) (p : Scales) (v : Convention)
    (F : Filter (PosProfile C)) (k : ℕ) : Prop :=
  ∀ ε > (0 : ℝ), MatrixRate F
    (fun n => {W | ε ≤ ‖P.parameters v n k W-(P.pop p k).θ‖})

/-- Matrix execution preserves the earlier row prefix. It is an algebraic
    identity, with no continuity asserted for the Borel input maps. -/
lemma window_run_prefix (P : Program C M L) (v : Convention) (n : PosProfile C) (W : Draw M n)
    {a k : ℕ} (ha : a ≤ k) (i : Fin (Width n)) :
    GenX.restrRow ha (P.run v n k W i) = P.run v n a W i := by
  exact congrFun (GenX.gvarsT_restrictD P.mat P.tr (P.paddedWith v n (fun _ => none)) ha W) i

lemma frozen_coupling_zero : CoupledRowRates P p v F 0 := by
  intro c ε hε s
  refine ⟨0,by simp,Filter.Eventually.of_forall fun n => ?_⟩
  have he (W : Draw M n) (i : Fin (Width n)) :
      P.mask c (P.run v n 0 W i) - P.mask c ((P.frozen p).run v n 0 W i) = 0 :=
    Subsingleton.elim _ _
  have hw (W : Draw M n) : coupledRowError P p v 0 c n W = 0 := by
    simp only [coupledRowError,he,norm_zero,zero_pow two_ne_zero]
    exact winAvg_const (n.2 c) (le_outerWidth n.1 c) 0
  simp [hw,hε.not_ge]

/-- Squaring a linear-growth gate discrepancy uses exactly the same H-cont
    transfer as an absolute quadratic-growth test. -/
lemma frozen_gate_error_rate {c₀ : C} {f : Row K × Row L → ℝ}
    (h : RankFreeHyp P p K c₀ f) (hSc : ClassScales P p) (hl : ActiveLimits P v p F K)
    (hk : k < K) (hRows : CoupledRowRates P p v F k)
    (hScalars : CoupledScalarRates P p v F k) :
    ∀ ε > (0 : ℝ), MatrixRate F (fun n => {W | ε ≤
      winAvg (n.1 (P.inputClass k)) (fun i =>
        |P.gate k (P.run v n k W i) (P.parameters v n k W) -
          P.freeze p k ((P.frozen p).run v n k W i)|^2)}) := by
  let c := P.inputClass k
  let g (x : Row k × Row L) := P.gate k x.1 x.2
  have hEq : P.classTest c g = g := by
    funext x
    change P.gate k (P.mask c x.1) x.2 = P.gate k x.1 x.2
    unfold Program.gate
    rw [mask_idempotent]
  have hg : HCont 1 (P.pop p k).law (P.pop p k).θ (P.classTest c g) := hEq.symm ▸ h.2.1 k hk
  have hM := polynomial_population (rankfree_jointBorel P h) (fun j hj => rankfree_frozen_growth P h hj) hk.le
  have hQ := quadratic_squared_increment (classLaw_polyMoments hM c)
    (rankfree_class_localization (rankfree_jointBorel P h) hk.le hM c hg)
  obtain ⟨hnull,hmom⟩ := frozen_reference_rates h hSc hl hk.le c
  intro ε hε
  have ht := rankfree_increment_window c ((P.frozen p).run v · k) (P.run v · k)
    (P.parameters v · k) hQ hnull hmom hScalars (hRows c) ε hε
  simpa only [Program.classTest,g,Program.freeze,Program.gate,c,mask_idempotent,MatrixRate] using ht

/-- The deterministic masked row recursion sees the new coordinate only in
    the output class. No norm of an unused padding block enters it. -/
lemma coupledRowError_succ (b : C) (n : PosProfile C) (W : Draw M n) :
    coupledRowError P p v (k+1) b n W ≤ coupledRowError P p v k b n W +
      if P.outputClass k = b then winAvg (n.1 b) (fun i =>
        (P.run v n (k+1) W i (Fin.last k) - (P.frozen p).run v n (k+1) W i (Fin.last k))^2) else 0 := by
  let G := P.run v n (k+1) W
  let H := (P.frozen p).run v n (k+1) W
  have h₁ (i : Fin (Width n)) : Fin.init (G i) = P.run v n k W i :=
    window_run_prefix P v n W (Nat.le_succ k) i
  have h₂ (i : Fin (Width n)) : Fin.init (H i) = (P.frozen p).run v n k W i :=
    window_run_prefix (P.frozen p) v n W (Nat.le_succ k) i
  have he (i : Fin (Width n)) :=
    masked_append_sq_bound P b (Fin.init (G i)) (Fin.init (H i)) (G i (Fin.last k)) (H i (Fin.last k))
  simp only [Fin.snoc_init_self] at he
  simp only [h₁,h₂] at he
  unfold coupledRowError
  by_cases hb : P.outputClass k = b
  · rw [if_pos hb,← winAvg_add_window]
    exact winAvg_mono _ fun i _ => by simpa only [hb,ite_true] using he i
  · rw [if_neg hb,add_zero]
    exact winAvg_mono _ fun i _ => by simpa only [hb,ite_false,add_zero] using he i

/-- Propagate the rank-free RMS coupling on any profile family with the two
    necessary normalization ratios. The same proof covers both conventions. -/
lemma frozen_coupling_rows_succ {c₀ : C} {f : Row K × Row L → ℝ}
    (h : RankFreeHyp P p K c₀ f) (hSc : ClassScales P p) (hl : ActiveLimits P v p F K)
    (hWidth : RMSProfileBounds P v F K) (hk : k < K)
    (hRows : CoupledRowRates P p v F k) (hScalars : CoupledScalarRates P p v F k) :
    CoupledRowRates P p v F (k+1) := by
  obtain ⟨R,Q,hR,hQ,hW⟩ := hWidth
  let T : Set (PosProfile C) := {n |
    (n.1 (P.inputClass k) : ℝ)/n.1 (P.outputClass k) ≤ R ∧
    (n.1 (P.inputClass k) : ℝ)/n.1 (P.normalizer v k) ≤ Q}
  have hT : T ∈ F := hW.mono fun n hn => hn k hk
  let S (n : PosProfile C) := {W | ∀ u : Row (n.1 (P.inputClass k)),
    ∑ i, (∑ j, activeMatrix P n k W i j*u j)^2 ≤
      64*((n.1 (P.inputClass k) : ℝ)+n.1 (P.outputClass k))*∑ j, u j^2}
  let B := 64*(1+R)*Q
  have hB : 0 ≤ B := by dsimp [B]; positivity
  intro c ε hε
  by_cases hc : P.outputClass k = c
  · let δ := ε/(2*(1+B))
    have hδ : 0 < δ := by dsimp [δ]; positivity
    let E (n : PosProfile C) (W : Draw M n) (i : Fin (Width n)) :=
      P.gate k (P.run v n k W i) (P.parameters v n k W) -
        P.freeze p k ((P.frozen p).run v n k W i)
    have hGate := frozen_gate_error_rate h hSc hl hk hRows hScalars δ hδ
    have hOp : MatrixRate F (fun n => (S n)ᶜ) := activeMatrix_norm_tail (P := P) k
    apply matrixRate_subset _ (matrixRate_union (matrixRate_union (matrixRate_union
      (hRows c (ε/2) (half_pos hε)) hGate) hOp) (matrixRate_profile_exception T hT))
    intro n W hBig
    by_contra hno
    have hn : n ∈ T := by
      by_contra hn
      exact hno (Or.inr hn)
    have hS : W ∈ S n := by
      by_contra hS
      exact hno (Or.inl (Or.inr hS))
    have hOld : coupledRowError P p v k c n W < ε/2 :=
      lt_of_not_ge fun h => hno (Or.inl (Or.inl (Or.inl h)))
    have hNew : winAvg (n.1 (P.inputClass k)) (fun i => |E n W i|^2) < δ :=
      lt_of_not_ge fun h => hno (Or.inl (Or.inl (Or.inr h)))
    let a := n.1 (P.inputClass k)
    let d := n.1 (P.normalizer v k)
    let b := n.1 (P.outputClass k)
    let e (j : Fin a) := E n W (Fin.castLE (le_outerWidth n.1 (P.inputClass k)) j)
    let G := P.run v n (k+1) W
    let H := (P.frozen p).run v n (k+1) W
    have he (i : Fin b) :
        G (Fin.castLE (le_outerWidth n.1 (P.outputClass k)) i) (Fin.last k) -
          H (Fin.castLE (le_outerWidth n.1 (P.outputClass k)) i) (Fin.last k) =
        √((d:ℝ)⁻¹)*(∑ j, activeMatrix P n k W i j*e j) := by
      have hr := window_run_active_last P v n k W i
      have hF := window_run_active_last (P.frozen p) v n k W i
      dsimp only at hr hF
      unfold G H
      erw [hr,hF,← mul_sub,← Finset.sum_sub_distrib]
      congr 1
      apply Finset.sum_congr rfl
      intro j _
      have hθ : (P.frozen p).scalars n ((P.frozen p).run v n k W) = 0 := Subsingleton.elim _ _
      change _ - activeMatrix P n k W i j * ((P.frozen p).gate k _ _) = _
      rw [hθ,frozen_gate_eq P]
      dsimp only [e,E,Program.parameters]
      rw [mul_sub]
      rfl
    have hL : winAvg (n.1 c) (fun i => (G i (Fin.last k)-H i (Fin.last k))^2) ≤
        B*winAvg a (fun i => |E n W i|^2) := by
      subst c
      have hCrop (w : Fin (Width n) → ℝ) : winAvg b w =
          avg (fun i : Fin b => w (Fin.castLE (le_outerWidth n.1 (P.outputClass k)) i)) := by
        rw [avg,winAvg_self,winAvg_eq (le_outerWidth n.1 (P.outputClass k))]
      rw [hCrop]
      simp_rw [he]
      have hK := rms_rectangular_displacement (n.2 _) (n.2 _) (n.2 _) (activeMatrix P n k W) hS hn.1 hn.2 e
      refine hK.trans_eq ?_
      congr 1
      unfold avg
      rw [winAvg_eq le_rfl,winAvg_eq (le_outerWidth n.1 _)]
      simp only [e,Fin.castLE_refl,sq_abs]
    have hU : B*winAvg a (fun i => |E n W i|^2) ≤ ε/2 := by
      refine (mul_le_mul_of_nonneg_left hNew.le hB).trans ?_
      dsimp only [δ]
      field_simp [(show 0 < 1+B by positivity).ne']
      nlinarith
    have hR := coupledRowError_succ (k := k) (P := P) (p := p) (v := v) c n W
    rw [if_pos hc] at hR
    change ε ≤ coupledRowError P p v (k+1) c n W at hBig
    have hG : winAvg (n.1 c) (fun i =>
        (P.run v n (k+1) W i (Fin.last k) - (P.frozen p).run v n (k+1) W i (Fin.last k))^2) ≤ ε/2 :=
      hL.trans hU
    linarith
  · apply matrixRate_subset _ (hRows c ε hε)
    intro n W hBig
    have h := coupledRowError_succ (k := k) (P := P) (p := p) (v := v) c n W
    rw [if_neg hc,add_zero] at h
    exact hBig.trans h

end TensorEngine.BorelFeedback.VarDim
