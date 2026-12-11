import TensorEngine.Proofs.Gaussian.AdaptiveQueries.GaussianSlice
import Mathlib.Probability.Kernel.CondDistrib

open MeasureTheory ProbabilityTheory
open TensorEngine.Programs (stdG)
open scoped Matrix ProbabilityTheory

noncomputable section

namespace TensorEngine.Gaussian.AdaptiveQueries

variable {A X : Type*} [Fintype A] [DecidableEq A] [MeasurableSpace X]

/-- Linear query coefficients can depend on the mark and the observations strictly before the query. -/
structure Queries (A X : Type*) [MeasurableSpace X] where
  coeff : (k : ℕ) → X × (Fin k → ℝ) → A → ℝ
  measurable_coeff : ∀ k, Measurable (coeff k)

def observe (q : Queries A X) (x : X) (Y : A → ℝ) : (k : ℕ) → Fin k → ℝ
  | 0 => Fin.elim0
  | k + 1 =>
    let s := observe q x Y k
    Fin.snoc s (dotProduct (q.coeff k (x, s)) Y)

omit [DecidableEq A] in
lemma observe_prefix (q : Queries A X) (x : X) (Y : A → ℝ) {i k : ℕ} (hik : i ≤ k) :
    observe q x Y k ∘ Fin.castLE hik = observe q x Y i := by
  induction k with
  | zero =>
    obtain rfl : i = 0 := Nat.eq_zero_of_le_zero hik
    funext a
    exact Fin.elim0 a
  | succ k ih =>
    rcases eq_or_lt_of_le hik with he | hl
    · subst i
      rfl
    · funext j
      have hj : Fin.castLE hik j = (Fin.castLE (Nat.le_of_lt_succ hl) j).castSucc := rfl
      change observe q x Y (k+1) (Fin.castLE hik j) = _
      rw [hj, observe, Fin.snoc_castSucc]
      exact congrFun (ih (Nat.le_of_lt_succ hl)) j


/-- Skip zero innovations; the projection does not use the mean. -/
def projection (q : Queries A X) (x : X) : (k : ℕ) → (Fin k → ℝ) → Matrix A A ℝ
  | 0, _ => 0
  | k + 1, s =>
    let past := s ∘ Fin.castSucc
    let P := projection q x k past
    let u := q.coeff k (x, past)
    let d := u - P.mulVec u
    P + (dotProduct d d)⁻¹ • Matrix.vecMulVec d d

def residual (q : Queries A X) (x : X) (k : ℕ) (s : Fin k → ℝ) : Matrix A A ℝ :=
  1 - projection q x k s

/-- Reconstruction of PG uses the actual observations and holds the mark, mean and noise scale fixed. -/
def measuredPart (q : Queries A X) (x : X) (m : A → ℝ) (b : ℝ) :
    (k : ℕ) → (Fin k → ℝ) → A → ℝ
  | 0, _ => 0
  | k + 1, s =>
    let past := s ∘ Fin.castSucc
    let g := measuredPart q x m b k past
    let u := q.coeff k (x, past)
    let d := (residual q x k past).mulVec u
    g + (((s (Fin.last k) - dotProduct u m) / b - dotProduct u g) /
      dotProduct d d) • d

omit [DecidableEq A] in
lemma measurable_projection (q : Queries A X) (k : ℕ) :
    Measurable fun (z : X × (Fin k → ℝ)) (i j : A) => projection q z.1 k z.2 i j := by
  induction k with
  | zero =>
    simp only [projection, Matrix.zero_apply]
    exact measurable_const
  | succ k ih =>
    let pre := fun z : X × (Fin (k+1) → ℝ) => (z.1, z.2 ∘ Fin.castSucc)
    have hpre : Measurable pre := measurable_fst.prodMk
      (measurable_pi_iff.2 fun i => (measurable_pi_apply i.castSucc).comp measurable_snd)
    have hP (i j : A) : Measurable fun z => projection q (pre z).1 k (pre z).2 i j :=
      ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp ih)).comp hpre
    have hu : Measurable fun z => q.coeff k (pre z) := (q.measurable_coeff k).comp hpre
    have hd := hu.sub (measurable_mv hP hu)
    refine measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_
    exact (hP i j).add ((measurable_dot hd hd).inv.mul
      (((measurable_pi_apply i).comp hd).mul ((measurable_pi_apply j).comp hd)))

lemma measurable_residual (q : Queries A X) (k : ℕ) :
    Measurable fun (z : X × (Fin k → ℝ)) (i j : A) => residual q z.1 k z.2 i j :=
  measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => measurable_const.sub
    ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp (measurable_projection q k)))

lemma projection_spec (q : Queries A X) (x : X) (k : ℕ) (s : Fin k → ℝ) :
    let P := projection q x k s
    P.transpose = P ∧ P * P = P ∧
      ∀ H : A → ℝ, P.mulVec H = 0 ↔
        ∀ i : Fin k, dotProduct (q.coeff i (x, s ∘ Fin.castLE i.isLt.le)) H = 0 := by
  induction k with
  | zero => simp [projection]
  | succ k ih =>
    let pre := s ∘ Fin.castSucc
    obtain ⟨ht, hi, hk⟩ := ih pre
    let P := projection q x k pre
    let u := q.coeff k (x, pre)
    obtain ⟨ht', hi', hk'⟩ := projection_extend P ht hi u
    refine ⟨ht', hi', fun H => (hk' H).trans ?_⟩
    rw [hk H]
    constructor
    · rintro ⟨hp, hu⟩
      intro j
      refine Fin.lastCases ?_ (fun i => ?_) j
      · exact hu
      · exact hp i
    · intro hp
      exact ⟨fun i => hp i.castSucc, hp (Fin.last k)⟩

omit [DecidableEq A] in
lemma measurable_observe (q : Queries A X) (k : ℕ) :
    Measurable fun z : X × (A → ℝ) => observe q z.1 z.2 k := by
  induction k with
  | zero => exact measurable_const
  | succ k ih =>
    have hc : Measurable fun z : X × (A → ℝ) => q.coeff k (z.1, observe q z.1 z.2 k) :=
      (q.measurable_coeff k).comp (measurable_fst.prodMk ih)
    refine measurable_pi_iff.2 (Fin.lastCases ?_ fun i => ?_)
    · simpa only [observe, Fin.snoc_last] using measurable_dot hc measurable_snd
    · simpa only [observe, Fin.snoc_castSucc] using (show Measurable fun z : X × (A → ℝ) => observe q z.1 z.2 k i from (measurable_pi_apply i).comp ih)

lemma measurable_measuredPart (q : Queries A X) (b : ℝ) (k : ℕ) :
    Measurable fun z : X × (A → ℝ) × (Fin k → ℝ) => measuredPart q z.1 z.2.1 b k z.2.2 := by
  induction k with
  | zero => exact measurable_const
  | succ k ih =>
    let pre := fun z : X × (A → ℝ) × (Fin (k+1) → ℝ) => (z.1, z.2.2 ∘ Fin.castSucc)
    have hpre : Measurable pre := measurable_fst.prodMk (measurable_pi_iff.2 fun i =>
      (measurable_pi_apply i.castSucc).comp (measurable_snd.comp measurable_snd))
    have hQ (i j : A) : Measurable fun z => residual q (pre z).1 k (pre z).2 i j :=
      ((measurable_pi_apply j).comp
        ((measurable_pi_apply i).comp (measurable_residual q k))).comp hpre
    have hu := (q.measurable_coeff k).comp hpre
    have hd := measurable_mv hQ hu
    have hg : Measurable fun z : X × (A → ℝ) × (Fin (k+1) → ℝ) =>
        measuredPart q z.1 z.2.1 b k (pre z).2 :=
      ih.comp (measurable_fst.prodMk ((measurable_fst.comp measurable_snd).prodMk (measurable_snd.comp hpre)))
    have hj : Measurable fun z : X × (A → ℝ) × (Fin (k+1) → ℝ) => z.2.2 (Fin.last k) :=
      (measurable_pi_apply _).comp (measurable_snd.comp measurable_snd)
    have hm : Measurable fun z : X × (A → ℝ) × (Fin (k+1) → ℝ) =>
        dotProduct (q.coeff k (pre z)) z.2.1 :=
      measurable_dot hu (measurable_fst.comp measurable_snd)
    exact hg.add ((((hj.sub hm).div_const b).sub (measurable_dot hu hg)).div
      (measurable_dot hd hd) |>.smul hd)

lemma measuredPart_eq (q : Queries A X) (x : X) (m G : A → ℝ) {b : ℝ} (hb : 0 < b) (k : ℕ) :
    let s := observe q x (m + b • G) k
    measuredPart q x m b k s = (projection q x k s).mulVec G := by
  induction k with
  | zero => simp [measuredPart, projection]
  | succ k ih =>
    let h := observe q x (m + b • G) k
    let P := projection q x k h
    let u := q.coeff k (x,h)
    let d := u - P.mulVec u
    have hp : P.transpose = P := (projection_spec q x k h).1
    have hs : (residual q x k h).mulVec u = d := by simp [residual,d,P,Matrix.sub_mulVec]
    have hc : (dotProduct u (m + b • G) - dotProduct u m) / b - dotProduct u (P.mulVec G) =
        dotProduct d G := by
      rw [dotProduct_add, dotProduct_smul, add_sub_cancel_left, smul_eq_mul,
        mul_div_cancel_left₀ _ hb.ne', show d = u - P.mulVec u from rfl, sub_dotProduct, dot_comm_mulVec hp]
    simp only [observe, measuredPart, projection, Function.comp_def, Fin.snoc_castSucc, Fin.snoc_last]
    change measuredPart q x m b k h + (((dotProduct u (m + b • G) - dotProduct u m) / b -
      dotProduct u (measuredPart q x m b k h)) / dotProduct ((residual q x k h).mulVec u)
       ((residual q x k h).mulVec u)) • (residual q x k h).mulVec u = _
    rw [ih, hs, hc, Matrix.add_mulVec, innovation_mulVec]

lemma posterior_measurable (q : Queries A X) (x : X) (m : A → ℝ) (b : ℝ) (k : ℕ) :
    Measurable fun z : (Fin k → ℝ) × (A → ℝ) =>
      measuredPart q x m b k z.1 + (residual q x k z.1).mulVec z.2 := by
  have h₁ := (measurable_measuredPart q b k).comp
    (measurable_const.prodMk (measurable_const.prodMk measurable_fst) :
      Measurable fun z : (Fin k → ℝ) × (A → ℝ) => (x,m,z.1))
  have h₂ (i j : A) : Measurable fun z : (Fin k → ℝ) × (A → ℝ) => residual q x k z.1 i j :=
    ((measurable_pi_apply j).comp
      ((measurable_pi_apply i).comp (measurable_residual q k))).comp
      (measurable_const.prodMk measurable_fst)
  exact h₁.add (measurable_mv h₂ measurable_snd)

def posteriorKernel (q : Queries A X) (x : X) (m : A → ℝ) (b : ℝ) (k : ℕ) :
    Kernel (Fin k → ℝ) (A → ℝ) :=
  mapParam (Kernel.const _ (stdG A)) fun z =>
    measuredPart q x m b k z.1 + (residual q x k z.1).mulVec z.2

instance (q : Queries A X) (x : X) (m : A → ℝ) (b : ℝ) (k : ℕ) :
    IsMarkovKernel (posteriorKernel q x m b k) :=
  mapParam_markov _ (posterior_measurable q x m b k)

lemma posteriorKernel_apply (q : Queries A X) (x : X) (m : A → ℝ) (b : ℝ) (k : ℕ) (h : Fin k → ℝ) :
    posteriorKernel q x m b k h =
      (stdG A).map fun Z => measuredPart q x m b k h + (residual q x k h).mulVec Z := by
  rw [posteriorKernel, mapParam_apply _ (posterior_measurable q x m b k), Kernel.const_apply]

private lemma measurable_snoc {k : ℕ} :
    Measurable fun z : (Fin k → ℝ) × ℝ => Fin.snoc (α := fun _ => ℝ) z.1 z.2 := by
  refine measurable_pi_iff.2 (Fin.lastCases ?_ fun i => ?_)
  · simpa only [Fin.snoc_last] using (measurable_snd : Measurable (Prod.snd : _ × ℝ → ℝ))
  · simpa only [Fin.snoc_castSucc,Function.comp_def] using
      (measurable_pi_apply i).comp (measurable_fst : Measurable (Prod.fst : (Fin k → ℝ) × ℝ → _))

private lemma posterior_step (q : Queries A X) (x : X) (m : A → ℝ) {b : ℝ} (hb : 0 < b) (k : ℕ)
    (h : Fin k → ℝ) :
    let r := fun G : A → ℝ => dotProduct (q.coeff k (x,h)) (m + b • G)
    let κ := posteriorKernel q x m b k
    let η := (posteriorKernel q x m b (k+1)).comap
      (fun z : (Fin k → ℝ) × ℝ => Fin.snoc (α := fun _ => ℝ) z.1 z.2) measurable_snoc
    (κ h).map (fun G => (r G,G)) =
      ((κ h).map r) ⊗ₘ η.comap (Prod.mk h) measurable_prodMk_left := by
  let g := measuredPart q x m b k h
  let P := projection q x k h
  let Q := residual q x k h
  let u := q.coeff k (x,h)
  let d := Q.mulVec u
  let r₀ := dotProduct u (m + b • g)
  let r := fun G : A → ℝ => dotProduct u (m + b • G)
  let J := Q - (dotProduct d d)⁻¹ • Matrix.vecMulVec d d
  let S := fun ρ : ℝ => g + (((ρ-r₀)/b)/dotProduct d d) • d
  obtain ⟨hP, hPP, _⟩ := projection_spec q x k h
  change P * P = P at hPP
  have hQ : Q.transpose = Q := by simp [Q,residual,hP]
  have hQQ : Q * Q = Q := by
    change (1-P)*(1-P) = 1-P
    simp [Matrix.sub_mul, Matrix.mul_sub, hPP]
  have hd : Q.mulVec d = d := by rw [show d = Q.mulVec u from rfl, Matrix.mulVec_mulVec, hQQ]
  have hr : Measurable r := measurable_dot measurable_const (measurable_const.add
    (measurable_id.const_smul b))
  have hY : Measurable fun Z => g + Q.mulVec Z :=
    measurable_const.add (measurable_mv (fun _ _ => measurable_const) measurable_id)
  have hY' (Z : A → ℝ) : r (g + Q.mulVec Z) = r₀ + b * dotProduct d Z := by
    change dotProduct u (m+b • (g+Q.mulVec Z)) = dotProduct u (m+b • g) + _
    rw [smul_add,← add_assoc,dotProduct_add,dotProduct_smul,smul_eq_mul,dot_comm_mulVec hQ]
  have hnew (ρ : ℝ) : measuredPart q x m b (k+1) (Fin.snoc (α := fun _ => ℝ) h ρ) = S ρ := by
    simp only [measuredPart,Function.comp_def,Fin.snoc_castSucc,Fin.snoc_last]
    change g + (((ρ-dotProduct u m)/b-dotProduct u g)/dotProduct d d) • d = _
    change _ = g + (((ρ-dotProduct u (m+b • g))/b)/dotProduct d d) • d
    rw [dotProduct_add,dotProduct_smul,smul_eq_mul]
    congr 3
    field_simp
    ring
  have hQnew (ρ : ℝ) : residual q x (k+1) (Fin.snoc (α := fun _ => ℝ) h ρ) = J := by
    simp only [residual,projection,Function.comp_def,Fin.snoc_castSucc]
    change 1 - (P + (dotProduct (u - P.mulVec u) (u - P.mulVec u))⁻¹ •
      Matrix.vecMulVec (u - P.mulVec u) (u - P.mulVec u)) = J
    have hdu : d = u - P.mulVec u := by simp [d,Q,residual,P,Matrix.sub_mulVec]
    rw [← hdu]
    change 1 - (P + _) = 1-P-_
    abel
  have hbase := affine_gaussian_step Q hQ hQQ d g hd r₀ b hb.ne'
  dsimp only at hbase
  dsimp only
  change ((posteriorKernel q x m b k h).map fun G => (r G,G)) =
    (posteriorKernel q x m b k h).map r ⊗ₘ
      ((posteriorKernel q x m b (k+1)).comap
        (fun z : (Fin k → ℝ) × ℝ => Fin.snoc (α := fun _ => ℝ) z.1 z.2) measurable_snoc).comap (Prod.mk h) measurable_prodMk_left
  have hrg : Measurable fun G => (r G,G) := hr.prodMk measurable_id
  rw [posteriorKernel_apply, Measure.map_map hrg hY, Measure.map_map hr hY]
  have hleft : (fun G => (r G,G)) ∘ (fun Z => g + Q.mulVec Z) =
      fun Z => (r₀ + b * dotProduct d Z,g + Q.mulVec Z) :=
    funext fun Z => Prod.ext (hY' Z) rfl
  have hright : r ∘ (fun Z => g + Q.mulVec Z) = fun Z => r₀ + b * dotProduct d Z := funext hY'
  rw [hleft,hright]
  refine hbase.trans ?_
  congr 1
  ext1 ρ
  have hf : Measurable fun z : ℝ × (A → ℝ) => S z.1 + J.mulVec z.2 :=
    (measurable_const.add ((((measurable_fst.sub_const _).div_const _).div_const _).smul measurable_const)).add
      (measurable_mv (fun _ _ => measurable_const) measurable_snd)
  rw [mapParam_apply _ hf, Kernel.const_apply, Kernel.comap_apply, Kernel.comap_apply,
    posteriorKernel_apply,hnew,hQnew]

/-- The explicit posterior kernel disintegrates the joint law of the transcript and the Gaussian. -/
theorem hasCondDistrib_adaptive (q : Queries A X) (x : X) (m : A → ℝ) {b : ℝ} (hb : 0 < b) (k : ℕ) :
    HasCondDistrib id (fun G => observe q x (m + b • G) k) (posteriorKernel q x m b k) (stdG A) := by
  let H (k : ℕ) := fun G => observe q x (m + b • G) k
  have hm : Measurable fun G : A → ℝ => m + b • G :=
    measurable_const.add ((measurable_id : Measurable (id : (A → ℝ) → A → ℝ)).const_smul b)
  have hH (k : ℕ) : Measurable (H k) :=
    (measurable_observe q k).comp (measurable_const.prodMk hm)
  change HasCondDistrib id (H k) (posteriorKernel q x m b k) (stdG A)
  induction k with
  | zero =>
    have h0 : posteriorKernel q x m b 0 = Kernel.const _ (stdG A) := by
      ext1 h
      rw [posteriorKernel_apply,Kernel.const_apply]
      simp [measuredPart,residual,projection]
    rw [h0]
    refine ⟨(hH 0).aemeasurable.prodMk aemeasurable_id, ?_⟩
    rw [Measure.compProd_const]
    have hconst : H 0 = fun _ => Fin.elim0 := rfl
    rw [hconst]
    simpa only [Measure.map_id] using
      (indepFun_const_left (μ := stdG A) (Fin.elim0 : Fin 0 → ℝ) id).map_prod_eq_prod_map_map
        aemeasurable_const aemeasurable_id
  | succ k ih =>
    let r := fun z : (Fin k → ℝ) × (A → ℝ) => dotProduct (q.coeff k (x,z.1)) (m+b • z.2)
    have hr : Measurable r := measurable_dot ((q.measurable_coeff k).comp
      (measurable_const.prodMk measurable_fst)) (measurable_const.add (measurable_snd.const_smul b))
    let η := (posteriorKernel q x m b (k+1)).comap
      (fun z : (Fin k → ℝ) × ℝ => Fin.snoc (α := fun _ => ℝ) z.1 z.2) measurable_snoc
    have h := parameter_update_joint (stdG A) (hH k) measurable_id (posteriorKernel q x m b k) hr η ih.map_eq
      (fun h => posterior_step q x m hb k h)
    exact h.comp_right (hf := measurable_snoc)

/-- The adaptive posterior on a slice with mark and base mean fixed. -/
theorem adaptive_gaussian (q : Queries A X) (x : X) (m : A → ℝ) {b : ℝ} (hb : 0 < b) (k : ℕ) :
    let s := fun G => observe q x (m + b • G) k
    ∀ᵐ h ∂(stdG A).map s, condDistrib id s (stdG A) h =
      (stdG A).map fun Z => measuredPart q x m b k h + (residual q x k h).mulVec Z := by
  let H (k : ℕ) := fun G => observe q x (m + b • G) k
  have hm : Measurable fun G : A → ℝ => m + b • G :=
    measurable_const.add ((measurable_id : Measurable (id : (A → ℝ) → A → ℝ)).const_smul b)
  have hH (k : ℕ) : Measurable (H k) :=
    (measurable_observe q k).comp (measurable_const.prodMk hm)
  suffices h : HasCondDistrib id (H k) (posteriorKernel q x m b k) (stdG A) by
    filter_upwards [condDistrib_ae_eq_of_measure_eq_compProd_of_measurable
      (hH k) measurable_id h.map_eq] with y hy
    exact hy.trans (posteriorKernel_apply q x m b k y)
  exact hasCondDistrib_adaptive q x m hb k

/-- Any finite shift in a realised residual space leaves the same observations. -/
lemma observe_add_residual (q : Queries A X) (x : X) (Y H : A → ℝ) (k : ℕ) :
    observe q x (Y + (residual q x k (observe q x Y k)).mulVec H) k = observe q x Y k := by
  let Z := (residual q x k (observe q x Y k)).mulVec H
  have hz (i : Fin k) : dotProduct (q.coeff i (x, observe q x Y i)) Z = 0 := by
    let s := observe q x Y k
    let P := projection q x k s
    have hP := projection_spec q x k s
    have hzero : P.mulVec Z = 0 := by
      change P.mulVec ((1 - P).mulVec H) = 0
      have hPP : P * P = P := hP.2.1
      rw [Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.mulVec_sub, Matrix.mulVec_mulVec, hPP, sub_self]
    have hz' := (hP.2.2 Z).1 hzero i
    change dotProduct (q.coeff i (x, observe q x Y k ∘ Fin.castLE i.isLt.le)) Z = 0 at hz'
    rwa [observe_prefix] at hz'
  change observe q x (Y + Z) k = observe q x Y k
  suffices h : ∀ j ≤ k, observe q x (Y + Z) j = observe q x Y j from h k le_rfl
  intro j hj
  induction j with
  | zero => rfl
  | succ j ih =>
    simp only [observe, ih (Nat.le_of_succ_le hj), dotProduct_add, hz ⟨j,hj⟩, add_zero]

end TensorEngine.Gaussian.AdaptiveQueries
