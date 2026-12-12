import TensorEngine.Proofs.BorelFeedback.VarDim.PopulationWindowEvidence
import TensorEngine.Proofs.BorelFeedback.VarDim.RankSweep

open Filter MeasureTheory
open scoped Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
    {P : Program C M L} {I : Type} [TopologicalSpace I]

/-- Fixed rank pattern and continuous input scales. No finite-width rank probability enters. -/
structure RankPath (P : Program C M L) (K : ℕ) (I : Type) [TopologicalSpace I] where
  scale : I → Scales
  hyp : ∀ b, RestrictedHyp P (scale b) K
  sigma : ∀ j, Continuous fun b => (scale b).σ j
  gamma : ∀ j, Continuous fun b => (scale b).γ j
  zeros : ∀ a b j, j < K → (P.pivot (scale a) j = 0 ↔ P.pivot (scale b) j = 0)
  keep : ∀ a b j, j < K → ∀ w, P.keep (scale a) j w = P.keep (scale b) j w

namespace RankPath

variable (T : RankPath P K I) (a : I)

lemma valid (b : I) : Valid P (T.scale b) .restricted K := T.hyp b

lemma pos_eq (b : I) (hk : k ≤ K) : P.pos (T.scale a) k = P.pos (T.scale b) k := by
  ext i
  have hn (r : I) : 0 < P.pivot (T.scale r) i ↔ P.pivot (T.scale r) i ≠ 0 :=
    ⟨fun h => h.ne',fun h => lt_of_le_of_ne (integral_nonneg fun _ => sq_nonneg _) h.symm⟩
  simp only [Program.pos,Finset.mem_filter,hn,ne_eq,T.zeros a b i (i.isLt.trans_le hk)]

lemma dead_eq (b : I) (hk : k ≤ K) :
    P.deadAt (T.scale a) Set.univ k = P.deadAt (T.scale b) Set.univ k := by
  ext i
  simp only [Program.deadAt,Finset.mem_filter,T.zeros a b i (i.isLt.trans_le hk)]

abbrev Reduced (k : ℕ) := Row (Fintype.card ↑(P.pos (T.scale a) k))

/-- Read every law in the reference coordinate system. -/
def law (k : ℕ) (b : I) : Measure (T.Reduced a k) :=
  (P.pop (T.scale b) k).law.map (pick (P.pos (T.scale a) k))

lemma moments (hk : k ≤ K) (b : I) : PolyMoments (T.law a k b) := by
  unfold law Reduced
  rw [T.pos_eq a b hk]
  exact valid_reduced_moments (T.valid b) hk

private def linearPart (P : Program C M L) (p : Scales) (J D : Finset (Fin k)) :
    Row (Fintype.card ↑J) →L[ℝ] Row (Fintype.card ↑D) :=
  LinearMap.toContinuousLinearMap (Matrix.toLin' (Matrix.of fun i j =>
    let m := ((Fintype.equivFin ↑D).symm i).val.val
    let l := ((Fintype.equivFin ↑J).symm j).val.val
    if l ∈ P.keep p m (cls P.mat P.tr m) then P.coef p m l else 0))

def lift (k : ℕ) (b : I) :=
  linearPart P (T.scale b) (P.pos (T.scale a) k) (P.deadAt (T.scale a) Set.univ k)

def PriorCoefficients (k : ℕ) : Prop :=
  ∀ j < k, ContinuousAt (fun b => P.coef (T.scale b) j) a

lemma lift_continuous (hk : k ≤ K) (hc : T.PriorCoefficients a k) :
    ContinuousAt (T.lift a k) a := by
  let J := P.pos (T.scale a) k
  let D := P.deadAt (T.scale a) Set.univ k
  let L₀ : Matrix (Fin (Fintype.card ↑D)) (Fin (Fintype.card ↑J)) ℝ ≃ₗ[ℝ]
      (T.Reduced a k →L[ℝ] Row (Fintype.card ↑D)) :=
    Matrix.toLin'.trans LinearMap.toContinuousLinearMap
  have hl : Continuous L₀ := L₀.toLinearMap.continuous_of_finiteDimensional
  unfold lift linearPart
  apply hl.continuousAt.comp_of_eq _ rfl
  refine continuousAt_pi.2 fun i => continuousAt_pi.2 fun j => ?_
  let m := ((Fintype.equivFin ↑D).symm i).val
  let l := ((Fintype.equivFin ↑J).symm j).val
  change ContinuousAt (fun b => if l.val ∈ P.keep (T.scale b) m (cls P.mat P.tr m)
    then P.coef (T.scale b) m l else 0) a
  simp_rw [fun b => T.keep b a m (m.isLt.trans_le hk)]
  split_ifs
  · exact continuousAt_pi.1 (hc m m.isLt) l
  · exact continuousAt_const

def recover (k : ℕ) (b : I) (u : T.Reduced a k) :=
  P.embed (T.scale a) Set.univ (fun j _ => P.coef (T.scale a) j) k 0 u (T.lift a k b u)

lemma embed_eq (b : I) (u : T.Reduced a k) (t : Row L) :
    P.embed (T.scale a) Set.univ (fun j _ => P.coef (T.scale a) j) k t u (T.lift a k b u) =
      T.recover a k b u := rfl

lemma recover_ae (hk : k ≤ K) (b : I) :
    T.recover a k b ∘ pick (P.pos (T.scale a) k) =ᵐ[(P.pop (T.scale b) k).law] id := by
  have hf := scaled_population_frozen_ae (p := T.scale b) (valid_jointBorel (T.valid b))
    (fun _ hj => restricted_frozen_growth (T.hyp b) hj) hk
  filter_upwards [hf] with u hu
  have hd : T.lift a k b (pick (P.pos (T.scale a) k) u) =
      pick (P.deadAt (T.scale a) Set.univ k) u := by
    unfold lift
    rw [T.pos_eq a b hk,T.dead_eq a b hk]
    exact (frozenEmbed_dead_projection _ _).symm.trans (congrArg (pick _) hu)
  simp only [Function.comp_apply,recover,hd,embed_all_picks,id_eq]

lemma observable (hk : k ≤ K) (hc : T.PriorCoefficients a k)
    {t : I → Row L} (ht : ContinuousAt t a) (he : t a = (P.pop (T.scale a) k).θ)
    {f : Row k × Row L → ℝ} (hf : P.zeroOsc (T.scale a) f) :
    Sweep (T.law a k a) a (fun b u => f (T.recover a k b u,t b)) := by
  let F := fun x : (T.Reduced a k × Row (Fintype.card ↑(P.deadAt (T.scale a) Set.univ k))) × Row L => f (P.embed (T.scale a) Set.univ (fun j _ => P.coef (T.scale a) j)
    k x.2 x.1.1 x.1.2,x.2)
  have ho : H2b (T.law a k a) (T.lift a k a) (t a) F := by rw [he]; exact hf.2
  exact Sweep.oscillating (T.moments a hk a) (T.lift_continuous a hk hc) ht ho

lemma moving_integral (hk : k ≤ K) (hl : LawSweep (T.law a k) a)
    {f : I → Row k → ℝ} (hm : ∀ b, Measurable (f b))
    (hf : Sweep (T.law a k a) a (fun b u => f b (T.recover a k b u))) :
    ContinuousAt (fun b => ∫ u, f b u ∂(P.pop (T.scale b) k).law) a := by
  have he (b : I) : (∫ u, f b (T.recover a k b u) ∂T.law a k b) =
      ∫ u, f b u ∂(P.pop (T.scale b) k).law := by
    unfold law
    rw [integral_map (measurable_pick _).aemeasurable (hf.meas b).aestronglyMeasurable]
    exact integral_congr_ae ((T.recover_ae a hk b).mono fun u hu => congrArg (f b) hu)
  simpa only [he] using hl.moving hf

end RankPath
end TensorEngine.BorelFeedback.VarDim
