import TensorEngine.Proofs.BorelFeedback.VarDim.ClassWindowEnvelope
import TensorEngine.Proofs.BorelFeedback.VarDim.HybridWindowEnvelope
import TensorEngine.Proofs.BorelFeedback.VarDim.PopulationWindowEvidence

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
variable {q : StagePolicy L}
set_option maxHeartbeats 800000

variable {D : WindowFamily C L} {dead : Set ℕ} {b : Coefficients L}

lemma avg_crop {n r : ℕ} (hr : r ≤ n) (f : Fin n → ℝ) :
    avg (fun i : Fin r => f (Fin.castLE hr i)) = winAvg r f := by
  unfold avg
  rw [winAvg_self,winAvg_eq hr]

/-- The deterministic sample seen by an active output window; ignored padding is
    absent from both the empirical moments and the exceptional-set union. -/
def terminalSample (D : WindowFamily C L) (c : C) :
    Sample D.Index (Fintype.card ↑(classPos P p k c)) L where
  Ω z := Fin (Width (D.profile z)) → Row k
  measurableSpace _ := inferInstance
  P z := Limits.weightLaw (Width (D.profile z)) k
  size z := (D.profile z).1 c
  row z i E :=
    pick (classPos P p k c) (familyResampled (P := P) (v := v) D z E
      (Fin.castLE (le_outerWidth (D.profile z).1 c) i))
  param z E :=
    P.scalarsWith (D.profile z) (D.seed z) (familyResampled (P := P) (v := v) D z E)

def terminalFree (D : WindowFamily C L) (c : C) (dead : Set ℕ) :
    ∀ z, Fin ((terminalSample (P := P) (p := p) (v := v) (k := k) D c).size z) →
      (terminalSample (P := P) (p := p) (v := v) (k := k) D c).Ω z →
        Row (Fintype.card ↑(classDead P p dead k c)) :=
  fun z i E => pick (classDead P p dead k c) (familyResampled (P := P) (v := v) D z E
    (Fin.castLE (le_outerWidth (D.profile z).1 c) i))

lemma terminal_transfer_ready {T : (j : ℕ) → (Row j → ℝ) → Prop} (S : WindowSupportFor (D := D) P v p q k)
    (hs : FamilyReducedRates (D := D) P v p T q k) (c : C) :
    FamilyTransferReady (D₀ := D) (T _) (terminalSample (P := P) (p := p) (v := v) D c)
      (classPosLaw P p k c) (P.pop p k).θ (fun z => familyRestrict (P := P) (p := p) (v := v) D q z k) S.good := by
  refine ⟨S.rare,?_,?_⟩
  · intro z N hNm hN i
    exact S.ac z c N hNm hN ⟨Fin.castLE (le_outerWidth _ _) i,i.isLt⟩
  · intro g hg hgp ε hε
    have he (z : D.Index) (E : Fin (Width (D.profile z)) → Row k) :=
      avg_crop (le_outerWidth (D.profile z).1 c) (fun i =>
        g (pick (classPos P p k c) (familyResampled (P := P) (v := v) D z E i)))
    simp only [terminalSample, he]
    exact hs c g hg hgp ε hε

/-- Both policies use the same center: the law of the masked frozen reconstruction. -/
private lemma terminal_center (h : Valid P p q K) (hk : k ≤ K) (c : C)
    {f : Row k × Row L → ℝ} (hf : P.osc p dead b (P.classTest c f))
    (hC : ∀ u, P.embed p dead b k (P.pop p k).θ u (P.surrogate p dead k u) = P.frozenEmbed p k u) :
    (∫ u, f (classEmbed P p dead b k c u (classSurrogate P p dead k c u) (P.pop p k).θ,(P.pop p k).θ)
      ∂classPosLaw P p k c) = P.realLimit p c f := by
  let μ := (P.pop p k).law
  let J := P.pos p k
  let J' := classPos P p k c
  let g (u : Row k) := f (P.mask c u,(P.pop p k).θ)
  have hgm : Measurable g := hf.1.comp (measurable_id.prodMk measurable_const)
  have hAE := scaled_population_frozen_ae_of_memLp (valid_jointBorel h)
    (fun _ hj => valid_population_inp_memLp h hj) hk
  have hObs : Measurable (fun u =>
      f (classEmbed P p dead b k c u (classSurrogate P p dead k c u) (P.pop p k).θ,(P.pop p k).θ)) := by
    obtain ⟨r₀,B,d,N,E,hO⟩ := class_window_oscillation h hk (valid_reduced_moments h hk) c (dead := dead) (b := b)
      (f := f) hf
    exact hO.measurable.comp ((measurable_id.prodMk (classSurrogate P p dead k c).continuous.measurable).prodMk measurable_const)
  unfold classPosLaw Program.realLimit
  rw [integral_map (measurable_pick J').aemeasurable hObs.aestronglyMeasurable]
  apply integral_congr_ae
  filter_upwards [hAE] with u hu
  have hp : pick J' u = classPack P J (pick J u) c := (classPack_pick J u c).symm
  rw [hp, classSurrogate_pack, classEmbed_pack, hC]
  exact congrArg g hu

/-- Restricted reconstruction always has this form: every coordinate is either
    retained or free, so the coupled scalar vector and fallback coefficients need not agree. -/
private lemma allzero_embed_constant (b b' : Coefficients L) (t t' : Row L)
    (u : Row (Fintype.card ↑(P.pos p k))) (z : Row (Fintype.card ↑(P.deadAt p Set.univ k))) :
    P.embed p Set.univ b k t u z = P.embed p Set.univ b' k t' u z := by
  funext i
  by_cases hi : i ∈ P.pos p k
  · simp [Program.embed,hi]
  · have hz : P.pivot p i = 0 := le_antisymm
      (le_of_not_gt fun hp => hi (Finset.mem_filter.2 ⟨Finset.mem_univ _,hp⟩))
      (integral_nonneg fun _ => sq_nonneg _)
    simp [Program.embed,hi,Program.deadAt,hz]

private lemma terminal_restricted_center :
    ∀ u, P.embed p Set.univ (fun j _ => P.coef p j) k (P.pop p k).θ u
      (P.surrogate p Set.univ k u) = P.frozenEmbed p k u := by
  intro u
  funext i
  by_cases hi : i ∈ P.pos p k
  · simp [Program.embed,Program.frozenEmbed,hi]
  · have hz : P.pivot p i = 0 := le_antisymm
      (le_of_not_gt fun hp => hi (Finset.mem_filter.2 ⟨Finset.mem_univ _,hp⟩))
      (integral_nonneg fun _ => sq_nonneg _)
    have hD : i ∈ P.deadAt p Set.univ k := by simp [Program.deadAt,hz]
    simpa [Program.embed,Program.frozenEmbed,hi,hD,Program.deadAt,hz] using
      surrogate_picked_coordinate (P := P) (p := p) Set.univ u i hD

/-- The compressed residual is controlled by the class-only residual sum. -/
private lemma terminal_hybrid_residual (c : C) (u : Row k) (m : ℕ) (hm : 0 < m) :
    ‖pick (classDead P p dead k c) u -
      classSurrogate P p dead k c (pick (classPos P p k c) u)‖^(2*m) ≤
      ∑ j ∈ P.deadAt p dead k, if P.outputClass j = c then
        |u j - picked (P.deadAt p dead k) (P.surrogate p dead k (pick (P.pos p k) u)) j|^(2*m)
      else 0 := by
  let Z := P.deadAt p dead k
  let Zc := classDead P p dead k c
  let e := Fintype.equivFin ↑Zc
  rw [classSurrogate_picks]
  refine (supNorm_pow_le_coordinate_sum (by omega) _).trans_eq ?_
  rw [← Finset.sum_filter]
  change (∑ i, |(pick Zc u - selectedPrefix Zc Z (P.surrogate p dead k (pick (P.pos p k) u))) i|^(2*m)) =
    ∑ j ∈ Zc, |u j - picked Z (P.surrogate p dead k (pick (P.pos p k) u)) j|^(2*m)
  rw [← Finset.sum_coe_sort Zc]
  apply Fintype.sum_equiv e.symm
  intro i
  rfl

private lemma terminal_pack_congr {J Z : Finset (Fin k)}
    {A : Row (Fintype.card ↑J) →L[ℝ] Row (Fintype.card ↑Z)} (hA : BlockDiagonal P J Z A)
    (w w' : Row (Fintype.card ↑J)) (c : C) (hww' : classPack P J w c = classPack P J w' c) :
    classPack P Z (A w) c = classPack P Z (A w') c := by
  let Zc := Z.filter fun (a : Fin k) => P.outputClass a = c
  funext i
  obtain ⟨j,rfl⟩ := (Fintype.equivFin ↑Zc).surjective i
  rw [classPack_at,classPack_at]
  refine hA c w w' (fun a ha => ?_) _ ((Finset.mem_filter.1 j.property).2)
  let a' : ↑(J.filter fun (j : Fin k) => P.outputClass j = c) := ⟨a.val,Finset.mem_filter.2 ⟨a.property,ha⟩⟩
  exact (classPack_at J w c a').symm.trans
    ((congrFun hww' (Fintype.equivFin _ a')).trans (classPack_at J w' c a'))

/-- The operator-norm cutoff is multiplied only by the retained norm of the
    tested class. Without block diagonality an uncontrolled other window would enter. -/
private lemma terminal_restricted_residual {B : Row (Fintype.card ↑(P.pos p k)) →L[ℝ]
      Row (Fintype.card ↑(P.deadAt p Set.univ k))}
    (hB : BlockDiagonal P (P.pos p k) (P.deadAt p Set.univ k) B)
    (u : Row (Fintype.card ↑(P.pos p k))) (c : C) :
    ‖classPack P (P.deadAt p Set.univ k) (B u) c -
      classPack P (P.deadAt p Set.univ k) (P.surrogate p Set.univ k u) c‖ ≤
      ‖B - P.surrogate p Set.univ k‖ * ‖classPack P (P.pos p k) u c‖ := by
  let J := P.pos p k
  let Z := P.deadAt p Set.univ k
  let A := P.surrogate p Set.univ k
  let w := extendClass P J c (classPack P J u c)
  have hw : classPack P J u c = classPack P J w c := (extendClass_pack (P := P) J c _).symm
  rw [terminal_pack_congr hB u w c hw,
    terminal_pack_congr (surrogate_blockDiagonal (P := P) (p := p) Set.univ) u w c hw]
  have hsub : classPack P Z (B w) c - classPack P Z (A w) c =
      classPack P Z ((B - A) w) c := by
    change selectedPrefix (classDead P p Set.univ k c) Z (B w) -
      selectedPrefix (classDead P p Set.univ k c) Z (A w) =
      selectedPrefix (classDead P p Set.univ k c) Z ((B - A) w)
    rw [ContinuousLinearMap.sub_apply,map_sub]
  rw [hsub]
  exact (selectedPrefix_norm_le (classDead P p Set.univ k c) Z ((B-A) w)).trans (((B-A).le_opNorm w).trans
    (mul_le_mul_of_nonneg_left (extendClass_norm_le (P := P) J c _) (norm_nonneg _)))

private lemma terminal_dead_rates_hybrid (hD : WindowRateAlgebra D)
    (S : WindowSupportFor (D := D) P v p (.hybrid dead b) k)
    (hs : HybridReconstructionFor (D := D) P v p S) (c : C) :
    DeadWindowRates (D₀ := D) (S := terminalSample (P := P) (p := p) (v := v) (k := k) D c)
      (R := fun z => familyRestrict (P := P) (p := p) (v := v) D (.hybrid dead b) z k)
      (classSurrogate P p dead k c) (terminalFree (k := k) (P := P) (p := p) (v := v) D c dead) := by
  intro m hm ε hε
  apply hD.mono _ (hs.2 c m hm ε hε)
  intro z
  apply measure_mono
  rintro E ⟨_,hE⟩
  simp only [Set.mem_setOf_eq] at hE ⊢
  refine hE.trans ?_
  rw [← avg_crop (le_outerWidth (D.profile z).1 c)]
  unfold avg
  exact winAvg_mono _ fun i _ => terminal_hybrid_residual (P := P) (p := p)
    (dead := dead) c (familyResampled (P := P) (v := v) D z E (Fin.castLE (le_outerWidth (D.profile z).1 c) i)) m hm

private lemma terminal_dead_rates_restricted (hD : WindowRateAlgebra D)
    (S : WindowSupportFor (D := D) P v p .restricted k)
    (hs : RestrictedReconstructionFor (D := D) P v p S)
    (ht : FamilyReducedRates (D := D) P v p (fun _ => PolyBounded) .restricted k) (c : C) :
    DeadWindowRates (D₀ := D) (S := terminalSample (P := P) (p := p) (v := v) (k := k) D c)
      (R := fun z => familyRestrict (P := P) (p := p) (v := v) D .restricted z k)
      (classSurrogate P p Set.univ k c) (terminalFree (k := k) (P := P) (p := p) (v := v) D c Set.univ) := by
  obtain ⟨B,hBm,hBD,hEq,hB⟩ := hs
  let S' := terminalSample (P := P) (p := p) (v := v) (k := k) D c
  let A := P.surrogate p Set.univ k
  let V := terminalFree (k := k) (P := P) (p := p) (v := v) D c Set.univ
  let R := fun z => familyRestrict (P := P) (p := p) (v := v) D .restricted z k
  let B' (z : D.Index) (E : S'.Ω z) := B z (fun j => GenX.restrRow (Nat.sub_le k 1) (E j))
  intro m hm ε hε
  let H (u : Row (Fintype.card ↑(classPos P p k c))) := (1+‖u‖)^(2*m)
  have hHm : Measurable H := by fun_prop
  have hH : PolyBounded H := ⟨1,2*m,fun u => by
    rw [one_mul]
    exact (abs_of_nonneg (pow_nonneg (by positivity) _)).le⟩
  let h₀ := ∫ u, H u ∂classPosLaw P p k c
  let T := 1+|h₀|
  have hT : 0 < T := by dsimp [T]; positivity
  have hδ : ∃ δ : ℝ, 0 < δ ∧ δ^(2*m)*T < ε := by
    have hc : Continuous (fun x : ℝ => x^(2*m)*T) := by fun_prop
    have hh : ∀ᶠ x : ℝ in 𝓝[Set.Ioi 0] 0, x^(2*m)*T < ε :=
      nhdsWithin_le_nhds ((hc.continuousAt (x := 0)).eventually
        (Iio_mem_nhds (show (0 : ℝ)^(2*m)*T < ε by simpa [show 2*m ≠ 0 by omega] using hε)))
    have hp : ∀ᶠ x : ℝ in 𝓝[Set.Ioi 0] 0, 0 < x := self_mem_nhdsWithin
    exact (hp.and hh).exists
  obtain ⟨δ,hδ,hδε⟩ := hδ
  let U₀ z := R z \ S.good z
  let U₁ z := R z ∩ {E | δ ≤ ‖B' z E - A‖}
  let U₂ z := R z ∩ {E | 1 ≤ |avg (fun i => H (S'.row z i E)) - h₀|}
  have hU₂ : D.rate (fun z => S'.P z (U₂ z)) := by
    exact (terminal_transfer_ready S ht c).frozen H hHm hH 1 one_pos
  apply hD.mono _ (hD.add (hD.add S.rare (hB δ hδ)) hU₂)
  intro z
  refine (measure_mono ?_).trans ((measure_union_le (U₀ z ∪ U₁ z) (U₂ z)).trans
    (add_le_add (measure_union_le (U₀ z) (U₁ z)) le_rfl))
  rintro E ⟨hER,hE⟩
  by_contra hn
  have hGood : E ∈ S.good z := by
    by_contra ha
    exact hn (Or.inl (Or.inl ⟨hER,ha⟩))
  have hOp : ‖B' z E - A‖ < δ := lt_of_not_ge fun ha => hn (Or.inl (Or.inr ⟨hER,ha⟩))
  have hAv : avg (fun i => H (S'.row z i E)) ≤ T := by
    have ha : |avg (fun i => H (S'.row z i E)) - h₀| < 1 :=
      lt_of_not_ge fun ha => hn (Or.inr ⟨hER,ha⟩)
    dsimp only [T]
    linarith [le_abs_self h₀,le_abs_self (avg (fun i => H (S'.row z i E)) - h₀)]
  let G := familyResampled (P := P) (v := v) D z E
  have hPt (i : Fin (S'.size z)) :
      ‖V z i E - classSurrogate P p Set.univ k c (S'.row z i E)‖^(2*m) ≤
        δ^(2*m)*H (S'.row z i E) := by
    let l := Fin.castLE (le_outerWidth (D.profile z).1 c) i
    let u := pick (P.pos p k) (G l)
    have he : pick (P.deadAt p Set.univ k) (G l) = B' z E u := by
      have he' := congrArg (pick (P.deadAt p Set.univ k)) (hEq z E hGood l)
      exact he'.trans (pick_window_embed_dead _ _ _)
    have hV : V z i E = classPack P (P.deadAt p Set.univ k) (B' z E u) c := by
      change pick (classDead P p Set.univ k c) (G l) = _
      exact (classPack_pick (P := P) (P.deadAt p Set.univ k) (G l) c).symm.trans
        (congrArg (fun y => classPack P (P.deadAt p Set.univ k) y c) he)
    have hU : S'.row z i E = classPack P (P.pos p k) u c := (classPack_pick (P := P) (P.pos p k) (G l) c).symm
    have hle : ‖V z i E - classSurrogate P p Set.univ k c (S'.row z i E)‖ ≤
        ‖B' z E - A‖ * ‖S'.row z i E‖ := by
      rw [hV,hU,classSurrogate_pack]
      exact terminal_restricted_residual (hBD z (fun j => GenX.restrRow (Nat.sub_le k 1) (E j))) u c
    unfold H
    rw [← mul_pow]
    exact pow_le_pow_left₀ (norm_nonneg _) (hle.trans
      ((mul_le_mul_of_nonneg_right hOp.le (norm_nonneg _)).trans
      (mul_le_mul_of_nonneg_left (le_add_of_nonneg_left zero_le_one) hδ.le))) _
  have hP : avg (fun i => ‖V z i E - classSurrogate P p Set.univ k c (S'.row z i E)‖^(2*m)) ≤
      δ^(2*m)*avg (fun i => H (S'.row z i E)) := by
    unfold avg
    rw [← winAvg_const_mul_window]
    exact winAvg_mono _ fun i _ => hPt i
  exact (not_lt_of_ge hE) (hP.trans_lt
    ((mul_le_mul_of_nonneg_left hAv (by positivity)).trans_lt hδε))

/-- Conditional terminal transfer: control only the selected scalar vector on
    the error event. This is what lets triangular scalar folds reuse the same row proof. -/
def FamilyLocalRows (D : WindowFamily C L) (q : StagePolicy L) (c : C)
    (Q : Row L → Row L) (f : Row k × Row L → ℝ) :=
  ∀ ε > (0 : ℝ), ∃ δ > (0 : ℝ), familyResRate D (fun z =>
    familyRestrict (P := P) (p := p) (v := v) D q z k ∩ {E |
      let G := familyResampled (P := P) (v := v) D z E
      let t := Q (P.scalarsWith (D.profile z) (D.seed z) G)
      ‖t-(P.pop p k).θ‖ ≤ δ ∧
        ε ≤ |winAvg ((D.profile z).1 c) (fun i => f (P.mask c (G i),t)) - P.realLimit p c f|})

/-- Reconstruction correctness and dead-error bounds are the only policy-specific parts. -/
private lemma terminal_transfer_of_reconstruction (hD : WindowRateAlgebra D)
    (h : Valid P p q K) (hk : k ≤ K)
    (S : WindowSupportFor (D := D) P v p q k)
    (hs : FamilyReducedRates (D := D) P v p (fun _ => PolyBounded) q k)
    (c : C) (Q : Row L → Row L) {f : Row k × Row L → ℝ}
    (hf : P.osc p dead b (P.classTest c f))
    (hC : ∀ u, P.embed p dead b k (P.pop p k).θ u (P.surrogate p dead k u) = P.frozenEmbed p k u)
    (hV : DeadWindowRates (D₀ := D) (S := terminalSample (P := P) (p := p) (v := v) (k := k) D c)
      (R := fun z => familyRestrict (P := P) (p := p) (v := v) D q z k)
      (classSurrogate P p dead k c) (terminalFree (k := k) (P := P) (p := p) (v := v) D c dead))
    (hS : ∀ z E, E ∈ S.good z →
      let G := familyResampled (P := P) (v := v) D z E
      let t := Q (P.scalarsWith (D.profile z) (D.seed z) G)
      ∀ i, G i = P.embed p dead b k t (pick (P.pos p k) (G i)) (pick (P.deadAt p dead k) (G i))) :
    FamilyLocalRows (P := P) (p := p) (v := v) D q c Q f := by
  let T₀ := terminalSample (P := P) (p := p) (v := v) (k := k) D c
  let T : Sample D.Index (Fintype.card ↑(classPos P p k c)) L :=
    { T₀ with param := fun z E => Q (T₀.param z E) }
  let V := terminalFree (k := k) (P := P) (p := p) (v := v) D c dead
  let R := fun z => familyRestrict (P := P) (p := p) (v := v) D q z k
  have hReady : FamilyTransferReady (D₀ := D) PolyBounded T (classPosLaw P p k c) (P.pop p k).θ R S.good := by
    obtain ⟨hBad,hAC,hFrozen⟩ := terminal_transfer_ready S hs c
    exact ⟨hBad,hAC,hFrozen⟩
  have hF := class_window_oscillation h hk (valid_reduced_moments h hk) c (f := f) hf
  have hCenter := terminal_center h hk c hf hC
  intro ε hε
  obtain ⟨δ,hδ,hRate⟩ := hybrid_window_transfer_local hD hReady
    (V := V) (show DeadWindowRates (D₀ := D) (S := T) (R := R) (classSurrogate P p dead k c) V from hV) hF hε
  refine ⟨δ,hδ,?_⟩
  let Av (z : D.Index) (E : T.Ω z) :=
    avg (fun i => f (classEmbed P p dead b k c (T.row z i E) (V z i E) (T.param z E),T.param z E))
  let U z := R z ∩ {E | ‖T.param z E - (P.pop p k).θ‖ ≤ δ ∧ ε ≤ |Av z E - P.realLimit p c f|}
  have hU : D.rate (fun z => T.P z (U z)) := by
    rw [hCenter] at hRate
    exact hRate
  apply hD.mono _ (hD.add S.rare hU)
  intro z
  refine (measure_mono ?_).trans (measure_union_le (R z \ S.good z) (U z))
  rintro E ⟨hER,hEq,hE⟩
  by_cases he : E ∈ S.good z
  · right
    refine ⟨hER,hEq,?_⟩
    have hAvg : Av z E = winAvg ((D.profile z).1 c) (fun i =>
        let G := familyResampled (P := P) (v := v) D z E
        f (P.mask c (G i), Q (P.scalarsWith (D.profile z) (D.seed z) G))) := by
      dsimp only [Av,T,T₀,V,terminalSample,terminalFree]
      rw [← avg_crop (le_outerWidth (D.profile z).1 c)]
      congr 1
      funext i
      rw [classEmbed_picks,← hS z E he _]
    rw [hAvg]
    exact hE
  · exact Or.inl ⟨hER,he⟩

/-- Transforming terminal scalars is permitted so long as it leaves the hybrid
    reconstruction unchanged. Restricted reconstruction is scalar independent. -/
lemma family_window_transfer_local {D : WindowFamily C L} (hD : WindowRateAlgebra D)
    (h : Valid P p q K) (hk : k ≤ K)
    (S : WindowSupportFor (D := D) P v p q k) (hS : ReconstructionFor (D := D) P v p q S)
    (hr : FamilyReducedRates (D := D) P v p (fun _ => PolyBounded) q k)
    (c : C) {f : Row k × Row L → ℝ} (hf : Admitted P p q (P.classTest c f))
    (Q : Row L → Row L)
    (hQ : match q with
      | .restricted => True
      | .hybrid dead b => ∀ t u z, P.embed p dead b k (Q t) u z = P.embed p dead b k t u z) :
    FamilyLocalRows (P := P) (p := p) (v := v) D q c Q f := by
  cases q with
  | restricted =>
    have hV := terminal_dead_rates_restricted hD S hS hr c
    obtain ⟨A,_,_,hRec,_⟩ := hS
    apply terminal_transfer_of_reconstruction (dead := Set.univ) (b := fun j _ => P.coef p j)
      hD h hk S hr c Q hf terminal_restricted_center hV
    intro z E hE
    dsimp only
    intro i
    let G := familyResampled (P := P) (v := v) D z E
    let t := Q (P.scalarsWith (D.profile z) (D.seed z) G)
    let u := pick (P.pos p k) (G i)
    let w := A z (fun j => GenX.restrRow (Nat.sub_le k 1) (E j)) u
    have he : G i = P.embed p Set.univ (fun _ _ _ => 0) k 0 u w := hRec z E hE i
    have hp : pick (P.deadAt p Set.univ k) (G i) = w :=
      (congrArg (pick (P.deadAt p Set.univ k)) he).trans (pick_window_embed_dead _ _ _)
    change G i = P.embed p Set.univ (fun j _ => P.coef p j) k t u (pick (P.deadAt p Set.univ k) (G i))
    rw [hp]
    exact he.trans (allzero_embed_constant (P := P) (p := p) _ _ 0 t u w)
  | hybrid dead b =>
    have hV := terminal_dead_rates_hybrid hD S hS c
    have hC := hybrid_window_embed_at_center (P := P) (p := p) (dead := dead) h.1.causal hk (fun j hj =>
      ((hybrid_population_window_data h j (hj.trans_le hk).le).2 (hj.trans_le hk)).2)
    apply terminal_transfer_of_reconstruction hD h hk S hr c Q hf hC hV
    intro z E hE
    dsimp only
    intro i
    change ∀ t u z, P.embed p dead b k (Q t) u z = P.embed p dead b k t u z at hQ
    rw [hQ]
    exact (hS.1 z E hE).1 i

lemma family_terminal_of_local (hD : WindowRateAlgebra D)
    (ht : FamilyScalarRates (D := D) P v p q k) {c : C} {f : Row k × Row L → ℝ}
    (hl : FamilyLocalRows (P := P) (p := p) (v := v) D q c id f) :
    FamilyTerminalRows (P := P) (p := p) (v := v) D q c f := by
  intro ε hε
  obtain ⟨δ,hδ,hLoc⟩ := hl ε hε
  apply hD.mono _ (hD.add hLoc (ht δ hδ))
  intro z
  refine (measure_mono ?_).trans (measure_union_le _ _)
  rintro E ⟨hER,hE⟩
  by_cases hδ' : ‖P.scalarsWith (D.profile z) (D.seed z)
      (familyResampled (P := P) (v := v) D z E) - (P.pop p k).θ‖ ≤ δ
  · exact Or.inl ⟨hER,hδ',hE⟩
  · exact Or.inr ⟨hER,(lt_of_not_ge hδ').le⟩

/-- The global form uses the scalar rates of the same invariant, rather than
    requiring any convergence of the original observable in its row argument. -/
lemma family_window_transfer {D : WindowFamily C L} (hD : WindowRateAlgebra D)
    (h : Valid P p q K) (hk : k ≤ K)
    (hs : FamilyInvariant (D := D) (P := P) (v := v) (p := p) (fun _ => PolyBounded) q k)
    (c : C) {f : Row k × Row L → ℝ} (hf : Admitted P p q (P.classTest c f)) :
    FamilyTerminalRows (P := P) (p := p) (v := v) D q c f := by
  obtain ⟨⟨S,hS⟩,hr,ht⟩ := hs
  exact family_terminal_of_local hD ht
    (family_window_transfer_local hD h hk S hS hr c hf id (by cases q <;> simp))

lemma active_window_transfer (h : Valid P p q K) (hk : k ≤ K) (hs : Invariant P v p F q k) (c : C) {f : Row k × Row L → ℝ}
    (hf : Admitted P p q (P.classTest c f)) :
    ∀ ε > (0 : ℝ), resRate F fun n => restrict P v p q n k ∩
      {E | ε ≤ |winAvg (n.1 c) (fun i =>
        f (P.mask c (P.resampled v n E i), P.scalars n (P.resampled v n E))) -
          P.realLimit p c f|} :=
  by
    cases q <;> exact family_window_transfer fixed_window_rate_algebra h hk hs c hf

end TensorEngine.BorelFeedback.VarDim
