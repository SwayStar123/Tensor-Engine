import Mathlib.Probability.ProductMeasure
import TensorEngine.Proofs.DyckTower.Root
import TensorEngine.Proofs.TrainedRules.WitnessSpace

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable
open Real VardimReal VardimReal.Forward VardimRate
open GenX

variable {N K : ℕ}

abbrev Flat (N K : ℕ) := Fin N × Fin K → ℝ
abbrev grid (N K : ℕ) := MeasurableEquiv.curry (Fin N) (Fin K) ℝ

lemma gridLaw :
    MeasurePreserving (grid N K) (stdG (Fin N × Fin K)) (Limits.weightLaw N K) := by
  refine ⟨(grid N K).measurable, ?_⟩
  unfold stdG Limits.weightLaw
  rw [← Measure.infinitePi_eq_pi]
  simpa only [Measure.infinitePi_eq_pi] using
    Measure.infinitePi_map_curry (fun (_ : Fin N) (_ : Fin K) => gaussianReal 0 1)

/-- A sub-array computation with specified column support and output law. -/
structure Extract (l : List ℕ) (d : Trial) (f : Flat N K → d.Ω) : Prop where
  mp : MeasurePreserving f (stdG (Fin N × Fin K)) d.μ
  dep : ∀ x y, (∀ a : Fin N × Fin K, a.2.val ∈ l → x a = y a) → f x = f y

lemma Extract.pair {l t : List ℕ} {a b : Trial} {f : Flat N K → a.Ω} {g : Flat N K → b.Ω}
    (h : (l ++ t).Nodup) (hf : Extract l a f) (hg : Extract t b g) :
    Extract (l ++ t) (a.pair b) (fun x => (f x,g x)) := by
  let S (l : List ℕ) := univ.filter (fun i : Fin N × Fin K => i.2.val ∈ l)
  have hd : Disjoint (S l) (S t) := Finset.disjoint_left.mpr fun i hi hi' =>
    (List.pairwise_append.mp h).2.2 i.2.val (mem_filter.mp hi).2 i.2.val (mem_filter.mp hi').2 rfl
  have hi := Rules.Trained.Witness.indep_of_depends_on _ _ hd f g hf.mp.measurable hg.mp.measurable
    (fun x y he => hf.dep x y fun i hl => he i (mem_filter.mpr ⟨mem_univ _,hl⟩))
    (fun x y he => hg.dep x y fun i hl => he i (mem_filter.mpr ⟨mem_univ _,hl⟩))
  have he : (stdG (Fin N × Fin K)).map (fun x => (f x,g x)) =
      ((stdG _).map f).prod ((stdG _).map g) :=
    hi.map_prod_eq_prod_map_map hf.mp.measurable.aemeasurable hg.mp.measurable.aemeasurable
  rw [hf.mp.map_eq, hg.mp.map_eq] at he
  exact ⟨⟨hf.mp.measurable.prodMk hg.mp.measurable,he⟩,fun x y e => Prod.ext
    (hf.dep x y fun i hi => e _ (List.mem_append_left _ hi))
    (hg.dep x y fun i hi => e _ (List.mem_append_right _ hi))⟩

variable {C : Type} [Fintype C] (n : PosProfile C)

lemma extractOne (o : C) {i : ℕ} (hi : i < K) (b : Bool) :
    Extract [i] (draw b (n.1 o))
      (fun x : Flat (Width n) K => standardize b (takeCol n (grid _ _ x) o i)) := by
  let ι (j : Fin (n.1 o)) : Fin (Width n) × Fin K := (Fin.castLE (le_outerWidth n.1 o) j, ⟨i,hi⟩)
  have he (x : Flat (Width n) K) : takeCol n (grid _ _ x) o i = fun j => x (ι j) := by
    funext j
    rw [takeCol, crop, colOf, dite_eq_left hi]
    rfl
  have hm : MeasurePreserving (fun x : Flat (Width n) K => fun j => x (ι j))
      (stdG _) (stdPi (n.1 o)) :=
    ⟨measurable_pi_iff.mpr fun j => measurable_pi_apply _, stdG_map_comp (g := ι) fun _ _ h =>
      Fin.ext (congrArg (fun z => z.1.val) h)⟩
  simp_rw [he]
  refine ⟨(standardLaw _ _).comp hm, fun x y h => ?_⟩
  exact congrArg (standardize b) (funext fun j => h (ι j) (by simp [ι]))

variable {M k r : ℕ} {U : Usage C M 0}

lemma extractPack {i j : ℕ} (D : Derivation U j i) (o : C) (h : D.chain.Nodup)
    (ht : ∀ a ∈ D.chain, a < K) :
    Extract D.chain ((forest D).draws n o) (fun x : Flat (Width n) K => pack n (grid _ _ x) D o) := by
  induction D generalizing o with
  | @leaf j i _ => exact extractOne n o (ht i (by simp [Derivation.chain])) false
  | @node j i s t _ _ l p hl hp =>
    rw [Derivation.chain, List.append_assoc] at h ht
    obtain ⟨h₁,h₂,_⟩ := List.pairwise_append.mp h
    have hx := hp o h₁ (fun a ha => ht _ (List.mem_append_left _ ha))
    have hy := hl (U.skeleton.inputClass s) (List.pairwise_append.mp h₂).1
      (fun a ha => ht _ (List.mem_append_right _ (List.mem_append_left _ ha)))
    have hw := extractOne n o (ht s (by simp)) false
    rw [Derivation.chain, List.append_assoc]
    exact Extract.pair h hx (Extract.pair h₂ hy hw)

lemma extractSuffix (f : ℕ → C) (o : C) (l : List ℕ) (i : ℕ) (b : Bool) (h : (i::l).Nodup)
    (ht : ∀ a ∈ i::l, a < K) :
    Extract (i::l) (pathDraw (n.1 o) (l.map fun j => n.1 (f j)) b)
      (fun x : Flat (Width n) K => suffix f o n (grid _ _ x) l b i) := by
  induction l generalizing i b with
  | nil => exact extractOne n o (ht i (by simp)) false
  | cons j l ih =>
    exact Extract.pair (l := [i]) (t := j::l) h (extractOne n (f j) (ht i (by simp)) b)
      (ih j false (List.nodup_cons.mp h).2 (fun a ha => ht _ (List.mem_cons_of_mem _ ha)))

lemma Witness.collectLaw [DecidableEq C] [Nonempty C] (W : Witness U k r) :
    MeasurePreserving (W.collect n) (Limits.weightLaw (Width n) W.stop) (W.trial n).μ := by
  have h : (W.tree.derive.chain ++ k :: W.path).Nodup := by
    simpa [Witness.route, Refocusing.chain] using W.sorted.nodup
  obtain ⟨h₁,h₂,_⟩ := List.pairwise_append.mp h
  have ht (a) (ha : a ∈ W.tree.derive.chain ++ k :: W.path) : a < W.stop :=
    W.before (by simpa [Witness.route,Refocusing.chain] using ha)
  have hx := extractPack n W.tree.derive W.source h₁ (fun i hi => ht _ (List.mem_append_left _ hi))
  have hy := extractSuffix n U.skeleton.inputClass W.out W.path k true h₂
    (fun i hi => ht _ (List.mem_append_right _ hi))
  have he : MeasurePreserving (W.collect n ∘ grid _ _) (stdG _) (W.trial n).μ := (Extract.pair h hx hy).mp
  have h' := he.comp (gridLaw.symm (e := grid _ _))
  have hcomp (N K : ℕ) : grid N K ∘ (grid N K).symm = id := funext (grid N K).apply_symm_apply
  rwa [Function.comp_assoc, hcomp, Function.comp_id] at h'

end TensorEngine.BorelFeedback.VarDim.Tower
