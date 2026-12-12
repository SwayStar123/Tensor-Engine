import TensorEngine.Proofs.BorelFeedback.VarDim.DirectedRates
import TensorEngine.Proofs.BorelFeedback.VarDim.ObservationAdmission
import TensorEngine.Proofs.BorelFeedback.VarDim.ProductTracking
import TensorEngine.Proofs.BorelFeedback.VarDim.Modes

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim


open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}

variable (P : Program C M L) (c : C) (f : Row K × Row L → ℝ)
/-- Distinct-row product tests track the independent moving law, uniformly over distinct index selections. -/
def DirectedProductTracking (E : Set (Edge C)) (R : ℝ) (K : ℕ) : Prop :=
  ∀ (d : C → ℕ) (g₀ : Row L → ℝ) (g : ∀ b, Fin (d b) → Row K → ℝ),
    Continuous g₀ → (∃ B : ℝ, ∀ t, |g₀ t| ≤ B) →
    (∀ b i, Continuous (g b i)) → (∃ B : ℝ, ∀ b i u, |g b i u| ≤ B) →
    ∀ ε > (0 : ℝ),
    ∀ᶠ n : PosProfile C in comap (fun n : PosProfile C => minDim n.1) atTop ⊓
        Filter.principal (directedBox E R),
      ∀ idx : ∀ b, Fin (d b) → Fin (n.1 b), (∀ b, Function.Injective (idx b)) →
        let p := P.edgeScales (edgeRatios E n)
        |(∫ W, let z := jointRows P .input (K := K) n W
          g₀ z.2 * ∏ b, ∏ i, g b i (z.1 b (idx b i)) ∂matsLaw M (Width n)) -
          g₀ (P.pop p K).θ * ∏ b, ∏ i, ∫ u, g b i u ∂P.classLaw p K b| < ε

lemma inProbability_of_tails {F : Filter (PosProfile C)} {p : PosProfile C → Scales}
    {v : Convention} (h : P.Tails F v K c f p (allDraws M)) (n : ℕ → PosProfile C)
    (hn : Tendsto n atTop F) (hm : Tendsto (fun j => minDim (n j).1) atTop atTop) :
    InProbability P v c f n (p ∘ n) := by
  intro ε hε
  obtain ⟨D,hD,hd⟩ := h ε hε 1
  have ht := ENNReal.Tendsto.const_div (ENNReal.tendsto_nat_nhds_top.comp hm) (Or.inr hD)
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (show Tendsto (fun j => D / (minDim (n j).1 : ℝ≥0∞)) atTop (𝓝 0) by
      simpa only [Function.comp_apply, ENNReal.div_top] using ht) (Eventually.of_forall fun _ => bot_le)
  simpa only [allDraws,Set.univ_inter,Function.comp_apply,pow_one] using hn.eventually hd

variable {E : Set (Edge C)} {R : ℝ}

/-- Extract a convergent ratio subsequence from a failure of uniform product tracking. -/
lemma directed_product_tracking (hE : P.steinEdges K ⊆ E)
    (h : ∀ r ∈ gammaBox E R, HybridHyp P (P.edgeScales r) K c f) :
    DirectedProductTracking P E R K := by
  intro d g₀ g h₀ hb₀ hg hb ε hε
  obtain ⟨B,hB⟩ := hb
  let center (r : Edge C → ℝ) :=
    g₀ (P.pop (P.edgeScales r) K).θ * ∏ b, ∏ i, ∫ u, g b i u ∂P.classLaw (P.edgeScales r) K b
  let J (N : PosProfile C) (e : ∀ b, Fin (d b) → Fin (N.1 b)) :=
    ∫ W, let z := jointRows P .input (K := K) N W
      g₀ z.2 * ∏ b, ∏ i, g b i (z.1 b (e b i)) ∂matsLaw M (Width N)
  let F := comap (fun n : PosProfile C => minDim n.1) atTop ⊓ Filter.principal (directedBox E R)
  by_contra hbad
  have hc (j : ℕ) : ∃ N ∈ directedBox E R, j ≤ minDim N.1 ∧
      ∃ e : ∀ b, Fin (d b) → Fin (N.1 b), (∀ b, Function.Injective (e b)) ∧
        ¬ |J N e - center (edgeRatios E N)| < ε := by
    have hm : Tendsto (fun n : PosProfile C => minDim n.1) F atTop :=
      tendsto_comap.mono_left inf_le_left
    have hd : ∀ᶠ n in F, n ∈ directedBox E R :=
      (show F ≤ Filter.principal _ from inf_le_right) (mem_principal.2 Set.Subset.rfl)
    obtain ⟨N,hN,hn,hne⟩ := ((not_eventually.1 hbad).and_eventually
      (hd.and (hm.eventually (eventually_ge_atTop j)))).exists
    obtain ⟨e,he⟩ := not_forall.mp hN
    exact ⟨N,hn,hne,e,not_imp.mp he⟩
  choose n hn hx e he hbad using hc
  obtain ⟨hcompact,_,hmap,_⟩ := directed_geometry E R
  have hmem (j : ℕ) := hmap (n j) (hn j)
  obtain ⟨r,hr,φ,hφ,hlim⟩ := hcompact.tendsto_subseq hmem
  have hm : Tendsto (fun j => minDim (n (φ j)).1) atTop atTop :=
    tendsto_atTop_mono (fun j => hx (φ j)) hφ.tendsto_atTop
  have hl : ClassLimits P .input K (n ∘ φ) (P.edgeScales r) := by
    intro b t ht htb
    have htest := hybrid_class_observation (h r hr) b ht htb
    exact inProbability_of_tails P b (t ∘ Prod.fst)
      ((directed_local P b (t ∘ Prod.fst) hE r).1 (Or.inr htest)) (n ∘ φ)
      (tendsto_comap_iff.2 hlim) hm
  have hj : Tendsto (fun j => J (n (φ j)) (e (φ j))) atTop (𝓝 (center r)) :=
    product_tracking (hybrid_joint_borel P c f (h r hr)) hl hm (fun j => e (φ j))
      (Eventually.of_forall fun j => he (φ j)) h₀ hb₀ hg ⟨B,hB⟩
  have hwithin : Tendsto (fun j => edgeRatios E (n (φ j))) atTop (𝓝[gammaBox E R] r) :=
    tendsto_nhdsWithin_iff.2 ⟨hlim,Eventually.of_forall fun j => hmem (φ j)⟩
  have hθ := (directed_box P c f hE (fun t ht => Or.inr (h t ht))).1.1
  have ht : Tendsto (fun j => center (edgeRatios E (n (φ j)))) atTop (𝓝 (center r)) := by
    apply Tendsto.mul (h₀.continuousAt.tendsto.comp ((hθ r hr).tendsto.comp hwithin))
    refine tendsto_finsetProd _ fun b _ => tendsto_finsetProd _ fun i _ => ?_
    have ha := (directed_box P b (g b i ∘ Prod.fst) hE (fun t ht =>
      Or.inr (hybrid_class_observation (h t ht) b (hg b i) (hB b i)))).1.2
    simp_rw [class_integral_eq _ _ (hg b i).measurable]
    exact (ha r hr).tendsto.comp hwithin
  have hd := (hj.sub ht).abs
  rw [sub_self,abs_zero] at hd
  obtain ⟨j,hj⟩ := (hd.eventually (gt_mem_nhds hε)).exists
  exact hbad (φ j) hj

end TensorEngine.BorelFeedback.VarDim
