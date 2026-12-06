/- The continuous-mapping step for the routed Gram, away from router ties. -/
import TensorEngine.Proofs.TopKLimit.MoeTopkInit.Law
import TensorEngine.Proofs.TopKLimit.MoeTopkInit.Selection
import TensorEngine.Proofs.TopKLimit.MoeTopkInit.RoutedGram

open MeasureTheory Filter Topology Set

noncomputable section

namespace TensorEngine.TopKLimit

variable {B N : ℕ}

abbrev RouteGramInput (N B : ℕ) := ℝ × (Fin N → Fin B → ℝ) × (Fin N → Fin N → ℝ)

private def scoreAt (φ : ℝ → ℝ) (b : Fin B) (e : Fin N) (p : RouteGramInput N B) :=
  φ (p.1 * p.2.1 e b)

private def fixedRouteGram (φ : ℝ → ℝ) (b b' : Fin B) (S T : Finset (Fin N)) (p : RouteGramInput N B) :=
  ∑ e ∈ S, ∑ f ∈ T,
    (scoreAt φ b e p / ∑ j ∈ S, scoreAt φ b j p) *
      (scoreAt φ b' f p / ∑ j ∈ T, scoreAt φ b' j p) * p.2.2 e f

private lemma continuous_fixedRouteGram {φ : ℝ → ℝ} (hc : Continuous φ) (hp : ∀ z, 0 < φ z)
    (b b' : Fin B) (S T : Finset (Fin N)) :
    Continuous (fixedRouteGram φ b b' S T) := by
  have hs (b : Fin B) (e : Fin N) : Continuous (scoreAt φ b e) := by unfold scoreAt; fun_prop
  have hw (b : Fin B) (S : Finset (Fin N)) (e : Fin N) (he : e ∈ S) :
      Continuous (fun p : RouteGramInput N B => scoreAt φ b e p / ∑ j ∈ S, scoreAt φ b j p) :=
    (hs b e).div (continuous_finsetSum _ fun j _ => hs b j) fun p =>
      (Finset.sum_pos (fun j _ => hp _) ⟨e, he⟩).ne'
  unfold fixedRouteGram
  exact continuous_finsetSum _ fun e he => continuous_finsetSum _ fun f hf =>
    ((hw b S e he).mul (hw b' T f hf)).mul (by fun_prop)

/-- Pair the selected scores with the current cross-expert Gram. -/
def routedCrossGram (φ : ℝ → ℝ) (k : ℕ) (b b' : Fin B) (p : RouteGramInput N B) : ℝ :=
  fixedRouteGram φ b b' (Ops.routeSel (fun e => p.2.1 e b) k none)
    (Ops.routeSel (fun e => p.2.1 e b') k none) p

lemma measurable_routedCrossGram {φ : ℝ → ℝ} (hc : Continuous φ) (hp : ∀ z, 0 < φ z)
    (k : ℕ) (b b' : Fin B) : Measurable (routedCrossGram (N := N) φ k b b') := by
  intro E hE
  let A (b : Fin B) (S : Finset (Fin N)) :=
    {p : RouteGramInput N B | Ops.routeSel (fun e => p.2.1 e b) k none = S}
  have hA (b : Fin B) (S : Finset (Fin N)) : MeasurableSet (A b S) :=
    (measurableSet_routeSel_eq k S).preimage (show Measurable (fun (p : RouteGramInput N B) e => p.2.1 e b) by fun_prop)
  have heq : routedCrossGram φ k b b' ⁻¹' E = ⋃ S : Finset (Fin N), ⋃ T : Finset (Fin N),
      A b S ∩ A b' T ∩ (fixedRouteGram φ b b' S T ⁻¹' E) := by
    ext p
    simp only [mem_preimage, mem_iUnion, mem_inter_iff, A, mem_setOf_eq]
    constructor
    · exact fun h => ⟨_, _, ⟨rfl, rfl⟩, h⟩
    · rintro ⟨S, T, ⟨hS, hT⟩, h⟩
      simpa only [routedCrossGram, hS, hT] using h
  rw [heq]
  exact MeasurableSet.iUnion fun S => MeasurableSet.iUnion fun T =>
    ((hA b S).inter (hA b' T)).inter ((continuous_fixedRouteGram hc hp b b' S T).measurable hE)

lemma continuousAt_routedCrossGram {φ : ℝ → ℝ} (hc : Continuous φ) (hp : ∀ z, 0 < φ z)
    (k : ℕ) (b b' : Fin B) {p : RouteGramInput N B} (ht : TieFree p.2.1) :
    ContinuousAt (routedCrossGram φ k b b') p := by
  have hG : Continuous (fun q : RouteGramInput N B => q.2.1) := by fun_prop
  have hS := hG.continuousAt.eventually (eventually_routeSel_eq k ht b)
  have hT := hG.continuousAt.eventually (eventually_routeSel_eq k ht b')
  refine (continuous_fixedRouteGram hc hp b b' (Ops.routeSel (fun e => p.2.1 e b) k none)
    (Ops.routeSel (fun e => p.2.1 e b') k none)).continuousAt.congr ?_
  filter_upwards [hS, hT] with q hq hq'
  simp only [routedCrossGram, hq, hq']

lemma routedCrossGram_diagonal (φ : ℝ → ℝ) (k : ℕ) (t : ℝ)
    (V : Fin B → Fin B → ℝ) (G : Fin N → Fin B → ℝ) (b b' : Fin B) :
    routedCrossGram φ k b b' (t, G, fun e f => if e = f then V b b' else 0) =
      routedGram φ k t V G b b' := by
  unfold routedCrossGram fixedRouteGram routedGram scoreAt
  exact diagonal_expert_gram _ _ _ _ _

/-- Evaluate the cross-Gram map at any field and scale representing the executed logits and selections. -/
lemma moeRouteExec_gram_eq_cross {n : ℕ} (act φ : ℝ → ℝ) (k : ℕ) (c : ℝ) (θ : MoeW N n)
    (xs : Fin B → Fin 2 → ℝ) (b b' : Fin B) (t : ℝ) (G : Fin N → Fin B → ℝ)
    (hsel : ∀ a, moeSel act φ k c none θ (xs a) = Ops.routeSel (fun e => G e a) k none)
    (hlog : ∀ e a, t * G e a = moeLogit act c θ (xs a) e) :
    (1 / (n : ℝ)) * ∑ i, moeRouteExec act φ k c none θ (xs b) i * moeRouteExec act φ k c none θ (xs b') i =
      routedCrossGram φ k b b' (t, G, expertGram act xs b b' θ) := by
  rw [moeRouteExec_gram_eq]
  unfold routedCrossGram fixedRouteGram
  dsimp only
  simp_rw [← hsel, scoreAt, hlog]
  refine Finset.sum_congr rfl fun e he => Finset.sum_congr rfl fun f hf => ?_
  simp only [moeGate, if_pos he, if_pos hf, expertGram]

end TensorEngine.TopKLimit
