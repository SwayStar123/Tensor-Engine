import TensorEngine.Proofs.BorelFeedback.VarDim.DirectedGeometry
import TensorEngine.Proofs.BorelFeedback.VarDim.RankFreeScalarRates

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

universe u

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (c : C) (f : Row K × Row L → ℝ)

/-- The three local conclusions share a population at an arbitrary nonnegative ratio vector. -/
def DirectedLocal (E : Set (Edge C)) (g : Edge C → ℝ) : Prop :=
  let p := P.edgeScales g
  let F := comap (edgeRatios E) (𝓝 g)
  ((ExactHyp P p K c f ∨ HybridHyp P p K c f) →
    P.Tails F .input K c f (fun _ => p) (allDraws M)) ∧
  (RestrictedHyp P p K → P.zeroOsc p (P.classTest c f) →
    P.Tails F .input K c f (fun _ => p) (fun n => P.rankEvent p .input n K))

/-- Active-window normalization for Convention II; even a zero Stein factor is allowed. -/
lemma directed_active_limits {E : Set (Edge C)} (hE : P.steinEdges K ⊆ E) (g : Edge C → ℝ) :
    ActiveLimits P .input (P.edgeScales g) (comap (edgeRatios E) (𝓝 g)) K := by
  refine ⟨fun _ _ => one_pos, fun _ _ _ _ _ => rfl, ?_, ?_⟩
  · intro k _
    refine tendsto_const_nhds.congr fun n => ?_
    simp only [gramScale, Program.edgeScales, Program.normalizer, Pi.one_apply, one_pow, mul_one]
    exact (div_self (Nat.cast_ne_zero.mpr (n.2 _).ne')).symm
  · intro k hk j hj h
    have hin : P.inputClass j = P.outputClass k := by
      obtain ⟨hm, ht⟩ := (cls_eq_opp_iff P.mat P.tr).1 h
      cases hj' : P.tr j <;> cases hk' : P.tr k <;>
        simp_all [Program.inputClass, Program.outputClass]
    have he : P.edge k ∈ E := hE ⟨k, hk, ⟨j, hj, h⟩, rfl⟩
    have ht := (tendsto_pi_nhds.1 (tendsto_comap :
      Tendsto (edgeRatios E) (comap (edgeRatios E) (𝓝 g)) (𝓝 g))) (P.edge k)
    refine ht.congr fun n => ?_
    unfold edgeRatios
    rw [if_pos he]
    simp only [Program.edge, crossWeight,
      Program.normalizer, Program.edgeScales, Pi.one_apply, mul_one, hin]
    have ha : (0 : ℝ) < n.1 (P.inputClass k) := Nat.cast_pos.2 (n.2 _)
    have hb : (0 : ℝ) < n.1 (P.outputClass k) := Nat.cast_pos.2 (n.2 _)
    rw [Real.sqrt_div ha.le]
    symm
    calc
      _ = (√(n.1 (P.inputClass k) : ℝ) * √(n.1 (P.inputClass k) : ℝ)) /
          (√(n.1 (P.inputClass k) : ℝ) * √(n.1 (P.outputClass k) : ℝ)) := by
        rw [Real.mul_self_sqrt ha.le]
      _ = _ := by
        field_simp [(Real.sqrt_pos.2 ha).ne', (Real.sqrt_pos.2 hb).ne']

/-- The localized Convention-II theorem, with no restriction on the fan-out ratio at other edges. -/
lemma directed_local {E : Set (Edge C)} (hE : P.steinEdges K ⊆ E) (g : Edge C → ℝ) :
    DirectedLocal P c f E g := by
  have hl := directed_active_limits P hE g
  constructor
  · intro h
    have hh := h.elim comp_to_hybrid id
    obtain ⟨dead,b,he,hi,hf⟩ := hh
    exact active_master (q := .hybrid dead b) ⟨he,hi⟩ hl c hf
  · intro h hf
    exact active_master (q := .restricted) h hl c hf

/-- T7(2a) population continuity and moving-centre tails. -/
def DirectedBoxRate (E : Set (Edge C)) (R : ℝ) : Prop :=
  CentersContinuous P (gammaBox E R) P.edgeScales c f ∧
    P.Tails (Filter.principal (directedBox E R)) .input K c f
      (P.edgeScales ∘ edgeRatios E) (allDraws M)

/-- Box assembly for the directed ratios from the localized theorem. -/
lemma directed_box {E : Set (Edge C)} {R : ℝ} (hE : P.steinEdges K ⊆ E)
    (h : ∀ g ∈ gammaBox E R, ExactHyp P (P.edgeScales g) K c f ∨ HybridHyp P (P.edgeScales g) K c f) :
    DirectedBoxRate P c f E R := by
  obtain ⟨hG, _, hmap, hdense⟩ := directed_geometry E R
  have hl := fun g hg => (directed_local P c f hE g).1 (h g hg)
  have hc := centers_of_local P .input c f hdense hl
  exact ⟨hc, moving_of_local P .input c f (r := edgeRatios E) (p := P.edgeScales) hG hmap hc hl⟩

/-- The Convention II op-norm budget only needs upper input/output ratios;
    the second normalization quotient is identically one. -/
lemma directed_RMSProfileBounds (g : Edge C → ℝ) :
    RMSProfileBounds P .input (comap (edgeRatios (P.allEdges K)) (𝓝 g)) K := by
  let B := 1+∑ e : Edge C, |g e|
  have hB : 0 ≤ B := by
    dsimp [B]
    positivity
  refine ⟨B^2,1,sq_nonneg _,zero_le_one,?_⟩
  have hT : Tendsto (edgeRatios (P.allEdges K))
      (comap (edgeRatios (P.allEdges K)) (𝓝 g)) (𝓝 g) := tendsto_comap
  have h₁ (e : Edge C) : ∀ᶠ n in comap (edgeRatios (P.allEdges K)) (𝓝 g),
      edgeRatios (P.allEdges K) n e < B := by
    have hlt : g e < B := by
      have h := Finset.single_le_sum (f := fun b : Edge C => |g b|) (fun b _ => abs_nonneg _) (mem_univ e)
      dsimp only [B]
      linarith [le_abs_self (g e)]
    exact (tendsto_order.1 (((continuous_apply e).continuousAt.tendsto).comp hT)).2 _ hlt
  filter_upwards [Filter.eventually_all.2 h₁] with n hn j hj
  have he : P.edge j ∈ P.allEdges K := ⟨j,hj,rfl⟩
  have hl := hn (P.edge j)
  rw [edgeRatios,ite_eq_left he] at hl
  have hsq := pow_le_pow_left₀ (Real.sqrt_nonneg _) hl.le 2
  rw [Real.sq_sqrt (by positivity)] at hsq
  have hpos : (n.1 (P.inputClass j) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (n.2 _).ne'
  exact ⟨hsq,by simp [Program.normalizer,hpos]⟩

/-- Local frozen coupling uses RMS-to-RMS operator bounds, allowing arbitrary fan-out expansion. -/
lemma directed_frozen_coupling {R : ℝ} {g : Edge C → ℝ}
    (hg : g ∈ gammaBox (P.allEdges K) R) (h : RankFreeHyp P (P.edgeScales g) K c f) :
    P.Tails (comap (edgeRatios (P.allEdges K)) (𝓝 g)) .input K c f (fun _ => P.edgeScales g) (allDraws M) := by
  have hs : ClassScales P (P.edgeScales g) := ⟨1,fun _ => one_ne_zero,rfl⟩
  have hE : P.steinEdges K ⊆ P.allEdges K := by
    rintro e ⟨j,hj,ha,rfl⟩
    exact ⟨j,hj,rfl⟩
  exact rankfree_coupling_tails h hs (directed_active_limits P hE g) (directed_RMSProfileBounds P g)

/-- P449 7.2: on all used edges only n_in / n_out is bounded (RMS-to-RMS transfer). -/
theorem vardim_directed_rankfree {R : ℝ}
    (h : ∀ g ∈ gammaBox (P.allEdges K) R, RankFreeHyp P (P.edgeScales g) K c f) :
    DirectedBoxRate P c f (P.allEdges K) R := by
  obtain ⟨hG, _, hmap, hdense⟩ := directed_geometry (P.allEdges K) R
  have hl := fun g hg => directed_frozen_coupling P c f hg (h g hg)
  have hc := centers_of_local P .input c f hdense hl
  exact ⟨hc, moving_of_local P .input c f (r := edgeRatios (P.allEdges K)) (p := P.edgeScales) hG hmap hc hl⟩

end TensorEngine.BorelFeedback.VarDim
