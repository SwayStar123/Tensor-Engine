import TensorEngine.Proofs.TPCor.NTK.Initialization
import TensorEngine.Proofs.TPCor.NTK.MLP

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.TPCor.NTK.MLP

open Programs
open Programs.NoRank.Initial (Draw GaussianDraws)

variable {L d b : ℕ} {φ Dφ : ℝ → ℝ} (h : Activation φ Dφ) (x : Fin b → Fin d → ℝ)

local notation "K" => 2 * (L * b)
local notation "Sig" => Signal (seeds L d + K)

private def actSignal (s : ℕ) (hs : s ≤ L) (a : Fin b) : Sig :=
  let reg := ((gate_regular L x h K).2 s hs a).1
  ⟨activationRead L x φ s a, reg.1, reg.2⟩

private def adjSignal (s : ℕ) (hs : s ≤ L) (a : Fin b) : Sig :=
  let reg := ((gate_regular L x h K).2 s hs a).2
  ⟨adjointRead L x Dφ s a, reg.1, reg.2⟩

/-- The input matrix contributes one vector block per fixed input coordinate. -/
def backwardPass : BackwardPass Sig b where
  matrices := L
  uses := L
  vectors := seeds L d
  owner := id
  source a s := actSignal h x s (Nat.le_of_lt s.isLt) a
  adjoint a s := adjSignal h x (s.val + 1) s.isLt a
  vector a v :=
    if hj : v.val < d then
      let g := adjSignal h x 0 (Nat.zero_le L) a
      let c := x a ⟨v.val, hj⟩ / Real.sqrt d
      ⟨fun z => g.val z * c, g.borel.mul measurable_const,
        g.bound.mul (Programs.Measurable.PolyBounded.const c)⟩
    else if hs : v.val < d + L + 1 then
      adjSignal h x (v.val - d) (by omega) a
    else actSignal h x L le_rfl a

private def blockIndex (n : ℕ) : Param L d n ≃ Parameter L (seeds L d) n :=
  (drawIndex L d n).trans {
    toFun := fun
      | .inl (i, v) => .inr ⟨v, i⟩
      | .inr (s, i, j) => .inl ⟨s, i, j⟩
    invFun := fun
      | .inl ⟨s, i, j⟩ => .inr (s, i, j)
      | .inr ⟨v, i⟩ => .inl (i, v)
    left_inv := by rintro (⟨i, v⟩ | ⟨s, i, j⟩) <;> rfl
    right_inv := by rintro (⟨s, i, j⟩ | ⟨v, i⟩) <;> rfl }

/-- Every block of the traced backward pass reads the matching executed derivative coefficient. -/
private theorem coordinate_slot {n : ℕ} (q : Draw L (seeds L d) n) (a : Fin b) (p : Param L d n) :
    coordinate (trace L x h) (backwardPass (L := L) h x) q a (blockIndex n p) =
      gradientSlot φ Dφ (unpack L q) (x a) p := by
  let row := (trace L x h).row K q
  have hA (s : ℕ) (hs : s ≤ L) (i : Fin n) :
      (actSignal h x s hs a).val (row i) = φ (pre φ (unpack L q) (x a) s i) :=
    congrArg φ (trace_execution L x h q s hs a i).1
  have hD (s : ℕ) (hs : s ≤ L) (i : Fin n) :
      (adjSignal h x s hs a).val (row i) = delta φ Dφ (unpack L q) (x a) (L - s) i :=
    (trace_execution L x h q s hs a i).2
  rcases p with ⟨i, j⟩ | (⟨s, i, j⟩ | (⟨s, i⟩ | i))
  · change ((backwardPass (L := L) h x).vector a ⟨j.val, by change _ < seeds L d; unfold seeds; omega⟩).val (row i) / Real.sqrt n = _
    simp only [backwardPass, dif_pos j.isLt]
    change (adjSignal h x 0 (Nat.zero_le L) a).val (row i) * (x a j / Real.sqrt d) / Real.sqrt n = _
    rw [hD]
    simp only [gradientSlot, Nat.sub_zero]
    ring
  · change (∑ t : Fin L, if t = s then (adjSignal h x (t.val + 1) t.isLt a).val (row i) *
        (actSignal h x t (Nat.le_of_lt t.isLt) a).val (row j) else 0) / (Real.sqrt n * Real.sqrt n) = _
    simp only [Finset.sum_ite_eq', Finset.mem_univ, if_true, hA, hD, gradientSlot, div_mul_div_comm]
  · have hlo : ¬ d + s.val < d := by omega
    have hhi : d + s.val < d + L + 1 := by
      have := s.isLt
      omega
    change ((backwardPass (L := L) h x).vector a ⟨d + s.val, by change _ < seeds L d; unfold seeds; omega⟩).val (row i) / Real.sqrt n = _
    simp only [backwardPass, dif_neg hlo, dif_pos hhi, Nat.add_sub_cancel_left, hD, gradientSlot]
  · have hlo : ¬ d + L + 1 < d := by omega
    change ((backwardPass (L := L) h x).vector a (Fin.last (d + L + 1))).val (row i) / Real.sqrt n = _
    simp only [backwardPass, Fin.val_last, dif_neg hlo, dif_neg (lt_irrefl _), hA, gradientSlot]

/-- The BP-like population contraction is the limit of the executed MLP Jacobian on every trace coupling. -/
theorem mlp_trace_ntk_at_init {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω)
    (q : ∀ n, Ω → Draw L (seeds L d) n) (hq : GaussianDraws (fun _ => ν) 0 1 q) :
    ∀ᵐ ω ∂ν, ∀ a a', Tendsto
      (fun n => tangentKernel (output φ) (unpack L (q n ω)) (x a) (x a')) atTop
      (𝓝 (contraction (backwardPass (L := L) h x) (limitPair (trace L x h)) a a')) := by
  apply network_ntk_at_init (trace L x h) (backwardPass (L := L) h x) (trace_backprop L x h)
    (fun t _ => (gate_regular L x h t).1.2) ν q hq (blockIndex (L := L) (d := d))
    (fun _ w a => output φ w (x a)) (fun n ω => unpack L (q n ω))
  intro n
  have hq' : MeasurePreserving (q n) ν (IV.ivLaw L n (0 : Fin (seeds L d) → ℝ) 1) :=
    ⟨hq.measurable n, hq.law n⟩
  have hm := (unpack_law (d := d) L n).comp hq'
  have H := gradient_coordinates_ae (L := L) h x n
  rw [← hm.map_eq] at H
  filter_upwards [ae_of_ae_map hm.measurable.aemeasurable H] with ω hω
  intro a
  have hc : (fun p => coordinate (trace L x h) (backwardPass (L := L) h x) (q n ω) a (blockIndex n p)) =
      gradientSlot φ Dφ (unpack L (q n ω)) (x a) := funext (coordinate_slot h x (q n ω) a)
  convert hω a using 1 <;> first | rfl | exact hc

/-- The certified tape contraction is the corrected recursion of `eq:MLPNTKDecompLimit` [M:262-272]. -/
theorem contraction_eq_kernel (a a' : Fin b) :
    contraction (backwardPass (L := L) h x) (limitPair (trace L x h)) a a' = kernel φ Dφ x L a a' := by
  let μ := fun n => IV.ivLaw L n (0 : Fin (seeds L d) → ℝ) 1
  let q := fun n (ω : ∀ n, Draw L (seeds L d) n) => ω n
  have hq : GaussianDraws (fun _ => Measure.infinitePi μ) 0 1 q :=
    ⟨Matrix.PosSemidef.one, fun n => measurable_pi_apply n,
      fun n => (measurePreserving_eval_infinitePi μ n).map_eq⟩
  have hu (n : ℕ) := (unpack_law (d := d) L n).comp (measurePreserving_eval_infinitePi μ n)
  obtain ⟨ω, h₁, h₂⟩ := ((mlp_trace_ntk_at_init h x _ q hq).and (mlp_ntk_at_init h x _
    (fun n ω => unpack L (q n ω)) (fun n => (hu n).measurable) (fun n => (hu n).map_eq))).exists
  exact tendsto_nhds_unique (h₁ a a') (h₂ a a')

end TensorEngine.TPCor.NTK.MLP
