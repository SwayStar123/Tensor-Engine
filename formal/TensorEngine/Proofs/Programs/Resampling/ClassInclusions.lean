/- Global class 𝒜 and jointly pseudo-Lipschitz programs satisfy local regularity. -/
import TensorEngine.Proofs.Programs.Degenerate.FrozenLimit
import TensorEngine.Proofs.Programs.Resampling.RowRegularity
import TensorEngine.Proofs.Programs.Resampling.Spec

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {M : ℕ} (p : Spec M) {I : (ℕ → ℝ≥0∞) → Prop}

lemma global_to_local (hA : p.Global) : ClassALoc p := by
  have hpt (a : ℕ) : limPtA p.mat p.tr p.σ p.φ p.ψ p.K a =
      fun ξ => Fin.append (fun b : Fin a => p.mstar b) (p.row a ξ) := by
    funext ξ
    unfold limPtA
    have heq : (fun b : Fin a => pg (p.star a) 4 b b) = fun b : Fin a => p.mstar b :=
      funext fun b => pg_star4_eq p.mat p.tr p.σ p.φ p.ψ b.isLt
    rw [heq] <;> rfl
  have hlocal {a : ℕ} {f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ}
      (hf : Measurable (stacked f)) (h : RegAt (stacked f) (limPtA p.mat p.tr p.σ p.φ p.ψ p.K a)) :
      LocalRegAt f (fun b => p.mstar b) (p.row a) := by
    rw [hpt] at h
    obtain ⟨⟨C, r, hC, hg⟩, hcts⟩ := h
    let c (b : Fin a) := p.mstar b
    let B : ℝ := 2 + ‖c‖
    refine ⟨measurable_of_stacked_joint hf, ?_, 1, one_pos, C * B^r, r, by positivity, ?_⟩
    · have heq : Function.uncurry f =
          stacked f ∘ (fun x : (Fin a → ℝ) × (Fin a → ℝ) => Fin.append x.1 x.2) :=
        funext fun x => (stacked_append f x.1 x.2).symm
      rw [heq]
      filter_upwards [hcts] with ξ hξ
      exact hξ.comp (x := (c, p.row a ξ)) (Fin.continuous_append a a).continuousAt
    · intro m u hm
      change ‖m - c‖ ≤ 1 at hm
      have hn : ‖m‖ ≤ 1 + ‖c‖ := by
        simpa only [sub_add_cancel] using
          (norm_add_le (m - c) c).trans (add_le_add hm le_rfl)
      have hbound : 1 + ‖Fin.append m u‖ ≤ B * (1 + ‖u‖) := by
        dsimp [B]
        nlinarith [norm_append_le m u, norm_nonneg c, norm_nonneg u, mul_nonneg (norm_nonneg c) (norm_nonneg u)]
      calc
        |f m u| = |stacked f (Fin.append m u)| := by rw [stacked_append]
        _ ≤ C * (1 + ‖Fin.append m u‖)^r := hg _
        _ ≤ C * (B * (1 + ‖u‖))^r :=
          mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hbound r) hC
        _ = C * B^r * (1 + ‖u‖)^r := by rw [mul_pow, mul_assoc]
  exact ⟨fun a _ => hA.1 a, fun b _ => hA.2.1 b,
    fun a ha => hlocal (hA.1 a) (hA.2.2.1 a ha),
    fun b hb => hlocal (hA.2.1 b) (hA.2.2.2 b hb)⟩

/-- Programs with jointly pseudo-Lipschitz input and moment maps belong to global class A. -/
theorem classA_of_jointPL {M : ℕ} (p : Spec M) (hφ : JointPL p.φ) (hψ : JointPL p.ψ) :
    p.Global := by
  have reg {f : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (hf : JointPL f) (a : ℕ) :
      Measurable (stacked (f a)) ∧ ∀ pt : (Fin a → ℝ) → Fin (a + a) → ℝ, RegAt (stacked (f a)) pt := by
    obtain ⟨L, q, h⟩ := hf a
    exact ⟨h.continuous.measurable, fun pt => ⟨(PB.of_pl h).2, ae_of_all _ fun _ => h.continuous.continuousAt⟩⟩
  exact ⟨fun a => (reg hφ a).1, fun b => (reg hψ b).1,
    fun a _ => (reg hφ a).2 _, fun b _ => (reg hψ b).2 _⟩

open Finset

/-- Polynomial bounds and measurability are preserved by composition. -/
lemma pb_comp_pb {k d : ℕ} {f : Fin d → (Fin k → ℝ) → ℝ} {g : (Fin d → ℝ) → ℝ}
    (hf : ∀ i, PB (f i)) (hg : PB g) : PB (fun ξ => g (fun i => f i ξ)) := by
  choose hm C q hC hb using hf
  obtain ⟨hg, B, r, hB, hbg⟩ := hg
  let A := ∑ i, C i
  let Q := ∑ i, q i
  have hA : 0 ≤ A := sum_nonneg fun i _ => hC i
  refine ⟨hg.comp (measurable_pi_iff.2 hm), B * (1 + A)^r, Q * r, by positivity, fun ξ => ?_⟩
  have hv : ‖fun i => f i ξ‖ ≤ A * (1 + ‖ξ‖)^Q :=
    (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => by
      rw [Real.norm_eq_abs]
      exact (hb i ξ).trans (bnd_mono ξ (hC i)
        (single_le_sum (f := C) (fun i _ => hC i) (mem_univ i))
        (single_le_sum (f := q) (fun _ _ => Nat.zero_le _) (mem_univ i)))
  have h1 : 1 + ‖fun i => f i ξ‖ ≤ (1 + A) * (1 + ‖ξ‖)^Q := by
    have : (1 : ℝ) ≤ (1 + ‖ξ‖)^Q := one_le_pow₀ (one_le_one_add_norm ξ)
    linarith
  calc
    |g fun i => f i ξ| ≤ B * (1 + ‖fun i => f i ξ‖)^r := hbg _
    _ ≤ B * ((1 + A) * (1 + ‖ξ‖)^Q)^r := by gcongr
    _ = B * (1 + A)^r * (1 + ‖ξ‖)^(Q * r) := by rw [mul_pow, ← pow_mul, mul_assoc]

end TensorEngine.Programs.GenX.ParamControlled
