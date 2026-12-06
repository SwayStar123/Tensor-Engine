/- Exact signed-batch deduplication for the executed MLP, independent of the optimizer or its limit theorem. -/
import TensorEngine.Proofs.BatchLimit.Sample
import TensorEngine.Proofs.Programs.Signs
import TensorEngine.Proofs.Programs.UpdateMap

noncomputable section

namespace TensorEngine.BatchLimit

/-- Adding sample columns increases the size of the blocked program. -/
lemma train_blocks_mono (T : ℕ) {stride P P' : ℕ} (h : P ≤ P') :
    (stride * (T * P) + 3) * (T * P + P) ≤ (stride * (T * P') + 3) * (T * P' + P') := by
  have ht := Nat.mul_le_mul_left T h
  gcongr

namespace SignedBatch

/-- A causal update of the batch-mean gradients has the same trajectory on signed and aggregated inputs. -/
theorem run_eq {S : Type*} {n d B B' : ℕ} {act dact : ℝ → ℝ} {σ : ℕ → ℕ} {s : ℕ → ℝ}
    {dl dl' : ℕ → ℝ → ℝ} {xs xs' : ℕ → Fin d → ℝ} (h : SignedBatch act dact B B' σ s dl dl' xs xs')
    (hB : 0 < B) (hB' : 0 < B') (weights : S → Weights n d) (step : ℕ → S → Weights n d → S)
    {r r' : ℕ → S} (h0 : r 0 = r' 0)
    (hr : ∀ t, r (t + 1) = step t (r t)
      (meanGrads act dact B xs dl (weights (r t)).2.1 (weights (r t)).1 (weights (r t)).2.2))
    (hr' : ∀ t, r' (t + 1) = step t (r' t)
      (meanGrads act dact B' xs' dl' (weights (r' t)).2.1 (weights (r' t)).1 (weights (r' t)).2.2))
    (t : ℕ) : r t = r' t :=
  Programs.causal_run_eq step (fun x => h.meanGrads_eq (weights x).2.1 (weights x).1 (weights x).2.2 hB hB') h0 hr hr' t

open Programs Programs.GenX Finset

/-- Consistent signed logistic labels aggregate to logistic derivatives weighted by the normalized multiplicities. -/
theorem tanh_weighted {d B B' : ℕ} {σ mult : ℕ → ℕ} {s ys κ : ℕ → ℝ} (xs : ℕ → Fin d → ℝ)
    (hmap : ∀ b < B, σ b < B') (hsgn : ∀ b < B, s b = 1 ∨ s b = -1 ∨ s b = 0)
    (hκ : ∀ b < B, s b ≠ 0 → s b * ys b = κ (σ b))
    (hfiber : ∀ u < B', ((range B).filter fun b => σ b = u ∧ s b ≠ 0).card = mult u) :
    SignedBatch Real.tanh (fun x => 1 - Real.tanh x ^ 2) B B' σ s (fun b => ylogistic (ys b))
      (fun u f => (B' : ℝ) * mult u / B * ylogistic (κ u) f) (signedInputs σ s xs) xs where
  agg := agg_fibers s _ _ hmap (fun b hb h0 f => by rw [ylogistic_smul, hκ b hb h0]) hfiber
  act_s := fun b hb => tanh_sign (hsgn b hb)
  dact_s := fun b hb => dtanh_sign (hsgn b hb)
  xs := fun _ _ => rfl

end SignedBatch

end TensorEngine.BatchLimit
