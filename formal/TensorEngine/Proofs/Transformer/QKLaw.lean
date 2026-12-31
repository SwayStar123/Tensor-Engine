/- (G3) `QKStep1Statement` under the network's own iid law: the program-array limits of `transformer_adam_qk_step1`
   (W_Q / W_K do not move, the scores vanish, the attention is causal-uniform at step 1) transfer to `law c` by the
   law transport of `Law.lean`. The step-0 weights of `exRun` are `W0`, so the network's own update from step 0 to 1
   is `own1`. -/
import TensorEngine.Proofs.Transformer.Limit
import TensorEngine.Proofs.Transformer.QK

open Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet InProb

variable {c : Cfg}

/-- The network's step-0 → 1 own update of a matrix is `own1` at its input row. -/
lemma ms_own_one {T : ℕ} (m : Mat c.L c.H) (p : Fin c.S) {n : ℕ} (Ws : Idx ((tfF c).net.nMat T) n → ℝ) :
    Stab.ms ((runW c T Ws 0).own (runW c T Ws 1) (.mat m) p) = Stab.ms (own1 c T m (matInRE m p) Ws) :=
  own_mat_eq Ws 0 m p

/-- **(G3) W_Q, W_K and the attention pattern do not move at step 1.** -/
theorem transformer_adam_qk_step1_law : QKStep1Statement := by
  intro c hc l h
  have h1 := transformer_adam_qk_step1 hc (le_refl 1) l h
  have hown : ∀ m : Mat c.L c.H, (∀ p, matInRE m p = .row ((tfF c).fw (.a l p))) →
      CvP (matsLaw ((tfF c).net.nMat 1)) (fun _ Ws => ∑ p, Stab.ms (own1 c 1 m (.row ((tfF c).fw (.a l p))) Ws)) 0 →
      CvP (law c) (ownMs c (.mat m) 0) 0 := fun m hm hz =>
    cvP_of_toConst c 1 (Φ := fun n Ws => ∑ p, Stab.ms ((runW c 1 Ws 0).own (runW c 1 Ws 1) (.mat m) p))
      (fun n => Finset.measurable_sum _ fun p _ => measurable_own hc (.mat m) p n (T := 1) (t := 0))
      (fun _ _ => rfl) (CvP.congr_pos (fun _ _ Ws => sum_congr rfl fun p _ => by
        rw [ms_own_one, hm p]) hz)
  refine ⟨hown _ (fun _ => rfl) h1.1, hown _ (fun _ => rfl) h1.2.1, fun p q => ⟨?_, ?_⟩⟩
  · exact cvP_of_toConst c 1 (obs_sc hc (T := 1) (t := 1) l h p q).1 (fun _ _ => rfl)
      (CvP.congr_pos (fun _ _ Ws => (transformer_adam_executed c 1 Ws).2.2.1 l h p q) (h1.2.2 p q).1)
  · exact cvP_of_toConst c 1 (obs_P hc (T := 1) (t := 1) l h p q).1 (fun _ _ => rfl)
      (CvP.congr_pos (fun _ _ Ws => (transformer_adam_executed c 1 Ws).2.2.2.1 l h p q) (h1.2.2 p q).2)

end TensorEngine.Programs.Transformer
