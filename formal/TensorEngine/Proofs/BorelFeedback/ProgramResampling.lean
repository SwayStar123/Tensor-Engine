-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.ProgramMeasurability
import TensorEngine.Proofs.BorelFeedback.Stage
import TensorEngine.Proofs.Programs.General.X.LawG

open MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K : ℕ} {P : Program M L}

/-- Clipping the unused tail leaves all inputs read by a prefix step unchanged. -/
lemma xin_clippedInput (P : Program M L) {K n k : ℕ} (hk : k < K) (G : Fin n → Row k) :
    GenX.xin (clippedInput P K) G = GenX.xin P.X G := by
  funext j
  by_cases hj : j ≤ k
  · simp [GenX.xin, hj, clippedInput, hj.trans_lt hk]
  · simp [GenX.xin, hj]

/-- The answer-to-row map only reads the executed portion of the input stream. -/
lemma Fprog_clippedInput (P : Program M L) (K n k : ℕ) (hk : k ≤ K)
    (E : Fin n → Row k) :
    GenX.Fprog P.mat P.tr (clippedInput P K) k E = GenX.Fprog P.mat P.tr P.X k E := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have hk' : k < K := hk
    have hGram (G : Fin n → Row k) :
        GenX.empGram (clippedInput P K) G = GenX.empGram P.X G := by
      unfold GenX.empGram
      rw [xin_clippedInput P hk' G]
    simp only [GenX.Fprog, ih hk'.le, GenX.newCoord, GenX.gam, hGram, GenX.qd, xin_clippedInput P hk']

/-- Clipping does not change the sequential simulated answers through the finite prefix. -/
lemma ansS_clippedInput (P : Program M L) (K n k : ℕ) (hk : k ≤ K)
    (E : Fin n → Row k) :
    GenX.ansS P.mat P.tr (clippedInput P K) k E = GenX.ansS P.mat P.tr P.X k E := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have hk' : k < K := hk
    simp only [GenX.ansS, ih hk'.le, Fprog_clippedInput P K n k hk'.le,
      GenX.ansStepS, GenX.projOut, GenX.qd, xin_clippedInput P hk']

/-- The resampled prefix is insensitive to instructions after the cutoff. -/
lemma resampled_clippedInput (P : Program M L) (K n k : ℕ) (hk : k ≤ K) :
    GenX.resGen P.mat P.tr (clippedInput P K) (n := n) k = P.resampled := by
  funext E
  simp only [Program.resampled, GenX.resGen, ansS_clippedInput P K n k hk,
    Fprog_clippedInput P K n k hk]

lemma measurable_run_before (h : Standing P K) (n k : ℕ) (hk : k ≤ K) :
    Measurable (P.run n k) := by
  rw [← run_clippedInput P K n k hk]
  have hf : (fun W => GenX.Fprog P.mat P.tr (clippedInput P K) k
      (GenX.ansR P.mat P.tr (clippedInput P K) k W)) = GenX.gvarsT P.mat P.tr (clippedInput P K) n k :=
    funext fun W => (GenX.gvarsT_eq_Fprog P.mat P.tr (clippedInput P K) W k).1.symm
  rw [← hf]
  exact (GenX.measurable_Fprog P.mat P.tr _ (measurable_clippedInput h) k).comp
    (GenX.measurable_ansR P.mat P.tr _ (measurable_clippedInput h) k)

lemma measurable_resampled_before (h : Standing P K) (n k : ℕ) (hk : k ≤ K) :
    Measurable (P.resampled (n := n) (k := k)) := by
  rw [← resampled_clippedInput P K n k hk]
  exact GenX.measurable_resGen P.mat P.tr _ (measurable_clippedInput h) k

/-- Apply the existing exact all-orientation resampling law to the clipped Borel program. -/
lemma run_resampled_law (h : Standing P K) (n k : ℕ) (hk : k ≤ K) :
    (matsLaw M n).map (P.run n k) = (Limits.weightLaw n k).map P.resampled := by
  rw [← run_clippedInput P K n k hk, ← resampled_clippedInput P K n k hk]
  exact GenX.resampleGen_law P.mat P.tr _ (measurable_clippedInput h) k

end TensorEngine.BorelFeedback
