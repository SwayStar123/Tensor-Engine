-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.PivotGaussian
import TensorEngine.Proofs.RankFree.PivotPerturb

open MeasureTheory
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

lemma zdot_single_pivot (S : Set ℕ) {k t : ℕ} (hk : k < K) (h : P.Mixed S)
    (hp : P.prefix .fast S k) (hs : P.SinglePivot S t k) :
    ∀ r > 0, Mode.fast.bdd fun n W => mom (2 * r) (NoRank.zdot P.mat P.tr P.input n K W k t) := by
  intro r hr
  have ht := hs.opposite.1
  have hj := substituted_input_omits P hk h hs
  have hd := projection_data_omits P ht (input_measurable P S h)
  have ha := independent_part_bdd P ht hr (substituted_input_ms P hk h hp hs)
    (fun n hn => independent_part_tail P ht hr hn (hj n) (hd n).1 (hd n).2.1 (hd n).2.2)
  have hb := perturb_part_bdd P hk hr h hp hs (fun _ => substituted_gate_reads P ht)
  exact zdot_of_resampled_parts P hk ht hr (input_measurable P S h) ha hb

end TensorEngine.Programs.RankFree
