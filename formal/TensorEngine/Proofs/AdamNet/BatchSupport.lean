/- The limit decoder uses the same selector as the finite run. This is
   needed for positivity: a register is deliberately *not* retained. -/
import TensorEngine.Proofs.AdamNet.BatchLimit
import TensorEngine.Proofs.TrainedSupport.ScheduledGain

noncomputable section

namespace TensorEngine.Programs.AdamNet.Batch

variable {T : ℕ} {Tag Mat Vec : Type} [Fintype Tag] [Fintype Mat] [Fintype Vec]
  (B : Batch T Tag Mat Vec) (s : Schedule Mat Vec)

omit [Fintype Mat] in
private theorem reg (x : Net.Tape) (t : ℕ) (d : Time T) :
    B.union.vecW (clocks s T) x (.inr d) t = if t ≤ d.val then 1 else 0 := by
  let c := (clocks s T).vec (.inr d)
  let a := B.union.acfg (B.union.veps (.inr d))
  have hz : B.union.gradW (clocks s T) x x (B.union.vgrad (.inr d)) = fun _ => 0 :=
    funext fun _ => Finset.sum_eq_zero fun i _ => Fin.elim0 i
  have off : c.offset 1 a (fun _ => 0) t = 0 := by
    induction t <;> simp [Clock.offset, *, AdamMlp.adS_zero_hist]
  rw [Net.vecW_eq, hz]
  change c.retain 1 t * 1 - 1 * c.offset 1 a (fun _ => 0) t = _
  rw [off, mul_zero, sub_zero, mul_one]
  clear off
  induction t with
  | zero => simp [Clock.retain]
  | succ t ih =>
    rw [Clock.retain, ih]
    simp only [Clock.keep, c, clocks, Sum.elim_inr, one_mul]
    split_ifs <;> first | omega | norm_num

theorem vgrad_limit (v : Vec) {t : ℕ} (ht : t ≤ T) (ξ : B.union.Noise T) :
    B.union.vgradW (clocks s T) T (.inl v) t ξ =
      ∑ i, B.limitW s t (((B.panel (index T t)).vgrad v).l i) ξ *
        B.limitW s t (((B.panel (index T t)).vgrad v).r i) ξ := by
  let g := fun d => (B.panel d).vgrad v
  let d := index T t
  let x := B.union.limitTape (clocks s T) T ξ
  let R := B.union.readW (clocks s T) x t
  let f (z : Σ a, Fin (g a).P) :=
    R ((mask z.1).prod (copy z.1 ((g z.1).l z.2))) * R (copy z.1 ((g z.1).r z.2))
  have hm (a : Time T) (e : Row T Tag Vec) :
      R ((mask a).prod e) = (if a.val = t then 1 else 0) * R e := by
    unfold R Net.readW Net.ev
    rw [RE.eval_prod, mask_eval _ t _ _ _ (B.reg s x t)]
  change (∑ p, f (slots g p)) = _
  rw [(slots g).sum_comp f, Fintype.sum_sigma, Finset.sum_eq_single d]
  · refine Finset.sum_congr rfl fun p _ => ?_
    have he : d.val = t := min_eq_left ht
    dsimp only [f]
    rw [hm, ite_eq_left he, one_mul]
    rfl
  · intro a _ hne
    have hn : a.val ≠ t := fun e => hne (Fin.ext (e.trans (min_eq_left ht).symm))
    exact Finset.sum_eq_zero fun p _ => by simp only [f, hm, hn, ↓reduceIte, zero_mul]
  · simp

#print axioms vgrad_limit

end TensorEngine.Programs.AdamNet.Batch
