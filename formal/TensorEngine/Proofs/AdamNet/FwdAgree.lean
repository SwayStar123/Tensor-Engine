/- A forward network and a hand-written network agree on the forward instructions (`FNet.pass_fw`): if `ι` renames
   the forward tags into the other network, its instruction at `ι a` is a's forward instruction, the
   generated network's matrix-use outputs, moments and rows at `fw a` are the other network's at `ι a`. -/
import TensorEngine.Proofs.AdamNet.FwdReg

noncomputable section

namespace TensorEngine.Programs.AdamNet

variable {Tag Tag' Mat Vec G G' : Type}

/-- The instruction with forward tags read through f. -/
def FIns.toIns (f : Tag → G) : FIns Tag Mat Vec → Ins G Mat Vec
  | .fwd k e => .fwd k (e.toRE f)
  | .row e => .row (e.toRE f)
  | .mom e e' => .mom (e.toRE f) (e'.toRE f)

lemma FE.eval_toRE_congr {P : Tag → Prop} {f : Tag → G} {f' : Tag → G'} {u m : G → ℝ} {u' m' : G' → ℝ}
    (w : Vec → ℝ) (hu : ∀ b, P b → u (f b) = u' (f' b)) (hm : ∀ b, P b → m (f b) = m' (f' b)) :
    ∀ e : FE Tag Vec, e.Reads P → (e.toRE f).eval u m w = (e.toRE f').eval u' m' w
  | .row a, h => hu a h
  | .vpar _, _ => rfl
  | .cst _, _ => rfl
  | .sum es, h => Finset.sum_congr rfl fun i _ => eval_toRE_congr w hu hm (es i) (h i)
  | .scl σ _ ms e, h => by
      simp only [FE.toRE, RE.eval, Function.comp_apply, eval_toRE_congr w hu hm e h.2,
        funext fun j => hm (ms j) (h.1 j)]
  | .lip g _ e, h => by simp only [FE.toRE, RE.eval, eval_toRE_congr w hu hm e h]
  | .vmul v e, h => by simp only [FE.toRE, RE.eval, eval_toRE_congr w hu hm e h]

lemma Net.reW_eq [Fintype Tag] (net : Net Tag Mat Vec) {n : ℕ} (W : Mat → Fin n → Fin n → ℝ) (w : Vec → Fin n → ℝ)
    (e : RE Tag Vec) (i : Fin n) :
    net.reW W w e i = e.eval (fun b => net.reW W w (.row b) i) (net.momW W w) (fun v => w v i) := rfl

namespace FNet

variable [Fintype Tag] [DecidableEq Tag] [DecidableEq Vec] [DecidableEq Mat] [Fintype Tag']
  (F : FNet Tag Mat Vec) (T : Net Tag' Mat Vec) (ι : Tag → Tag')

lemma ins_fw (a : Tag) : F.net.ins (F.fw a) = (F.ins a).toIns F.fw := by
  rcases hi : F.ins a with ⟨k, e⟩ | e | ⟨e, e'⟩ <;> simp only [net, fw, gins, hi, FIns.toIns]

variable {F T ι}

/-- The generated network's matrix-use output, moment and row at `fw a` are the other network's at `ι a`. -/
theorem pass_fw (hins : ∀ a, T.ins (ι a) = (F.ins a).toIns ι) (hF : F.WF)
    (hT : T.WF) {n : ℕ} (W : Mat → Fin n → Fin n → ℝ) (w : Vec → Fin n → ℝ) (a : Tag) :
    F.net.pass W w (F.fw a) = T.pass W w (ι a) ∧ ∀ i, F.net.reW W w (.row (F.fw a)) i = T.reW W w (.row (ι a)) i := by
  have hG := F.net_wf hF
  induction h : F.N.rk a using Nat.strong_induction_on generalizing a with
  | _ r ih =>
  have E : ∀ e : FE Tag Vec, e.Reads (fun b => F.N.rk b < F.N.rk a) →
      ∀ i, F.net.reW W w (e.toRE F.fw) i = T.reW W w (e.toRE ι) i := fun e he i =>
    (Net.reW_eq _ _ _ _ _).trans <| (FE.eval_toRE_congr (u := fun g => F.net.reW W w (.row g) i) (m := F.net.momW W w)
      (u' := fun g => T.reW W w (.row g) i) (m' := T.momW W w) (fun v => w v i)
      (fun b hb => (ih _ (h ▸ hb) b rfl).2 i) (fun b hb => congrArg Prod.snd (ih _ (h ▸ hb) b rfl).1) e he).trans
      (Net.reW_eq _ _ _ _ _).symm
  have hR := hF a
  have hi := hins a
  have hg := F.ins_fw a
  rcases hf : F.ins a with ⟨k, e⟩ | e | ⟨e, e'⟩
  · rw [hf] at hR hi hg
    simp only [FIns.Reads, FIns.toIns] at hR hi hg
    refine ⟨?_, fun i => ?_⟩
    · rw [Net.pass_fwd hG W w hg, Net.pass_fwd hT W w hi]
      exact congrArg (fun x => (Ops.linear (1 / Real.sqrt n) (W k) x, (0 : ℝ))) (funext (E e hR))
    · rw [Net.reW_row_fwd W w hG hg, Net.reW_row_fwd W w hT hi]
      rw [funext (E e hR)]
  · rw [hf] at hR hi hg
    simp only [FIns.Reads, FIns.toIns] at hR hi hg
    exact ⟨by rw [Net.pass_row W w hg, Net.pass_row W w hi], fun i => by
      rw [Net.reW_row_row W w hG hg, Net.reW_row_row W w hT hi, E e hR i]⟩
  · rw [hf] at hR hi hg
    simp only [FIns.Reads, FIns.toIns] at hR hi hg
    refine ⟨?_, fun i => ?_⟩
    · rw [Net.pass_mom hG W w hg, Net.pass_mom hT W w hi]
      rw [funext (E e hR.1), funext (E e' hR.2)]
    · show F.net.rowVal _ _ _ _ = T.rowVal _ _ _ _
      rw [Net.rowVal_of_mom hg, Net.rowVal_of_mom hi]

end FNet

end TensorEngine.Programs.AdamNet
