/- A common sign at initialization for a whole batch of sites. Repetitions
   of a lookup or label need not be deduplicated. Used only to start the
   paired-gain argument; none of these equalities is asserted after updates. -/
import TensorEngine.Proofs.TrainedSupport.Readout

open Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat]
  {net : Net Tag Mat Vec} {T : ℕ} {w : Vec → ℝ} {a : Mat → Bool → ℝ}
  {x : Mat → Bool → net.Noise T} {ξ : net.Noise T}

lemma vec_initial (v : Vec) (ξ : net.Noise T) :
    net.productRow T 0 (.vpar v) ξ = net.initR (net.raw T ξ) v := by
  change net.vparR (net.raw T ξ) (net.regR T ξ) v 0 = _
  rw [vparR_eq]
  simp [accUpd]

lemma Mix.initial {b : Bool} (m : net.Mix b) (h : net.Probe T w a x ξ) :
    m.out T 0 ξ = m.lead 0 (fun k => a k b) (fun k => x k b) := by
  refine sum_congr rfl fun j _ => congrArg (m.coeff j * ·) ?_
  have hi := m.use j
  cases b
  · exact (mat_initial (Or.inl hi) ξ).trans (h.fwd hi (Nat.zero_le T))
  · exact (mat_initial (Or.inr hi) ξ).trans (h.bwd hi (Nat.zero_le T))

lemma Mix.at_key {b : Bool} {m : net.Mix b} (p : m.Pick) {k : Mat}
    (hk : m.key p.i = k) {a : Mat → ℝ} (ha : a k = 1) (hz : ∀ l, l ≠ k → a l = 0)
    (x : Mat → net.Noise T) :
    m.lead 0 a x = m.coeff p.i * net.productRow T 0 (m.input p.i) (x k) := by
  rw [lead, sum_eq_single p.i]
  · rw [hk, ha, one_mul]
  · intro j _ hj
    rw [hz _ (fun h => hj (p.unique j (h.trans hk.symm))), zero_mul, mul_zero]
  · simp

lemma Mix.off {b : Bool} (m : net.Mix b) (h : net.Probe T w 0 x ξ) : m.out T 0 ξ = 0 := by
  simp [m.initial h, lead]

lemma Stream.initial (S : net.Stream) (h : net.Probe T w 0 x ξ) : S.val T 0 ξ = w S.emb := by
  simp only [val, vec_initial, initR, S.free, h.seed, S.writes.off h, add_zero]

lemma Skip.off {v : Vec} {f} (hs : net.Skip T 0 v f)
    (h : net.Probe T w 0 x ξ) (hw : ∀ i, i ≠ v → w i = 0) : f ξ = 0 := by
  induction hs with
  | zero => rfl
  | stream S e => exact (S.initial h).trans (hw _ e)
  | back m _ _ _ => simp only [m.off h, mul_zero]
  | add _ _ h₁ h₂ => simp only [h₁, h₂, add_zero]
  | mul _ _ h₁ => simp only [h₁, mul_zero]

namespace Sites

variable {A : net.Sites T}

lemma norm_first (i : Fin A.n) (h : net.Probe T w 0 x ξ) :
    A.norm 0 i ξ = A.scale 0 i * (A.base * w (A.S i).emb) := by
  simp only [norm, vec_initial, initR, A.init, Stream.initial _ h]

lemma Head.cot_first (H : A.Head) (i : Fin A.n) (v : Fin H.k)
    {f} {α : ℝ} (hs : net.Skip T 0 (H.col v) f)
    (h : net.Probe T w 0 x ξ) (hw : ∀ j, j ≠ H.col v → w j = 0) :
    H.cot i 0 α f ξ = α * (A.base * (H.coeff 0 i v * w (H.col v))) := by
  simp only [cot, pull, hs.off h hw, add_zero, vec_initial, initR, A.init, H.free, h.seed]
  rw [sum_eq_single v]
  · intro j _ hj
    rw [hw _ (H.inj.ne hj), mul_zero]
  · simp

end Sites

end TensorEngine.Programs.AdamNet.Net
