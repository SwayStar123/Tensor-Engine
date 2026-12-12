/- The transformer of `Transformer/Net.lean` as an AdamNet program: its vector parameters (`Vec`), the forward
   instruction labels (`FTag`) and their numbering by dependency rank (`fnumbering`). The backward rows are the
   generated adjoints of `Fwd.lean`.

   Labels per layer l, head h, positions p, r and output o: the stream `x l p` and its mean square `msx`; per layer the
   norm output `a`, the uses `q` `k` `v`, the score moments `s`, the head output `A`, the use `o`, the mid stream `y`
   (`msy`), the norm output `b`, the uses `hid` `dn`; then `z` and the output moments `f`. Ranks: block l at
   12 l + (0..11), top at 12 L + (2, 3); the numbering is (rank, injective encoding) (`AttnNet.Numbering.ofKey`). -/
import TensorEngine.Proofs.AttentionLimit.Classes

open Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

/-- The simp set unfolding the transformer's forward instruction table and its expression builders. -/
register_simp_attr tf_ins

/-- Run `t` on every case of the forward tag `a`, splitting the stream `x` at its input layer. -/
scoped macro "ftag_cases " a:ident " => " t:tacticSeq : tactic => `(tactic| (
  cases $a:ident with
  | x l p => cases l using Fin.cases <;> ($t)
  | _ => $t))

/-- The vector parameters: embedding column a (E e_a), readout row o, the attention / MLP norm gain of layer l and
    the final norm gain. -/
inductive Vec (L d O : ℕ) : Type
  | emb (a : Fin d)
  | rd (o : Fin O)
  | gA (l : Fin L)
  | gM (l : Fin L)
  | gF
  deriving DecidableEq, Fintype

set_option synthInstance.maxSize 4096 in -- the derived Fintype of this many-constructor sum exceeds the default limits
set_option synthInstance.maxHeartbeats 200000 in
/-- The forward instruction labels. -/
inductive FTag (L H S O : ℕ) : Type
  | x (l : Fin (L + 1)) (p : Fin S)
  | msx (l : Fin (L + 1)) (p : Fin S)
  | a (l : Fin L) (p : Fin S)
  | q (l : Fin L) (h : Fin H) (p : Fin S)
  | k (l : Fin L) (h : Fin H) (p : Fin S)
  | v (l : Fin L) (h : Fin H) (p : Fin S)
  | s (l : Fin L) (h : Fin H) (p r : Fin S)
  | A (l : Fin L) (h : Fin H) (p : Fin S)
  | o (l : Fin L) (h : Fin H) (p : Fin S)
  | y (l : Fin L) (p : Fin S)
  | msy (l : Fin L) (p : Fin S)
  | b (l : Fin L) (p : Fin S)
  | hid (l : Fin L) (p : Fin S)
  | dn (l : Fin L) (p : Fin S)
  | z (p : Fin S)
  | f (p : Fin S) (o : Fin O)
  deriving DecidableEq, Fintype

namespace FTag

variable {L H S O : ℕ}

/-- The dependency rank: forward block l at 12 l + (0..11), the top at 12 L + (2, 3). -/
def rk : FTag L H S O → ℕ
  | x l _ => 12 * l
  | msx l _ => 12 * l + 1
  | a l _ => 12 * l + 2
  | q l _ _ => 12 * l + 3
  | k l _ _ => 12 * l + 3
  | v l _ _ => 12 * l + 3
  | s l _ _ _ => 12 * l + 4
  | A l _ _ => 12 * l + 5
  | o l _ _ => 12 * l + 6
  | y l _ => 12 * l + 7
  | msy l _ => 12 * l + 8
  | b l _ => 12 * l + 9
  | hid l _ => 12 * l + 10
  | dn l _ => 12 * l + 11
  | z _ => 12 * L + 2
  | f _ _ => 12 * L + 3

/-- An injective encoding (the tie-break within a rank). -/
def enc (a : FTag L H S O) : ℕ := Fintype.equivFin (FTag L H S O) a

lemma enc_inj : Function.Injective (enc (L := L) (H := H) (S := S) (O := O)) :=
  Fin.val_injective.comp (Fintype.equivFin _).injective

/-- A sum over all tags is the sum over the constructors. -/
lemma sum_univ {M : Type} [AddCommMonoid M] (g : FTag L H S O → M) : ∑ t, g t =
    (∑ l, ∑ p, g (x l p)) + ((∑ l, ∑ p, g (msx l p)) + ((∑ l, ∑ p, g (a l p)) +
    ((∑ l, ∑ h, ∑ p, g (q l h p)) + ((∑ l, ∑ h, ∑ p, g (k l h p)) + ((∑ l, ∑ h, ∑ p, g (v l h p)) +
    ((∑ l, ∑ h, ∑ p, ∑ r, g (s l h p r)) + ((∑ l, ∑ h, ∑ p, g (A l h p)) + ((∑ l, ∑ h, ∑ p, g (o l h p)) +
    ((∑ l, ∑ p, g (y l p)) + ((∑ l, ∑ p, g (msy l p)) + ((∑ l, ∑ p, g (b l p)) + ((∑ l, ∑ p, g (hid l p)) +
    ((∑ l, ∑ p, g (dn l p)) + ((∑ p, g (z p)) + ∑ p, ∑ u, g (f p u))))))))))))))) := by
  simp only [Finset.univ, Fintype.elems, Finset.sum_map, Finset.sum_disjSum, Finset.sum_sigma']
  rfl

/-- `sum_univ` with the stream x split into its input x 0 and its block outputs x (l + 1). -/
lemma sum_univ_succ {M : Type} [AddCommMonoid M] (g : FTag L H S O → M) : ∑ t, g t =
    (∑ p, g (x 0 p)) + ((∑ l : Fin L, ∑ p, g (x l.succ p)) + ((∑ l, ∑ p, g (msx l p)) + ((∑ l, ∑ p, g (a l p)) +
    ((∑ l, ∑ h, ∑ p, g (q l h p)) + ((∑ l, ∑ h, ∑ p, g (k l h p)) + ((∑ l, ∑ h, ∑ p, g (v l h p)) +
    ((∑ l, ∑ h, ∑ p, ∑ r, g (s l h p r)) + ((∑ l, ∑ h, ∑ p, g (A l h p)) + ((∑ l, ∑ h, ∑ p, g (o l h p)) +
    ((∑ l, ∑ p, g (y l p)) + ((∑ l, ∑ p, g (msy l p)) + ((∑ l, ∑ p, g (b l p)) + ((∑ l, ∑ p, g (hid l p)) +
    ((∑ l, ∑ p, g (dn l p)) + ((∑ p, g (z p)) + ∑ p, ∑ u, g (f p u)))))))))))))))) := by
  rw [sum_univ, Fin.sum_univ_succ (f := fun l => ∑ p, g (x l p))]
  simp only [add_assoc]

end FTag

/-- The numbering of the forward instructions by (rank, encoding). -/
def fnumbering (L H S O : ℕ) : AttnNet.Numbering (FTag L H S O) :=
  AttnNet.Numbering.ofKey FTag.rk FTag.enc_inj

@[simp] lemma fnumbering_rk (L H S O : ℕ) : (fnumbering L H S O).rk = FTag.rk := rfl

end TensorEngine.Programs.Transformer
