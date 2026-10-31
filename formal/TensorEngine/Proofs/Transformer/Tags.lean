/- The transformer of `Transformer/Net.lean` as an AdamNet program (`Transformer/Spec.lean`): its vector parameters
   (`Vec`), its instruction labels (`Tag`) and their numbering by dependency rank (`numbering`).

   Labels per layer l, head h, positions p, r and output o; backward rows are n times the network's loss gradients.
   * Forward: the stream `x l p` (l ≤ L) and its mean square `msx`; per layer the attention norm output `a`, the uses
     `q`, `k`, `v` (W e/√n), the score moments `s l h p r` = ⟨q_p, k_r⟩_n, the head output `A`, the use `o` of W_O, the
     mid stream `y`, its mean square `msy`, the MLP norm output `b`, the uses `hid` (W_up) and `dn` (W_down on act(hid));
     then the final norm output `z` and the output moments `f p o` = ⟨R_o, z_p⟩_n.
   * Backward: `dz` (at z), the final norm's radial moment `rF`, the stream gradients `dx l p` (l ≤ L); per layer the
     transposed uses `dd` (W_down), `db` (W_up), `dA` (W_O), `bq`, `bk`, `bv` (W_Q, W_K, W_V), the rows `dh` (at hid),
     `dy`, `dv`, `dq`, `dk`, `da`, the moments `dP l h p r` = ⟨dA_p, v_r⟩_n and the radial moments `rM`, `rA` of the
     MLP / attention norm backward.
   Ranks: the forward block l at 12 l + (0..11), the top at 12 L + (0..6), the backward block l at `bw L l` + (0..12),
   blocks in reverse order. The numbering is (rank, any injective encoding) (`AttnNet.Numbering.ofKey`). -/
import TensorEngine.Proofs.AttentionLimit.Classes

noncomputable section

namespace TensorEngine.Programs.Transformer

/-- The vector parameters: embedding column a (E e_a), readout row o, the attention / MLP norm gain of layer l and
    the final norm gain. -/
inductive Vec (L d O : ℕ) : Type
  | emb (a : Fin d)
  | rd (o : Fin O)
  | gA (l : Fin L)
  | gM (l : Fin L)
  | gF
  deriving DecidableEq, Fintype

set_option synthInstance.maxSize 4096 in
set_option synthInstance.maxHeartbeats 200000 in
/-- The instruction labels (see the module docstring). -/
inductive Tag (L H S O : ℕ) : Type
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
  | dz (p : Fin S)
  | rF (p : Fin S)
  | dx (l : Fin (L + 1)) (p : Fin S)
  | dd (l : Fin L) (p : Fin S)
  | dh (l : Fin L) (p : Fin S)
  | db (l : Fin L) (p : Fin S)
  | rM (l : Fin L) (p : Fin S)
  | dy (l : Fin L) (p : Fin S)
  | dA (l : Fin L) (h : Fin H) (p : Fin S)
  | dP (l : Fin L) (h : Fin H) (p r : Fin S)
  | dv (l : Fin L) (h : Fin H) (p : Fin S)
  | dq (l : Fin L) (h : Fin H) (p : Fin S)
  | dk (l : Fin L) (h : Fin H) (p : Fin S)
  | bq (l : Fin L) (h : Fin H) (p : Fin S)
  | bk (l : Fin L) (h : Fin H) (p : Fin S)
  | bv (l : Fin L) (h : Fin H) (p : Fin S)
  | da (l : Fin L) (p : Fin S)
  | rA (l : Fin L) (p : Fin S)
  deriving DecidableEq, Fintype

namespace Tag

variable {L H S O : ℕ}

/-- The first rank of layer l's backward block. -/
def bw (L l : ℕ) : ℕ := 12 * L + 7 + 13 * (L - 1 - l)

/-- The dependency rank. -/
def rk : Tag L H S O → ℕ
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
  | dz _ => 12 * L + 4
  | rF _ => 12 * L + 5
  | dx l _ => if (l : ℕ) < L then bw L l + 12 else 12 * L + 6
  | dd l _ => bw L l
  | dh l _ => bw L l + 1
  | db l _ => bw L l + 2
  | rM l _ => bw L l + 3
  | dy l _ => bw L l + 4
  | dA l _ _ => bw L l + 5
  | dP l _ _ _ => bw L l + 6
  | dv l _ _ => bw L l + 7
  | dq l _ _ => bw L l + 8
  | dk l _ _ => bw L l + 8
  | bq l _ _ => bw L l + 9
  | bk l _ _ => bw L l + 9
  | bv l _ _ => bw L l + 9
  | da l _ => bw L l + 10
  | rA l _ => bw L l + 11

/-- An injective encoding (the tie-break within a rank). -/
def enc (a : Tag L H S O) : ℕ := Fintype.equivFin (Tag L H S O) a

lemma enc_inj : Function.Injective (enc (L := L) (H := H) (S := S) (O := O)) :=
  Fin.val_injective.comp (Fintype.equivFin _).injective

end Tag

/-- The numbering of the instructions by (rank, encoding). -/
def numbering (L H S O : ℕ) : AttnNet.Numbering (Tag L H S O) := AttnNet.Numbering.ofKey Tag.rk Tag.enc_inj

@[simp] lemma numbering_rk (L H S O : ℕ) : (numbering L H S O).rk = Tag.rk := rfl

end TensorEngine.Programs.Transformer
