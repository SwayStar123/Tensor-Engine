/- The instruction labels of the multi-head attention program with a trained embedding, and their numbering.

   Network (H heads, each head_dim = n; S positions; inputs x_p ∈ ℝ^d fixed; T SGD steps, steps t = 0..T): the trained
   parameters are the embedding E (n x d: H_p = E x_p, one-hot x_p = a column lookup), per head the matrices W_Q^h, W_K^h,
   W_V^h, W_O^h (n x n; W_O^h is the block of the output projection that reads head h) and the readout v.
   Instruction labels (`Tag H S d T`), `k : Fin 3` = Q, K, V:
   * `emb c`: the initial embedding column u_c (a G-var of a fresh matrix); `rd`: the initial readout v_0;
   * block t: `fz k h t p` (G-var of W_k^h applied forward to the input H_tp), `gh t r p' p` (the moment ⟨H_rp', H_tp⟩_n, r < t),
     `sc h t p q` (score moment ⟨Q_tp, K_tq⟩_n), `aa h t r p' p` (⟨A_rp', A_tp⟩_n, r < t), `fo h t p` (W_O^h forward on A^h_tp),
     `fm t p` (the output f_tp = ⟨v_t, Σ_h Y^h_tp⟩_n), `yy t r p' p` (⟨gy_rp', gy_tp⟩_n, r < t), `bo h t p` (W_O^h transposed
     on gy_tp), `dp h t p q` (⟨gA^h_tp, V^h_tq⟩_n), `bz k h t p` (W_k^h transposed on the scaled backward signal gZ^k_tp),
     `zz k h t r p' p` (⟨gZ^k_rp', gZ^k_tp⟩_n, r < t).
   The rank orders the families (dependencies always go to a strictly smaller rank); the numbering `idx` is the position in
   the lexicographic order of (rank, encoding), so no arithmetic on layouts is needed. -/
import TensorEngine.Proofs.AttentionLimit.LinProg

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads


set_option synthInstance.maxSize 4096 in
set_option synthInstance.maxHeartbeats 200000 in
/-- The instruction labels. Steps are `Fin (T+1)`. -/
inductive Tag (H S d T : ℕ) : Type
  | emb (c : Fin d)
  | rd
  | fz (k : Fin 3) (h : Fin H) (t : Fin (T + 1)) (p : Fin S)
  | gh (t r : Fin (T + 1)) (p' p : Fin S)
  | sc (h : Fin H) (t : Fin (T + 1)) (p q : Fin S)
  | aa (h : Fin H) (t r : Fin (T + 1)) (p' p : Fin S)
  | fo (h : Fin H) (t : Fin (T + 1)) (p : Fin S)
  | fm (t : Fin (T + 1)) (p : Fin S)
  | yy (t r : Fin (T + 1)) (p' p : Fin S)
  | bo (h : Fin H) (t : Fin (T + 1)) (p : Fin S)
  | dp (h : Fin H) (t : Fin (T + 1)) (p q : Fin S)
  | bz (k : Fin 3) (h : Fin H) (t : Fin (T + 1)) (p : Fin S)
  | zz (k : Fin 3) (h : Fin H) (t r : Fin (T + 1)) (p' p : Fin S)
  deriving DecidableEq, Fintype

namespace Tag

variable {H S d T : ℕ}

/-- The rank: 0 for the initial instructions, block t (base 16 (t + 1)) plus the family offset otherwise. -/
def rk : Tag H S d T → ℕ
  | emb _ => 0
  | rd => 0
  | fz _ _ t _ => 16 * (t.val + 1) + 1
  | gh t _ _ _ => 16 * (t.val + 1) + 2
  | sc _ t _ _ => 16 * (t.val + 1) + 3
  | aa _ t _ _ _ => 16 * (t.val + 1) + 4
  | fo _ t _ => 16 * (t.val + 1) + 5
  | fm t _ => 16 * (t.val + 1) + 6
  | yy t _ _ _ => 16 * (t.val + 1) + 7
  | bo _ t _ => 16 * (t.val + 1) + 8
  | dp _ t _ _ => 16 * (t.val + 1) + 9
  | bz _ _ t _ => 16 * (t.val + 1) + 10
  | zz _ _ t _ _ _ => 16 * (t.val + 1) + 11

/-- An injective encoding of the labels (within a family, increasing in the position). -/
def enc : Tag H S d T → ℕ
  | emb c => Nat.pair 0 c
  | rd => Nat.pair 1 0
  | fz k h t p => Nat.pair 2 (Nat.pair k (Nat.pair h (Nat.pair t p)))
  | gh t r p' p => Nat.pair 3 (Nat.pair t (Nat.pair r (Nat.pair p' p)))
  | sc h t p q => Nat.pair 4 (Nat.pair h (Nat.pair t (Nat.pair p q)))
  | aa h t r p' p => Nat.pair 5 (Nat.pair h (Nat.pair t (Nat.pair r (Nat.pair p' p))))
  | fo h t p => Nat.pair 6 (Nat.pair h (Nat.pair t p))
  | fm t p => Nat.pair 7 (Nat.pair t p)
  | yy t r p' p => Nat.pair 8 (Nat.pair t (Nat.pair r (Nat.pair p' p)))
  | bo h t p => Nat.pair 9 (Nat.pair h (Nat.pair t p))
  | dp h t p q => Nat.pair 10 (Nat.pair h (Nat.pair t (Nat.pair p q)))
  | bz k h t p => Nat.pair 11 (Nat.pair k (Nat.pair h (Nat.pair t p)))
  | zz k h t r p' p => Nat.pair 12 (Nat.pair k (Nat.pair h (Nat.pair t (Nat.pair r (Nat.pair p' p)))))

lemma enc_inj : Function.Injective (enc (H := H) (S := S) (d := d) (T := T)) := by
  intro a b h
  cases a <;> cases b <;> simp_all [enc, Nat.pair_eq_pair, Fin.ext_iff]

/-- The sort key: rank first, encoding second. -/
def key (a : Tag H S d T) : ℕ ×ₗ ℕ := toLex (a.rk, a.enc)

lemma key_inj : Function.Injective (key (H := H) (S := S) (d := d) (T := T)) := by
  intro a b h
  have h2 : a.enc = b.enc := by
    have := congrArg (fun z => (ofLex z).2) h
    simpa [key] using this
  exact enc_inj h2

lemma key_lt_of_rk {a b : Tag H S d T} (h : a.rk < b.rk) : key a < key b := by
  unfold key
  rw [Prod.Lex.toLex_lt_toLex]
  exact Or.inl h

/-- The number of labels below a in the key order. -/
def idx (a : Tag H S d T) : ℕ := (univ.filter fun b : Tag H S d T => key b < key a).card

lemma idx_lt_of_key {a b : Tag H S d T} (h : key a < key b) : idx a < idx b := by
  unfold idx
  refine Finset.card_lt_card (Finset.ssubset_iff_of_subset ?_ |>.2 ⟨a, ?_, ?_⟩)
  · intro c hc
    simp only [mem_filter, mem_univ, true_and] at hc ⊢
    exact lt_trans hc h
  · simp [h]
  · simp

lemma idx_inj : Function.Injective (idx (H := H) (S := S) (d := d) (T := T)) := by
  intro a b h
  by_contra hne
  rcases lt_trichotomy (key a) (key b) with hl | he | hg
  · exact absurd h (Nat.ne_of_lt (idx_lt_of_key hl))
  · exact hne (key_inj he)
  · exact absurd h.symm (Nat.ne_of_lt (idx_lt_of_key hg))

lemma idx_lt_card (a : Tag H S d T) : idx a < Fintype.card (Tag H S d T) := by
  unfold idx
  rw [← Finset.card_univ]
  refine Finset.card_lt_card (Finset.ssubset_iff_of_subset (Finset.subset_univ _) |>.2 ⟨a, mem_univ a, ?_⟩)
  simp

end Tag

/-- The numbering of the program's instructions. -/
def numbering (H S d T : ℕ) : Programs.AttnNet.Numbering (Tag H S d T) where
  idx := Tag.idx
  rk := Tag.rk
  inj := Tag.idx_inj
  lt_card := Tag.idx_lt_card
  mono := fun _ _ h => Tag.idx_lt_of_key (Tag.key_lt_of_rk h)

end TensorEngine.Programs.Heads
