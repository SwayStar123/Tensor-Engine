/- The instruction labels of the attention program and their numbering.

   Network (frozen token embeddings H_p = Σ_c x_pc u_c, S positions, d input dimensions, T SGD steps, steps
   t = 0..T): W_Q, W_K, W_V, W_O (n x n) and the readout v are trained. Instruction labels (`Tag S d T`):
   * `emb c`: the embedding column u_c (a G-var of a fresh matrix); `rd`: the initial readout v_0;
   * `gh p p'`: the moment ⟨H_p, H_p'⟩_n;
   * `fq p`, `fk p`, `fv p`: W_Q, W_K, W_V applied (forward) to H_p / √n;
   * block t: `sc t p q` (score moment ⟨Q_tp, K_tq⟩_n), `aa t r p' p` (⟨A_rp', A_tp⟩_n, used for r < t), `fo t p` (W_O
     forward on A_tp), `fm t p` (the output f_tp = ⟨v_t, Y_tp⟩_n), `yy t r p' p` (⟨gy_rp', gy_tp⟩_n, r < t),
     `bo t p` (W_O transposed on gy_tp), `dp t p q` (⟨gA_tp, V_tq⟩_n).
   The rank orders the families (dependencies always go to a strictly smaller rank); the numbering `idx` is the
   position in the lexicographic order of (rank, encoding), so no arithmetic on layouts is needed. -/
import TensorEngine.Proofs.AttentionLimit.LinProg

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet

/-- The instruction labels. Steps are `Fin (T+1)` (the steps r < t are the ones read). -/
inductive Tag (S d T : ℕ) : Type
  | emb (c : Fin d)
  | rd
  | gh (p p' : Fin S)
  | fq (p : Fin S)
  | fk (p : Fin S)
  | fv (p : Fin S)
  | sc (t : Fin (T + 1)) (p q : Fin S)
  | aa (t r : Fin (T + 1)) (p' p : Fin S)
  | fo (t : Fin (T + 1)) (p : Fin S)
  | fm (t : Fin (T + 1)) (p : Fin S)
  | yy (t r : Fin (T + 1)) (p' p : Fin S)
  | bo (t : Fin (T + 1)) (p : Fin S)
  | dp (t : Fin (T + 1)) (p q : Fin S)
  deriving DecidableEq, Fintype

namespace Tag

variable {S d T : ℕ}

/-- The rank: block (0 for the initial instructions, t + 1 for block t) times 16 plus the family. -/
def rk : Tag S d T → ℕ
  | emb _ => 0
  | rd => 0
  | gh _ _ => 1
  | fq _ => 2
  | fk _ => 2
  | fv _ => 2
  | sc t _ _ => 16 * (t.val + 1) + 1
  | aa t _ _ _ => 16 * (t.val + 1) + 2
  | fo t _ => 16 * (t.val + 1) + 3
  | fm t _ => 16 * (t.val + 1) + 4
  | yy t _ _ _ => 16 * (t.val + 1) + 5
  | bo t _ => 16 * (t.val + 1) + 6
  | dp t _ _ => 16 * (t.val + 1) + 7

/-- An injective encoding of the labels. -/
def enc : Tag S d T → ℕ
  | emb c => Nat.pair 0 c
  | rd => Nat.pair 1 0
  | gh p p' => Nat.pair 2 (Nat.pair p p')
  | fq p => Nat.pair 3 p
  | fk p => Nat.pair 4 p
  | fv p => Nat.pair 5 p
  | sc t p q => Nat.pair 6 (Nat.pair t (Nat.pair p q))
  | aa t r p' p => Nat.pair 7 (Nat.pair t (Nat.pair r (Nat.pair p' p)))
  | fo t p => Nat.pair 8 (Nat.pair t p)
  | fm t p => Nat.pair 9 (Nat.pair t p)
  | yy t r p' p => Nat.pair 10 (Nat.pair t (Nat.pair r (Nat.pair p' p)))
  | bo t p => Nat.pair 11 (Nat.pair t p)
  | dp t p q => Nat.pair 12 (Nat.pair t (Nat.pair p q))

lemma enc_inj : Function.Injective (enc (S := S) (d := d) (T := T)) := by
  intro a b h
  cases a <;> cases b <;> simp_all [enc, Nat.pair_eq_pair, Fin.ext_iff]

/-- The sort key: rank first, encoding second. -/
def key (a : Tag S d T) : ℕ ×ₗ ℕ := toLex (a.rk, a.enc)

lemma key_inj : Function.Injective (key (S := S) (d := d) (T := T)) := by
  intro a b h
  have h2 : a.enc = b.enc := by
    have := congrArg (fun z => (ofLex z).2) h
    simpa [key] using this
  exact enc_inj h2

lemma key_lt_of_rk {a b : Tag S d T} (h : a.rk < b.rk) : key a < key b := by
  unfold key
  rw [Prod.Lex.toLex_lt_toLex]
  exact Or.inl h

/-- The number of labels below a in the key order. -/
def idx (a : Tag S d T) : ℕ := (univ.filter fun b : Tag S d T => key b < key a).card

lemma idx_lt_of_key {a b : Tag S d T} (h : key a < key b) : idx a < idx b := by
  unfold idx
  refine Finset.card_lt_card (Finset.ssubset_iff_of_subset ?_ |>.2 ⟨a, ?_, ?_⟩)
  · intro c hc
    simp only [mem_filter, mem_univ, true_and] at hc ⊢
    exact lt_trans hc h
  · simp [h]
  · simp

lemma idx_inj : Function.Injective (idx (S := S) (d := d) (T := T)) := by
  intro a b h
  by_contra hne
  rcases lt_trichotomy (key a) (key b) with hl | he | hg
  · exact absurd h (Nat.ne_of_lt (idx_lt_of_key hl))
  · exact hne (key_inj he)
  · exact absurd h.symm (Nat.ne_of_lt (idx_lt_of_key hg))

lemma idx_lt_card (a : Tag S d T) : idx a < Fintype.card (Tag S d T) := by
  unfold idx
  rw [← Finset.card_univ]
  refine Finset.card_lt_card (Finset.ssubset_iff_of_subset (Finset.subset_univ _) |>.2 ⟨a, mem_univ a, ?_⟩)
  simp

end Tag

/-- The numbering of the attention program's instructions. -/
def numbering (S d T : ℕ) : Numbering (Tag S d T) where
  idx := Tag.idx
  rk := Tag.rk
  inj := Tag.idx_inj
  lt_card := Tag.idx_lt_card
  mono := fun _ _ h => Tag.idx_lt_of_key (Tag.key_lt_of_rk h)

end TensorEngine.Programs.AttnNet
