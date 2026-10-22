/- The tagged layout for the finite-width outer events of Adam-trained attention.

   The Gaussian instructions are exactly the attention instructions already numbered by `AttnNet.numbering`.
   An Adam block additionally has one event for every application of a trained matrix (Q, K, V, O forward and O
   transposed) and one readout event, at every position.  Keeping events distinct from Gaussian instructions is the
   same separation used by `Programs.AdamMlp`: an event is a finite-width outer average, not a fresh matrix use. -/
import TensorEngine.Proofs.AttentionLimit.Tags

namespace TensorEngine.Programs.AttentionAdam

open AttnNet

/-- The five matrix actions whose Adam corrections are finite-width outer averages. -/
abbrev MatrixUse := Fin 5
namespace MatrixUse
 def query : MatrixUse := 0
 def key : MatrixUse := 1
 def value : MatrixUse := 2
 def output : MatrixUse := 3
 def outputT : MatrixUse := 4
end MatrixUse

/-- Events carried by one training block.  `matrix` carries the row-wise correction to a matrix action, while
`readout` carries the scalar output (and hence the data needed by the coordinatewise readout update). -/
inductive Event (S T : ℕ) : Type
  | matrix (t : Fin (T + 1)) (use : MatrixUse) (p : Fin S)
  | readout (t : Fin (T + 1)) (p : Fin S)
  deriving DecidableEq, Fintype

namespace Event

variable {S T : ℕ}

/-- Block-major event rank.  All events of an earlier training step have smaller rank. -/
def rk : Event S T → ℕ
  | .matrix t u _ =>
      if u = MatrixUse.outputT then 8 * t + 4
      else if u = MatrixUse.output then 8 * t + 2
      else 8 * t + 1
  | .readout t _ => 8 * t + 3

/-- An injective encoding used only to break ties inside a rank. -/
def enc : Event S T → ℕ
  | .matrix t u p => Nat.pair 0 (Nat.pair t (Nat.pair u p))
  | .readout t p => Nat.pair 1 (Nat.pair t p)

lemma enc_inj : Function.Injective (enc (S := S) (T := T)) := by
  intro a b h
  cases a <;> cases b <;> simp_all [enc, Nat.pair_eq_pair, Fin.ext_iff]

/-- The lexicographic sort key of an event. -/
def key (a : Event S T) : ℕ ×ₗ ℕ := toLex (rk a, enc a)

lemma key_inj : Function.Injective (key (S := S) (T := T)) := by
  intro a b h
  apply enc_inj
  exact congrArg (fun z => (ofLex z).2) h

/-- The zero-based position in the lexicographic order `(rank, encoding)`. -/
def idx (a : Event S T) : ℕ :=
  (Finset.univ.filter fun b : Event S T => key b < key a).card

lemma idx_lt_of_key {a b : Event S T} (h : key a < key b) : idx a < idx b := by
  unfold idx
  refine Finset.card_lt_card (Finset.ssubset_iff_of_subset ?_ |>.2 ⟨a, ?_, ?_⟩)
  · intro c hc
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hc ⊢
    exact lt_trans hc h
  · simp [h]
  · simp

lemma idx_inj : Function.Injective (idx (S := S) (T := T)) := by
  intro a b h
  by_contra hne
  rcases lt_trichotomy (key a) (key b) with hl | he | hg
  · exact absurd h (Nat.ne_of_lt (idx_lt_of_key hl))
  · exact hne (key_inj he)
  · exact absurd h.symm (Nat.ne_of_lt (idx_lt_of_key hg))

lemma idx_lt_card (a : Event S T) : idx a < Fintype.card (Event S T) := by
  unfold idx
  rw [← Finset.card_univ]
  refine Finset.card_lt_card (Finset.ssubset_iff_of_subset (Finset.subset_univ _) |>.2 ⟨a, Finset.mem_univ a, ?_⟩)
  simp

lemma earlier_step {a b : Event S T} (h : rk a < rk b) : idx a < idx b := by
  apply idx_lt_of_key
  unfold key
  rw [Prod.Lex.toLex_lt_toLex]
  exact Or.inl h

end Event

/-- The Gaussian instruction supplying the initial matrix action corrected by a matrix event. -/
def instruction {S d T : ℕ} (t : Fin (T + 1)) (u : MatrixUse) (p : Fin S) : AttnNet.Tag S d T :=
  if u = MatrixUse.query then .fq p
  else if u = MatrixUse.key then .fk p
  else if u = MatrixUse.value then .fv p
  else if u = MatrixUse.output then .fo t p
  else .bo t p

/-- The layout uses precisely the existing attention numbering, and its event numbering is injective and causal by
training block. -/
theorem layout_valid (S d T : ℕ) :
    Function.Injective (AttnNet.numbering S d T).idx ∧
    Function.Injective (Event.idx (S := S) (T := T)) ∧
    (∀ a : Event S T, Event.idx a < Fintype.card (Event S T)) ∧
    (∀ a b : Event S T, Event.rk a < Event.rk b → Event.idx a < Event.idx b) := by
  exact ⟨(AttnNet.numbering S d T).inj, Event.idx_inj, Event.idx_lt_card, fun _ _ => Event.earlier_step⟩

end TensorEngine.Programs.AttentionAdam
