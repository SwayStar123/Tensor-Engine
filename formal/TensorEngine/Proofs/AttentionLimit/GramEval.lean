/- A finite, executable evaluator for every Gram entry used by the two-step
   attention moment chain.  `gramEntry` contains no row-map or integral: it is
   the table that is actually executed for a concrete `eta` and target. -/
import TensorEngine.Proofs.AttentionLimit.Gram2

namespace TensorEngine.Programs.AttnNet.Gm2

open Ch

inductive GramQuery where
  | emb (c c' : Fin 2)
  | rd
  | qq (p p' : Fin 2)
  | kk (p p' : Fin 2)
  | vv (p p' : Fin 2)
  | qk (p q : Fin 2)
  | rf0 (p : Fin 2)
  | b0v (p q : Fin 2)
  | rf1 (p : Fin 2)
  | f0f1 (p' p : Fin 2)
  | b1v (p q : Fin 2)
  | b1b0 (p p' : Fin 2)
  deriving DecidableEq, Repr

/-- Closed-form Gram-table evaluator.  It is polymorphic so rational instances
    can be reduced by the kernel, while the soundness theorem uses `Real`. -/
def pEntry {R : Type} [Field R] (p q : Fin 2) : R :=
  if q.val <= p.val then 1 / (p.val + 1) else 0

def mEntry {R : Type} [Field R] (p p' : Fin 2) : R := ∑ q, pEntry p q * pEntry p' q

def f1Entry {R : Type} [Field R] (eta : R) (target : Fin 2 -> R) (p : Fin 2) : R :=
  -3 * eta * ∑ q, (-target q) * mEntry q p

def gramEntry {R : Type} [Field R] (eta : R) (target : Fin 2 -> R) : GramQuery -> R
  | .emb c c' | .qq c c' | .kk c c' | .vv c c' => if c = c' then 1 else 0
  | .rd => 1
  | .qk _ _ | .rf0 _ | .b0v _ _ => 0
  | .rf1 p => -eta * ∑ p', mEntry p p' * (-target p')
  | .f0f1 p' p => mEntry p' p
  | .b1v p q => -eta * (f1Entry eta target p - target p)
      * ∑ p', (-target p') * pEntry p' q
  | .b1b0 p p' => (-target p') * (f1Entry eta target p - target p)

def queryTags : GramQuery -> Tag 2 2 2 × Tag 2 2 2
  | .emb c c' => (.emb c, .emb c')
  | .rd => (.rd, .rd)
  | .qq p p' => (.fq p, .fq p')
  | .kk p p' => (.fk p, .fk p')
  | .vv p p' => (.fv p, .fv p')
  | .qk p q => (.fq p, .fk q)
  | .rf0 p => (.rd, .fo 0 p)
  | .b0v p q => (.bo 0 p, .fv q)
  | .rf1 p => (.rd, .fo 1 p)
  | .f0f1 p' p => (.fo 0 p', .fo 1 p)
  | .b1v p q => (.bo 1 p, .fv q)
  | .b1b0 p p' => (.bo 1 p, .bo 0 p')

/-- The executed table equals the corresponding entries of the limit Gram. -/
theorem gramEntry_sound (eta : Real) (target : Fin 2 -> Real) (h : target 0 ≠ 0) (e : GramQuery) :
    Ch.GT eta target (queryTags e).1 (queryTags e).2 = gramEntry eta target e := by
  have hc : cc eta target 0 ≠ 0 := by simpa [cc_eq] using neg_ne_zero.mpr h
  have h0 := tbl0 eta target
  have h1 := tbl1 eta target hc
  have h2 := tbl2 eta target hc
  have hp : ∀ p q, pEntry p q = Step2.P p q := by
    intro p q
    fin_cases p <;> fin_cases q <;> norm_num [pEntry, Step2.P]
  have hm : ∀ p p', mEntry p p' = Step2.M p p' := by
    intro p p'
    simp only [mEntry, hp]
    rfl
  have hf : ∀ p, f1Entry eta target p = Step2.f1 eta target p := by
    intro p
    simp only [f1Entry, hm]
    simp [Step2.f1, Step2.c0]
  cases e <;> simp only [queryTags, gramEntry]
  · exact h0.emb _ _
  · exact h0.rd
  · exact h0.qq _ _
  · exact h0.kk _ _
  · exact h0.vv _ _
  · exact h0.qk _ _
  · exact h0.rf0 _
  · exact h0.b0v _ _
  · simpa [hm, Ch.mm_fm0 h0] using h1.rf1 _
  · simpa [hm] using h1.f0f1 _ _
  · simpa [hp, hf, Ch.mm_fm0 h0, Ch.mm_fm1 h0 h1] using h2.b1v _ _
  · simpa [hf, Ch.mm_fm0 h0, Ch.mm_fm1 h0 h1] using h2.b1b0 _ _

/-- A concrete per-instance check is kernel reduction, not a proof tactic over
    the row-map implementation. -/
example : gramEntry (1 / 2 : Rat) ![1, 1] (.f0f1 1 0) = 1 / 2 := by decide +kernel

end TensorEngine.Programs.AttnNet.Gm2
