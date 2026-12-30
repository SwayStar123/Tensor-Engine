/- The shape of a compiled program's maps: every initial column is read through its own parameter's base constant,
   every seed through the readout's, every other constant is drawless (a free factor's own, `Prog.drawless`), and every
   instruction's matrix and constant are one parameter's. `compile` checks
   it on a plain program (`Prog.shaped`); `Prog.shaped_sound` is that check's soundness. -/
import TensorEngine.Proofs.Core.NetsorProg

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert

/-- `e` reads columns of `V` through their parameter's constant (in `P`), if `sd` the seed through `sc`, and
    constants only where `fx` (drawless). -/
inductive Shape (P V : List String) (sc : ℕ) (fx : ℕ → Bool) : Bool → Expr → Prop
  | g (sd : Bool) (j : ℕ) : Shape P V sc fx sd (.g j)
  | c (sd : Bool) (q : ℕ) : fx q = true → Shape P V sc fx sd (.c q)
  | col (sd : Bool) (q i : ℕ) (n : String) : V[i]? = some n → n ∈ P → q = P.idxOf n →
      Shape P V sc fx sd (.mul (.c q) (.v i))
  | seed : Shape P V sc fx true (.mul (.c sc) .seed)
  | act (sd : Bool) (k : Kernel) {e : Expr} : Shape P V sc fx sd e → Shape P V sc fx sd (.act k e)
  | vjp (sd : Bool) (k : Kernel) {d x : Expr} : Shape P V sc fx sd d → Shape P V sc fx sd x →
      Shape P V sc fx sd (.vjp k d x)
  | add (sd : Bool) {a b : Expr} : Shape P V sc fx sd a → Shape P V sc fx sd b → Shape P V sc fx sd (.add a b)
  | mul (sd : Bool) {a b : Expr} : Shape P V sc fx sd a → Shape P V sc fx sd b → Shape P V sc fx sd (.mul a b)

/-- Instruction `i` applies matrix `q` read at `q`'s constant. -/
def InstrOK (mats params : List String) (i : Instr) : Prop :=
  ∃ q, mats[i.mat]? = some q ∧ q ∈ params ∧ i.scale = params.idxOf q

/-- Every map of `p` has the shape `compile` checks. -/
structure Prog.Shaped (p : Prog) : Prop where
  instrs : ∀ (k : ℕ) (i : Instr), p.instrs[k]? = some i →
    InstrOK p.mats p.params i ∧ Shape p.params p.vecs p.scale p.drawless true i.input
  readout : Shape p.params p.vecs p.scale p.drawless true p.readout
  rows : ∀ r ∈ p.rows, Shape p.params p.vecs p.scale p.drawless true r.expr

theorem Expr.shape_sound {P V : List String} {sc : ℕ} {fx : ℕ → Bool} {sd : Bool} :
    ∀ {e : Expr}, e.shape P V sc sd fx = true → Shape P V sc fx sd e
  | .g j, _ => .g sd j
  | .c q, h => .c sd q h
  | .act k e, h => .act sd k (Expr.shape_sound (e := e) h)
  | .vjp k d x, h => by
    simp only [Expr.shape, Expr.shapeStep, Expr.shapeWith, Expr.fold, Bool.and_eq_true] at h
    exact .vjp sd k (Expr.shape_sound h.1) (Expr.shape_sound h.2)
  | .add a b, h => by
    simp only [Expr.shape, Expr.shapeStep, Expr.shapeWith, Expr.fold, Bool.and_eq_true] at h
    exact .add sd (Expr.shape_sound h.1) (Expr.shape_sound h.2)
  | .mul a b, h => by
    simp only [Expr.shape, Expr.shapeStep, Expr.shapeWith, Expr.fold, Bool.or_eq_true, Bool.and_eq_true] at h
    rcases h with h | h
    · unfold Expr.leafShape Expr.leafWith at h
      split at h
      · rename_i q i
        obtain ⟨x, hx, hm⟩ := (Option.any_eq_true _ _).1 h
        simp only [Bool.and_eq_true, List.contains_iff_mem, beq_iff_eq] at hm
        exact .col sd q i x hx hm.1 hm.2
      · rename_i q
        simp only [Bool.and_eq_true, beq_iff_eq] at h
        obtain ⟨rfl, rfl⟩ := h
        exact .seed
      · cases h
    · exact .mul sd (Expr.shape_sound h.1) (Expr.shape_sound h.2)
  | .v _, h | .seed, h | .lit _, h | .mom _, h | .map .., h => by
    simp [Expr.shape, Expr.shapeStep, Expr.shapeWith, Expr.fold] at h

/-- `Prog.shaped` decides `Prog.Shaped`. -/
theorem Prog.shaped_sound {p : Prog} (h : p.shaped = true) : p.Shaped := by
  simp only [Prog.shaped, Bool.and_eq_true, List.all_eq_true] at h
  obtain ⟨⟨hi, hr⟩, hrows⟩ := h
  refine ⟨fun k i hk => ?_, Expr.shape_sound hr, fun r hm => Expr.shape_sound (hrows r hm)⟩
  obtain ⟨hm, hs⟩ := hi i (List.mem_of_getElem? hk)
  obtain ⟨q, hq, hc⟩ := (Option.any_eq_true _ _).1 hm
  simp only [Bool.and_eq_true, List.contains_iff_mem, beq_iff_eq] at hc
  exact ⟨⟨q, hq, hc.1, hc.2⟩, Expr.shape_sound hs⟩

/-- **Every plain compiled program has the shape**: each column and seed read through its own constant. -/
theorem compile_shaped {c : Cert} {p : Prog} (hc : compile c = .ok p) (hpl : p.plain = true) : p.Shaped :=
  Prog.shaped_sound ((compile_spec hc).2.2.2.2.1 hpl)

end TensorEngine.Core.Netsor
