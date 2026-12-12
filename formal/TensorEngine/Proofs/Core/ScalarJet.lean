/- Structural zeros for a pair of finite executions and the first one's tangent.
   A slot direction is arbitrary. Vanishing for all directions gives a zero pullback.
   Kernel contract: exact bilinearity and chain rule (or rounding that preserves
   the zero products and equalities used here), no singular executed derivative. -/
import TensorEngine.Core.ScalarJet
import TensorEngine.Proofs.Core.Support

namespace TensorEngine.Core.Scalar

variable {A B C : Type} [AddCommGroup A] [AddCommGroup B] [AddCommGroup C]

structure Sound (j : Jet) (x x' dx : A) (slot : Nat) : Prop where
  now : j.now → x = 0
  later : j.later → x' = 0
  same : j.same → x = x'
  dead : slot ∉ j.live → dx = 0

variable {s : Nat} {a b : Jet} {x x' dx : A} {y y' dy : B}

theorem Sound.map (h : Sound a x x' dx s) (f df : A → B) {p : Bool}
    (preserves : p → f 0 = 0) (linear : df 0 = 0) :
    Sound (a.map p) (f x) (f x') (df dx) s := by
  constructor
  · intro hn
    obtain ⟨l,r⟩ := Bool.and_eq_true_iff.mp hn
    rw [h.now l, preserves r]
  · intro hn
    obtain ⟨l,r⟩ := Bool.and_eq_true_iff.mp hn
    rw [h.later l, preserves r]
  · exact fun hn => congrArg f (h.same hn)
  · intro hn
    rw [h.dead hn, linear]

theorem Sound.join (h : Sound a x x' dx s) (k : Sound b y y' dy s)
    (f df : A → B → C) (zero : f 0 0 = 0) (linear : df 0 0 = 0) :
    Sound (a.join b) (f x y) (f x' y') (df dx dy) s := by
  constructor
  · intro hn
    obtain ⟨l,r⟩ := Bool.and_eq_true_iff.mp hn
    rw [h.now l, k.now r, zero]
  · intro hn
    obtain ⟨l,r⟩ := Bool.and_eq_true_iff.mp hn
    rw [h.later l, k.later r, zero]
  · intro hn
    obtain ⟨l,r⟩ := Bool.and_eq_true_iff.mp hn
    rw [h.same l, k.same r]
  · simp only [Jet.join, List.mem_eraseDups, List.mem_append, not_or]
    rintro ⟨l,r⟩
    rw [h.dead l, k.dead r, linear]

/-- Contraction, broadcast product and state update all use the same two annihilator laws. -/
theorem Sound.bilinear (h : Sound a x x' dx s) (k : Sound b y y' dy s)
    (f : A → B → C) (left : ∀ v, f 0 v = 0) (right : ∀ u, f u 0 = 0) :
    Sound (a.bilinear b) (f x y) (f x' y') (f dx y + f x dy) s := by
  constructor
  · intro hn
    rcases Bool.or_eq_true_iff.mp hn with l | r
    · rw [h.now l, left]
    · rw [k.now r, right]
  · intro hn
    rcases Bool.or_eq_true_iff.mp hn with l | r
    · rw [h.later l, left]
    · rw [k.later r, right]
  · simp only [Jet.bilinear, Bool.and_eq_true, Bool.or_eq_true]
    rintro ⟨l,r⟩
    calc
      _ = f x y' := by
        rcases r with eq | z
        · rw [k.same eq]
        · rw [h.now z, left, left]
      _ = _ := by
        rcases l with eq | z
        · rw [h.same eq]
        · rw [k.later z, right, right]
  · simp only [Jet.bilinear, List.mem_eraseDups, List.mem_append, not_or]
    rintro ⟨l,r⟩
    have fst : f dx y = 0 := by
      split at l
      · rename_i e
        rw [k.now e, right]
      · rw [h.dead l, left]
    have snd : f x dy = 0 := by
      split at r
      · rename_i e
        rw [h.now e, left]
      · rw [k.dead r, right]
    rw [fst, snd, add_zero]

theorem Sound.widen (h : Sound b x x' dx s) (cover : a.covers b) :
    Sound a x x' dx s := by
  simp only [Jet.covers, Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', List.all_eq_true,
    List.contains_iff_mem] at cover
  obtain ⟨⟨⟨ha,hb⟩,hc⟩,hd⟩ := cover
  exact ⟨fun p => h.now (ha.resolve_left (by simp [p])),
    fun p => h.later (hb.resolve_left (by simp [p])),
    fun p => h.same (hc.resolve_left (by simp [p])), fun p => h.dead (fun m => p (hd _ m))⟩

theorem loop_sound (u v d : Nat → A) (u0 : u 0 = 0) (v0 : v 0 = 0) (d0 : d 0 = 0)
    (step : ∀ n, Sound a (u n) (v n) (d n) s → Sound b (u (n+1)) (v (n+1)) (d (n+1)) s)
    (cover : a.covers b) (n : Nat) : Sound a (u n) (v n) (d n) s := by
  induction n with
  | zero => exact ⟨fun _ => u0, fun _ => v0, fun _ => u0.trans v0.symm, fun _ => d0⟩
  | succ n ih => exact (step n ih).widen cover

theorem difference_sound {i j : Nat} (h : (difference i j).isEmpty)
    : i = j := by
  let v : Nat → ℚ := fun n => n
  have empty : difference i j = [] := List.isEmpty_iff.mp h
  have eq := Support.evalPoly_normalize v [([i], 1), ([j], -1)]
  unfold difference at empty
  rw [empty] at eq
  simp [Support.evalPoly, Support.evalMono] at eq
  have same := sub_eq_zero.mp (show v i - v j = 0 by rw [sub_eq_add_neg, ← eq])
  unfold v at same
  exact_mod_cast same


/-- At each position the body supplies the next state and the output, including
    their tangents. Its executed zero laws are the obligations on a single step. -/
structure Feedback (s : Step) (body : List Node) (k j slot : Nat)
    (u v d x y dx : Nat → A) : Prop where
  valid : slot < s.start.length
  init : u 0 = 0 ∧ v 0 = 0 ∧ d 0 = 0
  step : ∀ a n, Sound a (u n) (v n) (d n) slot →
    let tape := sweep s body a
    Sound (tape[k]?.getD (k, unknownJet s)).2 (u (n+1)) (v (n+1)) (d (n+1)) slot ∧
    Sound (tape[j]?.getD (j, unknownJet s)).2 (x n) (y n) (dx n) slot

/-- The actual returned jet, not just a candidate invariant, covers every unrolling.
    Neither convergence nor the fuel bound is a kernel assumption. -/
theorem feedback_sound (s : Step) (body : List Node) (k j slot : Nat)
    (u v d x y dx : Nat → A) (h : Feedback s body k j slot u v d x y dx)
    (single : body.filterMap nextState = []) (n : Nat) :
    Sound (jet s (body ++ [⟨.loop, [k,j]⟩])) (x n) (y n) (dx n) slot := by
  let prog := body ++ [Node.mk .loop [k,j]]
  let result := fun (tape : Tape) => (tape.back?.map Prod.snd).getD (unknownJet s)
  have one (a : Jet) : Sound (result (sweep s prog a)) (x n) (y n) (dx n) slot := by
    let tape := sweep s body a
    let b := (tape[k]?.getD (k, unknownJet s)).2
    have eq : result (sweep s prog a) =
        if a.covers b then (tape[j]?.getD (j, unknownJet s)).2 else unknownJet s := by
      simp [result, prog, sweep, propagate, tape, b, List.foldl_append]
    rw [eq]
    split
    · rename_i ok
      have inv := loop_sound u v d h.init.1 h.init.2.1 h.init.2.2
        (fun i hi => (h.step a i hi).1) ok n
      exact (h.step a n inv).2
    · exact ⟨by simp [unknownJet], by simp [unknownJet], by simp [unknownJet],
        fun no => False.elim (no (List.mem_range.mpr h.valid))⟩
  have every (fuel : Nat) (a : Jet) :
      Sound (result (close s prog k a fuel)) (x n) (y n) (dx n) slot := by
    induction fuel generalizing a with
    | zero => exact one a
    | succ f ih =>
      rw [close]
      split
      · exact one a
      · exact ih _
  unfold jet
  rw [List.filterMap_append, single]
  exact every (s.start.length + 3) nilJet

end TensorEngine.Core.Scalar
