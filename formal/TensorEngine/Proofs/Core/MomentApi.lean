/- The token boundary of the half-line decider (`core.half_line_moments`). -/
import Std.Data.String.ToInt
import TensorEngine.Core.MomentApi

namespace TensorEngine.Core.Moment

open Protocol MomentApi

private theorem token_cons (op : String) (ts : List String) : token.run (op :: ts) = pure (op, ts) := rfl

private theorem parseNat (n : Nat) (rest : List String) :
    nat.run (toString n :: rest) = pure (n, rest) := by
  simp [nat, token_cons]

private theorem parseRat (q : Rat) (rest : List String) :
    rat.run (toString q.num :: toString q.den :: rest) = pure (q, rest) := by
  simp [rat, int, nat, token_cons, q.den_nz, Rat.mkRat_self]

private theorem rest_le (t : Term) (rest : List String) : rest.length ≤ (emit t rest).length := by
  induction t generalizing rest with
  | add a b ha hb | mul a b ha hb =>
    exact Nat.le_succ_of_le (Nat.le_trans (hb rest) (ha (emit b rest)))
  | neg a ha => exact Nat.le_succ_of_le (ha rest)
  | pow a n ha => exact Nat.le_succ_of_le (Nat.le_trans (Nat.le_succ rest.length) (ha (toString n :: rest)))
  | _ => simp only [emit, List.length_cons] <;> omega

/-- Even with more terms following, the token count suffices and the suffix is untouched. -/
theorem term_encode (t : Term) (rest : List String) (fuel : Nat)
    (h : (emit t rest).length ≤ fuel) : (term fuel).run (emit t rest) = pure (t, rest) := by
  induction t generalizing rest fuel with
  | add a b ha hb | mul a b ha hb =>
    cases fuel with
    | zero => simp [emit] at h
    | succ k =>
      simp only [emit, List.length_cons, Nat.succ_le_succ_iff] at h
      rw [term]
      simp [emit, token_cons, ha _ k h, hb _ k (Nat.le_trans (rest_le a (emit b rest)) h)]
  | neg a ha | pow a _ ha =>
    cases fuel with
    | zero => simp [emit] at h
    | succ k =>
      simp only [emit, List.length_cons, Nat.succ_le_succ_iff] at h
      rw [term]
      simp [emit, token_cons, ha _ k h, parseNat, -Nat.toString_eq_repr]
  | _ =>
    cases fuel with
    | zero => simp [emit] at h
    | succ k =>
      rw [term]
      simp [emit, token_cons, parseRat, -Int.toString_eq_repr, -Nat.toString_eq_repr]

/-- The reply format read by Python, applied to the decider's results. -/
def printed (mid : Bool) (m : List Rat) : String :=
  " ".intercalate ((if mid then "1" else "0") :: toString m.length ::
    m.flatMap fun q => [toString q.num, toString q.den])

/-- Exact graph of the shipped op at the token boundary: every encoding succeeds with the printed
    decider value and no other input succeeds. `run` supplies its own fuel from the request length. -/
theorem run_agrees (ts : List String) (answer : String) :
    MomentApi.run.run' ts = .ok answer ↔
      ∃ t : Term, ts = encode t ∧ answer = printed t.norm.mid (moments t) := by
  constructor
  · intro h
    cases ts with
    | nil => cases h
    | cons op ts =>
      by_cases hop : op = "moment"
      · subst op
        simp [MomentApi.run, token_cons] at h
        cases ht : (term ts.length.succ).run ts with
        | error e =>
          rw [ht] at h
          cases h
        | ok pair =>
          obtain ⟨t, rest⟩ := pair
          change (term ts.length.succ).run ts = pure (t, rest) at ht
          rw [ht, pure_bind] at h
          by_cases he : "moment" :: ts = encode t
          · refine ⟨t, he, ?_⟩
            cases rest <;> simp [he, printed] at h ⊢ <;> cases h <;> rfl
          · simp [he] at h
            cases rest <;> cases h
      · simp [MomentApi.run, token_cons, hop] at h
        cases h
  · rintro ⟨t, rfl, rfl⟩
    simp [MomentApi.run, encode, token_cons, term_encode t [] _ (Nat.le_succ _), printed]
    rfl

end TensorEngine.Core.Moment
