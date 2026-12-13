/- A lower replay that drops terms (`Cert.replay`: the unattained roles' parts, `Expr.dropRoles`) keeps a channel's
   scale only where one of its kept terms is at least every term of the full replay in that channel, at the
   certificate's point. Trusted: the dropped parts' terms are summands of the change they sit in, and the values are
   the terms' scales at x* (`Proofs/Core/Carries.lean` proves what the comparison gives). Lean core only. -/

namespace TensorEngine.Core.Cert

/-- Each channel the kept terms have a term in: every term of the full replay in it is at most a kept term of it
    (the `(channel, value at x*)` of each term). -/
def carries (full kept : List (String × Rat)) : Bool :=
  kept.all fun (ch, _) => (full.filter (·.1 == ch)).all fun (_, v) => kept.any fun (ch', w) => ch' == ch && v ≤ w

end TensorEngine.Core.Cert
