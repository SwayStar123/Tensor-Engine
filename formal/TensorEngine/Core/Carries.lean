/- A lower replay that drops terms (`Cert.replay`: the unattained roles' parts, `Expr.dropRoles`) keeps a channel's
   scale only where one of its kept terms is at least every term of the full replay in that channel, at the
   certificate's point. Trusted: the dropped parts' terms are summands of the change they sit in, and the values are
   the terms' scales at x* (`Proofs/Core/Carries.lean` proves what the comparison gives). Lean core only. -/

namespace TensorEngine.Core.Cert

/-- No kept term is above every full term of its channel, and in each channel the kept terms have a term in, one is at
    least every full term of it (the `(channel, value at x*)` of each term): the channel's peak is the full one. A
    channel with no kept term is a dropped emission's alone, or a replay left with no terms: no row reads it, and a
    row left unmatched is refused by the attainment table. -/
def carries (full kept : List (String × Rat)) : Bool :=
  kept.all (fun (ch, w) => full.any fun (ch', v) => ch' == ch && w ≤ v) &&
    kept.all fun (ch, _) => (full.filter (·.1 == ch)).all fun (_, v) => kept.any fun (ch', w) => ch' == ch && v ≤ w

end TensorEngine.Core.Cert
