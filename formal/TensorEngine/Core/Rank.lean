/- Update rank (`Assumptions.update_ranks`, the rules' `rank`): a flat step's cap, decided from its transform's
   descriptor (`Core/Structure.lean`, trusted as the transform's); `Optimizer.rank_for` takes it (`core.update_rank`),
   and a certificate's replay reads it from the `xf` lines (`Core/Cert.lean`), an exact rank's value aside. Soundness:
   `Proofs/Core/Rank.lean`. Lean core only. -/
import TensorEngine.Core.Structure

namespace TensorEngine.Core.Structure

open TensorEngine.Rules

/-- The rank cap of the descriptor's flat step: an orthogonalised or SOAP step's own, one for a rank-one gradient's
    balanced step (`update_norms.Balanced.cap`), none for the others (an entrywise normalised step: its division need
    not keep the inner's rank). -/
def Desc.cap : Desc → Cap
  | .spectral c | .rotated _ _ _ _ _ c => c
  | .balanced true _ => Cap.one
  | _ => .none

/-- The update rank: the cap where the structure is flat, else none (only a flat update's gain reads one). -/
def Desc.rank (d : Desc) : Cap := if d.decide == .flat then d.cap else .none

/-- `_` none, `exact` an exact rank, else the cap's mono (`Exp.toStr`). -/
def Cap.str : Cap → String
  | .none => "_"
  | .exact => "exact"
  | .mono e => e.toStr

/-- A monomial's exponent on the ray of rates `weights`, under the key `axis` (`rulecheck_fields.Along`). -/
def along (weights : Exp) (axis : String) (e : Exp) : Exp :=
  Exp.build [axis] fun _ => e.foldl (fun s (a, p) => s + p * weights.get a) 0

/-- The rank entry a replay on that ray reads for a mono cap; none: no entry (`withRanks` never asks for an exact
    rank's). -/
def Cap.setting (weights : Exp) (axis : String) : Cap → Option RankSetting
  | .mono e => some (.cap (along weights axis e))
  | _ => Option.none

end TensorEngine.Core.Structure
