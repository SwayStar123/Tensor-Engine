/- Update rank (`Assumptions.update_ranks`, the rules' `rank`): the setting of a flat update's counted rank
   (`rules.update_gains`), decided from its transform's descriptor (`Core/Structure.lean`, trusted as the transform's).
   The engine's `Optimizer.rank_for` is this decision (`tensor_engine/core.py` `update_rank`), and a certificate's replay
   reads it from the `xf` lines in place of the `ur` entry (`Core/Cert.lean`), but for an exact rank, whose value the
   descriptor does not carry. Soundness: `Proofs/Core/Rank.lean`. Lean core only. -/
import TensorEngine.Core.Structure

namespace TensorEngine.Core.Structure

open TensorEngine.Rules

/-- The rank cap of the descriptor's flat step: an orthogonalised or SOAP step's own, one for a rank-one gradient's
    balanced step (`update_norms.Balanced.cap`), none for the others. -/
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

/-- The rank entry a replay on that ray reads (`Assumptions.updateRanks`; none: no entry, as for an exact rank, whose
    value the descriptor does not carry). -/
def Cap.setting (weights : Exp) (axis : String) : Cap → Option RankSetting
  | .mono e => some (.cap (along weights axis e))
  | _ => Option.none

end TensorEngine.Core.Structure
