/- The verified core's one entry point (`te_core_call`, exported to C for `tensor_engine/core.py`).

   Single-line queries: `Core/Queries.lean`. A `cert` request checks a derivation's solves (`Core/Chain.lean`); an
   `overlap` request decides the score-value overlaps of a bound graph's lines (`Core/Overlap.lean`), a `product`
   request its contractions' product laws (`Core/Product.lean`).
   `cert-whatif <family>|...` accepts those blocker families (`decided`: the engine's decisions): never a verdict. -/
import TensorEngine.Core.Chain
import TensorEngine.Core.Queries

namespace TensorEngine.Core.Api

@[export te_core_call]
def call (request : String) : String :=
  let reply := match request.splitOn "\n" with
    | "cert" :: certificate => Cert.answer ("\n".intercalate certificate)
    | "overlap" :: lines => Cert.overlapAnswer ("\n".intercalate lines)
    | "product" :: lines => Cert.productAnswer ("\n".intercalate lines)
    | first :: certificate => match first.dropPrefix? "cert-whatif " with
      | some families => Cert.answer ("\n".intercalate certificate) (families.toString.splitOn "|")
      | Option.none => query request
    | [] => query request
  match reply with
  | .ok answer => "ok " ++ answer
  | .error e => "error " ++ e

end TensorEngine.Core.Api
