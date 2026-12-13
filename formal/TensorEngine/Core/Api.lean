/- The verified core's one entry point (`te_core_call`, exported to C for `tensor_engine/core.py`).

   Single-line queries: `Core/Queries.lean`. Nested quadrature: `Core/NestApi.lean`.
   A `cert` request checks a derivation's solves (`Core/Chain.lean`).
   `cert-whatif <family>|...` accepts those blocker families (`decided`: the engine's decisions): never a verdict. -/
import TensorEngine.Core.Chain
import TensorEngine.Core.Queries
import TensorEngine.Core.NestApi

namespace TensorEngine.Core.Api

@[export te_core_call]
def call (request : String) : String :=
  let reply := match request.splitOn "\n" with
    | "nest" :: lines => NestApi.answer false lines
    | "nest-shift" :: lines => NestApi.answer true lines
    | "cert" :: certificate => Cert.answer ("\n".intercalate certificate)
    | first :: certificate => match first.dropPrefix? "cert-whatif " with
      | some families => Cert.answer ("\n".intercalate certificate) (families.toString.splitOn "|")
      | Option.none => query request
    | [] => query request
  match reply with
  | .ok answer => "ok " ++ answer
  | .error e => "error " ++ e

end TensorEngine.Core.Api
