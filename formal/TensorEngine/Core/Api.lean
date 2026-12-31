/- The verified core's one entry point (`te_core_call`, exported to C for `tensor_engine/core.py`).

   Single-line queries: `Core/Queries.lean`. Nested quadrature: `Core/NestApi.lean`. A `cert` request checks a
   derivation's solves (`Core/Chain.lean`), a `cert-relaxed` request proposes rows its checker justifies in place of
   rejected ones (`Cert.relaxedRows`), a `solver` request runs the solver checkers on them (`Core/SolverData.lean`);
   an `overlap` request decides the score-value overlaps of a bound graph's lines (`Core/Overlap.lean`), a `product`
   request its contractions' product laws (`Core/Product.lean`), a `witness` request `end_to_end`'s hypotheses on a
   certificate (`Core/Witness.lean`), a `term-bind` request each op's term against its kernel's witness
   (`Core/TermBind.lean`). `adam-compile` diagnoses a single solve; only `cert` returns the graph
   digest for the emitter to check.
   A `cuts` request returns a certificate's split reads and copy cuts (`Cert.decideCuts`).
   `cert-whatif <family>|...` accepts those blocker families (`decided`: the engine's decisions): never a verdict. -/
import TensorEngine.Core.AdamOrder
import TensorEngine.Core.NestApi
import TensorEngine.Core.Queries
import TensorEngine.Core.SolverData
import TensorEngine.Core.TermBind
import TensorEngine.Core.Witness

namespace TensorEngine.Core.Api

@[export te_core_call]
def call (request : String) : String :=
  let reply := match request.splitOn "\n" with
    | "nest" :: lines => NestApi.answer false lines
    | "nest-shift" :: lines => NestApi.answer true lines
    | "adam-compile" :: certificate => do
      let c ← Cert.parse ("\n".intercalate certificate)
      if Rules.Protocol.str c.assume "adBatch" == "-" then
        discard <| AdamCompile.compileBound c
      else
        discard <| AdamCompile.compileOrderBound c
      return "closed"  -- diagnostic only: no credit or claim of trainer fidelity
    | "cert" :: certificate => Cert.answer ("\n".intercalate certificate)
    | "cert-relaxed" :: certificate => Cert.relaxedAnswer ("\n".intercalate certificate)
    | "overlap" :: lines => Cert.overlapAnswer ("\n".intercalate lines)
    | "passes" :: lines => Cert.passesAnswer ("\n".intercalate lines)
    | "cuts" :: certificate => Cert.cutsAnswer ("\n".intercalate certificate)
    | "lives" :: lines => Cert.livesAnswer ("\n".intercalate lines) false
    | "lives-strict" :: lines => Cert.livesAnswer ("\n".intercalate lines) true
    | "moments" :: lines => Cert.momentAnswer ("\n".intercalate lines)
    | "product" :: lines => Cert.productAnswer ("\n".intercalate lines)
    | "witness" :: certificate => Witness.answer ("\n".intercalate certificate)
    | "term-bind" :: certificate => TermBind.answer ("\n".intercalate certificate)
    | "solver" :: data => SolverData.answer ("\n".intercalate data)
    | first :: certificate => match first.dropPrefix? "cert-whatif ", first.dropPrefix? "witness-whatif " with
      | some families, _ => Cert.answer ("\n".intercalate certificate) (families.toString.splitOn "|")
      | _, some families => Witness.answer ("\n".intercalate certificate) (families.toString.splitOn "|")
      | Option.none, Option.none => query request
    | [] => query request
  match reply with
  | .ok answer => "ok " ++ answer
  | .error e => "error " ++ e

end TensorEngine.Core.Api
