/- `rulecheck`: evaluates the Lean model of the engine's exponent rules (`TensorEngine/Rules/Model.lean`) on
   queries read from stdin, one per line, printing one answer line each. Protocol (query keys, value syntax,
   answer format): `TensorEngine/Rules/Protocol.lean`. Used by `tests/test_rulecheck_differential.py`, which
   compares the answers with `tensor_engine/rules.py` on every op of real derivations. -/
import TensorEngine.Rules.Protocol

partial def loop (stdin : IO.FS.Stream) (stdout : IO.FS.Stream) : IO Unit := do
  let line ← stdin.getLine
  if line.isEmpty then return
  let line := line.trimAsciiEnd.toString
  if !line.isEmpty then
    stdout.putStrLn (TensorEngine.Rules.Protocol.evalLine line)
  loop stdin stdout

def main : IO Unit := do
  let stdout ← IO.getStdout
  loop (← IO.getStdin) stdout
  stdout.flush
