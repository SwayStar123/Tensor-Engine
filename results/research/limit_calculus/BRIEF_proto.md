# Prototype brief (limit-calculus research)

Repo /home/user/Tensor-Engine, branch cl-limit-calculus. Read CLAUDE.md (binding). Lean toolchain: `export
PATH=$HOME/.elan/bin:$PATH`. A cached build of the needed modules is running/has run (log
`/tmp/claude-0/s/139149184927/scratchpad/build2.log`; wait until it ends with `EXIT 0` before checking your file, with a
Monitor until-loop, never a plain sleep). NEVER run `lake build` yourself and never touch `formal/.lake` (the lead's
cache build owns it). Check your file with
`cd formal && LEAN_NUM_THREADS=2 lake env lean TensorEngine/Proofs/Proto/<YourFile>.lean` (single-file elaboration;
it reads the built oleans). If an import you need is not built, tell the lead in your final message instead of
building it. Never use `sorry`, `admit`, `axiom`, or `native_decide`. A partial prototype is reported as partial, with
exactly which step is missing.

**Goal.** Census finding: `Proofs/AdamNet/` (6.7k lines) proves the infinite-width limit of T executed Adam steps for
EVERY network of an IR (`AdamNet.Net`, `RE`, `Ins`; headlines `AdamNet.mom_limit`, `avg_limit`, `own_limit` in
`Proofs/AdamNet/Limit.lean`), yet the per-case directories (`Proofs/AdamBatch/` 7.5k, `Proofs/Programs/Adam/` ~6k,
`NormAdam/` 5.4k, `AttentionAdam/` 4.9k) re-prove the same closeness induction for their one network. Show, in Lean,
that an existing per-case headline is an INSTANCE of the general AdamNet theorem: write the network as an `AdamNet.Net`
value, discharge the hypotheses of `mom_limit` / `avg_limit` (WF, Reg, Bdd, consistency ...), and prove the per-case
statement (or the exact statement it is about, same conclusion) from it. If the per-case statement is about a
differently-defined executed network (its own `run`), you must also connect the two executed runs (an equality of
the executed quantities at every width); report the size of that bridge separately, since it is what a calculus
would make generic.

Put your work in a NEW file `formal/TensorEngine/Proofs/Proto/<YourFile>.lean` only (create the `Proto` dir). Do not
edit any other file. Report: (1) the target statement (quote path:line) and what you proved (full Lean statement);
(2) whether it is the per-case theorem verbatim, a weaker form, or the same conclusion under different hypotheses —
compare hypotheses one by one; (3) line counts: your instance file (split into: Net encoding, hypothesis discharge,
run bridge, final theorem) vs the bespoke proof it replaces (count the bespoke directory files the headline
transitively needs, e.g. via the imports chain; say how you counted); (4) what blocked you, if anything, and what a
general calculus would need to make the missing step free; (5) `lake env lean` output (must be clean: no errors, no
`sorry` warnings). Write the report to `results/research/limit_calculus/proto_<tag>.md`. Final message ≤ 25 lines.
Time budget: aim to finish within ~90 minutes of wall time; if the full instance is out of reach, deliver the
largest clean piece (e.g. the Net encoding + WF/Reg discharge + the limit for the network's moments) and report it
as partial.
