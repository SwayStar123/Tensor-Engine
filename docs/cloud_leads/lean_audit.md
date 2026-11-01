# Lean statement audit (Codex Cloud, gpt-6.1-sol, read-only review)

Lean checks proofs, not statements. Audit whether each claim in your group proves what the repo says it proves, and what
the engine relies on. Read `CLAUDE.md` ("Theory-only engine", "Formal work verifies the engine") and
`docs/cloud_tasks.md` ("Statement quality bar"), then `tensor_engine/claims/__init__.py` and `core.py` (how a `Claim`
ties prose, exponent reading and Lean statement together).

**For every claim in your group,** read:
- its `Claim` in `tensor_engine/claims/<module>.py` (`statement`, `terms`, `constants`, `used_by`, stated assumptions);
- the generated statement in `formal/TensorEngine/Generated/<Area>.lean`;
- its proof theorem(s) in `formal/TensorEngine/Proofs/...` (`<claim>_identity_holds`, `<claim>_scaling_holds` and any
  headline theorem the claim cites);
- every engine function in `used_by`, to see what the engine reads from it.

**Then judge, with a quote of the exact Lean line for each finding:**
1. **Prose vs Lean.** Does the Lean statement say what `statement` says? Look for:
   - over-claims: expectation stated where in probability is proved, all n where large n is proved, any activation
     where tanh is proved;
   - under-claims;
   - a different object than named.
2. **Engine reliance.** Does the theorem imply what the `used_by` code takes from it (the exponent reading, a constant,
   a sign, a regime)? Flag an engine reading that holds only under a hypothesis the engine never states.
3. **Vacuity.** Look for:
   - hypotheses that are unsatisfiable, or that imply the conclusion (restating it);
   - existential constants that hide n- or input-dependence;
   - a conclusion that is trivially true (e.g. a bound by ∞, or an `∃` met by 0).
   Name a witness if one exists in the repo; flag if none does.
4. **Tie to the shipped code.** Is the Lean object the executed op (`Ops/`, `OpsReal/` bridges, `primcheck`), or a
   separate model? If separate, is the gap stated in the prose?
5. **Quantifiers and limits.** Check the order of quantifiers, uniformity, the mode of convergence, and what is held
   fixed.

**Severity:**
- **must-fix:** the engine relies on something the Lean doesn't prove, or a statement is vacuous.
- **should-fix:** prose overstates, or a gap is unstated.
- **fine:** no finding.

Be adversarial: the default question is "what would make this theorem true while the engine's use of it is wrong?" Don't
pad: a claim with no finding gets one line.

**Output.**
- Write `lean_audit/<GROUP>.md` with one entry per claim: claim name, verdict, then for each finding the severity, the
  Lean quote (file:line), and one or two sentences.
- Change nothing else.
- End with a summary table of counts per severity, in the file and in your final message.
- You don't need to build Lean, but you may if it helps to check a statement.

Your group (module files in `tensor_engine/claims/`):
