# P449b2 referee — adversarial check of a Tensor Programs answer

You are an adversarial referee in probability theory. This is a read-and-think task: **write no files, edit nothing,
run no commands that change anything**; return your whole report as your reply text.

Below are (1) the prompt the author answered, with the refereed setting, givens and known counterexamples, and (2) the
author's answer. You did not write it. Check it line by line:
- every key step of every proof: does it follow? Name the first step that fails, and give a concrete counterexample to
  that step if you can;
- every hypothesis: is it used where claimed, is something used that is not assumed (rank stability, (LND), positive
  denominators, continuity, moment bounds, a coupling), are the quantifiers right (uniform in what, over which box);
- every counterexample: recompute it in full against the exact statement it claims to refute; check it meets every
  hypothesis of that statement;
- every claimed exponent or rate: check both the upper bound and the matching witness;
- consistency with the givens and the known counterexamples (an answer that contradicts a refereed counterexample is
  wrong somewhere).

Report, per target and per numbered result: ACCEPT / ACCEPT WITH FIXES (list the fixes, each precise enough to apply) /
REJECT (the failing step and why). End with: per target, the verdict you can certify (PROVED / REFUTED / OPEN) with
the exact statement that survives, and the must-fix list for a retry. Be ruthless; do not accept a step because it is
plausible. Do not re-solve the problem beyond what is needed to judge it.

Read both files in full with read_file (they are long; read every chunk):
- the prompt: `C:/Users/ASUS/.ccpool/worktrees/fa3c2092/results/p449/P449b2.md`
- the answer: `C:/Users/ASUS/.ccpool/worktrees/fa3c2092/results/p449/P449b2-neon.md` (it contains four concatenated drafts starting at lines 1, 169, 254 and 373; referee the LAST draft, lines 373 to the end, in full, and consult the earlier ones only where they disagree)
Optional context (read-only): the prior answers and referee reports in `C:/Users/ASUS/.ccpool/worktrees/fa3c2092/results/p449_prior/`, and the Lean tree `C:/Users/ASUS/.ccpool/worktrees/fa3c2092/formal/TensorEngine/Proofs/`.
