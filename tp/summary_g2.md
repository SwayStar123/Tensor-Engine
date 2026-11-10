Implemented G2 with fixed-axis sums and unrolled products, including zero-safe gradients and preservation of later prefixes’ leading orders.

Added value/VJP, covariance, finite-training, and reference tests. Updated coverage registration. `TP_SCOPE.md` is unchanged.

Syntax and whitespace checks passed; independent review found no remaining issues. Pytest remains unrun: `CLAUDE.md` requires cloud testing, and sandbox restrictions blocked commit/push.