I need to know whether a bounded-ratio exposure assumption suffices for the exposure-dependent scaling exponents of routed (MoE) parameters. A scaling engine assumes each expert is selected with probability exactly k/N given the realised router ("balanced exposure"); an earlier answer showed no executed balancer establishes this (realised loads can differ by O(1) under a shared-mean token law; a constant sign step two-cycles; one quantile sweep can leave O(1) error). It will be formalised in Lean 4 + Mathlib.

Give the complete result with full proofs. Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses and constants. If the target is false, give the counterexample and the strongest true replacement.

## Setting
N experts, top-k routing, B tokens per step, each expert e's parameters see the tokens routed to it; realised selection probabilities p_e (given the router and the token law). The engine's exposure-dependent rules: per-expert lr and Adam ε exponents and an SDE batch / duration clock with effective batch B·p_e, derived assuming p_e = k/N.

## Take as given (proved; quote, do not re-derive)
- Symmetry gives only E p_e = k/N; the realised p_e of a Gaussian router is random, O(1) away from k/N under a shared-mean token law and O(d^{-1/2}) for centred inputs.
- Exact population quantile calibration balances loads.

## Target
1. If c·k/N ≤ p_e ≤ C·k/N for all e, uniformly along width d, N and steps, then every exposure-dependent exponent is unchanged (only constants move); give the constants' dependence on c, C.
2. Conditions on the token law (finite vocabulary V vs continuous; shared mean vs centred) and on N(d) under which the ratio stays bounded, and a counterexample where min_e p_e·N/k → 0 as N grows (an expert starved at the exponent level).
