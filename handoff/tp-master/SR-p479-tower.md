# Statement review: origin/cl-136-p479-tower (P479 tower claims)

Verdict: **FIX** (one must-fix, docs only; the statements are sound and faithful).

## 1. vardim_borel_tower (Theorem 4, margin form)
- `Witness U k r` = a `Refocusing` tree plus a clean read path `k → first → rest` (reads chain, `Once` through
  `stop`, path matrices distinct (`fresh`) and disjoint from the tree's (`clean`)). The program
  (`Witness.program`) is the skeleton with gates: `1` at r, the linear chain `eg u (prev j)` on the tree, window
  `1{|z|≤1}` at `first`, tail `1{|z|≥1}` after it (paper's ρ fixed to 1), 0 elsewhere. This is the paper's witness.
- `exact_failure` rewrites `bad` (defined via `Program.average` on `matsLaw`) as `Program.run ⁻¹' F` and transports it
  through `resampleGen_law` to the Lemma 0 trial: built on the real VarDim run. Centres come from the
  real population (`realLimit`, `pivot`): pivot = q*, linear centre = M_T, nonzero centre = 1.
- `widths n` = input class of each path step; `widths_eq` gives E_1 = n_{o_k}. Iterates = `length` = L, applied to E_L:
  the paper's log^{(j)} E_j with j = L (the witness path ends at the tested step, so any j is a prefix witness).
  `widths` is `first :: rest` mapped, never empty; the final output width is not used (matches the paper).
- `block.bounded` bounds each proper closed subtree's gain: the paper's "inner subtrees bounded" (A15), giving bounded q*.
- Conclusion `c ≤ P(bad)` uniformly for minDim ≥ N: positive-probability failure of a test against its own centre,
  i.e. failure to track. Proof uses Markov (K = 0) with constant (1/2)^L per layer, so only E_L enters: stronger
  hypothesis-wise than the paper, weaker conclusion (c > 0, not → 1), which is still the paper's "fails to track".
- Not vacuous: the margin needs M_T² ≳ 2q* log^{(L)} E_L, reachable with disparate widths (e.g. g = A1, y = Aᵀg).

## 2. vardim_tower_window
`rare` = [n]: n·p ≤ ½; n::m::ns: recurse on exp(−1/(2·max(e²p, K log n/n))). With p_1 = exp(−(M−2)²/(2q*t)),
t > 1, this is the paper's (W_L) recursion with ρ = 1 and cap ½ instead of E^{−δ}. Faithful.

## 3. vardim_polynomial_pivot_floor / vardim_borel_pivot_floor
- `Leading`: recursive "top coefficient in the last coordinate is again Leading, ending in a nonzero constant".
  Every nonzero polynomial satisfies it; it does not presuppose the floor. Narrower than the paper's (a): every gate
  < K must be Leading, so programs with zero gates (paper: zero-pivot coordinates substituted as 0) are not covered.
  The claim text ("Nonzero polynomial gates") says so.
- Borel floor: the Stein premise `|stein j i| ≤ (2Λ·previous pivot j)^a` involves only earlier pivots (no
  circularity); the theorem's content (box-density iteration, tower T_{j+1} = exp(C(Λ T_j)^a)) is real and matches the
  paper. It is acceptable as a stated premise, but Λ is a free parameter, not 1 + max_T M_T; the paper's
  1/π_n ≤ T_K(Λ_n) needs Lemma 2(1)'s estimate, which is not proved here.

## 4. vardim_shifted_variance
Correct: p(b+√q x) has x^m coefficient a_m q^{m/2}; its He_m component gives variance ≥ a_m² m! q^m. m > 0 and q > 0
needed and present. (Mathlib `variance` is 0 off L², but polynomial Gaussians are in L², and the proof is sound.)

## 5. Generated/Readings.lean
Legitimate: `attainment.readings_lean` lists every `Bounds.UPPER` claim in `upperClaims`;
`vardim_borel_pivot_floor` is UPPER with 0 terms. This is the generator's output, not an unrelated change.

## Must-fix
1. Borel floor docs (`borel_floor` docstring, the claim `statement`, the formalization.md line) must say the Stein
   estimate is paper Lemma 2(1)'s, assumed and not proved here, and that Λ is unconstrained (not tied to max_T M_T),
   so the paper's 1/π_n ≤ T_K(Λ_n) is not yet obtained. The current docstring ("the coefficient upper estimate
   suffices, with no pivot or moment bounds assumed") does not say this.

## Should-fix
- `∀ K` in `vardim_tower_window` is redundant: `rare` is monotone, so `rare K` implies `rare 0` (and K < 0 equals K = 0).
  Drop K, or stop calling the floors "optional Chernoff floors" in docs.
- `cap_chernoff` (EXTRA_THEOREMS) is used by no claim: use it (a high-probability failure version) or delete it.
- Add a concrete `Witness` instance (the two-use slice plus one path step) to show the type is inhabited.
- `Leading` docstring "after deleting zero coordinates" is misleading (zero gates are excluded). Covering zero gates
  (paper's (a)) would be the stronger statement.
- Theorem 4 docstrings could mention ρ = 1 and that failure means probability ≥ c > 0.
