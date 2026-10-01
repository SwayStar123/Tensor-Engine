"""The engine's primitive claims, in one place: used by the rules and exported to Lean.

Every scaling rule is built from a few exact finite-size identities about second moments. Each
`Claim` holds:
  * the identity in words (``statement``);
  * its exponent reading: the output's scale exponent as a max of linear forms in named input
    exponents (``terms``). `rules.py` computes its gains from these coefficients, never from
    literals of its own;
  * a Lean 4 (Mathlib) statement template. `lean_source()` fills in the coefficients and emits
    `formal/TensorEngine/Generated.lean`.

So the implementation and the formal statement cannot silently diverge:
  * change a coefficient here and the engine's rules and the generated Lean statement change
    together;
  * `tests/test_claims.py` fails if the committed Generated.lean is stale;
  * the hand-written proofs (`formal/TensorEngine/Proofs.lean`) are checked by Lean against whatever
    was generated, and the test reports which claims are proved without `sorry`.

Regenerate after editing a claim:  python -m tensor_engine.claims --write
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .exponents import Mono

GENERATED = Path(__file__).resolve().parent.parent / "formal" / "TensorEngine" / "Generated.lean"


@dataclass(frozen=True)
class Claim:
    name: str
    used_by: str                                     # where the engine uses it
    statement: str                                   # the exact identity, in words
    terms: tuple[tuple[tuple[str, Fraction], ...], ...]   # output exponent = max over terms of sum coef * input
    lean_identity: str                               # Lean Prop: the exact finite-size identity
    lean_scaling: str                                # Lean Prop: its exponent reading; {c<i>_<input>} placeholders

    def exponent(self, **inputs: Mono) -> list[Mono]:
        """The output exponent's terms (their max is the exponent) for the given input exponents."""
        out = []
        for term in self.terms:
            m = Mono()
            for name, coef in term:
                m = m + inputs[name] * coef
            out.append(m)
        return out

    def coef(self, term: int, name: str) -> Fraction:
        return dict(self.terms[term]).get(name, Fraction(0))

    def lean(self) -> str:
        values = {f"c{i}_{name}": _lean_real(coef) for i, term in enumerate(self.terms) for name, coef in term}
        return (f"/-- {self.statement}\n    Used by: {self.used_by}. -/\n"
                f"def {self.name}_identity : Prop :=\n{_indent(self.lean_identity)}\n\n"
                f"/-- Exponent reading of `{self.name}_identity` (coefficients generated from the engine). -/\n"
                f"def {self.name}_scaling : Prop :=\n{_indent(self.lean_scaling.format(**values))}\n")


def _lean_real(q: Fraction) -> str:
    q = Fraction(q)
    return f"({q.numerator} : ℝ)" if q.denominator == 1 else f"(({q.numerator} : ℝ) / {q.denominator})"


def _indent(text: str) -> str:
    return "\n".join("  " + line if line else line for line in text.strip("\n").splitlines())


F = Fraction

SUM_OF_MEAN_PLUS_NOISE = Claim(
    name="sum_of_mean_plus_noise",
    used_by="rules.sum_gains (every sum: aligned / independent / diluted), rules.init_gain",
    statement=("For K terms m + xi_j with xi_j independent, mean zero, second moment s^2: "
               "E[(sum_j (m + xi_j))^2] = K^2 m^2 + K s^2. In exponents (K = N^k, m = N^mean, s = N^noise) "
               "the sum's scale is max(k + mean, k/2 + noise)."),
    terms=((("size", F(1)), ("mean", F(1))), (("size", F(1, 2)), ("noise", F(1)))),
    lean_identity="""
∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
  (K : ℕ) (m s : ℝ) (ξ : Fin K → Ω → ℝ),
  (∀ j, MemLp (ξ j) 2) →
  iIndepFun (fun _ => inferInstance) ξ →
  (∀ j, ∫ ω, ξ j ω = 0) →
  (∀ j, ∫ ω, (ξ j ω) ^ 2 = s ^ 2) →
  ∫ ω, (∑ j, (m + ξ j ω)) ^ 2 = (K : ℝ) ^ 2 * m ^ 2 + (K : ℝ) * s ^ 2
""",
    lean_scaling="""
∀ (N k μ σ : ℝ), 0 < N →
  (N ^ k) ^ 2 * (N ^ μ) ^ 2 + N ^ k * (N ^ σ) ^ 2
    = (N ^ ({c0_size} * k + {c0_mean} * μ)) ^ 2 + (N ^ ({c1_size} * k + {c1_noise} * σ)) ^ 2
""",
)

LINEAR_INIT_FORWARD = Claim(
    name="linear_init_forward",
    used_by="rules.forward (linear, random init: sigma + init_gain(fan_in) + x)",
    statement=("A random linear map at init: W_j independent, mean zero, second moment s^2, x fixed: "
               "E[(sum_j W_j x_j)^2] = s^2 sum_j x_j^2. With n = N^f inputs of RMS N^x and s = N^sigma, "
               "the output's scale exponent is sigma + f/2 + x."),
    terms=((("sigma", F(1)), ("fan_in", F(1, 2)), ("x", F(1))),),
    lean_identity="""
∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
  (n : ℕ) (s : ℝ) (W : Fin n → Ω → ℝ) (x : Fin n → ℝ),
  (∀ j, MemLp (W j) 2) →
  iIndepFun (fun _ => inferInstance) W →
  (∀ j, ∫ ω, W j ω = 0) →
  (∀ j, ∫ ω, (W j ω) ^ 2 = s ^ 2) →
  ∫ ω, (∑ j, W j ω * x j) ^ 2 = s ^ 2 * ∑ j, x j ^ 2
""",
    lean_scaling="""
∀ (N f σ ξ : ℝ), 0 < N →
  (N ^ σ) ^ 2 * (N ^ f * (N ^ ξ) ^ 2) = (N ^ ({c0_sigma} * σ + {c0_fan_in} * f + {c0_x} * ξ)) ^ 2
""",
)

ALIGNED_UPDATE_ACTION = Claim(
    name="aligned_update_action",
    used_by="rules.update_gains ('aligned': an update built from the input acts with gain fan_in)",
    statement=("An update aligned with the input, dW_j = a x_j, acts on x as sum_j dW_j x_j = a sum_j x_j^2 "
               "(exactly). With n = N^f inputs of RMS N^x and update entries of scale N^u (u = exponent of a "
               "plus x), the output's exponent is u + f + x."),
    terms=((("update", F(1)), ("fan_in", F(1)), ("x", F(1))),),
    lean_identity="""
∀ (n : ℕ) (a : ℝ) (x : Fin n → ℝ),
  ∑ j, (a * x j) * x j = a * ∑ j, x j ^ 2
""",
    lean_scaling="""
∀ (N f α ξ : ℝ), 0 < N →
  N ^ α * (N ^ f * (N ^ ξ) ^ 2) = N ^ ({c0_update} * (α + ξ) + {c0_fan_in} * f + {c0_x} * ξ)
""",
)

CLAIMS = {c.name: c for c in (SUM_OF_MEAN_PLUS_NOISE, LINEAR_INIT_FORWARD, ALIGNED_UPDATE_ACTION)}


def lean_source() -> str:
    header = ("/- GENERATED by `python -m tensor_engine.claims --write` from tensor_engine/claims.py.\n"
              "   Do not edit: change the claim in Python and regenerate. Proofs live in Proofs.lean. -/\n"
              "import Mathlib\n\n"
              "open MeasureTheory ProbabilityTheory\n\n"
              "namespace TensorEngine\n\n")
    return header + "\n".join(c.lean() for c in CLAIMS.values()) + "\nend TensorEngine\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="write formal/TensorEngine/Generated.lean")
    args = ap.parse_args()
    if args.write:
        GENERATED.parent.mkdir(parents=True, exist_ok=True)
        GENERATED.write_text(lean_source(), encoding="utf-8")
        print(f"wrote {GENERATED}")
    else:
        print(lean_source())


if __name__ == "__main__":
    main()
