"""The engine's primitive claims, in one place: used by the rules and exported to Lean.

Every scaling rule is built from a few exact finite-size identities about second moments. Each
`Claim` holds:
  * the identity in words (``statement``);
  * its exponent reading: the output's scale exponent as a max of linear forms in named input
    exponents (``terms``). `rules.py` computes its gains from these coefficients, never from
    literals of its own;
  * a Lean 4 (Mathlib) statement template. `lean_source()` fills in the coefficients and emits
    `formal/TensorEngine/Generated.lean`. Where an op is involved, the statement is about the op's
    executable Lean definition (`formal/TensorEngine/Ops.lean`, e.g. `Ops.linear`), the same
    definition that `tests/test_lean_differential.py` evaluates on Float and compares with
    `tensor_engine/torch_ops.py`.

So the implementation and the formal statement cannot silently diverge:
  * change a coefficient here and the engine's rules and the generated Lean statement change
    together;
  * the claims are about the computation torch executes (up to floating-point rounding, which the
    differential test bounds), not about a separate mathematical restatement of it;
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

_PROBABILITY = """∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]"""

SUM_OF_MEAN_PLUS_NOISE = Claim(
    name="sum_of_mean_plus_noise",
    used_by="rules.sum_gains (every sum: aligned / independent / diluted), rules.init_gain",
    statement=("For K terms m + xi_j with xi_j independent, mean zero, second moment s^2: "
               "E[(sum_j (m + xi_j))^2] = K^2 m^2 + K s^2 (the sum as executed: `Ops.sumFin`). In exponents "
               "(K = N^k, m = N^mean, s = N^noise) the sum's scale is max(k + mean, k/2 + noise)."),
    terms=((("size", F(1)), ("mean", F(1))), (("size", F(1, 2)), ("noise", F(1)))),
    lean_identity=_PROBABILITY + """
  (K : ℕ) (m s : ℝ) (ξ : Fin K → Ω → ℝ),
  (∀ j, MemLp (ξ j) 2) →
  iIndepFun ξ →
  (∀ j, ∫ ω, ξ j ω = 0) →
  (∀ j, ∫ ω, (ξ j ω) ^ 2 = s ^ 2) →
  ∫ ω, (Ops.sumFin K fun j => m + ξ j ω) ^ 2 = (K : ℝ) ^ 2 * m ^ 2 + (K : ℝ) * s ^ 2
""",
    lean_scaling="""
∀ (N k μ σ : ℝ), 0 < N →
  (N ^ k) ^ 2 * (N ^ μ) ^ 2 + N ^ k * (N ^ σ) ^ 2
    = (N ^ ({c0_size} * k + {c0_mean} * μ)) ^ 2 + (N ^ ({c1_size} * k + {c1_noise} * σ)) ^ 2
""",
)

LINEAR_INIT_FORWARD = Claim(
    name="linear_init_forward",
    used_by="rules.forward (linear, random init)",
    statement=("A random linear map at init, as executed (`Ops.linear`: y_i = (sum_j W_ij x_j) * k with the "
               "fused factor k): row i's entries W_ij independent, mean zero, second moment s^2, x fixed: "
               "E[y_i^2] = k^2 s^2 sum_j x_j^2. With n = N^f inputs of RMS N^x, s = N^sigma and k = N^factor, "
               "the output's scale exponent is sigma + f/2 + x + factor."),
    terms=((("sigma", F(1)), ("fan_in", F(1, 2)), ("x", F(1)), ("factor", F(1))),),
    lean_identity=_PROBABILITY + """
  (m n : ℕ) (k s : ℝ) (W : Fin m → Fin n → Ω → ℝ) (x : Fin n → ℝ) (i : Fin m),
  (∀ j, MemLp (W i j) 2) →
  iIndepFun (W i) →
  (∀ j, ∫ ω, W i j ω = 0) →
  (∀ j, ∫ ω, (W i j ω) ^ 2 = s ^ 2) →
  ∫ ω, (Ops.linear k (fun i' j => W i' j ω) x i) ^ 2 = k ^ 2 * (s ^ 2 * ∑ j, x j ^ 2)
""",
    lean_scaling="""
∀ (N f σ ξ κ : ℝ), 0 < N →
  (N ^ κ) ^ 2 * ((N ^ σ) ^ 2 * (N ^ f * (N ^ ξ) ^ 2))
    = (N ^ ({c0_sigma} * σ + {c0_fan_in} * f + {c0_x} * ξ + {c0_factor} * κ)) ^ 2
""",
)

ALIGNED_UPDATE_ACTION = Claim(
    name="aligned_update_action",
    used_by="rules.update_gains ('aligned': an update built from the input acts with gain fan_in)",
    statement=("An update aligned with the input, dW_ij = a_i x_j, acts on x through the executed linear map "
               "(`Ops.linear`, fused factor k) as y_i = k a_i sum_j x_j^2 (exactly). With n = N^f inputs of "
               "RMS N^x and update entries of scale N^u (u = exponent of a plus x), the output's exponent is "
               "u + f + x (plus the factor's exponent, which the rule adds as for every use of the map)."),
    terms=((("update", F(1)), ("fan_in", F(1)), ("x", F(1))),),
    lean_identity="""
∀ (m n : ℕ) (k : ℝ) (a : Fin m → ℝ) (x : Fin n → ℝ) (i : Fin m),
  Ops.linear k (fun i' j => a i' * x j) x i = k * (a i * ∑ j, x j ^ 2)
""",
    lean_scaling="""
∀ (N f α ξ : ℝ), 0 < N →
  N ^ α * (N ^ f * (N ^ ξ) ^ 2) = N ^ ({c0_update} * (α + ξ) + {c0_fan_in} * f + {c0_x} * ξ)
""",
)

RMS_NORM_OUTPUT = Claim(
    name="rms_norm_output",
    used_by="rules.forward / rules.delta (norm: output scale, and the saturation bound of its change)",
    statement=("RMSNorm as executed (`Ops.rmsnormGain`: x_i / sqrt(ms + eps) * g, ms = mean_j x_j^2, eps >= 0 "
               "inside the square root; torch_ops uses eps = 1e-12) with a uniform gain g (as at init, where "
               "the gain is all ones; the identity is not stated for a non-uniform gain), for every input x: "
               "mean_i out_i^2 = g^2 ms / (ms + eps), and hence <= g^2. Deterministic. So the output's scale is "
               "the gain's, independent of x's, up to the factor ms / (ms + eps) = 1 - O(eps / ms) (assumes "
               "ms >> eps, i.e. inputs not at the 1e-6 RMS level); every output, and so every change of the "
               "output, is bounded by |g| in RMS (the saturation of a norm's change). Exponent: gain."),
    terms=((("gain", F(1)),),),
    lean_identity="""
∀ (n : ℕ) (eps g : ℝ) (x : Fin n → ℝ), 0 ≤ eps →
  Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => g) x)
      = g ^ 2 * (Ops.meanSquare n x / (Ops.meanSquare n x + eps)) ∧
    Ops.meanSquare n (Ops.rmsnormGain eps (fun _ => g) x) ≤ g ^ 2
""",
    lean_scaling="""
∀ (N γ : ℝ), 0 < N →
  (N ^ γ) ^ 2 = (N ^ ({c0_gain} * γ)) ^ 2
""",
)

ROPE_ROTATION = Claim(
    name="rope_rotation",
    used_by="rules.forward / rules.delta (rope)",
    statement=("RoPE as executed (`Ops.rope`, rotate-half, angle_i = t base^(-2i/d)) at any position t and base "
               "preserves the sum of squares, sum_j rope(x)_j^2 = sum_j x_j^2, and is linear, so a change dx "
               "of the input changes the output by rope(dx). Deterministic. Exponent: that of its input "
               "(for the output and for its change)."),
    terms=((("x", F(1)),),),
    lean_identity="""
∀ (base : ℝ) (t h : ℕ) (x dx : Fin (h + h) → ℝ),
  (∑ j, (Ops.rope base t h x j) ^ 2 = ∑ j, x j ^ 2) ∧
    ∀ j, Ops.rope base t h (fun j' => x j' + dx j') j - Ops.rope base t h x j = Ops.rope base t h dx j
""",
    lean_scaling="""
∀ (N ξ : ℝ), 0 < N →
  (N ^ ξ) ^ 2 = (N ^ ({c0_x} * ξ)) ^ 2
""",
)

ATTEND_MEAN_PLUS_NOISE = Claim(
    name="attend_mean_plus_noise",
    used_by="rules.forward (attend: weights x values summed over the keys)",
    statement=("Attention's weighted sum as executed (`Ops.attend`: sum_k p_k v_k) of values v_k = m + xi_k "
               "(xi_k independent, mean zero, second moment s^2) with fixed weights p: "
               "E[out^2] = (sum_k p_k)^2 m^2 + (sum_k p_k^2) s^2. With K = N^k keys of uniform weight N^w: "
               "the output's exponent is max(k + w + mean, k/2 + w + noise). Uniform softmax weights "
               "(w = -k) average independent values down by K^-1/2; the engine's value_independence beta "
               "sets the common part's relative size K^-beta/2 (an assumption, not part of this identity)."),
    terms=((("size", F(1)), ("weight", F(1)), ("mean", F(1))),
           (("size", F(1, 2)), ("weight", F(1)), ("noise", F(1)))),
    lean_identity=_PROBABILITY + """
  (T : ℕ) (p : Fin T → ℝ) (m s : ℝ) (ξ : Fin T → Ω → ℝ),
  (∀ k, MemLp (ξ k) 2) →
  iIndepFun ξ →
  (∀ k, ∫ ω, ξ k ω = 0) →
  (∀ k, ∫ ω, (ξ k ω) ^ 2 = s ^ 2) →
  ∫ ω, (Ops.attend p fun k => m + ξ k ω) ^ 2 = (∑ k, p k) ^ 2 * m ^ 2 + (∑ k, p k ^ 2) * s ^ 2
""",
    lean_scaling="""
∀ (N k w μ σ : ℝ), 0 < N →
  (N ^ k * N ^ w) ^ 2 * (N ^ μ) ^ 2 + (N ^ k * (N ^ w) ^ 2) * (N ^ σ) ^ 2
    = (N ^ ({c0_size} * k + {c0_weight} * w + {c0_mean} * μ)) ^ 2
      + (N ^ ({c1_size} * k + {c1_weight} * w + {c1_noise} * σ)) ^ 2
""",
)

CLAIMS = {c.name: c for c in (SUM_OF_MEAN_PLUS_NOISE, LINEAR_INIT_FORWARD, ALIGNED_UPDATE_ACTION,
                              RMS_NORM_OUTPUT, ROPE_ROTATION, ATTEND_MEAN_PLUS_NOISE)}


def lean_source() -> str:
    header = ("/- GENERATED by `python -m tensor_engine.claims --write` from tensor_engine/claims.py.\n"
              "   Do not edit: change the claim in Python and regenerate. Proofs live in Proofs.lean. -/\n"
              "import Mathlib\n"
              "import TensorEngine.OpsReal\n\n"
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
