"""Certify a model's derivation (`tensor_engine.certificate`) and report: rows justified, the solved exponents
certified, the first blockers by family, and a what-if (never a verdict): the coverage with blocker families accepted
(the core's `cert-whatif`; `decided`: the engine's decisions; `tools/cert_whatif.py` searches them).

    python tools/derivation_certificate.py <model> [--optimizer sgd|...] [--save <dir>] [--accept <family>|...]
    python tools/derivation_certificate.py <model> --knock <premise> [--knock <premise> ...]

`--knock`: the rows the strict check stops justifying once the stated premises are dropped.

Models: `llama-dense` (the dense Llama release proxy, as `experiments.release.arms` traces it, under Adam), the model
zoo's `ZOO` and the derivation grid's graphs."""
from __future__ import annotations

import argparse
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path

from tensor_engine import ADAM, certificate, core, derive_for
from tensor_engine.model_zoo import models as M
from tensor_engine.rulecheck_fields import token
from tests.derivation_grid import GRAPHS, OPTIMIZERS

ZOO = ("mlp", "lookup_mlp", "prenorm_mlp_stack", "transformer", "gpt", "deep_transformer", "attention_block")


def plain(name: str, optimizer=ADAM):
    """The model's derivation without emission."""
    return inputs(name, optimizer)[0]


def inputs(name: str, optimizer=ADAM):
    """Derivation and, only for a concrete training recipe, the trainer used for emission."""
    if name == "llama-dense":
        from experiments.demos.predictions import TRACE_SEQ, proxy_config
        from experiments.release import arms, train
        from tensor_engine.setup_plan import Groups
        cfg = proxy_config("dense", seq=TRACE_SEQ)
        traced, d, _ = arms.derived(cfg)
        confirmed = arms.premised(d)
        groups = Groups(2**cfg.log2_lr, tuple(cfg.betas), arms.tuned_scale(cfg), cfg.eps, ADAM, cfg.weight_decay,
                        arms.reference_run(cfg), confirmed, stock=True)
        # train.main: whole global batches from Order, with _schedule applied to the initial group rates.
        steps = arms.EXECUTED(Fraction(cfg.tokens, cfg.batch_seqs * cfg.seq))
        return d, certificate.Trainer(
            traced, arms.construct(cfg), groups, training=arms.engine_training(d), confirmed=confirmed,
            steps=steps, seq=cfg.seq, batch=f"Order:{cfg.data_identity}:{cfg.seed}:{cfg.batch_seqs}",
            schedule=tuple(train._schedule(t, steps, cfg.warmup_frac, cfg.final_lr_frac) for t in range(steps)),
            clip=cfg.clip, hold_betas=cfg.engine_hold_betas)
    return derive_for(GRAPHS[name]() if name in GRAPHS else getattr(M, name)(), optimizer), None


def checked(emitted: list[certificate.Emitted], accept: frozenset) -> list[certificate.Report]:
    """Check a derivation with duals re-solved over the rows and pins the what-if accepts."""
    return certificate.check(certificate.redual(emitted, accept) if accept else emitted, accept)


def knocked_reports(emitted: list[certificate.Emitted], premises: list[str]) -> list[certificate.Report]:
    """The strict check of the chain without the stated ``premises`` (each must have been stated)."""
    chain = [e.text.split("\n") for e in emitted]
    for premise in premises:
        stated = [line.split(" ")[:2] == ["stated", token(premise)] for lines in chain for line in lines]
        if not any(stated):
            raise SystemExit(f"{premise!r} is not stated by this derivation")
        chain = [[line for line in lines if line.split(" ")[:2] != ["stated", token(premise)]] for lines in chain]
    return certificate.check([certificate.rebound(e, lines) for e, lines in zip(emitted, chain)])


def lost_rows(graph, e: certificate.Emitted, base: certificate.Report, knock: certificate.Report) -> list[str]:
    """The rows only the dropped premises justify: index, kind, sense (the variable's sign in the row), calls with
    their parameters, and the rejection the row falls to."""
    lines = e.text.split("\n")
    forms = [line.split()[2] for line in lines if line.startswith("row ")]
    calls = [line.split()[1] for line in lines if line.startswith("call ")]
    whys = [line.split() for line in lines if line.startswith("why ")]
    out = []
    for i in sorted(knock.rejected.keys() - base.rejected.keys()):
        _, kind, *rest = whys[i]
        text = f"row {i} {kind}"
        if kind in ("rule", "bound"):
            var = int(rest[0])
            text += f" {'>=' if certificate.entries(forms[i]).get(var, 0) < 0 else '<='} {e.variables[var]}"
        if kind not in ("rule", "bound", "require"):
            text += f" {rest[0]}"
        if kind in ("rule", "require") and rest[-1] != "-":
            used = sorted({graph.ops[int(calls[int(k)])].output.name for k in rest[-1].split(",")})
            text += f" calls {rest[-1]} of {','.join(used)}"
        out.append(f"{text}: {knock.rejected[i]}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("llama-dense", *ZOO, *GRAPHS))
    parser.add_argument("--optimizer", choices=tuple(OPTIMIZERS), help="default adam")
    parser.add_argument("--knock", action="append", help="a stated premise to drop, by exact name (repeatable; related "
                                                          "premises are not knocked automatically)")
    parser.add_argument("--save", type=Path, help="write the chain there")
    parser.add_argument("--accept", help="the families the what-if accepts, |-separated (default decided)")
    args = parser.parse_args()
    if args.knock and (args.accept or not core.available()):
        parser.error("--knock needs the built core and excludes --accept")
    if args.model == "llama-dense" and args.optimizer:
        parser.error("llama-dense is traced under Adam")
    optimizer = OPTIMIZERS[args.optimizer or "adam"]
    accept = args.accept or "decided"
    start = time.perf_counter()
    base, trainer = inputs(args.model, optimizer)
    g = base.graph if trainer is None else trainer.traced.graph
    print(f"trace and derive {time.perf_counter() - start:.1f} s, {len(g.ops)} ops")
    start = time.perf_counter()
    derivation, emitted = certificate.emit(lambda: derive_for(g, optimizer), optimizer, trainer=trainer)
    print(f"derive with emission {time.perf_counter() - start:.1f} s")
    print(f"exponents equal to a plain derive's: {derivation.scales == base.scales}")
    start = time.perf_counter()
    reports = certificate.check(emitted)
    print(f"checker {time.perf_counter() - start:.2f} s")
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        text = "\nsolve\n".join(e.text for e in emitted)
        (args.save / f"{args.model}.cert").write_text(text, encoding="utf-8")
    if args.knock:
        for k, (e, base, knock) in enumerate(zip(emitted, reports, knocked_reports(emitted, args.knock))):
            rows = lost_rows(g, e, base, knock)
            exponents = sum(v == "certified" for v in base.verdicts.values()) - sum(
                v == "certified" for v in knock.verdicts.values())
            print(f"solve {k}: {len(rows)} of {base.rows[1]} rows lost, {exponents} of {len(base.verdicts)} "
                  f"solved exponents no longer certified")
            print("\n".join(f"  {row}" for row in rows))
        return
    alternatives = checked(emitted, frozenset(accept.split("|")))
    for k, (e, report) in enumerate(zip(emitted, reports)):
        print(f"solve {k}: certificate {len(e.text.encode())} bytes, bound digest {e.bound_digest}")
        print(f"rows justified {report.rows[0]}/{report.rows[1]}" if report.rows else "rows: core unavailable")
        verdicts = report.verdicts
        print(f"certified {sum(v == 'certified' for v in verdicts.values())}/{len(verdicts)}")
        for v, verdict in verdicts.items():
            reads = f"  reads {report.reads[v]}, {'fragment' if report.fragment[v] else 'syntactic'}" \
                if v in report.reads else ""
            if report.pins.get(v):
                reads += "  holding " + ", ".join(map(str, report.pins[v]))
            if v in report.justified:
                reads = f"  {report.justified[v]}"
            print(f"  {v}: {verdict[:200]}{reads}")
        print("first blockers:")
        for name, n in Counter(family for family, _ in report.blockers.values()).most_common():
            print(f"  {n:3d}  {name}")
        if report.rows:
            certified = sum(v == "certified" for v in alternatives[k].verdicts.values())
            print(f"what-if (not a verdict) accepting {accept}: certified {certified}")


if __name__ == "__main__":
    main()
