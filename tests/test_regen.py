"""`tools/regen.py`: the generators it runs exist, and every generator a staleness message names is one of them or is
generated elsewhere for a stated reason."""
import importlib.util
import re

from tools import regen

COMMAND = re.compile(r"python ((?:-m )?[\w./]+(?: (?:--)?[a-z][\w-]*)*)")


def test_every_generator_a_staleness_message_names_is_run_or_generated_elsewhere():
    named = {command for path in (regen.ROOT / "tests").glob("test_*.py")
             for line in path.read_text(encoding="utf-8").splitlines() if "stale" in line
             for command in COMMAND.findall(line)}
    run = {" ".join(arguments) for _, arguments in regen.GENERATORS}
    assert {"-m tensor_engine.rulelang --write", "-m tests.gen_rulecheck_claims"} <= named     # the scan finds them
    assert named - run - regen.ELSEWHERE.keys() == set()


def test_every_generator_regen_runs_exists():
    for name, arguments in regen.GENERATORS:
        module = arguments[1] if arguments[0] == "-m" else None
        assert (importlib.util.find_spec(module) if module else (regen.ROOT / arguments[0]).is_file()), name
