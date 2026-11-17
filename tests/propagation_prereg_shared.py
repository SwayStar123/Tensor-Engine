"""The pre-registered propagation snapshot and its frontier / other key split, shared by the prereg test files."""
import json
import re
from pathlib import Path

from tests import propagation_cases as P

PATH = Path(__file__).parent / "golden" / "propagation_preregistered.json"
DATA = json.loads(PATH.read_text())
OLD, DERIVED = DATA["old"], DATA["derived"]
FRONTIER_KEYS = [key for key in sorted(DERIVED) if key.rsplit("/", 1)[0] in P.FRONTIER]
CASE_KEYS = [key for key in sorted(DERIVED) if key not in FRONTIER_KEYS]


class Issue:
    """Equal to an issue matching ``pattern`` whose first group is ``use``."""
    __hash__ = None

    def __init__(self, pattern, use):
        self.pattern, self.use = pattern, use

    def __eq__(self, issue):
        match = self.pattern.fullmatch(issue) if isinstance(issue, str) else None
        return match is not None and match[1] == self.use

    def __repr__(self):
        return f"Issue({self.use!r})"


GROWN_MAP_ISSUE = re.compile(r"(\S+): its sign update's RMS operator norm outgrows its tested gain "
                             r"\(claims\.NORMALIZED_UPDATE_OPERATOR's floor\), so `grown-map near identity` at that "
                             r"gain is false and the stream's grown-map response is not certified")
HELD_INIT_ISSUE = re.compile(r"(\S+)'s init is held at n\^-1, the product of its per-axis rules \(\1: every crossed "
                             r"fan's init: held, as the coupled derivation fails its evaluation at the returned rules "
                             r".+; it rests on the training-scale gradient reading \(`GradientScale\.TRAINING`: backward "
                             r"sums read aligned\): the init-scale reading of the same rules settles\)\): below its "
                             r"uses' fan bound .+ which is not derived")
ROUTE_UNSPLIT_ISSUE = re.compile(r"coefficients not derived: route (\S+): the parameters upstream of its scores .+ "
                                 r"have an update with no coherent / own split, .+")
# the full MoE replicas' grown-map and held-init issues, in issue order: (pattern, use) by key
_KIMI_MOE = [f"blocks.0.layers.{i}.moe" for i in range(4)]
MOE_ISSUES = {
    "deepseek_v4/adam": [(GROWN_MAP_ISSUE, f"blocks.0.moe{i}.body.{w}") for i in (1, 2) for w in ("w_up", "w_gate")]
                        + [(HELD_INIT_ISSUE, f"blocks.0.moe{i}.body.router.weight") for i in (1, 2)],
    "deepseek_v41/adam": [(GROWN_MAP_ISSUE, f"{stage}.0.moe.body.{w}") for stage in ("enc", "dec")
                          for w in ("w_up", "w_gate")]
                         + [(HELD_INIT_ISSUE, f"{stage}.0.moe.body.router.weight") for stage in ("dec", "enc")],
    **{f"{model}/adam": [(GROWN_MAP_ISSUE, f"{moe}.{w}") for moe in _KIMI_MOE for w in ("w_in", "w_gate")]
                        + [(HELD_INIT_ISSUE, f"{moe}.router.weight") for moe in _KIMI_MOE]
       for model in ("kimi_k3", "kimi_k3_residual")},
    **{f"{model}/muon": [(HELD_INIT_ISSUE, f"{moe}.router.weight") for moe in _KIMI_MOE]
       for model in ("kimi_k3", "kimi_k3_residual")},
    "deepseek_v4/muon": [(HELD_INIT_ISSUE, f"blocks.0.moe{i}.body.router.weight") for i in (1, 2)],
    "deepseek_v41/muon": [(HELD_INIT_ISSUE, f"{stage}.0.moe.body.router.weight") for stage in ("dec", "enc")],
}
