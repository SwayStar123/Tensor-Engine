"""The pre-registered propagation snapshot and its frontier / other key split, shared by the prereg test files."""
import json
import re
from pathlib import Path

from tensor_engine.exponents import MAX_MONOMIALS
from tensor_engine.solve import UNSETTLED_SHARES
from tests import propagation_cases as P

PATH = Path(__file__).parent / "golden" / "propagation_preregistered.json"
DATA = json.loads(PATH.read_text())
OLD, DERIVED = DATA["old"], DATA["derived"]
FRONTIER_KEYS = [key for key in sorted(DERIVED) if key.rsplit("/", 1)[0] in P.FRONTIER]
CASE_KEYS = [key for key in sorted(DERIVED) if key not in FRONTIER_KEYS]
# the issue of a use pinned at the bound (`solve._derived_propagation`); its evaluation's size is left to the golden
CAPPED_ISSUE = re.compile(rf"{re.escape(UNSETTLED_SHARES)}read by (\S+) are not derived \(a reduced scale of \d+ "
                          rf"monomials \(more than {MAX_MONOMIALS}\)\): read as the whole change built \(the "
                          rf"operator-norm bound\)")
# the uses pinned at the bound on the full replicas under Adam, in issue order (`CAPPED_ISSUE`)
CAPPED_USES = {
    "deepseek_v4": [f"blocks.0.moe{i}.body.{use}" for i in (1, 2) for use in ("router.weight", "w_gate", "w_up")],
    "deepseek_v41": ["enc.0.moe.body.router.weight", "enc.0.moe.body.w_gate", "enc.0.moe.body.w_up",
                     "enc_collapse.fn.weight", "wkv_global.weight", "dec.0.attn.body.wkv.weight",
                     "dec.0.moe.body.router.weight", "dec.0.moe.body.w_gate", "dec.0.moe.body.w_up"],
}
