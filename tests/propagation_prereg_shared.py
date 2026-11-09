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
