"""The strata's exact window-law weights (`tensor_engine.tp.strata.weights`, no model, no sampling) for the real-text
batches (256 windows of 32 pairs): written into text_strata.json as ``w2_exact`` with its enclosure radius.

    PYTHONPATH=<repo with the exact tp.strata> python exact_strata.py
"""
import json
from pathlib import Path

import numpy as np

from tensor_engine.assumptions import DataLaw
from tensor_engine.tp import strata

HERE = Path(__file__).parent
VOCAB, ROWS, SEQ = 50304, 256, 32


def main():
    data = DataLaw(stream=np.load(HERE / "data" / "stream.npy"), vocab=VOCAB)
    weight, radius = strata.weights(data, ROWS, SEQ)
    path = HERE / "text_strata.json"
    s = json.loads(path.read_text())
    s["w2_exact"], s["w2_exact_radius"], s["stream_record"] = weight.tolist(), radius, data.stream.record
    path.write_text(json.dumps(s, indent=1))
    print("exact weights (n_bg bin x n_in bin), L1 radius", radius, "record", data.stream.record)
    print(np.array2string(weight, precision=7, suppress_small=True))
    print("exact - empirical:", np.array2string(weight - np.asarray(s["w2_empirical"]), precision=5))


if __name__ == "__main__":
    main()
