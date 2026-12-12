"""One label per physical axis for operations addressing individual axes of a recorded layout."""
from ..exponents import ONE, is_mono
from . import term


def physical_labels(x):
    features = list(term.features(x.dims))
    labels = []
    for axis, entry in enumerate(x.physical_layout):
        if entry == "batch":
            labels.append(term.B)
        elif entry in x.dims:
            lab = next(label for label in features if label.dim == entry)
            features.remove(lab)
            labels.append(lab)
        else:
            labels.append(term.Label(f"p{axis}", term.POSITION, count=entry if is_mono(entry) else ONE))
    return tuple(labels)
