"""The steps a test runs before a transform's steady map (its declared output, damping and homogeneity)."""
from itertools import count

from tensor_engine.calculus import Wrapper
from tensor_engine.filter_transforms import Rectified


def steady_from(transform, betas) -> int:
    """The first step whose map is the steady one: past `Rectified`'s un-rectified steps, else 1."""
    while isinstance(transform, Wrapper):
        if isinstance(transform, Rectified):
            return next(t for t in count(1) if transform.rectification(t, betas[1]) is not None)
        transform = transform.inner
    return 1
