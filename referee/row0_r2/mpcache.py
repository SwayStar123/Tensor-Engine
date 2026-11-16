"""mpmath's tanh-sinh rule caches nodes for every distinct interval forever; nested quadratures over moving
breakpoints grow it without bound (two runs were OOM-killed). trim() drops the cache past a size cap."""
import mpmath as mp


def trim(cap=2000):
    if len(mp.mp._tanh_sinh.transformed_cache) > cap:
        mp.mp._tanh_sinh.clear()
