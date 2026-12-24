"""Verdicts of checks, and the refusals whose silence is harmless (`tests/test_plants.py`).

Every def that decides (raises a refusal, asserts, returns a verdict, or is named a check) is a soundness guard with
planted faults and clean cases, unless marked `refusal`: then a test driving it and asserting the refusal suffices."""
Fired = bool    # True: the check fired
Passed = bool   # True: the test passed; False is its fire
Record = object     # several verdicts in one value; its plant reads which is the fire


def refusal(why: str):
    """Marks a def whose silence cannot let through a wrong coefficient or baked extent, or misstate a coefficient's
    reported verification level (`Rule.verification`, `claims.credit`), ``why`` saying so; the def itself is
    returned."""
    def marked(fn):
        return fn
    return marked
