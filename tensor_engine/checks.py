"""A check's verdict says how to read it, so a reader tells a fire from a pass (`tests/test_plants.py`)."""
Fired = bool    # True: the check fired
Passed = bool   # True: the test passed; False is its fire
Record = object     # several verdicts in one value; its plant reads which is the fire
