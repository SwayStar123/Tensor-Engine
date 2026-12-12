"""The per-module memory release in conftest returns freed heap pages to the OS."""
import os
import sys

import pytest

from tests.conftest import release_freed_memory


def resident_bytes():
    with open("/proc/self/statm") as statm:
        return int(statm.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


@pytest.mark.skipif(sys.platform != "linux", reason="glibc malloc_trim")
def test_release_returns_fragmented_freed_pages():
    blocks = [bytearray(1000) for _ in range(300_000)]
    kept = blocks[::8]
    del blocks
    before = resident_bytes()
    release_freed_memory()
    assert before - resident_bytes() > 50 << 20
    assert len(kept) == 37_500
