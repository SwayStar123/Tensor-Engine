"""Pure helpers used by the Slurm whole-node task packer."""

from __future__ import annotations

from pathlib import Path


def commands(path, array_index, tasks_per_node):
    lines = []
    for number, raw in enumerate(Path(path).read_text().splitlines(), 1):
        command = raw.strip()
        if command and not command.startswith("#"):
            lines.append((number, command))
    start = array_index * tasks_per_node
    return lines[start : start + tasks_per_node]


def outcome(exit_codes):
    """Return ``done``, ``requeue``, or ``failed`` for a packed element.

    A task that stopped for a requeue (exit 3) outranks a failed sibling: the requeue resumes it, and finished tasks
    are skipped on the rerun. The failure is still recorded by the caller."""
    if any(code == 3 for code in exit_codes):
        return "requeue"
    if any(code != 0 for code in exit_codes):
        return "failed"
    return "done"
