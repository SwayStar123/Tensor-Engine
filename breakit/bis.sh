#!/bin/bash
out=$(timeout 900 python -m pytest "tests/test_lint_demo.py::test_lint_demo[hf_mixtral]" -q -p no:cacheprovider -p no:logging 2>&1 | tail -1)
echo "$(git rev-parse --short HEAD) $out" >> ../probes/bis.log
case "$out" in *"1 passed"*) exit 0;; *"1 failed"*) exit 1;; *) exit 125;; esac
