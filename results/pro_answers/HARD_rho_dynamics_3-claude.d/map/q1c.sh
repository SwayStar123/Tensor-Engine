#!/bin/bash
while pgrep -f q1b.sh > /dev/null; do sleep 5; done
export NT=1
python zoom.py A 1024 0-4 0.002 0.0002 > out/z2.log 2>&1
