#!/bin/bash
while pgrep -f q3.sh > /dev/null; do sleep 5; done
export NT=1
python zoom.py A 256 0-7 0.002 0.0001 > out/z1.log 2>&1
python zoom.py E 256 1-1 0.002 0.0002 >> out/z1.log 2>&1
python zoom.py E 256 3-5 0.002 0.0002 >> out/z1.log 2>&1
python zoom.py A 1024 3-3 0.002 0.0002 >> out/z1.log 2>&1
python zoom.py A 1024 1-1 0.002 0.0002 >> out/z1.log 2>&1
