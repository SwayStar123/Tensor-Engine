#!/bin/bash
# usage: go.sh case [flags]
cd "$(dirname "$0")"; n=$1; shift
OMP_NUM_THREADS=1 python run.py $n "$@" > raw/$n$( [[ "$*" == *--init* ]] && echo _init ).txt 2>&1
