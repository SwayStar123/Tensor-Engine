#!/bin/bash
# capped.sh SLICE CMD...: run CMD as this user in SLICE.slice (memory-capped), outside the agent service
sl=$1; shift
exec sudo -n --preserve-env systemd-run --quiet --scope --collect --slice=$sl.slice --uid=$(id -u) --gid=$(id -g) -- /usr/bin/env PATH="$PATH" HOME="$HOME" USER="$USER" "$@"
