#!/bin/bash
set -euo pipefail
exec "$(dirname "$0")/advance.sh" --variant medium "$@"
