#!/usr/bin/env bash
# CPU execution with native dev compute. No approximate or projected path.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
exec bash "$here/run.sh" full "$@"
