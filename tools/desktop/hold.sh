#!/usr/bin/env bash
# Run a project script and keep the terminal open afterwards (used by the app-menu launchers).
"$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/$1" "${@:2}"
echo; read -r -p "Finished. Press Enter to close..."
