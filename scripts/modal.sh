#!/bin/sh
# Run the Modal CLI from the repository root. MODAL_PROFILE selects the Modal profile (optional);
# MODAL selects the Modal executable (default: `modal` on PATH).
#   ./scripts/modal.sh run --detach modal_app.py --mode generate
cd "$(dirname "$0")/.." || exit 1
exec "${MODAL:-modal}" "$@"
