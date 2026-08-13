#!/usr/bin/env bash
set -euo pipefail

: "${RIGHTY_DEVICE:?Set RIGHTY_DEVICE to an iPhone UDID or device name}"

xcrun devicectl device copy from \
  --device "$RIGHTY_DEVICE" \
  --domain-type appDataContainer \
  --domain-identifier com.righty.live \
  --source Documents/RightyEvaluation \
  --destination ../../../evaluation/captures
