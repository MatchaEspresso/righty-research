#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"

git diff --check
(cd ios/RightyLive && xcodegen generate && plutil -lint RightyLive/Info.plist)
xcodebuild -project ios/RightyLive/RightyLive.xcodeproj -scheme RightyLive -configuration Debug -destination 'generic/platform=iOS Simulator' -derivedDataPath /private/tmp/righty-ios-verify CODE_SIGNING_ALLOWED=NO build >/dev/null

swiftc -module-cache-path /private/tmp/righty-swift-verify ios/RightyLive/RightyLive/Righty/RightyTypes.swift ios/RightyLive/RightyLive/Righty/RightyDecisionEngine.swift ios/RightyLive/tools/RightyLiveVideoProbe.swift -o /private/tmp/righty-live-replay
/private/tmp/righty-live-replay self-test
python3 -m unittest discover -s evaluation/tests -p 'test_*.py' -v
xcrun swiftc -parse-as-library -module-cache-path /private/tmp/righty-labeler-swift-cache evaluation/labeler/ShotDetector.swift -o /private/tmp/righty-shot-detector
xcrun swiftc -parse-as-library -module-cache-path /private/tmp/righty-dashboard-swift-cache \
  ios/RightyLive/RightyLive/Righty/RightyTypes.swift \
  ios/RightyLive/RightyLive/Righty/RightyDecisionEngine.swift \
  ios/RightyLive/RightyLive/Righty/AppleVisionPoseRunner.swift \
  evaluation/dashboard/RightyBatchEvaluator.swift \
  -o /private/tmp/righty-batch-evaluator

if rg -n --glob '*.swift' 'AVDepthData|AVCaptureDepthDataOutput|builtInLiDARDepthCamera|RightyDepth|torsoLean|kneeBend|leftRecoil|earlyShooting|ShareLink' ios/RightyLive/RightyLive; then
  echo 'Out-of-scope iOS implementation found.' >&2
  exit 1
fi
rg -q 'VNDetectHumanBodyPoseRequest' ios/RightyLive/RightyLive/Righty/AppleVisionPoseRunner.swift
rg -q 'VNDetectHumanBodyPose3DRequest' ios/RightyLive/RightyLive/Righty/AppleVisionPoseRunner.swift

trace_path="${RIGHTY_TRACE:-evaluation/fixtures/steady.trace.json}"
mkdir -p /private/tmp/righty-replay-a /private/tmp/righty-replay-b
/private/tmp/righty-live-replay replay "$trace_path" /private/tmp/righty-replay-a/predictions.json
/private/tmp/righty-live-replay replay "$trace_path" /private/tmp/righty-replay-b/predictions.json
cmp /private/tmp/righty-replay-a/predictions.json /private/tmp/righty-replay-b/predictions.json

echo 'Righty MVP verification passed.'
