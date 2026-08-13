# RightyLive iOS

RightyLive is the on-device portion of the Righty evaluation MVP.

- The rear wide-angle camera is placed physically in front of the shooter.
- `VNDetectHumanBodyPoseRequest` and `VNDetectHumanBodyPose3DRequest` run on the same camera frames.
- Both providers share a 2D wrist-derived gather/set window and deterministic filtering/gating logic, but provider thresholds may differ because their score scales are not interchangeable.
- Vision 2D controls feedback at the calibrated `0.043` shoulder-width threshold. Vision 3D is logged and displayed as an evaluation-only comparison path.
- An abstention never produces speech or haptics.

The app intentionally has no LiDAR, depth data, multicamera setup, knee/torso coaching, recording UI, ShareLink, or TestFlight automation.

## Development capture

DEBUG builds automatically capture raw video, paired Vision traces, and performance sidecars while a session is running. They are evaluation artifacts, not a product feature. Pull them from a connected iPhone with:

```sh
RIGHTY_DEVICE='<device UDID>' ./scripts/pull-evaluation-data.sh
```

Build the app from `project.yml`:

```sh
xcodegen generate
xcodebuild -project RightyLive.xcodeproj -scheme RightyLive -destination 'generic/platform=iOS Simulator' CODE_SIGNING_ALLOWED=NO build
```
