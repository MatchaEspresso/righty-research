import CoreGraphics
import CoreVideo
import Foundation
import ImageIO

final class RightyLiveAnalyzer {
    private let runner = AppleVisionPoseRunner()
    private let shotDetector = ShotWindowDetector()
    private var configuration: RightyPipelineConfiguration
    private var twoDSamples = [PoseHeadSample]()
    private var threeDSamples = [PoseHeadSample]()
    private var frameIndex = 0
    private var eventCount = 0
    private var droppedFrames = 0
    private var lastTimestamp: TimeInterval?

    init(configuration: RightyPipelineConfiguration = RightyPipelineConfiguration()) {
        self.configuration = configuration
    }

    var evaluationConfiguration: RightyPipelineConfiguration { configuration }

    func process(
        pixelBuffer: CVPixelBuffer,
        timestamp: TimeInterval,
        orientation: CGImagePropertyOrientation = .up
    ) -> RightyLiveResult {
        frameIndex += 1
        if let lastTimestamp, timestamp - lastTimestamp > 0.2 {
            droppedFrames += 1
        }
        lastTimestamp = timestamp

        let inference = runner.process(
            pixelBuffer: pixelBuffer,
            orientation: orientation,
            frameIndex: frameIndex,
            timestamp: timestamp
        )
        twoDSamples.append(inference.vision2D)
        threeDSamples.append(inference.vision3D)
        trimSamples(before: timestamp - 8)

        let window = shotDetector.ingest(
            frameIndex: inference.frameIndex,
            timestamp: inference.timestamp,
            wristPhase: inference.wristPhase
        )
        let event = window.map { emitEvent(for: $0, timestamp: timestamp) }
        let shotState: String
        if event != nil { shotState = "shot" }
        else if inference.wristPhase == nil { shotState = "need wrists" }
        else if inference.wristPhase ?? 0 >= 0.90 { shotState = "set point" }
        else { shotState = "watching" }

        let metric = RightyFrameMetric(
            frameIndex: inference.frameIndex,
            timestamp: inference.timestamp,
            hasPose: inference.has2DBody,
            wristPhase: inference.wristPhase,
            vision2D: inference.vision2D,
            vision3D: inference.vision3D,
            requestOrder: inference.requestOrder,
            totalLatencyMs: inference.totalLatencyMs,
            droppedFrames: droppedFrames,
            eventCount: eventCount,
            shotState: shotState,
            torsoCenter: inference.torsoCenter,
            headCenter: inference.headCenter,
            spineTop: inference.spineTop,
            spineBottom: inference.spineBottom
        )
        return RightyLiveResult(metric: metric, event: event)
    }

    func reset() {
        runner.reset()
        shotDetector.reset()
        twoDSamples.removeAll()
        threeDSamples.removeAll()
        frameIndex = 0
        eventCount = 0
        droppedFrames = 0
        lastTimestamp = nil
    }

    private func emitEvent(for window: ShotWindow, timestamp: TimeInterval) -> RightyEvent {
        eventCount += 1
        let decision2D = HeadShiftEvaluator.evaluate(
            provider: .vision2D,
            samples: twoDSamples,
            window: window,
            configuration: configuration
        )
        let decision3D = HeadShiftEvaluator.evaluate(
            provider: .vision3D,
            samples: threeDSamples,
            window: window,
            configuration: configuration
        )
        return RightyEvent(
            shotIndex: window.shotIndex,
            timestamp: timestamp,
            window: window,
            vision2D: decision2D,
            vision3D: decision3D,
            primaryProvider: configuration.primaryProvider
        )
    }

    private func trimSamples(before timestamp: TimeInterval) {
        let cutoff = Int64((timestamp * 1_000).rounded())
        twoDSamples.removeAll { $0.timestampMs < cutoff }
        threeDSamples.removeAll { $0.timestampMs < cutoff }
    }
}
