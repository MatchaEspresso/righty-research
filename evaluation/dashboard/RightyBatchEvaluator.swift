import AVFoundation
import CoreGraphics
import Foundation
import ImageIO

private struct CaptureManifest: Decodable {
    let session_id: String
    let shots: [CaptureShot]
}

private struct CaptureShot: Decodable {
    let shot_id: String
    let start_ms: Int64
    let end_ms: Int64
    let filename: String
}

private struct EvaluationFrame: Encodable {
    let clipID: String
    let shotID: String
    let frameIndex: Int
    let timestampMs: Int64
    let vision2D: PoseHeadSample
    let vision3D: PoseHeadSample
    let requestOrder: [PoseProvider]
    let vision2DMs: Double
    let vision3DMs: Double
    let totalAnalysisMs: Double
    let droppedFrames: Int
}

private struct Prediction: Encodable {
    let clipID: String
    let shotID: String
    let shotIndex: Int
    let eventMs: Int64
    let provider: PoseProvider
    let variant: String
    let decision: ProviderShotDecision
}

private struct ShotExecution: Encodable {
    let shotID: String
    let eventDetected: Bool
    let analyzedFrames: Int
    let durationMs: Int64
}

private struct RuntimeSummary: Encodable {
    let executionKind = "macos_offline_replay"
    let analysisIntervalMs: Int
    let processedVideoMs: Int64
    let wallClockMs: Double
    let framesProcessed: Int
    let operatingSystem: String
}

private struct EvaluationOutput: Encodable {
    let schemaVersion = 2
    let clipID: String
    let providers = ["vision_2d", "vision_3d"]
    let variants = ["raw", "filter_only", "gates_only", "full"]
    let runtime: RuntimeSummary
    let shots: [ShotExecution]
    let frames: [EvaluationFrame]
    let predictions: [Prediction]
}

private struct ProcessedShot {
    let frames: [EvaluationFrame]
    let predictions: [Prediction]
    let execution: ShotExecution
}

@main
private struct RightyBatchEvaluator {
    private static let analysisInterval: TimeInterval = 0.10

    static func main() async throws {
        guard CommandLine.arguments.count == 3 || CommandLine.arguments.count == 4 else {
            throw EvaluationError("usage: righty-batch-evaluator MANIFEST.json OUTPUT.json [SHOT_LIMIT]")
        }

        let manifestURL = URL(fileURLWithPath: CommandLine.arguments[1])
        let outputURL = URL(fileURLWithPath: CommandLine.arguments[2])
        let manifest = try JSONDecoder().decode(CaptureManifest.self, from: Data(contentsOf: manifestURL))
        let requestedLimit = CommandLine.arguments.count == 4 ? Int(CommandLine.arguments[3]) : nil
        let shots = requestedLimit.map { Array(manifest.shots.prefix(max(0, $0))) } ?? manifest.shots
        guard !shots.isEmpty else { throw EvaluationError("manifest has no shots to evaluate") }

        let started = DispatchTime.now().uptimeNanoseconds
        let shotsDirectory = manifestURL.deletingLastPathComponent().appendingPathComponent("shots", isDirectory: true)
        var allFrames = [EvaluationFrame]()
        var allPredictions = [Prediction]()
        var executions = [ShotExecution]()

        for (offset, shot) in shots.enumerated() {
            let videoURL = shotsDirectory.appendingPathComponent(shot.filename)
            guard FileManager.default.fileExists(atPath: videoURL.path) else {
                throw EvaluationError("missing review clip: \(videoURL.path)")
            }
            let processed = try await process(
                videoURL: videoURL,
                clipID: manifest.session_id,
                shot: shot
            )
            allFrames.append(contentsOf: processed.frames)
            allPredictions.append(contentsOf: processed.predictions)
            executions.append(processed.execution)
            writeProgress("RIGHTY_PROGRESS \(offset + 1) \(shots.count) \(shot.shot_id)")
        }

        let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - started) / 1_000_000
        let runtime = RuntimeSummary(
            analysisIntervalMs: Int((analysisInterval * 1_000).rounded()),
            processedVideoMs: executions.reduce(0) { $0 + $1.durationMs },
            wallClockMs: elapsedMs,
            framesProcessed: allFrames.count,
            operatingSystem: ProcessInfo.processInfo.operatingSystemVersionString
        )
        let output = EvaluationOutput(
            clipID: manifest.session_id,
            runtime: runtime,
            shots: executions,
            frames: allFrames,
            predictions: allPredictions
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(output).write(to: outputURL, options: .atomic)
    }

    private static func process(videoURL: URL, clipID: String, shot: CaptureShot) async throws -> ProcessedShot {
        let asset = AVURLAsset(url: videoURL)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            throw EvaluationError("\(shot.shot_id) has no readable video track")
        }
        let reader = try AVAssetReader(asset: asset)
        let readerOutput = AVAssetReaderTrackOutput(
            track: track,
            outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        )
        readerOutput.alwaysCopiesSampleData = false
        guard reader.canAdd(readerOutput) else {
            throw EvaluationError("could not attach video reader for \(shot.shot_id)")
        }
        reader.add(readerOutput)
        guard reader.startReading() else {
            throw reader.error ?? EvaluationError("could not start video reader for \(shot.shot_id)")
        }

        let orientation = imageOrientation(for: try await track.load(.preferredTransform))
        let runner = AppleVisionPoseRunner()
        let detector = ShotWindowDetector()
        var frames = [EvaluationFrame]()
        var twoDSamples = [PoseHeadSample]()
        var threeDSamples = [PoseHeadSample]()
        var detectedWindow: ShotWindow?
        var firstTimestamp: TimeInterval?
        var lastAnalyzed = -Double.infinity
        var frameIndex = 0

        while let sampleBuffer = readerOutput.copyNextSampleBuffer() {
            autoreleasepool {
                let sourceTimestamp = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sampleBuffer))
                guard sourceTimestamp.isFinite,
                      let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
                if firstTimestamp == nil { firstTimestamp = sourceTimestamp }
                let localTimestamp = sourceTimestamp - (firstTimestamp ?? sourceTimestamp)
                guard localTimestamp - lastAnalyzed >= analysisInterval - 0.001 else { return }
                lastAnalyzed = localTimestamp
                frameIndex += 1

                let inference = runner.process(
                    pixelBuffer: pixelBuffer,
                    orientation: orientation,
                    frameIndex: frameIndex,
                    timestamp: localTimestamp
                )
                twoDSamples.append(inference.vision2D)
                threeDSamples.append(inference.vision3D)
                frames.append(EvaluationFrame(
                    clipID: clipID,
                    shotID: shot.shot_id,
                    frameIndex: frameIndex,
                    timestampMs: shot.start_ms + Int64((localTimestamp * 1_000).rounded()),
                    vision2D: inference.vision2D,
                    vision3D: inference.vision3D,
                    requestOrder: inference.requestOrder,
                    vision2DMs: inference.vision2D.latencyMs,
                    vision3DMs: inference.vision3D.latencyMs,
                    totalAnalysisMs: inference.totalLatencyMs,
                    droppedFrames: 0
                ))
                if detectedWindow == nil {
                    detectedWindow = detector.ingest(
                        frameIndex: frameIndex,
                        timestamp: localTimestamp,
                        wristPhase: inference.wristPhase
                    )
                }
            }
        }

        if reader.status == .failed {
            throw reader.error ?? EvaluationError("video reader failed for \(shot.shot_id)")
        }

        var predictions = [Prediction]()
        if let detectedWindow {
            let globalWindow = ShotWindow(
                shotIndex: shotIndex(from: shot.shot_id),
                timestampMs: shot.start_ms + detectedWindow.timestampMs,
                baselineFrameIndices: detectedWindow.baselineFrameIndices,
                motionFrameIndices: detectedWindow.motionFrameIndices
            )
            let variants: [(String, Bool, Bool)] = [
                ("raw", false, false),
                ("filter_only", true, false),
                ("gates_only", false, true),
                ("full", true, true)
            ]
            for (variant, filtering, gates) in variants {
                var configuration = RightyPipelineConfiguration()
                configuration.filteringEnabled = filtering
                configuration.confidenceGatesEnabled = gates
                for (provider, samples) in [(PoseProvider.vision2D, twoDSamples), (.vision3D, threeDSamples)] {
                    predictions.append(Prediction(
                        clipID: clipID,
                        shotID: shot.shot_id,
                        shotIndex: globalWindow.shotIndex,
                        eventMs: globalWindow.timestampMs,
                        provider: provider,
                        variant: variant,
                        decision: HeadShiftEvaluator.evaluate(
                            provider: provider,
                            samples: samples,
                            window: globalWindow,
                            configuration: configuration
                        )
                    ))
                }
            }
        }

        return ProcessedShot(
            frames: frames,
            predictions: predictions,
            execution: ShotExecution(
                shotID: shot.shot_id,
                eventDetected: detectedWindow != nil,
                analyzedFrames: frames.count,
                durationMs: shot.end_ms - shot.start_ms
            )
        )
    }

    private static func shotIndex(from shotID: String) -> Int {
        Int(shotID.split(separator: "-").last ?? "0") ?? 0
    }

    private static func imageOrientation(for transform: CGAffineTransform) -> CGImagePropertyOrientation {
        let angle = atan2(transform.b, transform.a)
        let quarterTurn = Int((angle / (.pi / 2)).rounded())
        switch quarterTurn {
        case 1: return .right
        case -1: return .left
        case 2, -2: return .down
        default: return .up
        }
    }

    private static func writeProgress(_ message: String) {
        FileHandle.standardError.write(Data((message + "\n").utf8))
    }
}

private struct EvaluationError: Error, LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}
