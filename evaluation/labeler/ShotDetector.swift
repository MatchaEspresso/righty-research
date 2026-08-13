import AVFoundation
import CoreGraphics
import Foundation
import ImageIO
import Vision

private struct PhaseFrame {
    let timestamp: TimeInterval
    let phase: Double?
}

private struct Candidate: Codable {
    let event_ms: Int64
}

private struct Result: Codable {
    var schema_version = 1
    let duration_ms: Int64
    let candidates: [Candidate]
}

private final class ShotDetector {
    private var recent = [PhaseFrame]()
    private var lastEventTime = -Double.infinity
    private let eventWindowSeconds: TimeInterval = 4
    private let cooldownSeconds: TimeInterval = 4

    func ingest(timestamp: TimeInterval, wristPhase: Double?) -> Bool {
        recent.append(PhaseFrame(timestamp: timestamp, phase: wristPhase))
        recent.removeAll { timestamp - $0.timestamp > eventWindowSeconds }

        guard let wristPhase, wristPhase >= 0.90,
              timestamp - lastEventTime >= cooldownSeconds else {
            return false
        }

        let hasBaseline = recent.contains {
            guard let phase = $0.phase else { return false }
            return $0.timestamp <= timestamp - 0.15 && phase >= -0.25 && phase <= 0.65
        }
        guard hasBaseline else { return false }
        lastEventTime = timestamp
        return true
    }
}

@main
private struct RightyShotDetector {
    static func main() async throws {
        guard CommandLine.arguments.count == 3 else {
            throw DetectorError("usage: righty-shot-detector VIDEO OUTPUT.json")
        }

        let inputURL = URL(fileURLWithPath: CommandLine.arguments[1])
        let outputURL = URL(fileURLWithPath: CommandLine.arguments[2])
        let asset = AVURLAsset(url: inputURL)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            throw DetectorError("video has no readable video track")
        }

        let durationSeconds = try await asset.load(.duration).seconds
        guard durationSeconds.isFinite, durationSeconds > 0 else {
            throw DetectorError("video duration is invalid")
        }

        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(
            track: track,
            outputSettings: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
            ]
        )
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else {
            throw DetectorError("could not attach video reader output")
        }
        reader.add(output)
        guard reader.startReading() else {
            throw reader.error ?? DetectorError("could not start reading video")
        }

        let orientation = try await imageOrientation(for: track.load(.preferredTransform))
        let request = VNDetectHumanBodyPoseRequest()
        let detector = ShotDetector()
        let analysisInterval: TimeInterval = 0.10
        var lastAnalyzed = -Double.infinity
        var candidates = [Candidate]()

        while let sampleBuffer = output.copyNextSampleBuffer() {
            autoreleasepool {
                let timestamp = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sampleBuffer))
                guard timestamp.isFinite,
                      timestamp - lastAnalyzed >= analysisInterval - 0.001,
                      let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else {
                    return
                }
                lastAnalyzed = timestamp

                let handler = VNImageRequestHandler(
                    cvPixelBuffer: pixelBuffer,
                    orientation: orientation,
                    options: [:]
                )
                do {
                    try handler.perform([request])
                } catch {
                    return
                }
                let phase = request.results?.first.flatMap(wristPhase)
                if detector.ingest(timestamp: timestamp, wristPhase: phase) {
                    candidates.append(Candidate(event_ms: Int64((timestamp * 1_000).rounded())))
                    FileHandle.standardError.write(Data("Detected attempt at \(String(format: "%.2f", timestamp))s\n".utf8))
                }
            }
        }

        if reader.status == .failed {
            throw reader.error ?? DetectorError("video reader failed")
        }

        let result = Result(
            duration_ms: Int64((durationSeconds * 1_000).rounded()),
            candidates: candidates
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(result).write(to: outputURL, options: .atomic)
    }

    private static func wristPhase(_ observation: VNHumanBodyPoseObservation) -> Double? {
        guard let leftShoulder = point(.leftShoulder, observation),
              let rightShoulder = point(.rightShoulder, observation),
              let leftHip = point(.leftHip, observation),
              let rightHip = point(.rightHip, observation),
              let leftWrist = point(.leftWrist, observation),
              let rightWrist = point(.rightWrist, observation) else {
            return nil
        }
        let shoulderY = (leftShoulder.location.y + rightShoulder.location.y) / 2
        let hipY = (leftHip.location.y + rightHip.location.y) / 2
        let torsoHeight = shoulderY - hipY
        guard abs(torsoHeight) > 0.005 else { return nil }
        return Double((max(leftWrist.location.y, rightWrist.location.y) - hipY) / torsoHeight)
    }

    private static func point(
        _ name: VNHumanBodyPoseObservation.JointName,
        _ observation: VNHumanBodyPoseObservation
    ) -> VNRecognizedPoint? {
        guard let point = try? observation.recognizedPoint(name), point.confidence >= 0.20 else {
            return nil
        }
        return point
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
}

private struct DetectorError: Error, LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}
