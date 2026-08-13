#if DEBUG
import AVFoundation
import Foundation

/// Developer-only capture for paired raw video, Vision outputs, and timings.
/// It has no UI and is excluded from release builds.
final class RightyEvaluationCapture {
    private struct TraceFrame: Codable {
        let frameIndex: Int
        let timestampMs: Int64
        let wristPhase: Double?
        let vision2D: PoseHeadSample
        let vision3D: PoseHeadSample
        let requestOrder: [PoseProvider]
    }

    private struct PerformanceFrame: Codable {
        let frameIndex: Int
        let vision2DMs: Double
        let vision3DMs: Double
        let totalAnalysisMs: Double
        let droppedFrames: Int
    }

    private struct Trace: Codable {
        var schemaVersion = 1
        let clipID: String
        let configuration: RightyPipelineConfiguration
        var frames: [TraceFrame]
        var events: [RightyEvent]
    }

    private struct Performance: Codable {
        var schemaVersion = 1
        let clipID: String
        var frames: [PerformanceFrame]
    }

    private var clipID: String?
    private var directory: URL?
    private var writer: AVAssetWriter?
    private var input: AVAssetWriterInput?
    private var adaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var startTime: CMTime?
    private var trace: Trace?
    private var performance: Performance?

    func start(configuration: RightyPipelineConfiguration) {
        guard clipID == nil else { return }
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withColonSeparatorInTime]
        let id = "righty-\(formatter.string(from: Date()).replacingOccurrences(of: ":", with: "-"))"
        let root = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("RightyEvaluation", isDirectory: true)
            .appendingPathComponent(id, isDirectory: true)
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        clipID = id
        directory = root
        trace = Trace(clipID: id, configuration: configuration, frames: [], events: [])
        performance = Performance(clipID: id, frames: [])
    }

    func append(pixelBuffer: CVPixelBuffer, timestamp: CMTime, result: RightyLiveResult) {
        guard clipID != nil else { return }
        if writer == nil { makeWriter(pixelBuffer: pixelBuffer, timestamp: timestamp) }
        appendPixelBuffer(pixelBuffer, timestamp: timestamp)
        trace?.frames.append(TraceFrame(
            frameIndex: result.metric.frameIndex,
            timestampMs: Int64((result.metric.timestamp * 1_000).rounded()),
            wristPhase: result.metric.wristPhase,
            vision2D: result.metric.vision2D,
            vision3D: result.metric.vision3D,
            requestOrder: result.metric.requestOrder
        ))
        performance?.frames.append(PerformanceFrame(
            frameIndex: result.metric.frameIndex,
            vision2DMs: result.metric.vision2D.latencyMs,
            vision3DMs: result.metric.vision3D.latencyMs,
            totalAnalysisMs: result.metric.totalLatencyMs,
            droppedFrames: result.metric.droppedFrames
        ))
        if let event = result.event { trace?.events.append(event) }
    }

    func stop() {
        guard let directory, let trace, let performance else { return }
        input?.markAsFinished()
        let writer = writer
        writer?.finishWriting { [trace, performance] in
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            try? encoder.encode(trace).write(to: directory.appendingPathComponent("\(trace.clipID).trace.json"), options: .atomic)
            try? encoder.encode(performance).write(to: directory.appendingPathComponent("\(performance.clipID).performance.json"), options: .atomic)
        }
        self.writer = nil
        input = nil
        adaptor = nil
        startTime = nil
        self.trace = nil
        self.performance = nil
        clipID = nil
        self.directory = nil
    }

    private func makeWriter(pixelBuffer: CVPixelBuffer, timestamp: CMTime) {
        guard let directory, let clipID else { return }
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let url = directory.appendingPathComponent("\(clipID).mov")
        guard let writer = try? AVAssetWriter(outputURL: url, fileType: .mov) else { return }
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height
        ])
        input.expectsMediaDataInRealTime = true
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: width,
            kCVPixelBufferHeightKey as String: height
        ])
        guard writer.canAdd(input) else { return }
        writer.add(input)
        writer.startWriting()
        writer.startSession(atSourceTime: timestamp)
        self.writer = writer
        self.input = input
        self.adaptor = adaptor
        startTime = timestamp
    }

    private func appendPixelBuffer(_ pixelBuffer: CVPixelBuffer, timestamp: CMTime) {
        guard input?.isReadyForMoreMediaData == true else { return }
        _ = adaptor?.append(pixelBuffer, withPresentationTime: timestamp)
    }
}
#endif
