import Foundation

@main
struct RightyLiveVideoProbe {
    private struct TraceFrame: Codable {
        let frameIndex: Int
        let timestampMs: Int64
        let wristPhase: Double?
        let vision2D: PoseHeadSample
        let vision3D: PoseHeadSample
        let requestOrder: [PoseProvider]
    }

    private struct Trace: Codable {
        let schemaVersion: Int
        let clipID: String
        let configuration: RightyPipelineConfiguration
        let frames: [TraceFrame]
        let events: [RightyEvent]
    }

    private struct Prediction: Codable {
        let clipID: String
        let shotIndex: Int
        let eventMs: Int64
        let provider: PoseProvider
        let variant: String
        let decision: ProviderShotDecision
    }

    private struct Output: Codable {
        var schemaVersion = 1
        let clipID: String
        let predictions: [Prediction]
    }

    static func main() throws {
        let arguments = Array(CommandLine.arguments.dropFirst())
        switch arguments.first {
        case "self-test":
            try selfTest()
        case "replay":
            guard arguments.count == 3 else { throw UsageError() }
            try replay(tracePath: arguments[1], outputPath: arguments[2])
        default:
            throw UsageError()
        }
    }

    private static func replay(tracePath: String, outputPath: String) throws {
        let trace = try JSONDecoder().decode(Trace.self, from: Data(contentsOf: URL(fileURLWithPath: tracePath)))
        let twoD = trace.frames.map(\.vision2D)
        let threeD = trace.frames.map(\.vision3D)
        let variants: [(String, Bool, Bool)] = [
            ("raw", false, false),
            ("filter_only", true, false),
            ("gates_only", false, true),
            ("full", true, true)
        ]
        var predictions = [Prediction]()
        for event in trace.events.sorted(by: { $0.shotIndex < $1.shotIndex }) {
            for (variant, filtering, gates) in variants {
                var configuration = trace.configuration
                configuration.filteringEnabled = filtering
                configuration.confidenceGatesEnabled = gates
                for (provider, samples) in [(PoseProvider.vision2D, twoD), (.vision3D, threeD)] {
                    predictions.append(Prediction(
                        clipID: trace.clipID,
                        shotIndex: event.shotIndex,
                        eventMs: event.window.timestampMs,
                        provider: provider,
                        variant: variant,
                        decision: HeadShiftEvaluator.evaluate(provider: provider, samples: samples, window: event.window, configuration: configuration)
                    ))
                }
            }
        }
        let output = Output(clipID: trace.clipID, predictions: predictions)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(output).write(to: URL(fileURLWithPath: outputPath), options: .atomic)
    }

    private static func selfTest() throws {
        let window = ShotWindow(shotIndex: 1, timestampMs: 100, baselineFrameIndices: [1, 2, 3], motionFrameIndices: [1, 2, 3, 4, 5, 6])
        let values = [0.0, 0.0, 0.0, 0.0, 0.30, 0.0]
        let samples = values.enumerated().map { index, offset in
            PoseHeadSample(provider: .vision2D, frameIndex: index + 1, timestampMs: Int64(index * 33), offsetSW: offset, quality: 0.9, available: true, invalidReason: nil, latencyMs: 0)
        }
        var raw = RightyPipelineConfiguration()
        raw.filteringEnabled = false
        raw.confidenceGatesEnabled = false
        let rawDecision = HeadShiftEvaluator.evaluate(provider: .vision2D, samples: samples, window: window, configuration: raw)
        guard rawDecision.verdict == .headShift else { throw ValidationError("raw spike should shift") }
        var filtered = raw
        filtered.filteringEnabled = true
        let filteredDecision = HeadShiftEvaluator.evaluate(provider: .vision2D, samples: samples, window: window, configuration: filtered)
        guard filteredDecision.verdict == .noShift else { throw ValidationError("median filter should reject isolated spike") }
        print("PASS self-test")
    }
}

private struct UsageError: Error, LocalizedError {
    var errorDescription: String? { "usage: RightyLiveVideoProbe self-test | replay TRACE.json OUTPUT.json" }
}

private struct ValidationError: Error, LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}
