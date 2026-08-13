import CoreGraphics
import Foundation

enum PoseProvider: String, Codable, CaseIterable {
    case vision2D = "vision_2d"
    case vision3D = "vision_3d"

    var displayName: String {
        switch self {
        case .vision2D: return "Vision 2D"
        case .vision3D: return "Vision 3D"
        }
    }
}

enum RightyVerdict: String, Codable {
    case noShift = "no_shift"
    case headShift = "head_shift"
    case abstain
}

enum AbstentionReason: String, Codable, CaseIterable {
    case providerUnavailable = "provider_unavailable"
    case missingHead = "missing_head"
    case missingShoulders = "missing_shoulders"
    case missingTorso = "missing_torso"
    case lowJointConfidence = "low_joint_confidence"
    case invalidShoulderWidth = "invalid_shoulder_width"
    case nonFiniteOffset = "non_finite_offset"
    case insufficientSamples = "insufficient_samples"
    case lowWindowCoverage = "low_window_coverage"
    case temporalJump = "temporal_jump"
}

struct PoseHeadSample: Codable {
    let provider: PoseProvider
    let frameIndex: Int
    let timestampMs: Int64
    let offsetSW: Double?
    let quality: Double?
    let available: Bool
    let invalidReason: AbstentionReason?
    let latencyMs: Double
}

struct ProviderShotDecision: Codable {
    let provider: PoseProvider
    let rawShiftSW: Double?
    let filteredShiftSW: Double?
    let verdict: RightyVerdict
    let abstentionReasons: [AbstentionReason]
    let validBaselineSamples: Int
    let validMotionSamples: Int
    let baselineCoverage: Double
    let motionCoverage: Double

    var shouldCue: Bool { verdict != .abstain }
}

struct ShotWindow: Codable {
    let shotIndex: Int
    let timestampMs: Int64
    let baselineFrameIndices: [Int]
    let motionFrameIndices: [Int]
}

struct RightyFrameMetric: Identifiable {
    let frameIndex: Int
    let timestamp: TimeInterval
    let hasPose: Bool
    let wristPhase: Double?
    let vision2D: PoseHeadSample
    let vision3D: PoseHeadSample
    let requestOrder: [PoseProvider]
    let totalLatencyMs: Double
    let droppedFrames: Int
    let eventCount: Int
    let shotState: String
    let torsoCenter: CGPoint?
    let headCenter: CGPoint?
    let spineTop: CGPoint?
    let spineBottom: CGPoint?

    var id: Int { frameIndex }
}

struct RightyEvent: Codable, Identifiable {
    let shotIndex: Int
    let timestamp: TimeInterval
    let window: ShotWindow
    let vision2D: ProviderShotDecision
    let vision3D: ProviderShotDecision
    let primaryProvider: PoseProvider

    var id: Int { shotIndex }

    var primaryDecision: ProviderShotDecision {
        primaryProvider == .vision2D ? vision2D : vision3D
    }

    var shouldCue: Bool { primaryDecision.shouldCue }

    var primaryFeedbackPhrase: String {
        switch primaryDecision.verdict {
        case .noShift: return "Good shot"
        case .headShift: return "Head shifted right"
        case .abstain: return ""
        }
    }
}

struct RightyLiveResult {
    let metric: RightyFrameMetric
    let event: RightyEvent?
}

struct VisionInferenceFrame {
    let frameIndex: Int
    let timestamp: TimeInterval
    let wristPhase: Double?
    let vision2D: PoseHeadSample
    let vision3D: PoseHeadSample
    let requestOrder: [PoseProvider]
    let totalLatencyMs: Double
    let has2DBody: Bool
    let torsoCenter: CGPoint?
    let headCenter: CGPoint?
    let spineTop: CGPoint?
    let spineBottom: CGPoint?
}
