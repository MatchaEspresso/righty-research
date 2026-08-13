import Foundation

struct RightyPipelineConfiguration: Codable {
    var filteringEnabled = true
    var confidenceGatesEnabled = true
    var primaryProvider: PoseProvider = .vision2D
    var medianWindowSize = 3
    var filterResetGapMs: Int64 = 200
    /// Legacy shared threshold retained so older frozen traces still decode.
    var shiftThresholdSW = 0.08
    /// Calibrated on all 36 usable labeled attempts; see evaluation/config/calibration.json.
    var vision2DShiftThresholdSW: Double? = 0.043
    /// Vision 3D remains evaluation-only. Keep its legacy boundary descriptive, not production-tuned.
    var vision3DShiftThresholdSW: Double? = 0.08
    var min2DJointConfidence = 0.20
    var minSamplesPerPhase = 3
    var minPhaseCoverage = 0.70
    var maxOffsetJumpSW = 0.25
    var maxJumpGapMs: Int64 = 100

    func shiftThreshold(for provider: PoseProvider) -> Double {
        switch provider {
        case .vision2D: return vision2DShiftThresholdSW ?? shiftThresholdSW
        case .vision3D: return vision3DShiftThresholdSW ?? shiftThresholdSW
        }
    }
}

final class ShotWindowDetector {
    private struct PhaseFrame {
        let frameIndex: Int
        let timestamp: TimeInterval
        let phase: Double?
    }

    private var recent = [PhaseFrame]()
    private var lastEventTime: TimeInterval = -Double.infinity
    private var nextShotIndex = 1
    private let eventWindowSeconds: TimeInterval = 4
    private let cooldownSeconds: TimeInterval = 4

    func ingest(frameIndex: Int, timestamp: TimeInterval, wristPhase: Double?) -> ShotWindow? {
        recent.append(PhaseFrame(frameIndex: frameIndex, timestamp: timestamp, phase: wristPhase))
        recent.removeAll { timestamp - $0.timestamp > eventWindowSeconds }

        guard let wristPhase, wristPhase >= 0.90,
              timestamp - lastEventTime >= cooldownSeconds else {
            return nil
        }

        let baseline = recent.filter {
            guard let phase = $0.phase else { return false }
            return $0.timestamp <= timestamp - 0.15 && phase >= -0.25 && phase <= 0.65
        }
        guard !baseline.isEmpty else { return nil }

        let window = ShotWindow(
            shotIndex: nextShotIndex,
            timestampMs: Int64((timestamp * 1_000).rounded()),
            baselineFrameIndices: baseline.map(\.frameIndex),
            motionFrameIndices: recent.map(\.frameIndex)
        )
        nextShotIndex += 1
        lastEventTime = timestamp
        return window
    }

    func reset() {
        recent.removeAll()
        lastEventTime = -Double.infinity
        nextShotIndex = 1
    }
}

enum HeadShiftEvaluator {
    static func evaluate(
        provider: PoseProvider,
        samples: [PoseHeadSample],
        window: ShotWindow,
        configuration: RightyPipelineConfiguration
    ) -> ProviderShotDecision {
        let indexed = Dictionary(uniqueKeysWithValues: samples.map { ($0.frameIndex, $0) })
        let baseline = window.baselineFrameIndices.compactMap { indexed[$0] }
        let motion = window.motionFrameIndices.compactMap { indexed[$0] }
        let baselineValid = baseline.filter(valid)
        let motionValid = motion.filter(valid)

        let baselineCoverage = coverage(valid: baselineValid.count, total: window.baselineFrameIndices.count)
        let motionCoverage = coverage(valid: motionValid.count, total: window.motionFrameIndices.count)
        var reasons = structuralReasons(from: baseline + motion, validCount: baselineValid.count + motionValid.count)

        guard reasons.isEmpty else {
            return decision(provider, nil, nil, reasons, baselineValid, motionValid, baselineCoverage, motionCoverage)
        }

        if configuration.confidenceGatesEnabled {
            if baselineValid.count < configuration.minSamplesPerPhase || motionValid.count < configuration.minSamplesPerPhase {
                reasons.append(.insufficientSamples)
            }
            if baselineCoverage < configuration.minPhaseCoverage || motionCoverage < configuration.minPhaseCoverage {
                reasons.append(.lowWindowCoverage)
            }
            if provider == .vision2D,
               (baselineValid + motionValid).compactMap(\.quality).contains(where: { $0 < configuration.min2DJointConfidence }) {
                reasons.append(.lowJointConfidence)
            }
            if hasTemporalJump(in: baselineValid + motionValid, configuration: configuration) {
                reasons.append(.temporalJump)
            }
        } else if baselineValid.isEmpty || motionValid.isEmpty {
            reasons.append(.insufficientSamples)
        }

        guard reasons.isEmpty else {
            return decision(provider, nil, nil, reasons, baselineValid, motionValid, baselineCoverage, motionCoverage)
        }

        let filtered = configuration.filteringEnabled
            ? filteredOffsets(samples, configuration: configuration)
            : Dictionary(uniqueKeysWithValues: samples.compactMap { sample in
                sample.offsetSW.map { (sample.frameIndex, $0) }
            })
        let baselineOffsets = window.baselineFrameIndices.compactMap { filtered[$0] }
        let motionOffsets = window.motionFrameIndices.compactMap { filtered[$0] }
        guard let baselineMedian = median(baselineOffsets), let motionMax = motionOffsets.max() else {
            return decision(provider, nil, nil, [.insufficientSamples], baselineValid, motionValid, baselineCoverage, motionCoverage)
        }
        let shift = motionMax - baselineMedian
        let rawBaseline = median(baselineValid.compactMap(\.offsetSW))
        let rawShift = rawBaseline.flatMap { base in motionValid.compactMap(\.offsetSW).max().map { $0 - base } }
        let verdict: RightyVerdict = shift >= configuration.shiftThreshold(for: provider) ? .headShift : .noShift
        return ProviderShotDecision(
            provider: provider,
            rawShiftSW: rawShift,
            filteredShiftSW: shift,
            verdict: verdict,
            abstentionReasons: [],
            validBaselineSamples: baselineValid.count,
            validMotionSamples: motionValid.count,
            baselineCoverage: baselineCoverage,
            motionCoverage: motionCoverage
        )
    }

    private static func valid(_ sample: PoseHeadSample) -> Bool {
        sample.available && sample.offsetSW?.isFinite == true
    }

    private static func structuralReasons(from samples: [PoseHeadSample], validCount: Int) -> [AbstentionReason] {
        if samples.contains(where: { $0.offsetSW.map { !$0.isFinite } ?? false }) {
            return [.nonFiniteOffset]
        }
        if samples.isEmpty { return [.providerUnavailable] }
        guard validCount == 0 else { return [] }
        let reasons = samples.compactMap(\.invalidReason)
        return reasons.isEmpty ? [.providerUnavailable] : Array(Set(reasons)).sorted { $0.rawValue < $1.rawValue }
    }

    private static func hasTemporalJump(in samples: [PoseHeadSample], configuration: RightyPipelineConfiguration) -> Bool {
        let sorted = samples.sorted { $0.frameIndex < $1.frameIndex }
        for (previous, current) in zip(sorted, sorted.dropFirst()) {
            guard let a = previous.offsetSW, let b = current.offsetSW,
                  current.timestampMs - previous.timestampMs <= configuration.maxJumpGapMs else { continue }
            if abs(b - a) > configuration.maxOffsetJumpSW { return true }
        }
        return false
    }

    private static func filteredOffsets(_ samples: [PoseHeadSample], configuration: RightyPipelineConfiguration) -> [Int: Double] {
        var result = [Int: Double]()
        var trail = [Double]()
        var previousTimestamp: Int64?
        for sample in samples.sorted(by: { $0.frameIndex < $1.frameIndex }) {
            guard let offset = sample.offsetSW, offset.isFinite else { continue }
            if let previousTimestamp, sample.timestampMs - previousTimestamp > configuration.filterResetGapMs {
                trail.removeAll()
            }
            trail.append(offset)
            if trail.count > configuration.medianWindowSize { trail.removeFirst() }
            result[sample.frameIndex] = median(trail) ?? offset
            previousTimestamp = sample.timestampMs
        }
        return result
    }

    private static func decision(
        _ provider: PoseProvider,
        _ raw: Double?,
        _ filtered: Double?,
        _ reasons: [AbstentionReason],
        _ baseline: [PoseHeadSample],
        _ motion: [PoseHeadSample],
        _ baselineCoverage: Double,
        _ motionCoverage: Double
    ) -> ProviderShotDecision {
        ProviderShotDecision(
            provider: provider,
            rawShiftSW: raw,
            filteredShiftSW: filtered,
            verdict: .abstain,
            abstentionReasons: Array(Set(reasons)).sorted { $0.rawValue < $1.rawValue },
            validBaselineSamples: baseline.count,
            validMotionSamples: motion.count,
            baselineCoverage: baselineCoverage,
            motionCoverage: motionCoverage
        )
    }

    private static func coverage(valid: Int, total: Int) -> Double {
        guard total > 0 else { return 0 }
        return Double(valid) / Double(total)
    }

    private static func median(_ values: [Double]) -> Double? {
        guard !values.isEmpty else { return nil }
        let sorted = values.sorted()
        let middle = sorted.count / 2
        return sorted.count.isMultiple(of: 2)
            ? (sorted[middle - 1] + sorted[middle]) / 2
            : sorted[middle]
    }
}
