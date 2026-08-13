import CoreGraphics
import Foundation
import Vision
import simd

final class AppleVisionPoseRunner {
    private var request2D = VNDetectHumanBodyPoseRequest()
    private var request3D = VNDetectHumanBodyPose3DRequest()

    func process(
        pixelBuffer: CVPixelBuffer,
        orientation: CGImagePropertyOrientation,
        frameIndex: Int,
        timestamp: TimeInterval
    ) -> VisionInferenceFrame {
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: orientation, options: [:])
        let order: [PoseProvider] = frameIndex.isMultiple(of: 2) ? [.vision2D, .vision3D] : [.vision3D, .vision2D]
        var observation2D: VNHumanBodyPoseObservation?
        var observation3D: VNHumanBodyPose3DObservation?
        var latency2D = 0.0
        var latency3D = 0.0

        for provider in order {
            let start = DispatchTime.now().uptimeNanoseconds
            switch provider {
            case .vision2D:
                do {
                    try handler.perform([request2D])
                    observation2D = request2D.results?.first
                } catch {
                    observation2D = nil
                }
                latency2D = elapsedMs(since: start)
            case .vision3D:
                do {
                    try handler.perform([request3D])
                    observation3D = request3D.results?.first
                } catch {
                    observation3D = nil
                }
                latency3D = elapsedMs(since: start)
            }
        }

        let extracted2D = extract2D(observation2D)
        let sample2D = PoseHeadSample(
            provider: .vision2D,
            frameIndex: frameIndex,
            timestampMs: milliseconds(timestamp),
            offsetSW: extracted2D.offsetSW,
            quality: extracted2D.quality,
            available: extracted2D.offsetSW != nil,
            invalidReason: extracted2D.reason,
            latencyMs: latency2D
        )
        let extracted3D = extract3D(observation3D)
        let sample3D = PoseHeadSample(
            provider: .vision3D,
            frameIndex: frameIndex,
            timestampMs: milliseconds(timestamp),
            offsetSW: extracted3D.offsetSW,
            quality: nil,
            available: extracted3D.offsetSW != nil,
            invalidReason: extracted3D.reason,
            latencyMs: latency3D
        )

        return VisionInferenceFrame(
            frameIndex: frameIndex,
            timestamp: timestamp,
            wristPhase: extracted2D.wristPhase,
            vision2D: sample2D,
            vision3D: sample3D,
            requestOrder: order,
            totalLatencyMs: latency2D + latency3D,
            has2DBody: observation2D != nil,
            torsoCenter: extracted2D.torsoCenter,
            headCenter: extracted2D.headCenter,
            spineTop: extracted2D.shoulderCenter,
            spineBottom: extracted2D.hipCenter
        )
    }

    func reset() {
        // Vision 3D can retain temporal request state; make clip boundaries explicit.
        request2D = VNDetectHumanBodyPoseRequest()
        request3D = VNDetectHumanBodyPose3DRequest()
    }

    private struct TwoDExtraction {
        let offsetSW: Double?
        let quality: Double?
        let wristPhase: Double?
        let reason: AbstentionReason?
        let headCenter: CGPoint?
        let torsoCenter: CGPoint?
        let shoulderCenter: CGPoint?
        let hipCenter: CGPoint?
    }

    private func extract2D(_ observation: VNHumanBodyPoseObservation?) -> TwoDExtraction {
        guard let observation else {
            return TwoDExtraction(offsetSW: nil, quality: nil, wristPhase: nil, reason: .providerUnavailable, headCenter: nil, torsoCenter: nil, shoulderCenter: nil, hipCenter: nil)
        }
        guard let leftShoulder = point(.leftShoulder, in: observation),
              let rightShoulder = point(.rightShoulder, in: observation) else {
            return TwoDExtraction(offsetSW: nil, quality: nil, wristPhase: nil, reason: .missingShoulders, headCenter: nil, torsoCenter: nil, shoulderCenter: nil, hipCenter: nil)
        }
        guard let leftHip = point(.leftHip, in: observation),
              let rightHip = point(.rightHip, in: observation) else {
            return TwoDExtraction(offsetSW: nil, quality: nil, wristPhase: nil, reason: .missingTorso, headCenter: nil, torsoCenter: nil, shoulderCenter: nil, hipCenter: nil)
        }
        let shoulderCenter = midpoint(leftShoulder.location, rightShoulder.location)
        let hipCenter = midpoint(leftHip.location, rightHip.location)
        let torsoCenter = midpoint(shoulderCenter, hipCenter)
        let wristPhase = phase(leftWrist: point(.leftWrist, in: observation), rightWrist: point(.rightWrist, in: observation), shoulderCenter: shoulderCenter, hipCenter: hipCenter)
        guard let head = estimateHead(in: observation) else {
            return TwoDExtraction(offsetSW: nil, quality: nil, wristPhase: wristPhase, reason: .missingHead, headCenter: nil, torsoCenter: torsoCenter, shoulderCenter: shoulderCenter, hipCenter: hipCenter)
        }
        let dx = rightShoulder.location.x - leftShoulder.location.x
        let dy = rightShoulder.location.y - leftShoulder.location.y
        let widthSquared = Double(dx * dx + dy * dy)
        guard widthSquared > 0.000025 else {
            return TwoDExtraction(offsetSW: nil, quality: nil, wristPhase: wristPhase, reason: .invalidShoulderWidth, headCenter: head.location, torsoCenter: torsoCenter, shoulderCenter: shoulderCenter, hipCenter: hipCenter)
        }
        let headDx = Double(head.location.x - torsoCenter.x)
        let headDy = Double(head.location.y - torsoCenter.y)
        let offset = (headDx * Double(dx) + headDy * Double(dy)) / widthSquared
        guard offset.isFinite else {
            return TwoDExtraction(offsetSW: nil, quality: nil, wristPhase: wristPhase, reason: .nonFiniteOffset, headCenter: head.location, torsoCenter: torsoCenter, shoulderCenter: shoulderCenter, hipCenter: hipCenter)
        }
        let quality = [head.confidence, leftShoulder.confidence, rightShoulder.confidence, leftHip.confidence, rightHip.confidence]
            .map(Double.init)
            .reduce(0, +) / 5
        return TwoDExtraction(offsetSW: offset, quality: quality, wristPhase: wristPhase, reason: nil, headCenter: head.location, torsoCenter: torsoCenter, shoulderCenter: shoulderCenter, hipCenter: hipCenter)
    }

    private func extract3D(_ observation: VNHumanBodyPose3DObservation?) -> (offsetSW: Double?, reason: AbstentionReason?) {
        guard let observation else { return (nil, .providerUnavailable) }
        guard let head = point3D(.centerHead, in: observation) ?? point3D(.topHead, in: observation) else {
            return (nil, .missingHead)
        }
        guard let centerShoulder = point3D(.centerShoulder, in: observation),
              let root = point3D(.root, in: observation) else {
            return (nil, .missingTorso)
        }
        guard let leftShoulder = point3D(.leftShoulder, in: observation),
              let rightShoulder = point3D(.rightShoulder, in: observation) else {
            return (nil, .missingShoulders)
        }
        let axis = rightShoulder - leftShoulder
        let width = length(axis)
        guard width > 0.0001 else { return (nil, .invalidShoulderWidth) }
        let torsoCenter = (centerShoulder + root) * 0.5
        let offset = Double(dot(head - torsoCenter, axis) / width / width)
        return offset.isFinite ? (offset, nil) : (nil, .nonFiniteOffset)
    }

    private func point(_ name: VNHumanBodyPoseObservation.JointName, in observation: VNHumanBodyPoseObservation) -> VNRecognizedPoint? {
        guard let point = try? observation.recognizedPoint(name), point.confidence >= 0.20 else { return nil }
        return point
    }

    private func estimateHead(in observation: VNHumanBodyPoseObservation) -> (location: CGPoint, confidence: VNConfidence)? {
        let points = [.nose, .leftEye, .rightEye, .leftEar, .rightEar].compactMap { point($0, in: observation) }
        guard !points.isEmpty else { return nil }
        let total = points.reduce(CGFloat(0)) { $0 + CGFloat($1.confidence) }
        guard total > 0 else { return nil }
        let x = points.reduce(CGFloat(0)) { $0 + $1.location.x * CGFloat($1.confidence) } / total
        let y = points.reduce(CGFloat(0)) { $0 + $1.location.y * CGFloat($1.confidence) } / total
        let confidence = points.map(\.confidence).reduce(0, +) / VNConfidence(points.count)
        return (CGPoint(x: x, y: y), confidence)
    }

    private func phase(leftWrist: VNRecognizedPoint?, rightWrist: VNRecognizedPoint?, shoulderCenter: CGPoint, hipCenter: CGPoint) -> Double? {
        guard let leftWrist, let rightWrist else { return nil }
        let torsoHeight = shoulderCenter.y - hipCenter.y
        guard abs(torsoHeight) > 0.005 else { return nil }
        return Double((max(leftWrist.location.y, rightWrist.location.y) - hipCenter.y) / torsoHeight)
    }

    private func point3D(_ name: VNHumanBodyPose3DObservation.JointName, in observation: VNHumanBodyPose3DObservation) -> SIMD3<Double>? {
        guard let matrix = try? observation.cameraRelativePosition(name) else { return nil }
        return SIMD3<Double>(Double(matrix.columns.3.x), Double(matrix.columns.3.y), Double(matrix.columns.3.z))
    }

    private func midpoint(_ a: CGPoint, _ b: CGPoint) -> CGPoint {
        CGPoint(x: (a.x + b.x) / 2, y: (a.y + b.y) / 2)
    }

    private func milliseconds(_ timestamp: TimeInterval) -> Int64 {
        Int64((timestamp * 1_000).rounded())
    }

    private func elapsedMs(since start: UInt64) -> Double {
        Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
    }
}
