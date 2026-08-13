import SwiftUI

struct RightyOverlayView: View {
    let metric: RightyFrameMetric?
    let event: RightyEvent?

    var body: some View {
        Canvas { context, size in
            guard let metric else { return }
            drawGuides(metric, in: &context, size: size)
            drawHUD(metric, event: event, in: &context, size: size)
        }
    }

    private func drawGuides(_ metric: RightyFrameMetric, in context: inout GraphicsContext, size: CGSize) {
        if let top = metric.spineTop, let bottom = metric.spineBottom {
            var path = Path()
            path.move(to: screenPoint(top, size: size))
            path.addLine(to: screenPoint(bottom, size: size))
            context.stroke(path, with: .color(.cyan), lineWidth: 3)
        }
        if let head = metric.headCenter {
            let point = screenPoint(head, size: size)
            var path = Path()
            path.addEllipse(in: CGRect(x: point.x - 11, y: point.y - 11, width: 22, height: 22))
            context.stroke(path, with: .color(.yellow), lineWidth: 3)
        }
    }

    private func drawHUD(_ metric: RightyFrameMetric, event: RightyEvent?, in context: inout GraphicsContext, size: CGSize) {
        let rect = CGRect(x: 16, y: size.height - 154, width: min(430, size.width - 32), height: 128)
        context.fill(Path(roundedRect: rect, cornerRadius: 8), with: .color(.black.opacity(0.65)))
        let twoD = metric.vision2D.offsetSW.map { String(format: "%+.3f sw", $0) } ?? metric.vision2D.invalidReason?.rawValue ?? "--"
        let threeD = metric.vision3D.offsetSW.map { String(format: "%+.3f sw", $0) } ?? metric.vision3D.invalidReason?.rawValue ?? "--"
        let phase = metric.wristPhase.map { String(format: "%.2f", $0) } ?? "--"
        let last = event.map { "last \($0.primaryDecision.verdict.rawValue)" } ?? ""
        let text = Text("Vision 2D \(twoD)  \(String(format: "%.1fms", metric.vision2D.latencyMs))\nVision 3D \(threeD)  \(String(format: "%.1fms", metric.vision3D.latencyMs))\nphase \(phase)  \(metric.shotState)  shots \(metric.eventCount)\nframe \(metric.frameIndex) total \(String(format: "%.1fms", metric.totalLatencyMs)) dropped \(metric.droppedFrames)\n\(last)")
            .font(.system(size: 14, design: .monospaced))
            .foregroundStyle(.white)
        context.draw(text, at: CGPoint(x: rect.minX + 12, y: rect.minY + 12), anchor: .topLeading)
    }

    private func screenPoint(_ point: CGPoint, size: CGSize) -> CGPoint {
        CGPoint(x: point.x * size.width, y: size.height - point.y * size.height)
    }
}
