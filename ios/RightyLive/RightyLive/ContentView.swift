import SwiftUI

struct ContentView: View {
    @StateObject private var camera = CameraModel()
    private let feedback = FeedbackEngine()

    var body: some View {
        ZStack(alignment: .top) {
            CameraPreviewView(session: camera.session)
                .ignoresSafeArea()
            RightyOverlayView(metric: camera.latestMetric, event: camera.latestEvent)
                .ignoresSafeArea()

            VStack(spacing: 12) {
                HStack {
                    statusPill
                    Spacer()
                    Button(camera.isRunning ? "Stop" : "Start") {
                        camera.isRunning ? camera.stop() : camera.start()
                    }
                    .buttonStyle(.borderedProminent)
                }
                if let event = camera.latestEvent { eventCard(event) }
            }
            .padding(.horizontal, 16)
            .padding(.top, 18)
        }
        .preferredColorScheme(.dark)
        .task { await camera.prepare() }
        .onChange(of: camera.latestEvent?.id) { _, _ in
            guard let event = camera.latestEvent else { return }
            feedback.playCue(for: event)
        }
    }

    private var statusPill: some View {
        let text: String
        if !camera.isAuthorized { text = "Camera permission needed" }
        else if !camera.isRunning { text = "Ready" }
        else if camera.latestMetric?.hasPose == true { text = "Live pose" }
        else { text = "Looking for pose" }
        return Text(text)
            .font(.system(.footnote, design: .monospaced))
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            .background(.black.opacity(0.55), in: Capsule())
    }

    private func eventCard(_ event: RightyEvent) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            Text("Shot \(event.shotIndex) · \(event.primaryProvider.displayName) controls feedback")
                .font(.system(.headline, design: .rounded))
            decisionRow(event.vision2D)
            decisionRow(event.vision3D)
            if event.primaryDecision.verdict == .abstain {
                Text("No cue: \(event.primaryDecision.abstentionReasons.map(\.rawValue).joined(separator: ", "))")
                    .font(.caption2.monospaced())
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(event.primaryDecision.verdict.tint.opacity(0.88), in: RoundedRectangle(cornerRadius: 8))
    }

    private func decisionRow(_ decision: ProviderShotDecision) -> some View {
        Text("\(decision.provider.displayName): \(decision.verdict.rawValue)  shift \(format(decision.filteredShiftSW))  coverage \(String(format: "%.0f%%", decision.motionCoverage * 100))")
            .font(.system(.caption, design: .monospaced))
    }

    private func format(_ value: Double?) -> String {
        value.map { String(format: "%+.2f sw", $0) } ?? "--"
    }
}

private extension RightyVerdict {
    var tint: Color {
        switch self {
        case .noShift: return .green
        case .headShift: return .red
        case .abstain: return .gray
        }
    }
}
