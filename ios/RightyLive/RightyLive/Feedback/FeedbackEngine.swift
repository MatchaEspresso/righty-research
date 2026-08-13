import AVFoundation
import UIKit

@MainActor
final class FeedbackEngine {
    private let haptics = UINotificationFeedbackGenerator()
    private let speechSynthesizer = AVSpeechSynthesizer()

    init() { haptics.prepare() }

    func playCue(for event: RightyEvent) {
        guard event.shouldCue else { return }
        switch event.primaryDecision.verdict {
        case .noShift:
            haptics.notificationOccurred(.success)
        case .headShift:
            haptics.notificationOccurred(.warning)
        case .abstain:
            return
        }
        let phrase = event.primaryFeedbackPhrase
        guard !phrase.isEmpty else { return }
        if speechSynthesizer.isSpeaking { speechSynthesizer.stopSpeaking(at: .immediate) }
        let utterance = AVSpeechUtterance(string: phrase)
        utterance.rate = AVSpeechUtteranceDefaultSpeechRate * 0.95
        speechSynthesizer.speak(utterance)
    }
}
