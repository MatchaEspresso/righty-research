import AVFoundation
import SwiftUI
import UIKit

final class CameraModel: NSObject, ObservableObject {
    let session = AVCaptureSession()

    @Published private(set) var isAuthorized = false
    @Published private(set) var isRunning = false
    @Published private(set) var latestMetric: RightyFrameMetric?
    @Published private(set) var latestEvent: RightyEvent?

    private let sessionQueue = DispatchQueue(label: "righty.camera.session")
    private let videoQueue = DispatchQueue(label: "righty.camera.video")
    private let analyzer = RightyLiveAnalyzer()
#if DEBUG
    private let evaluationCapture = RightyEvaluationCapture()
#endif
    private var didConfigure = false
    private var videoConnection: AVCaptureConnection?
    private let rotationLock = NSLock()
    private var targetRotationAngle: CGFloat = 90

    override init() {
        super.init()
        NotificationCenter.default.addObserver(
            self,
            selector: #selector(orientationChanged),
            name: UIDevice.orientationDidChangeNotification,
            object: nil
        )
        Task { @MainActor in updateRotationAngle() }
    }

    deinit {
        NotificationCenter.default.removeObserver(self)
    }

    func prepare() async {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            await MainActor.run { isAuthorized = true }
            configureIfNeeded()
        case .notDetermined:
            let granted = await AVCaptureDevice.requestAccess(for: .video)
            await MainActor.run { isAuthorized = granted }
            if granted { configureIfNeeded() }
        default:
            await MainActor.run { isAuthorized = false }
        }
    }

    func start() {
        guard isAuthorized else { return }
        configureIfNeeded()
#if DEBUG
        videoQueue.async { [weak self] in
            guard let self else { return }
            self.evaluationCapture.start(configuration: self.analyzer.evaluationConfiguration)
        }
#endif
        sessionQueue.async { [weak self] in
            guard let self, !self.session.isRunning else { return }
            self.session.startRunning()
            Task { @MainActor in self.isRunning = true }
        }
    }

    func stop() {
        videoQueue.async { [weak self] in
#if DEBUG
            self?.evaluationCapture.stop()
#endif
            self?.analyzer.reset()
        }
        sessionQueue.async { [weak self] in
            guard let self else { return }
            if self.session.isRunning { self.session.stopRunning() }
            Task { @MainActor in self.isRunning = false }
        }
    }

    private func configureIfNeeded() {
        guard !didConfigure else { return }
        didConfigure = true
        sessionQueue.async { [weak self] in
            guard let self else { return }
            self.session.beginConfiguration()
            self.session.sessionPreset = .hd1280x720
            guard let camera = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
                  let input = try? AVCaptureDeviceInput(device: camera),
                  self.session.canAddInput(input) else {
                self.session.commitConfiguration()
                return
            }
            self.session.addInput(input)
            let output = AVCaptureVideoDataOutput()
            output.alwaysDiscardsLateVideoFrames = true
            output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
            output.setSampleBufferDelegate(self, queue: self.videoQueue)
            if self.session.canAddOutput(output) { self.session.addOutput(output) }
            self.videoConnection = output.connection(with: .video)
            self.applyRotation()
            self.session.commitConfiguration()
        }
    }

    @objc private func orientationChanged() {
        Task { @MainActor in updateRotationAngle() }
    }

    @MainActor
    private func updateRotationAngle() {
        guard let scene = UIApplication.shared.connectedScenes.first(where: { $0.activationState == .foregroundActive }) as? UIWindowScene else { return }
        let angle: CGFloat
        switch scene.interfaceOrientation {
        case .landscapeLeft: angle = 180
        case .landscapeRight: angle = 0
        case .portraitUpsideDown: angle = 270
        default: angle = 90
        }
        rotationLock.lock()
        targetRotationAngle = angle
        rotationLock.unlock()
        sessionQueue.async { [weak self] in self?.applyRotation() }
    }

    private func applyRotation() {
        rotationLock.lock()
        let angle = targetRotationAngle
        rotationLock.unlock()
        if let connection = videoConnection, connection.isVideoRotationAngleSupported(angle) {
            connection.videoRotationAngle = angle
        }
    }
}

extension CameraModel: AVCaptureVideoDataOutputSampleBufferDelegate {
    nonisolated func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let timestamp = CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds
        let result = analyzer.process(pixelBuffer: pixelBuffer, timestamp: timestamp)
#if DEBUG
        evaluationCapture.append(
            pixelBuffer: pixelBuffer,
            timestamp: CMSampleBufferGetPresentationTimeStamp(sampleBuffer),
            result: result
        )
#endif
        Task { @MainActor in
            latestMetric = result.metric
            if let event = result.event { latestEvent = event }
        }
    }
}
