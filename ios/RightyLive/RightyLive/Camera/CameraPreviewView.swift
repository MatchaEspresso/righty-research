import AVFoundation
import SwiftUI
import UIKit

struct CameraPreviewView: UIViewRepresentable {
    let session: AVCaptureSession

    func makeUIView(context: Context) -> PreviewView {
        let view = PreviewView()
        view.videoPreviewLayer.session = session
        view.videoPreviewLayer.videoGravity = .resizeAspectFill
        return view
    }

    func updateUIView(_ uiView: PreviewView, context: Context) {}
}

final class PreviewView: UIView {
    private var lastVideoRotationAngle: CGFloat = 90

    override class var layerClass: AnyClass {
        AVCaptureVideoPreviewLayer.self
    }

    var videoPreviewLayer: AVCaptureVideoPreviewLayer {
        layer as! AVCaptureVideoPreviewLayer
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        videoPreviewLayer.frame = bounds
        let angle = currentVideoRotationAngle()
        if let connection = videoPreviewLayer.connection,
           connection.isVideoRotationAngleSupported(angle),
           connection.videoRotationAngle != angle {
            connection.videoRotationAngle = angle
        }
    }

    private func currentVideoRotationAngle() -> CGFloat {
        guard let windowScene = window?.windowScene else {
            return lastVideoRotationAngle
        }
        let orientation = windowScene.interfaceOrientation
        switch orientation {
        case .landscapeLeft:
            lastVideoRotationAngle = 180
        case .landscapeRight:
            lastVideoRotationAngle = 0
        case .portraitUpsideDown:
            lastVideoRotationAngle = 270
        case .portrait, .unknown:
            lastVideoRotationAngle = 90
        @unknown default:
            lastVideoRotationAngle = 90
        }
        return lastVideoRotationAngle
    }
}
