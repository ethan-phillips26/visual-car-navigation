import SwiftUI

struct ContentView: View {
    @EnvironmentObject private var recorder: Recorder
    @AppStorage("cameraHeight") private var height = 1.25

    var body: some View {
        HStack(spacing: 16) {
            preview
            VStack(alignment: .leading, spacing: 8) {
                readings
                Spacer(minLength: 0)
                if let notice = recorder.notice {
                    Text(notice).font(.footnote).foregroundStyle(.red)
                }
                if let problem = recorder.problem {
                    Text(problem).font(.footnote).foregroundStyle(.orange)
                }
                Stepper("Lens height \(height, specifier: "%.2f") m", value: $height, in: 0.5...3, step: 0.05)
                    .font(.footnote)
                    .disabled(recorder.recording)
                recordButton
            }
            .frame(width: 270)
        }
        .padding()
        .preferredColorScheme(.dark)
    }

    private var preview: some View {
        ZStack {
            Color.black
            if let image = recorder.preview {
                Image(uiImage: image)
                    .resizable()
                    .scaledToFit()
                    // the horizon belongs near this line
                    .overlay(Rectangle().fill(.yellow.opacity(0.6)).frame(height: 1))
            } else {
                Text("Waiting for the camera")
            }
        }
    }

    private var readings: some View {
        let s = recorder.stats
        return VStack(alignment: .leading, spacing: 4) {
            row("Time", Duration.seconds(s.seconds).formatted(.time(pattern: .minuteSecond)))
            row("Camera", String(format: "%.0f /s", s.frameRate))
            row("Motion", String(format: "%.0f /s", s.motionRate))
            row("GPS", s.gpsAccuracy < 0 ? "none" : String(format: "±%.0f m, %.0f km/h", s.gpsAccuracy, max(s.gpsSpeed, 0) * 3.6))
            row("ARKit", s.tracking)
            row("Phone heat", s.heat)
            row("Free space", String(format: "%.1f GB", s.freeGB))
        }
        .font(.callout.monospacedDigit())
    }

    private func row(_ name: String, _ value: String) -> some View {
        HStack {
            Text(name).foregroundStyle(.secondary)
            Spacer()
            Text(value)
        }
    }

    private var recordButton: some View {
        Button {
            if recorder.recording { recorder.stop() } else { recorder.start(height: height) }
        } label: {
            Text(recorder.recording ? "Stop" : "Record")
                .font(.title3.bold())
                .frame(maxWidth: .infinity)
        }
        .buttonStyle(.borderedProminent)
        .controlSize(.large)
        .tint(recorder.recording ? .gray : .red)
        .disabled(!recorder.recording && !recorder.ready)
    }
}
