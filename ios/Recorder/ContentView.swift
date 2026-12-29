import SwiftUI

struct ContentView: View {
    @EnvironmentObject private var recorder: Recorder
    @AppStorage("cameraHeight") private var height = 1.25

    var body: some View {
        if recorder.aiming { aim } else { record }
    }

    private var aim: some View {
        VStack(spacing: 12) {
            Text("Point the back of the phone the way the car is facing").font(.title2.bold())
            Text("Hold it upright, away from the car's metal and any magnetic mount.")
                .foregroundStyle(.secondary)
            Text(recorder.heading?.text ?? "–").font(.system(size: 56, weight: .bold).monospacedDigit())
            Text(compassHint).font(.footnote).foregroundStyle(.orange)
            Button { recorder.capture() } label: {
                Text("Capture heading").font(.title3.bold()).frame(width: 280)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
            .disabled(recorder.heading == nil)
            Button("Skip") { recorder.skipHeading() }
        }
        .multilineTextAlignment(.center)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding()
        .preferredColorScheme(.dark)
    }

    private var compassHint: String {
        guard let heading = recorder.heading else {
            return "No heading yet. Hold the phone upright and allow location access."
        }
        return heading.accuracy < 1 ? "The compass is not calibrated: move the phone in a figure of eight." : " "
    }

    private var record: some View {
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
                if !recorder.recording {
                    HStack {
                        Text("Car heading").foregroundStyle(.secondary)
                        Spacer()
                        Text(recorder.captured?.text ?? "not captured")
                        Button("Redo") { recorder.redoHeading() }
                    }
                    .font(.footnote)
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
