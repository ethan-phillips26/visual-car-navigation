import SwiftUI

@main
struct RecorderApp: App {
    @StateObject private var recorder = Recorder()
    @Environment(\.scenePhase) private var phase

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(recorder)
                .onChange(of: phase, initial: true) { _, now in
                    switch now {
                    case .active: recorder.activate()
                    case .background: recorder.deactivate()
                    default: break
                    }
                }
        }
    }
}
