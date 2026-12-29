import ARKit
import CoreLocation
import CoreMotion
import SwiftUI
import UIKit

struct Stats {
    var seconds = 0.0
    var frameRate = 0.0
    var motionRate = 0.0
    var gpsAccuracy = -1.0
    var gpsSpeed = -1.0
    var tracking = "off"
    var heat = "normal"
    var freeGB = 0.0
}

/// A compass reading: where the back of the phone points, degrees clockwise from true north.
struct Heading: Equatable {
    var degrees: Double
    var accuracy: Int           // 2 high, 1 medium, 0 low, -1 not calibrated

    var text: String {
        let names = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]
        return String(format: "%.0f° ", degrees) + names[Int((degrees / 45).rounded()) % 8]
    }
}

/// Records camera, motion sensors, GPS and ARKit's own tracking.
///
/// All time stamps are seconds since the phone started, the clock ARKit and Core Motion already use.
/// Sensor data is handled on `work`; published values change on the main queue.
final class Recorder: NSObject, ObservableObject {
    @Published private(set) var recording = false
    @Published private(set) var ready = false
    @Published private(set) var stats = Stats()
    @Published private(set) var preview: UIImage?
    @Published private(set) var problem: String?
    /// Why the last recording ended by itself. Stays until the next one starts.
    @Published private(set) var notice: String?
    /// The first screen, which captures the car's heading. The camera starts after it.
    @Published private(set) var aiming = true
    @Published private(set) var heading: Heading?       // now; nil while unknown or not held upright
    @Published private(set) var captured: Heading?

    private static let width = 640
    private static let interval = 0.1           // seconds between stored pictures
    private static let jpegQuality = 0.9
    private static let gravity = 9.80665
    private static let minimumFreeGB = 1.0
    private static let headingLasts = 600.0     // seconds: later the car may have moved

    private let session = ARSession()
    private let motion = CMMotionManager()
    private let location = CLLocationManager()
    private let work = DispatchQueue(label: "recorder.work", qos: .userInitiated)
    private lazy var workOperations: OperationQueue = {
        let queue = OperationQueue()
        queue.underlyingQueue = work
        return queue
    }()
    private var timer: Timer?
    private var capturedAt = 0.0
    private var compassAt = 0.0
    private var active = false

    // Used on `work` only.
    private var writer: DriveWriter?
    private var meta: [String: Any]?            // waits for the first picture, which brings the lens values
    private var height = 1.25
    private var startedAt = 0.0
    private var nextFrame = 0.0
    private var nextPreview = 0.0
    private var accel: SIMD3<Double>?
    private var frameCount = 0
    private var motionCount = 0
    private var countedAt = 0.0
    private var trackingName = "off"
    private var trackingState = 0
    private var lastFix: CLLocation?
    private var lastFixSimulated = false

    private static func now() -> Double { ProcessInfo.processInfo.systemUptime }

    override init() {
        super.init()
        session.delegate = self
        session.delegateQueue = work
        location.delegate = self
        location.desiredAccuracy = kCLLocationAccuracyBestForNavigation
        location.activityType = .automotiveNavigation
        location.pausesLocationUpdatesAutomatically = false
    }

    // MARK: - App on and off the screen

    @MainActor func activate() {
        guard !active else { return }
        active = true
        UIApplication.shared.isIdleTimerDisabled = true
        guard ARWorldTrackingConfiguration.isSupported else {
            problem = "ARKit is not available on this phone."
            return
        }
        if !aiming { runSession() }
        startMotion()
        startCompass()
        location.requestWhenInUseAuthorization()
        location.startUpdatingLocation()
        timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self else { return }
                self.everySecond()
            }
        }
    }

    @MainActor func deactivate() {
        guard active else { return }
        if recording {
            stop(because: "The app left the screen, so recording stopped.")
        }
        active = false
        timer?.invalidate()
        session.pause()
        motion.stopGyroUpdates()
        motion.stopAccelerometerUpdates()
        motion.stopDeviceMotionUpdates()
        location.stopUpdatingLocation()
        UIApplication.shared.isIdleTimerDisabled = false
    }

    private func runSession() {
        let configuration = ARWorldTrackingConfiguration()
        configuration.worldAlignment = .gravity
        configuration.isAutoFocusEnabled = false        // a moving lens would look like movement
        configuration.isLightEstimationEnabled = false
        // Full 4:3 picture, as few pictures a second as ARKit offers: less heat.
        let formats = ARWorldTrackingConfiguration.supportedVideoFormats.filter {
            $0.captureDeviceType == .builtInWideAngleCamera
                && abs($0.imageResolution.width / $0.imageResolution.height - 4.0 / 3.0) < 0.01
        }
        if let format = formats.min(by: {
            ($0.framesPerSecond, $0.imageResolution.width) < ($1.framesPerSecond, $1.imageResolution.width)
        }) {
            configuration.videoFormat = format
        }
        session.run(configuration, options: [.resetTracking, .removeExistingAnchors])
    }

    private func startMotion() {
        guard motion.isGyroAvailable, motion.isAccelerometerAvailable else {
            problem = "The motion sensors are not available."
            return
        }
        motion.accelerometerUpdateInterval = 0.01
        motion.gyroUpdateInterval = 0.01
        motion.startAccelerometerUpdates(to: workOperations) { [weak self] data, _ in
            guard let self, let a = data?.acceleration else { return }
            // Core Motion counts gravity as pointing down; the drive format wants a sensor's reading,
            // which is +1 g upwards at rest.
            self.accel = SIMD3(a.x, a.y, a.z) * -Self.gravity
        }
        motion.startGyroUpdates(to: workOperations) { [weak self] data, _ in
            guard let self, let data, let accel = self.accel else { return }
            self.motionCount += 1
            let g = data.rotationRate
            self.save { try $0.addMotion(data.timestamp, gyro: SIMD3(g.x, g.y, g.z), accel: accel) }
        }
    }

    /// The compass, as the direction the camera points. Needs location access for true north.
    private func startCompass() {
        guard CMMotionManager.availableAttitudeReferenceFrames().contains(.xTrueNorthZVertical) else { return }
        compassAt = Self.now()
        motion.stopDeviceMotionUpdates()
        motion.deviceMotionUpdateInterval = 0.2
        motion.startDeviceMotionUpdates(using: .xTrueNorthZVertical, to: workOperations) { [weak self] data, _ in
            guard let self, let data else { return }
            let accuracy = Int(data.magneticField.accuracy.rawValue)
            let reading = Self.cameraHeading(data).map { Heading(degrees: $0, accuracy: accuracy) }
            DispatchQueue.main.async {
                self.compassAt = Self.now()
                self.heading = reading
            }
            if let reading {
                self.save { try $0.addCompass(data.timestamp, heading: reading.degrees, accuracy: accuracy) }
            }
        }
    }

    /// Degrees clockwise from north, or nil when the camera points nearly straight up or down.
    private static func cameraHeading(_ data: CMDeviceMotion) -> Double? {
        let m = data.attitude.rotationMatrix
        let up = -SIMD3(data.gravity.x, data.gravity.y, data.gravity.z)
        // North and up in the phone's axes are the matrix's first and third rows, or its columns:
        // gravity shows which.
        let byRow = simd_dot(SIMD3(m.m31, m.m32, m.m33), up) > simd_dot(SIMD3(m.m13, m.m23, m.m33), up)
        let north = byRow ? SIMD3(m.m11, m.m12, m.m13) : SIMD3(m.m11, m.m21, m.m31)
        let east = simd_cross(north, up)
        let camera = SIMD3(0.0, 0.0, -1.0)
        let n = simd_dot(camera, north), e = simd_dot(camera, east)
        guard hypot(n, e) > 0.5 else { return nil }
        let degrees = atan2(e, n) * 180 / .pi
        return degrees < 0 ? degrees + 360 : degrees
    }

    // MARK: - The car's heading

    @MainActor func capture() {
        guard let heading else { return }
        captured = heading
        capturedAt = Self.now()
        startCamera()
    }

    @MainActor func skipHeading() {
        captured = nil
        startCamera()
    }

    /// Back to the first screen.
    @MainActor func redoHeading() {
        guard !recording else { return }
        captured = nil
        aiming = true
        session.pause()
        preview = nil
    }

    @MainActor private func startCamera() {
        aiming = false
        if active { runSession() }
    }

    // MARK: - Recording

    @MainActor func start(height: Double) {
        guard !recording else { return }
        recording = true
        problem = nil
        notice = nil
        let carHeading = captured
        captured = nil                  // for this drive only: the car moves now
        let device = "\(Self.model()) iOS \(UIDevice.current.systemVersion)"
        work.async {
            do {
                let writer = try DriveWriter()
                let now = Self.now()
                self.height = height
                self.startedAt = now
                self.nextFrame = now
                self.meta = ["format": 1, "source": "phone", "device": device, "video": "video.mjpeg",
                             "mono_start": now, "wall_start": Date().timeIntervalSince1970]
                if let carHeading {
                    self.meta?["heading"] = carHeading.degrees
                    self.meta?["heading_accuracy"] = carHeading.accuracy
                }
                self.writer = writer
                writer.note(now, "recording on \(device), ARKit \(self.trackingName)")
            } catch {
                DispatchQueue.main.async {
                    self.recording = false
                    self.notice = "Could not start: \(error.localizedDescription)"
                }
            }
        }
    }

    @MainActor func stop() { stop(because: nil) }

    @MainActor private func stop(because reason: String?) {
        // Finish before returning: the app may be suspended right after this.
        work.sync { self.finish(reason) }
        recording = false
        problem = nil
        if let reason { notice = reason }
    }

    /// On `work`.
    private func finish(_ reason: String?) {
        guard let writer else { return }
        self.writer = nil
        meta = nil
        writer.note(Self.now(), reason ?? "stopped")
        writer.close()
    }

    /// On `work`. Writes if a recording is running; a failed write ends it.
    private func save(_ write: (DriveWriter) throws -> Void) {
        guard let writer else { return }
        do {
            try write(writer)
        } catch {
            let reason = "Recording stopped: \(error.localizedDescription)"
            finish(reason)
            DispatchQueue.main.async {
                self.recording = false
                self.notice = reason
            }
        }
    }

    // MARK: - Status

    @MainActor private func everySecond() {
        if captured != nil, Self.now() - capturedAt > Self.headingLasts { captured = nil }
        if Self.now() - compassAt > 3 {     // for example started before location access was given
            heading = nil
            startCompass()
        }
        let heat: String
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: heat = "normal"
        case .fair: heat = "warm"
        case .serious: heat = "HOT"
        case .critical: heat = "TOO HOT"
        @unknown default: heat = "unknown"
        }
        let home = URL(fileURLWithPath: NSHomeDirectory())
        let free = (try? home.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]))?
            .volumeAvailableCapacityForImportantUsage ?? 0
        let freeGB = Double(free) / 1e9
        work.async {
            let now = Self.now()
            let span = max(now - self.countedAt, 0.001)
            var s = Stats()
            s.seconds = self.writer == nil ? 0 : now - self.startedAt
            s.frameRate = Double(self.frameCount) / span
            s.motionRate = Double(self.motionCount) / span
            s.tracking = self.trackingName
            s.heat = heat
            s.freeGB = freeGB
            if let fix = self.lastFix, -fix.timestamp.timeIntervalSinceNow < 5 {
                s.gpsAccuracy = fix.horizontalAccuracy
                s.gpsSpeed = fix.speed
            }
            self.frameCount = 0
            self.motionCount = 0
            self.countedAt = now
            // Upright means the phone's right-hand edge points up (charging port on the right).
            let upright = (self.accel?.x ?? 0) > 0.7 * Self.gravity
            let simulated = self.lastFixSimulated
            if let writer = self.writer {
                writer.sync()
                writer.note(now, String(format: "camera %.0f/s motion %.0f/s gps %.0f m arkit %@ heat %@",
                                        s.frameRate, s.motionRate, s.gpsAccuracy, s.tracking, heat))
            }
            DispatchQueue.main.async {
                self.show(s, upright: upright, simulated: simulated)
            }
        }
    }

    @MainActor private func show(_ s: Stats, upright: Bool, simulated: Bool) {
        guard active else { return }
        stats = s
        ready = upright && !simulated && s.frameRate > 0 && s.motionRate > 0 && s.freeGB > Self.minimumFreeGB
        if recording {
            if s.freeGB < Self.minimumFreeGB { stop(because: "Recording stopped: the phone is nearly full.") }
            return
        }
        if s.freeGB < Self.minimumFreeGB {
            problem = "Not enough free space."
        } else if s.frameRate == 0 {
            problem = "No camera picture. Check that Settings > Carnav allows the camera."
        } else if !upright {
            problem = "Mount the phone sideways, charging port on the right."
        } else if simulated {
            problem = "The phone's location is simulated. Turn that off to record real GPS."
        } else if s.gpsAccuracy < 0 || s.gpsAccuracy > 20 {
            problem = "Waiting for good GPS."
        } else {
            problem = "Press Record, then stay parked for 15 seconds."
        }
    }

    private static func model() -> String {
        var info = utsname()
        uname(&info)
        return withUnsafeBytes(of: &info.machine) { String(decoding: $0.prefix(while: { $0 != 0 }), as: UTF8.self) }
    }
}

// MARK: - Camera and ARKit tracking

extension Recorder: ARSessionDelegate {
    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let t = frame.timestamp
        let camera = frame.camera
        describe(camera.trackingState)
        let wantPreview = t >= nextPreview
        // half a camera frame of slack, so that 30 or 60 a second divide evenly into 10
        guard t >= nextFrame - 0.008 else { return }
        nextFrame = max(nextFrame + Self.interval, t + Self.interval / 2)
        frameCount += 1
        guard writer != nil || wantPreview else { return }

        let full = camera.imageResolution
        let height = Int((Double(Self.width) * full.height / full.width).rounded())
        guard let image = GreyImage(frame.capturedImage, width: Self.width, height: height) else { return }
        if wantPreview {
            nextPreview = t + 0.5
            let picture = UIImage(cgImage: image.cgImage)
            DispatchQueue.main.async { self.preview = picture }
        }
        guard writer != nil, t >= startedAt, let jpeg = image.jpeg(quality: Self.jpegQuality) else { return }

        if var meta {
            let k = camera.intrinsics
            let scale = Double(Self.width) / full.width
            meta["camera"] = ["f": Double(k[0][0]) * scale,
                              "cx": (Double(k[2][0]) + 0.5) * scale - 0.5,
                              "cy": (Double(k[2][1]) + 0.5) * scale - 0.5,
                              "dist": [Double](), "size": [Self.width, height],
                              "height": self.height, "calibrated": true] as [String: Any]
            self.meta = nil
            save { try $0.writeMeta(meta) }
        }
        let pose = camera.transform
        let position = SIMD3(pose.columns.3.x, pose.columns.3.y, pose.columns.3.z)
        let rotation = simd_quatf(pose).vector
        let state = trackingState
        save {
            try $0.addFrame(t, jpeg: jpeg)
            try $0.addPose(t, position: position, rotation: rotation, state: state)
        }
    }

    private func describe(_ state: ARCamera.TrackingState) {
        switch state {
        case .normal: (trackingName, trackingState) = ("tracking", 2)
        case .notAvailable: (trackingName, trackingState) = ("none", 0)
        case .limited(.initializing): (trackingName, trackingState) = ("starting", 1)
        case .limited(.excessiveMotion): (trackingName, trackingState) = ("too fast", 1)
        case .limited(.insufficientFeatures): (trackingName, trackingState) = ("too little detail", 1)
        case .limited: (trackingName, trackingState) = ("limited", 1)
        }
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        writer?.note(Self.now(), "ARKit failed: \(error.localizedDescription)")
        if (error as? ARError)?.code == .cameraUnauthorized { return }     // the status line says what to do
        DispatchQueue.main.asyncAfter(deadline: .now() + 1) {
            if self.active && !self.aiming { self.runSession() }
        }
    }

    func sessionWasInterrupted(_ session: ARSession) {
        writer?.note(Self.now(), "camera interrupted")
    }

    func sessionInterruptionEnded(_ session: ARSession) {
        writer?.note(Self.now(), "camera back")
    }
}

// MARK: - GPS

extension Recorder: CLLocationManagerDelegate {
    func locationManager(_ manager: CLLocationManager, didUpdateLocations locations: [CLLocation]) {
        let uptime = Self.now()
        let clock = Date()
        work.async {
            for fix in locations where fix.horizontalAccuracy >= 0 {
                let simulated = fix.sourceInformation?.isSimulatedBySoftware ?? false
                self.lastFix = fix
                self.lastFixSimulated = simulated
                let t = uptime - clock.timeIntervalSince(fix.timestamp)
                guard t >= self.startedAt - 1 else { continue }     // an old position the phone remembered
                self.save {
                    try $0.addGPS(t, lat: fix.coordinate.latitude, lon: fix.coordinate.longitude,
                                  accuracy: fix.horizontalAccuracy, speed: fix.speed,
                                  speedAccuracy: fix.speedAccuracy, course: fix.course, simulated: simulated)
                }
            }
        }
    }

    func locationManagerDidChangeAuthorization(_ manager: CLLocationManager) {
        // called on the main thread, also right after the user has answered
        let status = manager.authorizationStatus
        if active, status == .authorizedWhenInUse || status == .authorizedAlways {
            manager.startUpdatingLocation()
        }
    }

    func locationManager(_ manager: CLLocationManager, didFailWithError error: Error) {
        let message = error.localizedDescription
        work.async { self.writer?.note(Self.now(), "GPS: \(message)") }
    }
}
