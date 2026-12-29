import Foundation

/// Appends one drive to a folder in the format described under "Recording format" in README.md.
///
/// Every call must come from the same serial queue. Only `sync` leaves it, for a queue of its own,
/// because waiting for the storage would hold up the sensors.
final class DriveWriter {
    let folder: URL
    private let video, frames, imu, gps, arkit, compass, log: FileHandle
    private var offset = 0
    private let syncQueue = DispatchQueue(label: "drive.sync", qos: .utility)

    init() throws {
        let files = FileManager.default
        let root = try files.url(for: .documentDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
        let taken = try files.contentsOfDirectory(atPath: root.path)
            .filter { $0.hasPrefix("drive_") }
            .compactMap { Int($0.dropFirst(6)) }
        let folder = root.appendingPathComponent(String(format: "drive_%04d", (taken.max() ?? 0) + 1))
        try files.createDirectory(at: folder, withIntermediateDirectories: false)
        self.folder = folder

        func open(_ name: String, _ header: String = "") throws -> FileHandle {
            let url = folder.appendingPathComponent(name)
            try Data(header.utf8).write(to: url)
            let handle = try FileHandle(forWritingTo: url)
            try handle.seekToEnd()
            return handle
        }
        video = try open("video.mjpeg")
        frames = try open("frames.csv", "t,offset,bytes\n")
        imu = try open("imu.csv", "t,gx,gy,gz,ax,ay,az\n")
        gps = try open("gps.csv", "t,lat,lon,accuracy,speed,speed_accuracy,course,simulated\n")
        arkit = try open("arkit.csv", "t,x,y,z,qx,qy,qz,qw,state\n")
        compass = try open("compass.csv", "t,heading,accuracy\n")
        log = try open("record.log")
    }

    func writeMeta(_ meta: [String: Any]) throws {
        let data = try JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: folder.appendingPathComponent("meta.json"), options: .atomic)
    }

    /// The picture goes first, so a row never points to more than was written.
    func addFrame(_ t: Double, jpeg: Data) throws {
        try video.write(contentsOf: jpeg)
        try line(frames, String(format: "%.6f,%ld,%ld", t, offset, jpeg.count))
        offset += jpeg.count
    }

    func addMotion(_ t: Double, gyro g: SIMD3<Double>, accel a: SIMD3<Double>) throws {
        try line(imu, String(format: "%.6f,%.6f,%.6f,%.6f,%.5f,%.5f,%.5f", t, g.x, g.y, g.z, a.x, a.y, a.z))
    }

    func addGPS(_ t: Double, lat: Double, lon: Double, accuracy: Double, speed: Double, speedAccuracy: Double,
                course: Double, simulated: Bool) throws {
        try line(gps, String(format: "%.3f,%.8f,%.8f,%.2f,%.3f,%.3f,%.2f,%d",
                             t, lat, lon, accuracy, speed, speedAccuracy, course, simulated ? 1 : 0))
    }

    /// state: 2 tracking, 1 limited, 0 none.
    func addPose(_ t: Double, position p: SIMD3<Float>, rotation q: SIMD4<Float>, state: Int) throws {
        let v = [p.x, p.y, p.z, q.x, q.y, q.z, q.w].map { String(format: "%.5f", Double($0)) }
        try line(arkit, String(format: "%.6f,", t) + v.joined(separator: ",") + ",\(state)")
    }

    /// heading: where the camera points, degrees clockwise from true north.
    /// accuracy: 2 high, 1 medium, 0 low, -1 not calibrated.
    func addCompass(_ t: Double, heading: Double, accuracy: Int) throws {
        try line(compass, String(format: "%.3f,%.1f,%ld", t, heading, accuracy))
    }

    func note(_ t: Double, _ message: String) {
        try? line(log, String(format: "%.1f ", t) + message)
    }

    func sync() {
        let all = [video, frames, imu, gps, arkit, compass, log]
        syncQueue.async { all.forEach { try? $0.synchronize() } }
    }

    func close() {
        syncQueue.sync {
            for f in [video, frames, imu, gps, arkit, compass, log] {
                try? f.synchronize()
                try? f.close()
            }
        }
    }

    private func line(_ file: FileHandle, _ text: String) throws {
        try file.write(contentsOf: Data((text + "\n").utf8))
    }
}
