import AppKit
import Foundation

struct EnergyMeasurement: Sendable {
    let meanWatts: Double
    let joulesPerToken: Double
}

final class EnergySampler: @unchecked Sendable {
    private let outputURL: URL
    private let readyURL: URL
    private let stopURL: URL
    private let lock = NSLock()
    private var finished = false
    private var scriptError: Error?

    private init(directory: URL) {
        self.outputURL = directory.appending(path: "powermetrics.plist")
        self.readyURL = directory.appending(path: "ready")
        self.stopURL = directory.appending(path: "stop")
    }

    static func start() async throws -> EnergySampler {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let directory = support
            .appending(path: "Juno/Measurements/")
            .appending(path: ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "-"))
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)

        let sampler = EnergySampler(directory: directory)
        sampler.launch()
        try await sampler.waitUntilReady()
        try await Task.sleep(for: .seconds(1))
        return sampler
    }

    func stop() async throws {
        _ = FileManager.default.createFile(atPath: stopURL.path, contents: Data())
        let deadline = Date().addingTimeInterval(15)
        while Date() < deadline {
            let state = completionState
            if state.finished {
                if let error = state.error {
                    throw error
                }
                return
            }
            try await Task.sleep(for: .milliseconds(100))
        }
        throw EnergySamplerError.stopTimedOut
    }

    func measurement(from startedAt: Date, to finishedAt: Date, tokens: Int) throws -> EnergyMeasurement {
        let data = try Data(contentsOf: outputURL)
        let samples = try timedSamples(from: data)
        var joules = 0.0
        var measuredSeconds = 0.0

        for sample in samples {
            let overlapStart = max(startedAt, sample.startedAt)
            let overlapEnd = min(finishedAt, sample.finishedAt)
            let overlap = overlapEnd.timeIntervalSince(overlapStart)
            if overlap <= 0 {
                continue
            }
            measuredSeconds += overlap
            joules += sample.watts * overlap
        }

        guard measuredSeconds > 0, tokens > 0 else {
            throw EnergySamplerError.noSamples
        }
        return EnergyMeasurement(
            meanWatts: joules / measuredSeconds,
            joulesPerToken: joules / Double(tokens)
        )
    }

    private func launch() {
        let command = """
        /usr/bin/powermetrics --samplers cpu_power,gpu_power -i 200 -f plist -b 1 -o \(shellQuote(outputURL.path)) >/dev/null 2>&1 & sampler=$!; /usr/bin/touch \(shellQuote(readyURL.path)); while [ ! -e \(shellQuote(stopURL.path)) ]; do /bin/sleep 0.1; done; /bin/kill -INT \"$sampler\"; wait \"$sampler\"
        """
        let source = "do shell script \(appleScriptQuote(command)) with administrator privileges"

        DispatchQueue.global(qos: .userInitiated).async { [self] in
            var errorInfo: NSDictionary?
            let result = NSAppleScript(source: source)?.executeAndReturnError(&errorInfo)
            lock.lock()
            if result == nil || errorInfo != nil {
                scriptError = EnergySamplerError.authorizationFailed
            }
            finished = true
            lock.unlock()
        }
    }

    private func waitUntilReady() async throws {
        let deadline = Date().addingTimeInterval(120)
        while Date() < deadline {
            if FileManager.default.fileExists(atPath: readyURL.path) {
                return
            }
            let state = completionState
            if state.finished {
                throw state.error ?? EnergySamplerError.authorizationFailed
            }
            try await Task.sleep(for: .milliseconds(100))
        }
        throw EnergySamplerError.authorizationTimedOut
    }

    private var completionState: (finished: Bool, error: Error?) {
        lock.lock()
        defer { lock.unlock() }
        return (finished, scriptError)
    }

    private func timedSamples(from data: Data) throws -> [TimedPowerSample] {
        let samples = try data.split(separator: 0).map { document -> PowerSample in
            let value = try PropertyListSerialization.propertyList(
                from: Data(document),
                options: [],
                format: nil
            )
            guard
                let dictionary = value as? [String: Any],
                let timestamp = dictionary["timestamp"] as? Date,
                let elapsedNanoseconds = dictionary["elapsed_ns"] as? NSNumber,
                let processor = dictionary["processor"] as? [String: Any],
                let cpuPower = processor["cpu_power"] as? NSNumber,
                let gpuPower = processor["gpu_power"] as? NSNumber
            else {
                throw EnergySamplerError.invalidSamples
            }
            return PowerSample(
                timestamp: timestamp,
                duration: elapsedNanoseconds.doubleValue / 1_000_000_000,
                watts: (cpuPower.doubleValue + gpuPower.doubleValue) / 1000
            )
        }
        guard !samples.isEmpty else {
            throw EnergySamplerError.noSamples
        }

        var offsets = [Double](repeating: 0, count: samples.count)
        for index in 1..<samples.count {
            offsets[index] = offsets[index - 1] + samples[index].duration
        }
        var lowerBound = -Double.infinity
        var upperBound = Double.infinity
        for index in samples.indices {
            let timestamp = samples[index].timestamp.timeIntervalSinceReferenceDate
            lowerBound = max(lowerBound, timestamp - offsets[index])
            upperBound = min(upperBound, timestamp + 1 - offsets[index])
        }
        guard lowerBound < upperBound else {
            throw EnergySamplerError.invalidSamples
        }

        let firstSampleEnd = (lowerBound + upperBound) / 2
        return samples.indices.map { index in
            let finishedAt = Date(timeIntervalSinceReferenceDate: firstSampleEnd + offsets[index])
            return TimedPowerSample(
                startedAt: finishedAt.addingTimeInterval(-samples[index].duration),
                finishedAt: finishedAt,
                watts: samples[index].watts
            )
        }
    }

    private func shellQuote(_ value: String) -> String {
        "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    private func appleScriptQuote(_ value: String) -> String {
        "\"" + value
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
            .replacingOccurrences(of: "\n", with: " ") + "\""
    }
}

enum EnergySamplerError: LocalizedError {
    case authorizationFailed
    case authorizationTimedOut
    case stopTimedOut
    case noSamples
    case invalidSamples

    var errorDescription: String? {
        switch self {
        case .authorizationFailed:
            "Energy measurement requires administrator authorization."
        case .authorizationTimedOut:
            "Administrator authorization timed out."
        case .stopTimedOut:
            "Energy measurement did not stop cleanly."
        case .noSamples:
            "No power samples were captured during the benchmark."
        case .invalidSamples:
            "Power samples could not be aligned with the benchmark."
        }
    }
}

private struct PowerSample {
    let timestamp: Date
    let duration: TimeInterval
    let watts: Double
}

private struct TimedPowerSample {
    let startedAt: Date
    let finishedAt: Date
    let watts: Double
}
