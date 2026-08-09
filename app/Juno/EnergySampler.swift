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
        self.outputURL = directory.appending(path: "powermetrics.txt")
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
        let text = try String(contentsOf: outputURL, encoding: .utf8)
        let samples = text.components(separatedBy: "*** Sampled system activity").dropFirst()
        var joules = 0.0
        var powers: [Double] = []

        for sample in samples {
            guard
                let header = sample.split(separator: "\n", maxSplits: 1).first,
                let timestamp = timestamp(in: String(header)),
                startedAt...finishedAt ~= timestamp,
                let elapsedMilliseconds = number(in: String(header), pattern: #"\(([0-9.]+)ms elapsed\)"#),
                let cpu = number(in: sample, pattern: #"(?m)^CPU Power: ([0-9]+) mW"#),
                let gpu = number(in: sample, pattern: #"(?m)^GPU Power: ([0-9]+) mW"#)
            else {
                continue
            }

            let watts = (cpu + gpu) / 1000
            powers.append(watts)
            joules += watts * elapsedMilliseconds / 1000
        }

        guard !powers.isEmpty, tokens > 0 else {
            throw EnergySamplerError.noSamples
        }
        return EnergyMeasurement(
            meanWatts: powers.reduce(0, +) / Double(powers.count),
            joulesPerToken: joules / Double(tokens)
        )
    }

    private func launch() {
        let command = """
        /usr/bin/powermetrics --samplers cpu_power,gpu_power -i 200 -o \(shellQuote(outputURL.path)) >/dev/null 2>&1 & sampler=$!; /usr/bin/touch \(shellQuote(readyURL.path)); while [ ! -e \(shellQuote(stopURL.path)) ]; do /bin/sleep 0.1; done; /bin/kill -INT \"$sampler\"; wait \"$sampler\"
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

    private func timestamp(in header: String) -> Date? {
        guard
            let range = header.range(of: #"\(([^)]+ [+-][0-9]{4})\)"#, options: .regularExpression)
        else {
            return nil
        }
        let value = String(header[range]).dropFirst().dropLast()
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "EEE MMM dd HH:mm:ss yyyy Z"
        return formatter.date(from: String(value))
    }

    private func number(in text: String, pattern: String) -> Double? {
        guard
            let expression = try? NSRegularExpression(pattern: pattern),
            let match = expression.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)),
            let range = Range(match.range(at: 1), in: text)
        else {
            return nil
        }
        return Double(text[range])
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
        }
    }
}
