import AppKit
import Foundation

@MainActor
final class ServerController: NSObject, ObservableObject {
    struct Metrics: Equatable {
        var activeRequests = 0
        var queuedRequests = 0
        var generatedTokens: UInt64 = 0
        var generationTokensPerSecond = 0.0
        var uptimeSeconds: TimeInterval = 0
    }

    enum State: Equatable {
        case stopped
        case starting
        case ready
        case stopping
        case failed(String)
    }

    @Published private(set) var state = State.stopped
    @Published private(set) var endpoint: URL?
    @Published private(set) var servedModelURL: URL?
    @Published private(set) var metrics = Metrics()

    private let executableURL: URL?
    private var process: Process?
    private var outputPipe: Pipe?
    private var output = ""
    private var hasModelAccess = false
    private var metricsURL: URL?
    private var metricsTask: Task<Void, Never>?
    private var startedAt: Date?

    init(executableURL: URL? = Bundle.main.url(forAuxiliaryExecutable: "llama-server")) {
        self.executableURL = executableURL
        super.init()
        NotificationCenter.default.addObserver(
            self,
            selector: #selector(applicationWillTerminate),
            name: NSApplication.willTerminateNotification,
            object: nil
        )
    }

    deinit {
        NotificationCenter.default.removeObserver(self)
        metricsTask?.cancel()
        process?.terminate()
    }

    func start(modelURL: URL, port: UInt16 = 8080) {
        guard process == nil else {
            return
        }
        guard let executableURL else {
            state = .failed("Juno could not find its server executable.")
            return
        }

        let endpoint = URL(string: "http://127.0.0.1:\(port)/v1")!
        let process = Process()
        let outputPipe = Pipe()

        process.executableURL = executableURL
        process.arguments = [
            "-m", modelURL.path,
            "-t", "2",
            "-tb", "2",
            "--host", "127.0.0.1",
            "--port", String(port),
            "-np", "1",
            "--metrics",
            "--cors-origins", "localhost",
            "--no-cors-credentials",
        ]
        process.standardOutput = outputPipe
        process.standardError = outputPipe

        var environment = ProcessInfo.processInfo.environment
        environment["GGML_JUNO_Q2_K"] = "1"
        environment["GGML_JUNO_IQ2_S"] = "1"
        environment["GGML_JUNO_IQ2_XS"] = "1"
        environment["GGML_JUNO_IQ3_XXS"] = "1"
        environment["GGML_JUNO_IQ3_S"] = "1"
        environment["GGML_JUNO_IQ4_XS"] = "1"
        environment["GGML_JUNO_RECEIPT"] = "1"
        environment["GGML_JUNO_RELEASE_SOURCE_PAGES"] = "1"
        process.environment = environment

        self.process = process
        self.outputPipe = outputPipe
        self.output = ""
        self.servedModelURL = modelURL
        self.hasModelAccess = modelURL.startAccessingSecurityScopedResource()
        self.endpoint = endpoint
        self.metricsURL = URL(string: "http://127.0.0.1:\(port)/metrics")
        self.metrics = Metrics()
        self.state = .starting

        outputPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty else {
                return
            }
            Task { @MainActor in
                self?.consume(data)
            }
        }
        process.terminationHandler = { [weak self] process in
            Task { @MainActor in
                self?.didTerminate(process)
            }
        }

        do {
            try process.run()
        } catch {
            finish()
            state = .failed(error.localizedDescription)
        }
    }

    func stop() {
        guard let process else {
            state = .stopped
            return
        }
        guard process.isRunning else {
            finish()
            state = .stopped
            return
        }

        state = .stopping
        process.terminate()
    }

    private func consume(_ data: Data) {
        output += String(decoding: data, as: UTF8.self)
        if output.count > 32_768 {
            output.removeFirst(output.count - 32_768)
        }
        if state == .starting && output.contains("listening on http://") {
            state = .ready
            startedAt = Date()
            startMetricsPolling()
        }
    }

    private func startMetricsPolling() {
        metricsTask?.cancel()
        metricsTask = Task { [weak self] in
            while !Task.isCancelled {
                await self?.refreshMetrics()
                try? await Task.sleep(for: .seconds(1))
            }
        }
    }

    private func refreshMetrics() async {
        guard let metricsURL, let startedAt else {
            return
        }

        do {
            let (data, response) = try await URLSession.shared.data(from: metricsURL)
            guard let response = response as? HTTPURLResponse, response.statusCode == 200,
                  var metrics = Self.parseMetrics(data) else {
                return
            }
            metrics.uptimeSeconds = Date().timeIntervalSince(startedAt)
            self.metrics = metrics
        } catch {
            return
        }
    }

    private static func parseMetrics(_ data: Data) -> Metrics? {
        let text = String(decoding: data, as: UTF8.self)
        var values: [Substring: Double] = [:]

        for line in text.split(whereSeparator: \Character.isNewline) where !line.hasPrefix("#") {
            let fields = line.split(whereSeparator: \Character.isWhitespace)
            if fields.count == 2, let value = Double(fields[1]) {
                values[fields[0]] = value
            }
        }

        guard values["llamacpp:tokens_predicted_total"] != nil else {
            return nil
        }

        return Metrics(
            activeRequests: Int(values["llamacpp:requests_processing"] ?? 0),
            queuedRequests: Int(values["llamacpp:requests_deferred"] ?? 0),
            generatedTokens: UInt64(values["llamacpp:tokens_predicted_total"] ?? 0),
            generationTokensPerSecond: values["llamacpp:predicted_tokens_seconds"] ?? 0
        )
    }

    private func didTerminate(_ process: Process) {
        let wasStopping = state == .stopping
        let message = output
            .split(whereSeparator: \.isNewline)
            .last
            .map(String.init)
        finish()

        if wasStopping || process.terminationStatus == 0 {
            state = .stopped
        } else {
            state = .failed(message ?? "Server exited with status \(process.terminationStatus).")
        }
    }

    private func finish() {
        metricsTask?.cancel()
        metricsTask = nil
        outputPipe?.fileHandleForReading.readabilityHandler = nil
        process?.terminationHandler = nil
        process = nil
        outputPipe = nil
        endpoint = nil
        metricsURL = nil
        startedAt = nil
        metrics = Metrics()

        if hasModelAccess {
            servedModelURL?.stopAccessingSecurityScopedResource()
        }
        servedModelURL = nil
        hasModelAccess = false
    }

    @objc private func applicationWillTerminate() {
        stop()
    }
}
