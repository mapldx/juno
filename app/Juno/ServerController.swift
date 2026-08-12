import AppKit
import Foundation

@MainActor
final class ServerController: NSObject, ObservableObject {
    enum State: Equatable {
        case stopped
        case starting
        case ready
        case stopping
        case failed(String)
    }

    @Published private(set) var state = State.stopped
    @Published private(set) var endpoint: URL?
    @Published private(set) var apiKey: String?

    private let executableURL: URL?
    private var process: Process?
    private var outputPipe: Pipe?
    private var output = ""
    private var modelURL: URL?
    private var hasModelAccess = false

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

        let apiKey = UUID().uuidString.lowercased()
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
            "--api-key", apiKey,
        ]
        process.standardOutput = outputPipe
        process.standardError = outputPipe

        var environment = ProcessInfo.processInfo.environment
        environment["GGML_JUNO_Q2_K"] = "1"
        environment["GGML_JUNO_IQ2_S"] = "1"
        environment["GGML_JUNO_IQ3_XXS"] = "1"
        environment["GGML_JUNO_RECEIPT"] = "1"
        environment["GGML_JUNO_RELEASE_SOURCE_PAGES"] = "1"
        process.environment = environment

        self.process = process
        self.outputPipe = outputPipe
        self.output = ""
        self.modelURL = modelURL
        self.hasModelAccess = modelURL.startAccessingSecurityScopedResource()
        self.endpoint = endpoint
        self.apiKey = apiKey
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
        }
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
        outputPipe?.fileHandleForReading.readabilityHandler = nil
        process?.terminationHandler = nil
        process = nil
        outputPipe = nil
        endpoint = nil
        apiKey = nil

        if hasModelAccess {
            modelURL?.stopAccessingSecurityScopedResource()
        }
        modelURL = nil
        hasModelAccess = false
    }

    @objc private func applicationWillTerminate() {
        stop()
    }
}
