import AppKit
import Darwin
import Foundation
import SwiftUI

struct ContentView: View {
    private enum Destination {
        case benchmark
        case hardware
    }

    private enum BenchmarkState {
        case idle
        case running(BenchmarkProgress)
        case complete(BenchmarkComparison)
        case failed(String)

        var isRunning: Bool {
            if case .running = self {
                true
            } else {
                false
            }
        }
    }

    @State private var destination = Destination.benchmark
    @State private var modelURL: URL? = DemoModel.isDownloaded ? DemoModel.localURL : nil
    @State private var benchmarkState = BenchmarkState.idle
    @State private var isDownloadingModel = false
    @State private var modelDownloadProgress: DemoModelDownloadProgress?
    @State private var modelDownloadTask: Task<Void, Never>?
    @State private var modelError: String?
    @State private var measureEnergy = false
    @State private var isShowingRemoveDemoModelConfirmation = false

    private let available: Bool
    private let vectorLength: Int
    private let chip: String
    private let memory: String
    private let systemVersion: String

    init() {
        let available = juno_sme2_available() != 0
        self.available = available
        self.vectorLength = available ? Int(juno_sme_vector_length()) : 0
        self.chip = Self.systemValue("machdep.cpu.brand_string") ?? "Unknown"
        self.memory = ByteCountFormatter.string(
            fromByteCount: Int64(ProcessInfo.processInfo.physicalMemory),
            countStyle: .memory
        )

        let version = ProcessInfo.processInfo.operatingSystemVersion
        self.systemVersion = "\(version.majorVersion).\(version.minorVersion).\(version.patchVersion)"
    }

    var body: some View {
        HStack(spacing: 0) {
            destinations
                .frame(width: 280)

            Divider()

            Group {
                switch destination {
                case .benchmark:
                    benchmark
                case .hardware:
                    hardware
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .frame(minWidth: 820, minHeight: 560)
    }

    private var destinations: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 10) {
                Image("JunoMark")
                    .resizable()
                    .scaledToFit()
                    .frame(width: 32, height: 32)

                VStack(alignment: .leading, spacing: 1) {
                    Text("Juno")
                        .font(.title3.weight(.semibold))

                    Text("Efficient low-bit AI with SME2")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }
            .padding(.horizontal, 10)
            .padding(.bottom, 18)

            destinationRow(
                title: "Benchmark",
                detail: "Compare native and Juno",
                symbol: "gauge.with.dots.needle.67percent",
                destination: .benchmark
            )

            destinationRow(
                title: "Hardware details",
                detail: "SME2 and vector width",
                symbol: "cpu",
                destination: .hardware
            )

            Spacer()
        }
        .padding(12)
        .padding(.top, 12)
    }

    private func destinationRow(
        title: String,
        detail: String,
        symbol: String,
        destination rowDestination: Destination
    ) -> some View {
        Button {
            destination = rowDestination
        } label: {
            HStack(spacing: 12) {
                Image(systemName: symbol)
                    .font(.system(size: 15, weight: .medium))
                    .frame(width: 20)

                VStack(alignment: .leading, spacing: 2) {
                    Text(title)
                        .font(.body.weight(.medium))

                    Text(detail)
                        .font(.caption)
                        .foregroundStyle(destination == rowDestination ? .white.opacity(0.7) : .secondary)
                }

                Spacer()
            }
            .foregroundStyle(destination == rowDestination ? .white : .primary)
            .padding(.horizontal, 10)
            .padding(.vertical, 9)
            .background(
                destination == rowDestination ? Color.accentColor : Color.clear,
                in: RoundedRectangle(cornerRadius: 8)
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    @ViewBuilder
    private var benchmark: some View {
        if case .complete(let comparison) = benchmarkState {
            BenchmarkResultsView(comparison: comparison) {
                benchmarkState = .idle
            }
        } else {
            ScrollView {
                VStack(alignment: .leading, spacing: 24) {
                    VStack(alignment: .leading, spacing: 7) {
                        Text("Benchmark Juno")
                            .font(.title.weight(.semibold))

                        Text("Run the same model and prompt through the native CPU path and Juno’s SME2 path.")
                            .foregroundStyle(.secondary)
                    }

                    modelPicker
                    promptCard
                    energyOption

                    switch benchmarkState {
                    case .idle, .complete:
                        EmptyView()
                    case .running(let progress):
                        VStack(alignment: .leading, spacing: 10) {
                            HStack(spacing: 10) {
                                ProgressView()
                                    .controlSize(.small)
                                Text(benchmarkProgressTitle(progress))
                                    .foregroundStyle(.secondary)
                            }

                            if measureEnergy {
                                VStack(alignment: .leading, spacing: 5) {
                                    ProgressView(
                                        value: Double(max(0, progress.pass - 1)),
                                        total: Double(progress.total)
                                    )
                                    .frame(maxWidth: 260)

                                    Text("Avoid heavy work until the benchmark finishes.")
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                }
                            }
                        }
                    case .failed(let message):
                        Label(message, systemImage: "exclamationmark.triangle.fill")
                            .foregroundStyle(.red)
                    }

                    Button(action: runBenchmark) {
                        Text(benchmarkState.isRunning ? "Running…" : "Run benchmark")
                            .frame(minWidth: 120)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                    .disabled(modelURL == nil || !available || benchmarkState.isRunning)
                }
                .frame(maxWidth: 720, alignment: .leading)
                .padding(40)
            }
        }
    }

    private var modelPicker: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 14) {
                Image(systemName: usesDemoModel ? "checkmark.circle.fill" : "shippingbox")
                    .font(.system(size: 22))
                    .foregroundStyle(usesDemoModel ? Color.green : Color.secondary)
                    .frame(width: 30)

                VStack(alignment: .leading, spacing: 3) {
                    Text(customModelURL?.lastPathComponent ?? DemoModel.name)
                        .fontWeight(.medium)
                        .lineLimit(1)

                    Text(customModelURL == nil ? DemoModel.detail : customModelURL!.deletingLastPathComponent().path)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
                .layoutPriority(1)

                Spacer(minLength: 16)

                if isDownloadingModel {
                    modelDownloadStatus
                } else {
                    HStack(spacing: 10) {
                        if !usesDemoModel {
                            Button(DemoModel.isDownloaded ? "Use Demo" : "Download Model", action: downloadDemoModel)
                                .pointingHandCursor()
                        }

                        if customModelURL == nil {
                            demoModelActions
                        }
                    }
                }
            }

            Button("Choose another model…", action: chooseModel)
                .buttonStyle(.link)
                .pointingHandCursor()

            if let modelError {
                Label(modelError, systemImage: "exclamationmark.triangle.fill")
                    .font(.caption)
                    .foregroundStyle(.red)
            }
        }
        .padding(16)
        .background(.quaternary.opacity(0.45), in: RoundedRectangle(cornerRadius: 12))
        .alert("Remove downloaded model?", isPresented: $isShowingRemoveDemoModelConfirmation) {
            Button("Cancel", role: .cancel) {}
            Button("Remove Model", role: .destructive, action: removeDemoModel)
        } message: {
            Text("This removes the 581 MB example model from this Mac. You can download it again later.")
        }
    }

    private var demoModelActions: some View {
        Menu {
            Link(destination: URL(string: "https://huggingface.co/second-state/Llama-3.2-1B-Instruct-GGUF")!) {
                Label("View on Hugging Face", systemImage: "arrow.up.right")
            }

            if DemoModel.isDownloaded {
                Divider()

                Button(role: .destructive) {
                    isShowingRemoveDemoModelConfirmation = true
                } label: {
                    Label("Remove Downloaded Model", systemImage: "trash")
                }
            }
        } label: {
            Image(systemName: "ellipsis.circle")
                .font(.title3)
        }
        .menuStyle(.borderlessButton)
        .menuIndicator(.hidden)
        .fixedSize()
        .help("Model actions")
        .pointingHandCursor()
    }

    private var modelDownloadStatus: some View {
        HStack(spacing: 10) {
            if let modelDownloadProgress, modelDownloadProgress.totalBytes > 0 {
                ProgressView(value: modelDownloadProgress.fraction)
                    .frame(minWidth: 80, idealWidth: 140, maxWidth: 180)

                Text(modelDownloadDescription)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .monospacedDigit()
                    .fixedSize()
            } else {
                ProgressView()
                    .controlSize(.small)

                Text("Starting…")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            Button("Cancel", action: cancelModelDownload)
                .font(.caption)
                .fixedSize()
                .pointingHandCursor()
        }
    }

    private var promptCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("EXAMPLE PROMPT")
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.secondary)

            Text(BenchmarkRunner.prompt)
                .textSelection(.enabled)
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.quaternary.opacity(0.45), in: RoundedRectangle(cornerRadius: 12))
    }

    private var energyOption: some View {
        VStack(alignment: .leading, spacing: 4) {
            Toggle("Measure energy use", isOn: $measureEnergy)
                .toggleStyle(.checkbox)
                .disabled(benchmarkState.isRunning)

            Text("Runs Native and Juno twice with Apple’s powermetrics. This may take several minutes; avoid heavy work until it finishes. macOS will ask for administrator access.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }

    private var hardware: some View {
        VStack(alignment: .leading, spacing: 28) {
            Image(systemName: available ? "checkmark.circle.fill" : "cpu")
                .font(.system(size: 44, weight: .regular))
                .foregroundStyle(available ? Color.green : Color.secondary)

            VStack(alignment: .leading, spacing: 7) {
                Text(available ? "SME2 available" : "SME2 unavailable")
                    .font(.title.weight(.semibold))

                Text(available
                     ? "This Mac provides the hardware Juno uses."
                     : "This Mac does not provide SME2 hardware.")
                    .foregroundStyle(.secondary)
            }

            Grid(alignment: .leading, horizontalSpacing: 42, verticalSpacing: 14) {
                GridRow {
                    Text("Chip").foregroundStyle(.secondary)
                    Text(chip).fontWeight(.medium)
                }
                GridRow {
                    Text("Unified memory").foregroundStyle(.secondary)
                    Text(memory).fontWeight(.medium)
                }
                GridRow {
                    Text("Architecture").foregroundStyle(.secondary)
                    Text(architecture).fontWeight(.medium)
                }
                GridRow {
                    Text("macOS").foregroundStyle(.secondary)
                    Text(systemVersion).fontWeight(.medium).monospacedDigit()
                }
                GridRow {
                    Text("SME2").foregroundStyle(.secondary)
                    Text(available ? "Available" : "Unavailable").fontWeight(.medium)
                }
                GridRow {
                    Text("Vector width").foregroundStyle(.secondary)
                    Text(available ? "\(vectorLength * 8)-bit" : "—").fontWeight(.medium).monospacedDigit()
                }
            }

            Spacer()
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .padding(40)
    }

    private func chooseModel() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.allowedContentTypes = [.data]
        panel.prompt = "Choose Model"
        if panel.runModal() == .OK {
            modelURL = panel.url
            modelError = nil
            benchmarkState = .idle
        }
    }

    private func downloadDemoModel() {
        if DemoModel.isDownloaded {
            modelURL = DemoModel.localURL
            modelError = nil
            benchmarkState = .idle
            return
        }

        isDownloadingModel = true
        modelDownloadProgress = nil
        modelError = nil
        modelDownloadTask = Task {
            do {
                modelURL = try await DemoModel.download { progress in
                    Task { @MainActor in
                        modelDownloadProgress = progress
                    }
                }
                benchmarkState = .idle
            } catch is CancellationError {
            } catch {
                modelError = error.localizedDescription
            }
            isDownloadingModel = false
            modelDownloadProgress = nil
            modelDownloadTask = nil
        }
    }

    private func cancelModelDownload() {
        modelDownloadTask?.cancel()
    }

    private func removeDemoModel() {
        do {
            try DemoModel.removeDownloaded()
            modelURL = nil
            modelError = nil
            benchmarkState = .idle
        } catch {
            modelError = error.localizedDescription
        }
    }

    private var modelDownloadDescription: String {
        guard let progress = modelDownloadProgress, progress.totalBytes > 0 else {
            return "0%"
        }
        let percentage = Int((progress.fraction * 100).rounded(.down))
        return "\(percentage)%"
    }

    private func runBenchmark() {
        guard let modelURL else {
            return
        }
        let shouldMeasureEnergy = measureEnergy
        benchmarkState = .running(BenchmarkProgress(
            pass: 0,
            total: shouldMeasureEnergy ? 4 : 2,
            engine: ""
        ))
        Task {
            do {
                let comparison = try await Task.detached(priority: .userInitiated) {
                    try await BenchmarkRunner.run(
                        modelURL: modelURL,
                        measureEnergy: shouldMeasureEnergy
                    ) { progress in
                        DispatchQueue.main.async {
                            benchmarkState = .running(progress)
                        }
                    }
                }.value
                benchmarkState = .complete(comparison)
            } catch {
                benchmarkState = .failed(error.localizedDescription)
            }
        }
    }

    private func benchmarkProgressTitle(_ progress: BenchmarkProgress) -> String {
        guard progress.pass > 0 else {
            return measureEnergy ? "Preparing energy measurement…" : "Preparing benchmark…"
        }
        return "Pass \(progress.pass) of \(progress.total) · Measuring \(progress.engine)"
    }

    private var usesDemoModel: Bool {
        modelURL?.standardizedFileURL == DemoModel.localURL.standardizedFileURL
    }

    private var customModelURL: URL? {
        usesDemoModel ? nil : modelURL
    }

    private var architecture: String {
#if arch(arm64)
        "arm64"
#elseif arch(x86_64)
        "x86_64"
#else
        "Unknown"
#endif
    }

    private static func systemValue(_ name: String) -> String? {
        var size = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else {
            return nil
        }

        var value = [CChar](repeating: 0, count: size)
        guard sysctlbyname(name, &value, &size, nil, 0) == 0 else {
            return nil
        }

        return String(cString: value)
    }
}

#Preview {
    ContentView()
}

private extension View {
    func pointingHandCursor() -> some View {
        onHover { isHovering in
            (isHovering ? NSCursor.pointingHand : NSCursor.arrow).set()
        }
        .onDisappear {
            NSCursor.arrow.set()
        }
    }
}
