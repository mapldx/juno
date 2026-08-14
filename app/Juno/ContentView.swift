import AppKit
import Darwin
import Foundation
import MarkdownUI
import SwiftUI

struct ContentView: View {
    private enum Destination {
        case chat
        case inspect
        case benchmark
        case serve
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

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @EnvironmentObject private var serverController: ServerController
    @Namespace private var playgroundComposer

    @State private var destination = Destination.chat
    @State private var modelURL: URL? = DemoModel.isDownloaded ? DemoModel.localURL : nil
    @State private var benchmarkState = BenchmarkState.idle
    @State private var isDownloadingModel = false
    @State private var modelDownloadProgress: DemoModelDownloadProgress?
    @State private var modelDownloadTask: Task<Void, Never>?
    @State private var modelError: String?
    @State private var measureEnergy = false
    @State private var isShowingRemoveDemoModelConfirmation = false
    @State private var chatPrompt = ""
    @State private var chatEngine = ChatEngine.juno
    @State private var submittedChatPrompt = ""
    @State private var chatResponse: ChatResponse?
    @State private var streamedChatResponse = ChatResponseParts.empty
    @State private var chatError: String?
    @State private var isGeneratingResponse = false
    @State private var chatCancellation: ChatCancellation?
    @State private var chatMaximumTokens: Int32 = 512
    @State private var chatThinkingMode = ChatThinkingMode.automatic
    @State private var customTokenLimit = "512"
    @State private var isShowingCustomTokenLimit = false
    @State private var recentModelURLs = RecentModels.load()
    @State private var modelMetadata: [URL: ModelMetadata] = [:]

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
                case .chat:
                    chat
                case .inspect:
                    inspect
                case .benchmark:
                    benchmark
                case .serve:
                    serve
                case .hardware:
                    hardware
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .frame(minWidth: 820, minHeight: 560)
        .task {
            await loadModelMetadata()
        }
        .alert("Maximum tokens", isPresented: $isShowingCustomTokenLimit) {
            TextField("Maximum tokens", text: $customTokenLimit)
            Button("Cancel", role: .cancel) {}
            Button("Set") {
                if let limit = validCustomTokenLimit {
                    chatMaximumTokens = limit
                }
            }
            .disabled(validCustomTokenLimit == nil)
        } message: {
            Text("Generation may finish earlier when the model completes its response.")
        }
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
                title: "Playground",
                detail: "Try one local prompt",
                symbol: "bubble.left.and.bubble.right",
                destination: .chat
            )

            destinationRow(
                title: "Inspect",
                detail: "Tensor support and coverage",
                symbol: "square.stack.3d.up",
                destination: .inspect
            )

            destinationRow(
                title: "Benchmark",
                detail: "Compare native and Juno",
                symbol: "gauge.with.dots.needle.67percent",
                destination: .benchmark
            )

            destinationRow(
                title: "Serve",
                detail: "OpenAI-compatible local API",
                symbol: "network",
                destination: .serve
            )

            destinationRow(
                title: "Hardware details",
                detail: "SME2 and vector width",
                symbol: "cpu",
                destination: .hardware
            )

            Spacer()

            VStack(alignment: .leading, spacing: 4) {
                Link(destination: URL(string: "https://github.com/mapldx/juno")!) {
                    HStack(spacing: 4) {
                        Text("GitHub")
                        Image(systemName: "arrow.up.right")
                    }
                }
                .font(.footnote)

                Text("Version \(appVersion)")
                    .font(.caption)
                    .foregroundStyle(.tertiary)
            }
            .padding(.horizontal, 10)
        }
        .padding(12)
        .padding(.top, 12)
        .padding(.bottom, 12)
    }

    private var chat: some View {
        VStack(spacing: 0) {
            if modelURL != nil && submittedChatPrompt.isEmpty {
                playgroundInitialState
            } else {
                chatConversation

                if modelURL != nil {
                    chatComposer(centered: false)
                }
            }
        }
        .animation(
            reduceMotion ? nil : .spring(response: 0.4, dampingFraction: 1),
            value: submittedChatPrompt.isEmpty
        )
    }

    private var playgroundInitialState: some View {
        VStack(spacing: 14) {
            HStack {
                Spacer(minLength: 24)

                Text("What would you like to try?")
                    .font(.title2.weight(.semibold))
                    .padding(.horizontal, 4)
                    .frame(maxWidth: 720, alignment: .leading)

                Spacer(minLength: 24)
            }

            chatComposer(centered: true)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(.horizontal, 32)
        .padding(.bottom, 36)
    }

    @ViewBuilder
    private var chatConversation: some View {
        if modelURL == nil {
            VStack(spacing: 14) {
                Image(systemName: "shippingbox")
                    .font(.system(size: 34))
                    .foregroundStyle(.secondary)

                VStack(spacing: 5) {
                    Text("Choose a local model")
                        .font(.title3.weight(.semibold))
                    Text("Use Juno’s example model or select a GGUF from this Mac.")
                        .foregroundStyle(.secondary)
                }

                HStack(spacing: 10) {
                    Button("Choose Model…", action: chooseModel)
                        .pointingHandCursor()
                    Button("Download Example Model", action: downloadDemoModel)
                        .buttonStyle(.borderedProminent)
                        .pointingHandCursor()
                }

                if isDownloadingModel {
                    modelDownloadStatus
                }

                if let modelError {
                    Label(modelError, systemImage: "exclamationmark.triangle.fill")
                        .font(.caption)
                        .foregroundStyle(.red)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .padding(32)
        } else {
            ScrollView {
                VStack(alignment: .leading, spacing: 28) {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Prompt")
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.tertiary)

                        Text(submittedChatPrompt)
                            .font(.title2.weight(.semibold))
                            .textSelection(.enabled)
                    }

                    Divider()

                    VStack(alignment: .leading, spacing: 16) {
                        HStack {
                            Text(chatResponse?.engine.rawValue ?? chatEngine.rawValue)
                                .font(.headline)

                            Spacer()

                            if let chatResponse {
                                Text(chatResponseDetail(chatResponse))
                                    .font(.caption)
                                    .foregroundStyle(.tertiary)
                                    .monospacedDigit()
                            } else if isGeneratingResponse {
                                Text("Generating…")
                                    .font(.caption)
                                    .foregroundStyle(.tertiary)
                            }
                        }

                        if isGeneratingResponse {
                            if streamedChatResponse.answer.isEmpty && streamedChatResponse.reasoning == nil {
                                HStack(spacing: 8) {
                                    ProgressView()
                                        .controlSize(.small)
                                    Text("Starting response…")
                                        .foregroundStyle(.secondary)
                                }
                            } else {
                                chatResponseContent(streamedChatResponse)
                            }
                        } else if let chatError {
                            Label(chatError, systemImage: "exclamationmark.triangle.fill")
                                .foregroundStyle(.red)
                        } else if let chatResponse {
                            let response = chatResponse.text.trimmingCharacters(in: .whitespacesAndNewlines)
                            chatResponseContent(ChatResponseParts(
                                reasoning: chatResponse.reasoning,
                                answer: response.isEmpty
                                    ? "The model stopped without generating a response."
                                    : response
                            ))
                        }
                    }
                }
                .frame(maxWidth: 720, alignment: .leading)
                .padding(.horizontal, 40)
                .padding(.top, 36)
                .padding(.bottom, 32)
                .frame(maxWidth: .infinity, alignment: .top)
            }
        }
    }

    private func chatComposer(centered: Bool) -> some View {
        HStack {
            Spacer(minLength: 24)

            VStack(alignment: .leading, spacing: 8) {
                VStack(alignment: .leading, spacing: 14) {
                    TextField("Enter a prompt", text: $chatPrompt, axis: .vertical)
                        .textFieldStyle(.plain)
                        .lineLimit(centered ? 2...5 : 1...4)
                        .padding(.trailing, centered ? 52 : 0)
                        .disabled(isGeneratingResponse)
                        .onSubmit(sendChatMessage)

                    HStack(spacing: 10) {
                        Toggle("Enable Juno", isOn: junoEnabled)
                            .toggleStyle(.switch)
                            .controlSize(.small)
                            .fixedSize()
                            .disabled(isGeneratingResponse || selectedModelJunoSupport == false)
                            .help(selectedModelJunoSupport == false
                                  ? "No Juno-compatible tensors were found in this model."
                                  : "Use Juno’s SME2 path")
                            .pointingHandCursor(enabled: !isGeneratingResponse && selectedModelJunoSupport != false)

                        Spacer(minLength: 24)

                        HStack(spacing: 8) {
                            Menu {
                                Picker("Recent Models", selection: selectedModel) {
                                    ForEach(modelMenuURLs, id: \.standardizedFileURL) { url in
                                        Text(modelMenuTitle(url))
                                            .tag(Optional(url))
                                    }
                                }
                                .pickerStyle(.inline)

                                Divider()
                                Button("Choose Model…", action: chooseModel)
                            } label: {
                                Text("\(selectedModelDisplayName)  \(Image(systemName: "chevron.down"))")
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                                    .frame(maxWidth: 240)
                                    .foregroundStyle(.secondary)
                            }
                            .menuStyle(.borderlessButton)
                            .menuIndicator(.hidden)
                            .fixedSize(horizontal: true, vertical: false)
                            .disabled(isGeneratingResponse)
                            .help(modelURL?.lastPathComponent ?? "Choose model")
                            .pointingHandCursor(enabled: !isGeneratingResponse)

                            Menu {
                                Picker("Maximum tokens", selection: $chatMaximumTokens) {
                                    ForEach([128, 256, 512, 1_024], id: \.self) { limit in
                                        Text("\(limit) tokens")
                                            .tag(Int32(limit))
                                    }
                                }
                                .pickerStyle(.inline)

                                Divider()
                                Button("Custom…") {
                                    customTokenLimit = String(chatMaximumTokens)
                                    isShowingCustomTokenLimit = true
                                }

                                if selectedModelSupportsThinking {
                                    Divider()

                                    Picker("Thinking", selection: $chatThinkingMode) {
                                        ForEach(ChatThinkingMode.allCases) { mode in
                                            Text(mode.title).tag(mode)
                                        }
                                    }
                                    .pickerStyle(.inline)
                                }
                            } label: {
                                Image(systemName: "slider.horizontal.3")
                                    .font(.system(size: 15, weight: .medium))
                                    .frame(width: 24, height: 24)
                                    .foregroundStyle(.secondary)
                            }
                            .menuStyle(.borderlessButton)
                            .menuIndicator(.hidden)
                            .fixedSize()
                            .disabled(isGeneratingResponse)
                            .help(generationSettingsDescription)
                            .pointingHandCursor(enabled: !isGeneratingResponse)

                            Button(action: isGeneratingResponse ? stopChatGeneration : sendChatMessage) {
                                Image(systemName: isGeneratingResponse
                                      ? "stop.circle.fill"
                                      : "arrow.up.circle.fill")
                                    .font(.system(size: 24))
                            }
                            .buttonStyle(.plain)
                            .foregroundStyle(chatActionAvailable ? Color.accentColor : Color.secondary)
                            .disabled(!chatActionAvailable)
                            .help(isGeneratingResponse ? "Stop generating" : "Run prompt")
                            .pointingHandCursor(enabled: chatActionAvailable)
                        }
                    }
                }
                .padding(14)
                .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16))
                .overlay {
                    RoundedRectangle(cornerRadius: 16)
                        .strokeBorder(.separator.opacity(0.45))
                }
                .overlay(alignment: .topTrailing) {
                    if centered {
                        Image("JunoMascot")
                            .resizable()
                            .scaledToFit()
                            .frame(width: 52, height: 52)
                            .offset(x: -18, y: -28)
                            .allowsHitTesting(false)
                            .accessibilityHidden(true)
                    }
                }
                .matchedGeometryEffect(id: "playground-composer", in: playgroundComposer)

                Text(centered ? "Prompts and responses stay on this Mac." : "Each run starts fresh.")
                    .font(.caption)
                    .foregroundStyle(.tertiary)
                    .padding(.horizontal, 4)
            }
            .frame(maxWidth: 720)

            Spacer(minLength: 24)
        }
        .padding(.top, centered ? 0 : 12)
        .padding(.bottom, centered ? 0 : 14)
        .background {
            if !centered {
                Rectangle().fill(.ultraThinMaterial)
            }
        }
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
                    .disabled(
                        modelURL == nil || !available || selectedModelJunoSupport != true || benchmarkState.isRunning
                    )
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

                    Text(selectedModelEligibilityDescription)
                    .font(.caption)
                    .foregroundStyle(.secondary)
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
        .disabled(benchmarkState.isRunning || isGeneratingResponse)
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

            Text("Repeats each measurement with Apple’s powermetrics. Takes a few minutes and requires administrator access.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }

    private var inspect: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                VStack(alignment: .leading, spacing: 7) {
                    Text("Inspect model")
                        .font(.title.weight(.semibold))

                    Text("See how Juno would route the tensors in a GGUF before running it.")
                        .foregroundStyle(.secondary)
                }

                modelPicker

                if let metadata = selectedModelMetadata {
                    inspectionSummary(metadata)
                    formatBreakdown(metadata)
                    tensorDirectory(metadata)
                } else if modelURL != nil {
                    HStack(spacing: 10) {
                        ProgressView()
                            .controlSize(.small)
                        Text("Inspecting model…")
                            .foregroundStyle(.secondary)
                    }
                }
            }
            .frame(maxWidth: 760, alignment: .leading)
            .padding(40)
            .frame(maxWidth: .infinity, alignment: .top)
        }
    }

    private func inspectionSummary(_ metadata: ModelMetadata) -> some View {
        VStack(alignment: .leading, spacing: 18) {
            VStack(alignment: .leading, spacing: 6) {
                Label(
                    metadata.hasJunoEligibleTensors
                        ? "Juno acceleration available"
                        : "Native CPU only",
                    systemImage: metadata.hasJunoEligibleTensors
                        ? "checkmark.circle.fill"
                        : "circle.slash"
                )
                .font(.title2.weight(.semibold))
                .foregroundStyle(metadata.hasJunoEligibleTensors ? Color.green : Color.secondary)

                Text("\(metadata.eligibleWeightPercentage)% of stored model-weight bytes are eligible for Juno.")
                    .font(.headline)

                Text("Eligible means Juno has an accelerated calculation for the tensor’s format and shape. Other tensors stay on the native CPU path. This predicts routing; it is not a speed estimate or proof of SME2 dispatch.")
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            ProgressView(
                value: Double(metadata.eligibleWeightBytes),
                total: Double(max(metadata.totalWeightBytes, 1))
            )
            .tint(metadata.hasJunoEligibleTensors ? .green : .secondary)
            .accessibilityLabel("Juno eligible model weights")
            .accessibilityValue("\(metadata.eligibleWeightPercentage) percent")

            Grid(alignment: .leading, horizontalSpacing: 30, verticalSpacing: 12) {
                GridRow {
                    inspectionMetric(
                        title: "Juno eligible",
                        tensors: metadata.eligibleTensorCount,
                        bytes: metadata.eligibleWeightBytes
                    )
                    inspectionMetric(
                        title: "Shape fallback",
                        tensors: metadata.fallbackTensorCount,
                        bytes: metadata.fallbackWeightBytes
                    )
                    inspectionMetric(
                        title: "Native only",
                        tensors: metadata.unsupportedTensorCount,
                        bytes: metadata.unsupportedWeightBytes
                    )
                }
            }
        }
        .padding(20)
        .background(.quaternary.opacity(0.45), in: RoundedRectangle(cornerRadius: 14))
    }

    private func inspectionMetric(title: String, tensors: Int, bytes: UInt64) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title)
                .font(.caption)
                .foregroundStyle(.secondary)
            Text(modelByteCount(bytes))
                .font(.title3.weight(.semibold))
                .monospacedDigit()
            Text("\(tensors) tensor\(tensors == 1 ? "" : "s")")
                .font(.caption)
                .foregroundStyle(.secondary)
                .monospacedDigit()
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func formatBreakdown(_ metadata: ModelMetadata) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Weight formats")
                .font(.headline)

            Grid(alignment: .leading, horizontalSpacing: 26, verticalSpacing: 10) {
                GridRow {
                    Text("Format")
                    Text("Juno")
                    Text("Fallback")
                    Text("Native")
                    Text("Stored")
                }
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)

                Divider().gridCellColumns(5)

                ForEach(metadata.formatSummaries) { summary in
                    GridRow {
                        Text(summary.type)
                            .fontWeight(.medium)
                        Text(summary.eligibleTensorCount.formatted())
                        Text(summary.fallbackTensorCount.formatted())
                        Text(summary.unsupportedTensorCount.formatted())
                        Text(modelByteCount(summary.bytes))
                    }
                    .monospacedDigit()
                }
            }
            .textSelection(.enabled)
        }
    }

    private func tensorDirectory(_ metadata: ModelMetadata) -> some View {
        DisclosureGroup {
            LazyVStack(spacing: 0) {
                ForEach(Array(metadata.tensors.enumerated()), id: \.offset) { _, tensor in
                    HStack(spacing: 12) {
                        VStack(alignment: .leading, spacing: 3) {
                            Text(tensor.name)
                                .fontWeight(.medium)
                                .lineLimit(1)
                                .truncationMode(.middle)

                            Text(tensor.dimensions.map(String.init).joined(separator: " × "))
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .monospacedDigit()
                        }

                        Spacer(minLength: 16)

                        Text(tensor.type)
                            .frame(width: 70, alignment: .trailing)
                        Text(modelByteCount(tensor.bytes))
                            .frame(width: 70, alignment: .trailing)
                        tensorStatusLabel(tensor.status)
                            .frame(width: 82, alignment: .trailing)
                    }
                    .font(.caption)
                    .padding(.vertical, 9)

                    Divider()
                }
            }
            .textSelection(.enabled)
            .padding(.top, 8)
        } label: {
            Text("Tensor directory")
                .font(.headline)
        }
    }

    private func tensorStatusLabel(_ status: ModelTensorStatus) -> some View {
        let label: String
        let symbol: String
        let color: Color
        switch status {
        case .eligible:
            label = "Juno"
            symbol = "checkmark.circle.fill"
            color = .green
        case .fallback:
            label = "Fallback"
            symbol = "arrow.triangle.branch"
            color = .orange
        case .unsupported:
            label = "Native"
            symbol = "circle"
            color = .secondary
        }
        return Label(label, systemImage: symbol)
            .foregroundStyle(color)
    }

    private var hardware: some View {
        VStack(alignment: .leading, spacing: 28) {
            Image(systemName: hardwareReady ? "checkmark.circle.fill" : "cpu")
                .font(.system(size: 44, weight: .regular))
                .foregroundStyle(hardwareReady ? Color.green : Color.secondary)

            VStack(alignment: .leading, spacing: 7) {
                Text(hardwareTitle)
                    .font(.title.weight(.semibold))

                Text(hardwareDescription)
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
                GridRow {
                    Text("Juno requires").foregroundStyle(.secondary)
                    Text("SME2, 512-bit streaming vectors").fontWeight(.medium)
                }
            }

            Spacer()
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .padding(40)
    }

    private var hardwareReady: Bool {
        available && vectorLength == 64
    }

    private var hardwareTitle: String {
        if hardwareReady {
            return "Juno ready"
        }
        return available ? "Unsupported vector length" : "SME2 unavailable"
    }

    private var hardwareDescription: String {
        if hardwareReady {
            return "This Mac provides the hardware Juno uses."
        }
        if available {
            return "This Mac has SME2, but Juno requires a 512-bit streaming vector length."
        }
        return "This Mac does not provide SME2 hardware."
    }

    private var appVersion: String {
        Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "0.1.0"
    }

    private var serve: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                VStack(alignment: .leading, spacing: 7) {
                    Text("Serve Juno")
                        .font(.title.weight(.semibold))

                    Text("Connect local apps to this model through an OpenAI-compatible API.")
                        .foregroundStyle(.secondary)
                }

                if !serverIsActive {
                    modelPicker
                }

                serverStatusCard
            }
            .frame(maxWidth: 720, alignment: .leading)
            .padding(40)
            .frame(maxWidth: .infinity, alignment: .top)
        }
    }

    private var serverStatusCard: some View {
        VStack(alignment: .leading, spacing: 18) {
            HStack(spacing: 12) {
                serverStatusSymbol

                VStack(alignment: .leading, spacing: 3) {
                    Text(serverStatusTitle)
                        .font(.headline)

                    Text(serverStatusDetail)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(2)
                }

                Spacer()

                serverAction
            }

            if let servedModelURL = serverController.servedModelURL {
                Divider()

                serverDetailRow(
                    title: "Model",
                    value: modelDisplayName(servedModelURL)
                )
            }

            if serverController.state == .ready, let endpoint = serverController.endpoint {
                serverDetailRow(title: "Endpoint", value: endpoint.absoluteString) {
                    Button {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(endpoint.absoluteString, forType: .string)
                    } label: {
                        Image(systemName: "doc.on.doc")
                    }
                    .buttonStyle(.borderless)
                    .help("Copy endpoint")
                    .pointingHandCursor()
                }

                Divider()

                serverMetrics
            }
        }
        .padding(18)
        .background(.quaternary.opacity(0.45), in: RoundedRectangle(cornerRadius: 14))
        .animation(
            reduceMotion ? nil : .spring(response: 0.35, dampingFraction: 1),
            value: serverController.state
        )
    }

    private var serverMetrics: some View {
        HStack(alignment: .top, spacing: 28) {
            serverMetric(
                title: "Active requests",
                value: serverController.metrics.activeRequests.formatted(),
                detail: serverController.metrics.queuedRequests > 0
                    ? "\(serverController.metrics.queuedRequests.formatted()) queued"
                    : nil
            )
            serverMetric(
                title: "Generated",
                value: serverController.metrics.generatedTokens.formatted(),
                detail: "tokens"
            )
            serverMetric(
                title: "Generation speed",
                value: serverController.metrics.generationTokensPerSecond > 0
                    ? serverController.metrics.generationTokensPerSecond.formatted(.number.precision(.fractionLength(1)))
                    : "—",
                detail: serverController.metrics.generationTokensPerSecond > 0 ? "tokens/s" : nil
            )
            serverMetric(
                title: "Uptime",
                value: serverUptime,
                detail: nil
            )
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func serverMetric(title: String, value: String, detail: String?) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.caption)
                .foregroundStyle(.secondary)

            Text(value)
                .font(.title3.weight(.semibold))
                .monospacedDigit()

            if let detail {
                Text(detail)
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var serverUptime: String {
        let seconds = Int(serverController.metrics.uptimeSeconds)
        if seconds < 60 {
            return "\(seconds)s"
        }
        if seconds < 3_600 {
            return "\(seconds / 60)m \(seconds % 60)s"
        }
        return "\(seconds / 3_600)h \((seconds % 3_600) / 60)m"
    }

    @ViewBuilder
    private var serverStatusSymbol: some View {
        switch serverController.state {
        case .starting, .stopping:
            ProgressView()
                .controlSize(.small)
                .frame(width: 22, height: 22)
        case .ready:
            Image(systemName: "checkmark.circle.fill")
                .foregroundStyle(.green)
                .font(.title3)
                .frame(width: 22, height: 22)
        case .failed:
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(.red)
                .font(.title3)
                .frame(width: 22, height: 22)
        case .stopped:
            Image(systemName: "circle")
                .foregroundStyle(.secondary)
                .font(.title3)
                .frame(width: 22, height: 22)
        }
    }

    @ViewBuilder
    private var serverAction: some View {
        switch serverController.state {
        case .stopped, .failed:
            Button("Start Server") {
                if let modelURL {
                    serverController.start(modelURL: modelURL)
                }
            }
            .buttonStyle(.borderedProminent)
            .disabled(modelURL == nil)
            .pointingHandCursor(enabled: modelURL != nil)
        case .starting, .ready:
            Button("Stop Server", action: serverController.stop)
                .pointingHandCursor()
        case .stopping:
            Button("Stopping…") {}
                .disabled(true)
        }
    }

    private func serverDetailRow<Accessory: View>(
        title: String,
        value: String,
        @ViewBuilder accessory: () -> Accessory
    ) -> some View {
        HStack(spacing: 12) {
            Text(title)
                .foregroundStyle(.secondary)
                .frame(width: 70, alignment: .leading)

            Text(value)
                .lineLimit(1)
                .truncationMode(.middle)
                .textSelection(.enabled)

            Spacer(minLength: 8)

            accessory()
        }
        .font(.callout)
    }

    private func serverDetailRow(title: String, value: String) -> some View {
        serverDetailRow(title: title, value: value) {
            EmptyView()
        }
    }

    private var serverIsActive: Bool {
        switch serverController.state {
        case .starting, .ready, .stopping:
            true
        case .stopped, .failed:
            false
        }
    }

    private var serverStatusTitle: String {
        switch serverController.state {
        case .stopped:
            "Server stopped"
        case .starting:
            "Starting server"
        case .ready:
            "Server running"
        case .stopping:
            "Stopping server"
        case .failed:
            "Server could not start"
        }
    }

    private var serverStatusDetail: String {
        switch serverController.state {
        case .stopped:
            "Choose a model, then start its local endpoint."
        case .starting:
            "Loading the model and preparing Juno."
        case .ready:
            "Ready for local requests."
        case .stopping:
            "Releasing the model and closing the endpoint."
        case .failed(let message):
            message
        }
    }

    private func chooseModel() {
        guard !benchmarkState.isRunning, !isGeneratingResponse else {
            return
        }
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.allowedContentTypes = [.data]
        panel.prompt = "Choose Model"
        if panel.runModal() == .OK {
            guard let url = panel.url else {
                return
            }
            recentModelURLs = RecentModels.remember(url)
            selectModel(url)
        }
    }

    private func selectModel(_ url: URL) {
        modelURL = url
        modelError = nil
        benchmarkState = .idle
        resetChat()
        Task {
            await loadModelMetadata(for: [url])
        }
    }

    private func downloadDemoModel() {
        if DemoModel.isDownloaded {
            modelURL = DemoModel.localURL
            modelError = nil
            benchmarkState = .idle
            resetChat()
            return
        }

        isDownloadingModel = true
        modelDownloadProgress = nil
        modelError = nil
        modelDownloadTask = Task {
            do {
                let downloadedURL = try await DemoModel.download { progress in
                    Task { @MainActor in
                        modelDownloadProgress = progress
                    }
                }
                modelURL = downloadedURL
                await loadModelMetadata(for: [downloadedURL])
                benchmarkState = .idle
                resetChat()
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
            resetChat()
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

    private var canSendChatMessage: Bool {
        modelURL != nil
            && available
            && !isGeneratingResponse
            && !chatPrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private var chatActionAvailable: Bool {
        isGeneratingResponse || canSendChatMessage
    }

    private var validCustomTokenLimit: Int32? {
        guard let limit = Int32(customTokenLimit), limit > 0 else {
            return nil
        }
        return limit
    }

    private var junoEnabled: Binding<Bool> {
        Binding(
            get: { chatEngine == .juno },
            set: { chatEngine = $0 ? .juno : .native }
        )
    }

    private func sendChatMessage() {
        guard let modelURL, canSendChatMessage else {
            return
        }
        let prompt = chatPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        submittedChatPrompt = prompt
        chatPrompt = ""
        chatResponse = nil
        streamedChatResponse = .empty
        chatError = nil
        isGeneratingResponse = true
        let cancellation = ChatCancellation()
        chatCancellation = cancellation
        let maximumTokens = chatMaximumTokens
        let thinking = chatThinkingMode

        Task {
            do {
                let engine = chatEngine
                let response = try await Task.detached(priority: .userInitiated) {
                    try ChatRunner.generate(
                        modelURL: modelURL,
                        prompt: prompt,
                        engine: engine,
                        maximumTokens: maximumTokens,
                        thinking: thinking,
                        cancellation: cancellation
                    ) { parts in
                        DispatchQueue.main.async {
                            if chatCancellation === cancellation {
                                streamedChatResponse = parts
                            }
                        }
                    }
                }.value
                if chatCancellation === cancellation {
                    chatResponse = response
                    streamedChatResponse = ChatResponseParts(
                        reasoning: response.reasoning,
                        answer: response.text
                    )
                }
            } catch {
                if chatCancellation === cancellation {
                    chatError = error.localizedDescription
                }
            }
            if chatCancellation === cancellation {
                chatCancellation = nil
                isGeneratingResponse = false
            }
        }
    }

    private func stopChatGeneration() {
        chatCancellation?.cancel()
    }

    private func resetChat() {
        chatCancellation?.cancel()
        chatCancellation = nil
        submittedChatPrompt = ""
        chatResponse = nil
        streamedChatResponse = .empty
        chatError = nil
        isGeneratingResponse = false
    }

    private func chatResponseDetail(_ response: ChatResponse) -> String {
        var details = [
            "\(response.generatedTokens) tokens",
            response.elapsedSeconds.formatted(.number.precision(.fractionLength(2))) + " s",
            response.tokensPerSecond.formatted(.number.precision(.fractionLength(1))) + " t/s",
            response.engine.rawValue
        ]
        if response.engine == .juno, response.dispatchCount > 0 {
            details.append("\(response.dispatchReceipt.verifiedFormats.joined(separator: " + ")) verified")
        }
        return details.joined(separator: " · ")
    }

    @ViewBuilder
    private func chatResponseContent(_ parts: ChatResponseParts) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            if let reasoning = parts.reasoning, !reasoning.isEmpty {
                DisclosureGroup("Reasoning") {
                    Markdown(reasoning)
                        .padding(.top, 8)
                }
                .foregroundStyle(.secondary)
            }

            if !parts.answer.isEmpty {
                Markdown(parts.answer)
            }
        }
        .textSelection(.enabled)
    }

    private var selectedModelSupportsThinking: Bool {
        guard let modelURL else {
            return false
        }
        return modelMetadata[modelURL.standardizedFileURL]?.supportsThinking == true
    }

    private var selectedModelMetadata: ModelMetadata? {
        guard let modelURL else {
            return nil
        }
        return modelMetadata[modelURL.standardizedFileURL]
    }

    private var selectedModelJunoSupport: Bool? {
        guard let modelURL else {
            return nil
        }
        return modelMetadata[modelURL.standardizedFileURL]?.hasJunoEligibleTensors
    }

    private var selectedModelEligibilityDescription: String {
        guard let modelURL, let metadata = modelMetadata[modelURL.standardizedFileURL] else {
            return "Inspecting model…"
        }
        guard metadata.hasJunoEligibleTensors else {
            return "Juno does not support this model’s weight formats yet."
        }
        return "Juno acceleration available"
    }

    private var generationSettingsDescription: String {
        var description = "Generation settings · \(chatMaximumTokens) token maximum"
        if selectedModelSupportsThinking {
            description += " · Thinking \(chatThinkingMode.title.lowercased())"
        }
        return description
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

    private var selectedModelDisplayName: String {
        guard let modelURL else {
            return "Choose Model"
        }
        return modelDisplayName(modelURL)
    }

    private var selectedModel: Binding<URL?> {
        Binding(
            get: { modelURL },
            set: { url in
                if let url {
                    selectModel(url)
                }
            }
        )
    }

    private var modelMenuURLs: [URL] {
        guard let modelURL else {
            return []
        }

        var urls = [modelURL]
        urls.append(contentsOf: recentModelURLs.filter {
            $0.standardizedFileURL != modelURL.standardizedFileURL
                && $0.standardizedFileURL != DemoModel.localURL.standardizedFileURL
        })
        if DemoModel.isDownloaded,
           modelURL.standardizedFileURL != DemoModel.localURL.standardizedFileURL {
            urls.append(DemoModel.localURL)
        }
        return urls
    }

    private func modelMenuTitle(_ url: URL) -> String {
        let name = modelDisplayName(url)
        guard let metadata = modelMetadata[url.standardizedFileURL] else {
            return name
        }
        let quantization = metadata.quantization.components(separatedBy: " - ").first
            ?? metadata.quantization
        let detail = metadata.hasJunoEligibleTensors ? quantization : "\(quantization) · Native only"
        return "\(name) · \(detail)"
    }

    private func modelDisplayName(_ url: URL) -> String {
        url.standardizedFileURL == DemoModel.localURL.standardizedFileURL
            ? DemoModel.name
            : url.deletingPathExtension().lastPathComponent
    }

    private func modelByteCount(_ bytes: UInt64) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .file)
    }

    private func loadModelMetadata(for candidates: [URL]? = nil) async {
        let urls = (candidates ?? [DemoModel.localURL] + recentModelURLs).filter {
            FileManager.default.fileExists(atPath: $0.path)
        }
        let values = await Task.detached(priority: .utility) {
            urls.reduce(into: [URL: ModelMetadata]()) { result, url in
                if let metadata = ModelMetadata.read(from: url) {
                    result[url.standardizedFileURL] = metadata
                }
            }
        }.value
        modelMetadata.merge(values) { _, latest in latest }
        if let modelURL, modelMetadata[modelURL.standardizedFileURL]?.hasJunoEligibleTensors == false {
            chatEngine = .native
        }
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
        .environmentObject(ServerController(executableURL: nil))
}

private extension View {
    func pointingHandCursor(enabled: Bool = true) -> some View {
        onHover { isHovering in
            (isHovering && enabled ? NSCursor.pointingHand : NSCursor.arrow).set()
        }
        .onDisappear {
            NSCursor.arrow.set()
        }
    }
}
