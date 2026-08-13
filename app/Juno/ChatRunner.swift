import Foundation

enum ChatEngine: String, CaseIterable, Identifiable, Sendable {
    case juno = "Juno"
    case native = "Native"

    var id: Self { self }
}

enum ChatThinkingMode: Int32, CaseIterable, Identifiable, Sendable {
    case automatic = -1
    case disabled = 0
    case enabled = 1

    var id: Self { self }

    var title: String {
        switch self {
        case .automatic: "Automatic"
        case .disabled: "Off"
        case .enabled: "On"
        }
    }
}

struct ChatResponse: Sendable {
    let text: String
    let reasoning: String?
    let generatedTokens: Int32
    let elapsedSeconds: Double
    let tokensPerSecond: Double
    let dispatchReceipt: JunoDispatchReceipt
    let engine: ChatEngine

    var dispatchCount: UInt64 {
        dispatchReceipt.total
    }
}

struct ChatResponseParts: Sendable {
    let reasoning: String?
    let answer: String

    static let empty = ChatResponseParts(reasoning: nil, answer: "")
}

final class ChatCancellation: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false

    func cancel() {
        lock.withLock {
            cancelled = true
        }
    }

    fileprivate var isCancelled: Bool {
        lock.withLock { cancelled }
    }
}

private final class ChatStream: @unchecked Sendable {
    let cancellation: ChatCancellation
    private let update: @Sendable (ChatResponseParts) -> Void
    private(set) var parts = ChatResponseParts.empty

    init(cancellation: ChatCancellation, update: @escaping @Sendable (ChatResponseParts) -> Void) {
        self.cancellation = cancellation
        self.update = update
    }

    func receive(
        reasoning: UnsafePointer<CChar>?,
        reasoningSize: Int,
        answer: UnsafePointer<CChar>?,
        answerSize: Int
    ) -> Int32 {
        let reasoningText = reasoning.map {
            String(decoding: UnsafeRawBufferPointer(start: $0, count: reasoningSize), as: UTF8.self)
        }
        let answerText = answer.map {
            String(decoding: UnsafeRawBufferPointer(start: $0, count: answerSize), as: UTF8.self)
        } ?? ""
        parts = ChatResponseParts(
            reasoning: reasoningText?.isEmpty == false ? reasoningText : nil,
            answer: answerText
        )
        update(parts)
        return cancellation.isCancelled ? 1 : 0
    }
}

private func receiveChatUpdate(
    _ reasoning: UnsafePointer<CChar>?,
    _ reasoningSize: Int,
    _ answer: UnsafePointer<CChar>?,
    _ answerSize: Int,
    _ context: UnsafeMutableRawPointer?
) -> Int32 {
    guard let context else {
        return 1
    }
    return Unmanaged<ChatStream>.fromOpaque(context).takeUnretainedValue().receive(
        reasoning: reasoning,
        reasoningSize: reasoningSize,
        answer: answer,
        answerSize: answerSize
    )
}

enum ChatError: LocalizedError {
    case modelLoadFailed
    case generationFailed(Int32)

    var errorDescription: String? {
        switch self {
        case .modelLoadFailed:
            "The selected model could not be loaded."
        case .generationFailed(let status):
            "Generation failed with status \(status)."
        }
    }
}

enum ChatRunner {
    static func generate(
        modelURL: URL,
        prompt: String,
        engine: ChatEngine,
        maximumTokens: Int32,
        thinking: ChatThinkingMode,
        cancellation: ChatCancellation,
        onUpdate: @escaping @Sendable (ChatResponseParts) -> Void
    ) throws -> ChatResponse {
        let access = modelURL.startAccessingSecurityScopedResource()
        defer {
            if access {
                modelURL.stopAccessingSecurityScopedResource()
            }
        }

        let model = modelURL.path.withCString {
            juno_model_load($0, engine == .juno ? 1 : 0)
        }
        guard let model else {
            throw ChatError.modelLoadFailed
        }
        defer {
            juno_model_free(model)
        }

        var result = juno_benchmark_result(
            prompt_tokens: 0,
            generated_tokens: 0,
            elapsed_seconds: 0,
            tokens_per_second: 0,
            dispatch_count: 0,
            q2_k_dispatch_count: 0,
            iq2_s_dispatch_count: 0,
            iq3_xxs_dispatch_count: 0,
            iq3_s_dispatch_count: 0,
            iq4_xs_dispatch_count: 0,
            iq2_xs_dispatch_count: 0,
            output_bytes: 0
        )
        let stream = ChatStream(cancellation: cancellation, update: onUpdate)
        let context = Unmanaged.passUnretained(stream).toOpaque()
        let status = prompt.withCString { prompt in
            juno_model_chat_stream(
                model,
                prompt,
                maximumTokens,
                1,
                thinking.rawValue,
                receiveChatUpdate,
                context,
                &result
            )
        }
        guard status == 0 else {
            throw ChatError.generationFailed(status)
        }

        return ChatResponse(
            text: stream.parts.answer,
            reasoning: stream.parts.reasoning,
            generatedTokens: result.generated_tokens,
            elapsedSeconds: result.elapsed_seconds,
            tokensPerSecond: result.tokens_per_second,
            dispatchReceipt: JunoDispatchReceipt(result),
            engine: engine
        )
    }
}
