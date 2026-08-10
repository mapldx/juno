import Foundation

enum ChatEngine: String, CaseIterable, Identifiable, Sendable {
    case juno = "Juno"
    case native = "Native"

    var id: Self { self }
}

struct ChatResponse: Sendable {
    let text: String
    let generatedTokens: Int32
    let elapsedSeconds: Double
    let tokensPerSecond: Double
    let dispatchCount: UInt64
    let engine: ChatEngine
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
    private let update: @Sendable (String) -> Void
    private var data = Data()

    init(cancellation: ChatCancellation, update: @escaping @Sendable (String) -> Void) {
        self.cancellation = cancellation
        self.update = update
    }

    var text: String {
        String(decoding: data, as: UTF8.self)
    }

    func receive(_ bytes: UnsafePointer<CChar>?, size: Int) -> Int32 {
        if let bytes, size > 0 {
            data.append(UnsafeRawPointer(bytes).assumingMemoryBound(to: UInt8.self), count: size)
            if let text = String(data: data, encoding: .utf8) {
                update(text)
            }
        }
        return cancellation.isCancelled ? 1 : 0
    }
}

private func receiveChatToken(
    _ bytes: UnsafePointer<CChar>?,
    _ size: Int,
    _ context: UnsafeMutableRawPointer?
) -> Int32 {
    guard let context else {
        return 1
    }
    return Unmanaged<ChatStream>.fromOpaque(context).takeUnretainedValue().receive(bytes, size: size)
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
        cancellation: ChatCancellation,
        onUpdate: @escaping @Sendable (String) -> Void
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
            output_bytes: 0
        )
        let stream = ChatStream(cancellation: cancellation, update: onUpdate)
        let context = Unmanaged.passUnretained(stream).toOpaque()
        let status = prompt.withCString { prompt in
            juno_model_generate_stream(
                model,
                prompt,
                maximumTokens,
                1,
                receiveChatToken,
                context,
                &result
            )
        }
        guard status == 0 else {
            throw ChatError.generationFailed(status)
        }

        return ChatResponse(
            text: stream.text,
            generatedTokens: result.generated_tokens,
            elapsedSeconds: result.elapsed_seconds,
            tokensPerSecond: result.tokens_per_second,
            dispatchCount: result.dispatch_count,
            engine: engine
        )
    }
}
