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
    private static let maximumTokens: Int32 = 256

    static func generate(modelURL: URL, prompt: String, engine: ChatEngine) throws -> ChatResponse {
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

        var output = [CChar](repeating: 0, count: 32_768)
        var result = juno_benchmark_result(
            prompt_tokens: 0,
            generated_tokens: 0,
            elapsed_seconds: 0,
            tokens_per_second: 0,
            dispatch_count: 0,
            output_bytes: 0
        )
        let status = prompt.withCString { prompt in
            output.withUnsafeMutableBufferPointer { output in
                juno_model_generate(
                    model,
                    prompt,
                    maximumTokens,
                    1,
                    output.baseAddress,
                    output.count,
                    &result
                )
            }
        }
        guard status == 0 else {
            throw ChatError.generationFailed(status)
        }

        let text = output.withUnsafeBufferPointer {
            String(cString: $0.baseAddress!)
        }
        return ChatResponse(
            text: text,
            generatedTokens: result.generated_tokens,
            elapsedSeconds: result.elapsed_seconds,
            tokensPerSecond: result.tokens_per_second,
            dispatchCount: result.dispatch_count,
            engine: engine
        )
    }
}
