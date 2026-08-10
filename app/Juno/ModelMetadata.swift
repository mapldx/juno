import Foundation

struct ModelMetadata: Sendable {
    let quantization: String
    let supportsJuno: Bool
    let supportsThinking: Bool

    static func read(from url: URL) -> ModelMetadata? {
        let access = url.startAccessingSecurityScopedResource()
        defer {
            if access {
                url.stopAccessingSecurityScopedResource()
            }
        }

        var buffer = [CChar](repeating: 0, count: 64)
        var accelerated: Int32 = 0
        let status = url.path.withCString {
            juno_model_quantization($0, &buffer, buffer.count, &accelerated)
        }
        guard status == 0 else {
            return nil
        }
        return ModelMetadata(
            quantization: String(cString: buffer),
            supportsJuno: accelerated != 0,
            supportsThinking: url.path.withCString { juno_model_supports_thinking($0) == 1 }
        )
    }
}
