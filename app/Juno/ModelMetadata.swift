import Foundation

struct ModelMetadata: Sendable {
    let quantization: String
    let tensorCount: Int
    let eligibleTensorCount: Int
    let totalWeightBytes: UInt64
    let eligibleWeightBytes: UInt64
    let supportsThinking: Bool

    var hasJunoEligibleTensors: Bool {
        eligibleTensorCount > 0
    }

    var eligibleWeightPercentage: Int {
        guard totalWeightBytes > 0 else {
            return 0
        }
        return Int((Double(eligibleWeightBytes) / Double(totalWeightBytes) * 100).rounded())
    }

    static func read(from url: URL) -> ModelMetadata? {
        let access = url.startAccessingSecurityScopedResource()
        defer {
            if access {
                url.stopAccessingSecurityScopedResource()
            }
        }

        var buffer = [CChar](repeating: 0, count: 64)
        let status = url.path.withCString {
            juno_model_quantization($0, &buffer, buffer.count, nil)
        }
        guard status == 0 else {
            return nil
        }

        var inspection = juno_model_inspection()
        let inspectionStatus = url.path.withCString {
            juno_model_inspect($0, nil, 0, &inspection)
        }
        guard inspectionStatus == 0 else {
            return nil
        }

        return ModelMetadata(
            quantization: String(cString: buffer),
            tensorCount: inspection.tensor_count,
            eligibleTensorCount: inspection.eligible_tensor_count,
            totalWeightBytes: inspection.total_weight_bytes,
            eligibleWeightBytes: inspection.eligible_weight_bytes,
            supportsThinking: url.path.withCString { juno_model_supports_thinking($0) == 1 }
        )
    }
}
