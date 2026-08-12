import Foundation

enum ModelTensorStatus: Sendable, Equatable {
    case eligible
    case fallback
    case unsupported
}

struct ModelTensorMetadata: Sendable {
    let name: String
    let type: String
    let dimensions: [Int64]
    let bytes: UInt64
    let status: ModelTensorStatus
}

struct ModelFormatSummary: Identifiable, Sendable {
    let type: String
    let eligibleTensorCount: Int
    let fallbackTensorCount: Int
    let unsupportedTensorCount: Int
    let bytes: UInt64

    var id: String { type }
}

struct ModelMetadata: Sendable {
    let quantization: String
    let tensorCount: Int
    let eligibleTensorCount: Int
    let fallbackTensorCount: Int
    let unsupportedTensorCount: Int
    let totalWeightBytes: UInt64
    let eligibleWeightBytes: UInt64
    let fallbackWeightBytes: UInt64
    let unsupportedWeightBytes: UInt64
    let tensors: [ModelTensorMetadata]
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

    var formatSummaries: [ModelFormatSummary] {
        let groups = Dictionary(grouping: tensors, by: \.type)
        return groups.map { type, tensors in
            ModelFormatSummary(
                type: type,
                eligibleTensorCount: tensors.count { $0.status == .eligible },
                fallbackTensorCount: tensors.count { $0.status == .fallback },
                unsupportedTensorCount: tensors.count { $0.status == .unsupported },
                bytes: tensors.reduce(0) { $0 + $1.bytes }
            )
        }
        .sorted {
            if $0.eligibleTensorCount == 0 && $1.eligibleTensorCount > 0 {
                return false
            }
            if $0.eligibleTensorCount > 0 && $1.eligibleTensorCount == 0 {
                return true
            }
            return $0.bytes > $1.bytes
        }
    }

    static func read(from url: URL) -> ModelMetadata? {
        let access = url.startAccessingSecurityScopedResource()
        defer {
            if access {
                url.stopAccessingSecurityScopedResource()
            }
        }

        var buffer = [CChar](repeating: 0, count: 64)
        let quantizationStatus = url.path.withCString {
            juno_model_quantization($0, &buffer, buffer.count, nil)
        }
        guard quantizationStatus == 0 else {
            return nil
        }

        var inspection = juno_model_inspection()
        let summaryStatus = url.path.withCString {
            juno_model_inspect($0, nil, 0, &inspection)
        }
        guard summaryStatus == 0 else {
            return nil
        }

        var tensorRecords = [juno_tensor_info](
            repeating: juno_tensor_info(),
            count: inspection.tensor_count
        )
        let inspectionStatus = url.path.withCString { path in
            tensorRecords.withUnsafeMutableBufferPointer { records in
                juno_model_inspect(path, records.baseAddress, records.count, &inspection)
            }
        }
        guard inspectionStatus == 0 else {
            return nil
        }

        let tensors = tensorRecords.map { record in
            ModelTensorMetadata(
                name: string(from: record.name),
                type: string(from: record.type),
                dimensions: dimensions(from: record.dimensions),
                bytes: record.bytes,
                status: status(from: record.status)
            )
        }

        return ModelMetadata(
            quantization: String(cString: buffer),
            tensorCount: inspection.tensor_count,
            eligibleTensorCount: inspection.eligible_tensor_count,
            fallbackTensorCount: inspection.fallback_tensor_count,
            unsupportedTensorCount: inspection.unsupported_tensor_count,
            totalWeightBytes: inspection.total_weight_bytes,
            eligibleWeightBytes: inspection.eligible_weight_bytes,
            fallbackWeightBytes: inspection.fallback_weight_bytes,
            unsupportedWeightBytes: inspection.unsupported_weight_bytes,
            tensors: tensors,
            supportsThinking: url.path.withCString { juno_model_supports_thinking($0) == 1 }
        )
    }

    private static func string<T>(from value: T) -> String {
        withUnsafeBytes(of: value) { bytes in
            bytes.bindMemory(to: CChar.self).baseAddress.map(String.init(cString:)) ?? ""
        }
    }

    private static func dimensions<T>(from value: T) -> [Int64] {
        var dimensions = withUnsafeBytes(of: value) { bytes in
            Array(bytes.bindMemory(to: Int64.self))
        }
        while dimensions.count > 1 && dimensions.last == 1 {
            dimensions.removeLast()
        }
        return dimensions
    }

    private static func status(from value: juno_tensor_status) -> ModelTensorStatus {
        switch value {
        case JUNO_TENSOR_ELIGIBLE:
            .eligible
        case JUNO_TENSOR_FALLBACK:
            .fallback
        default:
            .unsupported
        }
    }
}
