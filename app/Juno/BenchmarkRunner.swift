import CryptoKit
import Foundation

struct BenchmarkRun: Sendable {
    let generatedTokens: Int32
    let responseTokens: Int32
    let tokensPerSecond: Double
    let elapsedSeconds: Double
    let dispatchCount: UInt64
    let response: String
    let outputSHA256: String
    let startedAt: Date
    let finishedAt: Date
    var energy: EnergyMeasurement?
}

struct BenchmarkComparison: Sendable {
    let native: BenchmarkRun
    let juno: BenchmarkRun

    var outputsMatch: Bool {
        native.response == juno.response
    }

    var junoDispatchVerified: Bool {
        native.dispatchCount == 0 && juno.dispatchCount > 0
    }

    var speedChange: Double {
        juno.tokensPerSecond / native.tokensPerSecond - 1
    }

    var energyChange: Double? {
        guard let nativeEnergy = native.energy, let junoEnergy = juno.energy else {
            return nil
        }
        return junoEnergy.joulesPerToken / nativeEnergy.joulesPerToken - 1
    }
}

enum BenchmarkError: LocalizedError {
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

enum BenchmarkRunner {
    private static let quickGeneratedTokens: Int32 = 64
    private static let energyGeneratedTokens: Int32 = 128
    private static let responseMaximumTokens: Int32 = 128
    static let prompt = """
    Complete this story:

    Juno is a tiny jellyfish who lives inside a laptop. Every time someone asks for help, Juno
    """

    static func run(modelURL: URL, measureEnergy: Bool) async throws -> BenchmarkComparison {
        let access = modelURL.startAccessingSecurityScopedResource()
        defer {
            if access {
                modelURL.stopAccessingSecurityScopedResource()
            }
        }

        let generatedTokens = measureEnergy ? energyGeneratedTokens : quickGeneratedTokens
        let sampler: EnergySampler? = if measureEnergy {
            try await EnergySampler.start()
        } else {
            nil
        }
        do {
            var native = try run(
                modelURL: modelURL,
                accelerated: false,
                generatedTokens: generatedTokens
            )
            var juno = try run(
                modelURL: modelURL,
                accelerated: true,
                generatedTokens: generatedTokens
            )
            if let sampler {
                try await sampler.stop()
                native.energy = try sampler.measurement(
                    from: native.startedAt,
                    to: native.finishedAt,
                    tokens: Int(generatedTokens)
                )
                juno.energy = try sampler.measurement(
                    from: juno.startedAt,
                    to: juno.finishedAt,
                    tokens: Int(generatedTokens)
                )
            }
            return BenchmarkComparison(native: native, juno: juno)
        } catch {
            if let sampler {
                try? await sampler.stop()
            }
            throw error
        }
    }

    private static func run(
        modelURL: URL,
        accelerated: Bool,
        generatedTokens: Int32
    ) throws -> BenchmarkRun {
        let model = modelURL.path.withCString {
            juno_model_load($0, accelerated ? 1 : 0)
        }
        guard let model else {
            throw BenchmarkError.modelLoadFailed
        }
        defer {
            juno_model_free(model)
        }

        var responseOutput = [CChar](repeating: 0, count: 32_768)
        var responseResult = juno_benchmark_result(
            prompt_tokens: 0,
            generated_tokens: 0,
            elapsed_seconds: 0,
            tokens_per_second: 0,
            dispatch_count: 0,
            output_bytes: 0
        )
        let responseStatus = prompt.withCString { prompt in
            responseOutput.withUnsafeMutableBufferPointer { output in
                juno_model_generate(
                    model,
                    prompt,
                    responseMaximumTokens,
                    1,
                    output.baseAddress,
                    output.count,
                    &responseResult
                )
            }
        }
        guard responseStatus == 0 else {
            throw BenchmarkError.generationFailed(responseStatus)
        }

        var benchmarkOutput = [CChar](repeating: 0, count: 32_768)
        var result = juno_benchmark_result(
            prompt_tokens: 0,
            generated_tokens: 0,
            elapsed_seconds: 0,
            tokens_per_second: 0,
            dispatch_count: 0,
            output_bytes: 0
        )
        let startedAt = Date()
        let status = prompt.withCString { prompt in
            benchmarkOutput.withUnsafeMutableBufferPointer { output in
                juno_model_benchmark(
                    model,
                    prompt,
                    generatedTokens,
                    1,
                    output.baseAddress,
                    output.count,
                    &result
                )
            }
        }
        let finishedAt = Date()
        guard status == 0 else {
            throw BenchmarkError.generationFailed(status)
        }

        let response = responseOutput.withUnsafeBufferPointer {
            String(cString: $0.baseAddress!)
        }
        let digest = SHA256.hash(data: Data(response.utf8))
            .map { String(format: "%02x", $0) }
            .joined()

        return BenchmarkRun(
            generatedTokens: result.generated_tokens,
            responseTokens: responseResult.generated_tokens,
            tokensPerSecond: result.tokens_per_second,
            elapsedSeconds: result.elapsed_seconds,
            dispatchCount: result.dispatch_count,
            response: response,
            outputSHA256: digest,
            startedAt: startedAt,
            finishedAt: finishedAt,
            energy: nil
        )
    }
}
