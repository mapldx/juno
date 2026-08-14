import CryptoKit
import Foundation

struct BenchmarkRun: Sendable {
    let responseTokens: Int32
    let response: String
    let outputSHA256: String
    let replay: BenchmarkReplayRun
    let samples: [BenchmarkSample]

    var tokensPerSecond: Double {
        average(samples.map(\.tokensPerSecond))
    }

    var elapsedSeconds: Double {
        average(samples.map(\.elapsedSeconds))
    }

    var dispatchCount: UInt64 {
        guard !samples.isEmpty else {
            return 0
        }
        return q2KDispatchCount + iq2SDispatchCount + iq3XXSDispatchCount + iq3SDispatchCount +
            iq4XSDispatchCount
    }

    var q2KDispatchCount: UInt64 {
        average(samples.map { $0.dispatchReceipt.q2K })
    }

    var iq2SDispatchCount: UInt64 {
        average(samples.map { $0.dispatchReceipt.iq2S })
    }

    var iq3XXSDispatchCount: UInt64 {
        average(samples.map { $0.dispatchReceipt.iq3XXS })
    }

    var iq3SDispatchCount: UInt64 {
        average(samples.map { $0.dispatchReceipt.iq3S })
    }

    var iq4XSDispatchCount: UInt64 {
        average(samples.map { $0.dispatchReceipt.iq4XS })
    }

    var energy: EnergyMeasurement? {
        let measurements = samples.compactMap(\.energy)
        guard measurements.count == samples.count else {
            return nil
        }
        return EnergyMeasurement(
            meanWatts: average(measurements.map(\.meanWatts)),
            joulesPerToken: average(measurements.map(\.joulesPerToken))
        )
    }

    var energyVariation: Double? {
        variation(samples.compactMap { $0.energy?.joulesPerToken })
    }

    var throughputVariation: Double? {
        variation(samples.map(\.tokensPerSecond))
    }
}

struct BenchmarkSample: Sendable {
    let generatedTokens: Int32
    let tokensPerSecond: Double
    let elapsedSeconds: Double
    let dispatchReceipt: JunoDispatchReceipt
    let startedAt: Date
    let finishedAt: Date
    var energy: EnergyMeasurement?

    var dispatchCount: UInt64 {
        dispatchReceipt.total
    }
}

struct BenchmarkProgress: Sendable {
    let pass: Int
    let total: Int
    let engine: String
}

struct BenchmarkReplayFrame: Sendable {
    let tokens: Int
    let elapsedSeconds: Double
    let response: String
}

struct BenchmarkReplayRun: Sendable {
    let frames: [BenchmarkReplayFrame]
    let tokens: Int32
    let elapsedSeconds: Double

    static let empty = BenchmarkReplayRun(frames: [], tokens: 0, elapsedSeconds: 0)

    func frame(at elapsedSeconds: Double) -> BenchmarkReplayFrame? {
        frames.last { $0.elapsedSeconds <= elapsedSeconds }
    }
}

struct BenchmarkReplay: Sendable {
    let native: BenchmarkReplayRun
    let juno: BenchmarkReplayRun

    var elapsedSeconds: Double {
        max(native.elapsedSeconds, juno.elapsedSeconds)
    }
}

struct BenchmarkComparison: Sendable {
    let native: BenchmarkRun
    let juno: BenchmarkRun

    var replay: BenchmarkReplay {
        BenchmarkReplay(native: native.replay, juno: juno.replay)
    }

    var outputsMatch: Bool {
        native.response == juno.response
    }

    var junoDispatchVerified: Bool {
        native.samples.allSatisfy { $0.dispatchCount == 0 }
            && juno.samples.allSatisfy { $0.dispatchCount > 0 }
    }

    var speedChange: Double {
        juno.tokensPerSecond / native.tokensPerSecond - 1
    }

    var energyChange: Double? {
        guard energyStable == true, let nativeEnergy = native.energy, let junoEnergy = juno.energy else {
            return nil
        }
        return junoEnergy.joulesPerToken / nativeEnergy.joulesPerToken - 1
    }

    var throughputStable: Bool? {
        guard
            let nativeThroughputVariation = native.throughputVariation,
            let junoThroughputVariation = juno.throughputVariation
        else {
            return nil
        }
        return max(nativeThroughputVariation, junoThroughputVariation) <= 0.10
    }

    var energyStable: Bool? {
        guard
            native.energy != nil,
            juno.energy != nil,
            throughputStable == true,
            let nativeEnergyVariation = native.energyVariation,
            let junoEnergyVariation = juno.energyVariation
        else {
            return native.energy == nil || juno.energy == nil ? nil : false
        }
        return max(nativeEnergyVariation, junoEnergyVariation) <= 0.10
    }
}

private func average(_ values: [Double]) -> Double {
    values.isEmpty ? 0 : values.reduce(0, +) / Double(values.count)
}

private func average(_ values: [UInt64]) -> UInt64 {
    values.isEmpty ? 0 : values.reduce(0, +) / UInt64(values.count)
}

private func variation(_ values: [Double]) -> Double? {
    guard values.count > 1 else {
        return nil
    }
    let mean = average(values)
    guard mean > 0, let minimum = values.min(), let maximum = values.max() else {
        return nil
    }
    return (maximum - minimum) / mean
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
    private static let warmupGeneratedTokens: Int32 = 16
    static let prompt = """
    Turn this private voice memo into a concise reminder with a title, deadline, and checklist:

    "Before Friday, send Maya the revised launch deck, confirm the 2 PM demo with the design team, and ask Leo whether the battery results are ready. Do not publish anything until Maya approves the final numbers."
    """

    static func run(
        modelURL: URL,
        measureEnergy: Bool,
        progress: @escaping @Sendable (BenchmarkProgress) -> Void
    ) async throws -> BenchmarkComparison {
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
            let totalPasses = measureEnergy ? 4 : 2
            progress(BenchmarkProgress(pass: 1, total: totalPasses, engine: "Native"))
            var native = try runModel(
                modelURL: modelURL,
                accelerated: false,
                generatedTokens: generatedTokens,
                includeResponse: true,
                repetitions: 1,
                nextPass: nil
            )
            progress(BenchmarkProgress(pass: 2, total: totalPasses, engine: "Juno"))
            var juno = try runModel(
                modelURL: modelURL,
                accelerated: true,
                generatedTokens: generatedTokens,
                includeResponse: true,
                repetitions: measureEnergy ? 2 : 1,
                nextPass: measureEnergy
                    ? { progress(BenchmarkProgress(pass: 3, total: totalPasses, engine: "Juno")) }
                    : nil
            )
            if measureEnergy {
                progress(BenchmarkProgress(pass: 4, total: totalPasses, engine: "Native"))
                let finalNative = try runModel(
                    modelURL: modelURL,
                    accelerated: false,
                    generatedTokens: generatedTokens,
                    includeResponse: false,
                    repetitions: 1,
                    nextPass: nil
                )
                native.samples.append(contentsOf: finalNative.samples)
            }
            if let sampler {
                try await sampler.stop()
                try measure(&native, with: sampler)
                try measure(&juno, with: sampler)
            }
            return BenchmarkComparison(native: native.result, juno: juno.result)
        } catch {
            if let sampler {
                try? await sampler.stop()
            }
            throw error
        }
    }

    private static func runModel(
        modelURL: URL,
        accelerated: Bool,
        generatedTokens: Int32,
        includeResponse: Bool,
        repetitions: Int,
        nextPass: (() -> Void)?
    ) throws -> PendingRun {
        let model = modelURL.path.withCString {
            juno_model_load($0, accelerated ? 1 : 0)
        }
        guard let model else {
            throw BenchmarkError.modelLoadFailed
        }
        defer {
            juno_model_free(model)
        }

        var response: GeneratedResponse?
        if includeResponse {
            response = try generateResponse(with: model)
        }

        var samples: [BenchmarkSample] = []
        for index in 0..<repetitions {
            if index > 0 {
                nextPass?()
            }
            _ = try benchmark(with: model, generatedTokens: warmupGeneratedTokens)
            samples.append(try benchmark(with: model, generatedTokens: generatedTokens))
        }
        return PendingRun(response: response, samples: samples)
    }

    private static func generateResponse(with model: OpaquePointer) throws -> GeneratedResponse {
        let recorder = BenchmarkResponseRecorder()
        let context = Unmanaged.passUnretained(recorder).toOpaque()
        var result = emptyResult()
        let status = prompt.withCString { prompt in
            juno_model_generate_stream(
                model,
                prompt,
                responseMaximumTokens,
                1,
                receiveBenchmarkResponseToken,
                context,
                &result
            )
        }
        guard status == 0 else {
            throw BenchmarkError.generationFailed(status)
        }
        let replay = recorder.finish(tokens: result.generated_tokens)
        let text = replay.frames.last?.response ?? ""
        let digest = SHA256.hash(data: Data(text.utf8))
            .map { String(format: "%02x", $0) }
            .joined()
        return GeneratedResponse(tokens: result.generated_tokens, text: text, sha256: digest, replay: replay)
    }

    private static func benchmark(
        with model: OpaquePointer,
        generatedTokens: Int32
    ) throws -> BenchmarkSample {
        var benchmarkOutput = [CChar](repeating: 0, count: 32_768)
        var result = emptyResult()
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
        return BenchmarkSample(
            generatedTokens: result.generated_tokens,
            tokensPerSecond: result.tokens_per_second,
            elapsedSeconds: result.elapsed_seconds,
            dispatchReceipt: JunoDispatchReceipt(result),
            startedAt: startedAt,
            finishedAt: finishedAt,
            energy: nil
        )
    }

    private static func measure(_ run: inout PendingRun, with sampler: EnergySampler) throws {
        for index in run.samples.indices {
            let sample = run.samples[index]
            run.samples[index].energy = try sampler.measurement(
                from: sample.startedAt,
                to: sample.finishedAt,
                tokens: Int(sample.generatedTokens)
            )
        }
    }

    private static func emptyResult() -> juno_benchmark_result {
        juno_benchmark_result(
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
    }
}

private struct GeneratedResponse {
    let tokens: Int32
    let text: String
    let sha256: String
    let replay: BenchmarkReplayRun
}

private final class BenchmarkResponseRecorder {
    private let startedAt = ProcessInfo.processInfo.systemUptime
    private var data = Data()
    private var receivedTokens = 0
    private var frames: [BenchmarkReplayFrame] = []

    func receive(_ bytes: UnsafePointer<CChar>?, size: Int) -> Int32 {
        receivedTokens += 1
        if let bytes, size > 0 {
            data.append(UnsafeRawPointer(bytes).assumingMemoryBound(to: UInt8.self), count: size)
        }
        if let response = String(data: data, encoding: .utf8) {
            frames.append(BenchmarkReplayFrame(
                tokens: receivedTokens,
                elapsedSeconds: ProcessInfo.processInfo.systemUptime - startedAt,
                response: response
            ))
        }
        return 0
    }

    func finish(tokens: Int32) -> BenchmarkReplayRun {
        let elapsedSeconds = ProcessInfo.processInfo.systemUptime - startedAt
        let response = String(decoding: data, as: UTF8.self)
        if frames.last?.response != response {
            frames.append(BenchmarkReplayFrame(
                tokens: Int(tokens),
                elapsedSeconds: elapsedSeconds,
                response: response
            ))
        }
        return BenchmarkReplayRun(frames: frames, tokens: tokens, elapsedSeconds: elapsedSeconds)
    }
}

private func receiveBenchmarkResponseToken(
    _ bytes: UnsafePointer<CChar>?,
    _ size: Int,
    _ context: UnsafeMutableRawPointer?
) -> Int32 {
    guard let context else {
        return 1
    }
    return Unmanaged<BenchmarkResponseRecorder>.fromOpaque(context)
        .takeUnretainedValue()
        .receive(bytes, size: size)
}

private struct PendingRun {
    let response: GeneratedResponse?
    var samples: [BenchmarkSample]

    var result: BenchmarkRun {
        BenchmarkRun(
            responseTokens: response?.tokens ?? 0,
            response: response?.text ?? "",
            outputSHA256: response?.sha256 ?? "",
            replay: response?.replay ?? .empty,
            samples: samples
        )
    }
}
