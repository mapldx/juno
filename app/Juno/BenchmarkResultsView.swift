import SwiftUI

struct BenchmarkResultsView: View {
    let comparison: BenchmarkComparison
    let runAgain: () -> Void

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 28) {
                header

                VStack(alignment: .leading, spacing: 18) {
                    VStack(alignment: .leading, spacing: 10) {
                        outcome

                        Text(impactSummary)
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                    }

                    comparisonTable
                    proofLine
                    response
                }
            }
            .frame(maxWidth: .infinity, alignment: .topLeading)
            .padding(40)
        }
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline) {
            VStack(alignment: .leading, spacing: 5) {
                Text("Benchmark complete")
                    .font(.title.weight(.semibold))

                Text("Native CPU and Juno ran the same model and prompt.")
                    .foregroundStyle(.secondary)
            }

            Spacer()

            Button("Run again", action: runAgain)
        }
    }

    private var outcome: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(speedSummary)
                .font(.system(size: 34, weight: .semibold, design: .rounded))
                .tracking(-0.75)

            if let energySummary {
                Text(energySummary)
                    .font(.title2.weight(.medium))
            }
        }
    }

    private var comparisonTable: some View {
        Grid(alignment: .leading, horizontalSpacing: 34, verticalSpacing: 10) {
            GridRow {
                Text("")
                Text("Native")
                Text("Juno")
            }
            .font(.caption.weight(.semibold))
            .foregroundStyle(.secondary)

            tableRow("Throughput", native: throughput(comparison.native), juno: throughput(comparison.juno))
            tableRow("Elapsed", native: elapsed(comparison.native), juno: elapsed(comparison.juno))

            if let nativeEnergy = comparison.native.energy, let junoEnergy = comparison.juno.energy {
                tableRow("Power", native: watts(nativeEnergy), juno: watts(junoEnergy))
                tableRow("Energy", native: energy(nativeEnergy), juno: energy(junoEnergy))
            }

            tableRow(
                "SME2 dispatches",
                native: comparison.native.dispatchCount.formatted(),
                juno: comparison.juno.dispatchCount.formatted()
            )
        }
        .monospacedDigit()
    }

    private var proofLine: some View {
        HStack(spacing: 14) {
            validationLabel(
                passed: comparison.outputsMatch,
                success: "Exact output match",
                failure: "Output variation",
                failureColor: .orange
            )
            validationLabel(
                passed: comparison.junoDispatchVerified,
                success: "SME2 verified",
                failure: "SME2 not verified",
                failureColor: .red
            )
        }
        .font(.subheadline.weight(.medium))
    }

    @ViewBuilder
    private var response: some View {
        if comparison.outputsMatch {
            responseCard("Response", run: comparison.juno)
        } else {
            responseCard("Native response", run: comparison.native)
            responseCard("Juno response", run: comparison.juno)
        }
    }

    private func responseCard(_ title: String, run: BenchmarkRun) -> some View {
        VStack(alignment: .leading, spacing: 7) {
            HStack {
                Text("\(title) · \(BenchmarkRunner.generatedTokens)-token limit")
                    .font(.caption)
                    .foregroundStyle(.secondary)

                Spacer()

                Text(String(run.outputSHA256.prefix(12)))
                    .font(.caption.monospaced())
                    .foregroundStyle(.tertiary)
            }

            Text(run.response.trimmingCharacters(in: .whitespacesAndNewlines) + "…")
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(14)
        .background(.quaternary.opacity(0.45), in: RoundedRectangle(cornerRadius: 10))
    }

    private func tableRow(_ title: String, native: String, juno: String) -> some View {
        GridRow {
            Text(title)
                .foregroundStyle(.secondary)
            Text(native)
            Text(juno)
        }
    }

    private func validationLabel(
        passed: Bool,
        success: String,
        failure: String,
        failureColor: Color
    ) -> some View {
        Label(
            passed ? success : failure,
            systemImage: passed ? "checkmark.circle.fill" : "xmark.circle.fill"
        )
        .foregroundStyle(passed ? Color.green : failureColor)
    }

    private var speedSummary: String {
        let change = comparison.speedChange
        let percentage = abs(change * 100).formatted(.number.precision(.fractionLength(1)))
        let direction = change >= 0 ? "faster" : "slower"
        return "Juno ran \(percentage)% \(direction)"
    }

    private var energySummary: String? {
        guard let change = comparison.energyChange else {
            return nil
        }
        let percentage = abs(change * 100).formatted(.number.precision(.fractionLength(1)))
        let direction = change <= 0 ? "less" : "more"
        return "with \(percentage)% \(direction) energy per token"
    }

    private var impactSummary: String {
        if
            let nativeEnergy = comparison.native.energy,
            let junoEnergy = comparison.juno.energy,
            junoEnergy.joulesPerToken > 0
        {
            let multiplier = nativeEnergy.joulesPerToken / junoEnergy.joulesPerToken
            if multiplier >= 1 {
                let value = multiplier.formatted(.number.precision(.fractionLength(2)))
                return "At this rate, Juno could generate \(value)× as much text using the same measured compute energy."
            }
        }

        let change = comparison.speedChange
        let percentage = abs(change * 100).formatted(.number.precision(.fractionLength(1)))
        let direction = change >= 0 ? "more" : "less"
        return "Juno generated \(percentage)% \(direction) text per second."
    }

    private func throughput(_ run: BenchmarkRun) -> String {
        run.tokensPerSecond.formatted(.number.precision(.fractionLength(2))) + " t/s"
    }

    private func elapsed(_ run: BenchmarkRun) -> String {
        run.elapsedSeconds.formatted(.number.precision(.fractionLength(2))) + " s"
    }

    private func watts(_ measurement: EnergyMeasurement) -> String {
        measurement.meanWatts.formatted(.number.precision(.fractionLength(2))) + " W"
    }

    private func energy(_ measurement: EnergyMeasurement) -> String {
        measurement.joulesPerToken.formatted(.number.precision(.fractionLength(4))) + " J/token"
    }
}
