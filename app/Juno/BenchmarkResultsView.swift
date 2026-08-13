import SwiftUI

struct BenchmarkResultsView: View {
    let comparison: BenchmarkComparison
    let runAgain: () -> Void

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var selectedSection = Section.replay
    @State private var replayCompleted = false

    private enum Section: Hashable {
        case replay
        case details
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                header

                if replayCompleted {
                    VStack(alignment: .leading, spacing: 10) {
                        outcome

                        Text(impactSummary)
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                    }

                    Picker("Benchmark view", selection: $selectedSection) {
                        Text("Replay").tag(Section.replay)
                        Text("Details").tag(Section.details)
                    }
                    .pickerStyle(.segmented)
                    .labelsHidden()
                    .frame(width: 180)
                }

                switch selectedSection {
                case .replay:
                    BenchmarkRaceView(
                        replay: comparison.replay,
                        completed: replayCompleted
                    ) {
                        if reduceMotion {
                            replayCompleted = true
                        } else {
                            withAnimation(.spring(response: 0.35, dampingFraction: 1)) {
                                replayCompleted = true
                            }
                        }
                    }
                case .details:
                    VStack(alignment: .leading, spacing: 18) {
                        comparisonTable
                        proofLine
                        response
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .topLeading)
            .padding(40)
        }
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline) {
            VStack(alignment: .leading, spacing: 5) {
                Text(replayCompleted ? "Benchmark complete" : "Native vs Juno")
                    .font(.title.weight(.semibold))

                Text(
                    replayCompleted
                        ? "Native CPU and Juno ran the same model and prompt."
                        : "Replaying isolated response runs on a shared timeline."
                )
                    .foregroundStyle(.secondary)
            }

            Spacer()

            if replayCompleted {
                Button("Run again", action: runAgain)
            }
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
                    .foregroundStyle(comparison.energyStable == false ? Color.orange : Color.primary)
            }
        }
    }

    private var comparisonTable: some View {
        VStack(alignment: .leading, spacing: 8) {
            Grid(alignment: .leading, horizontalSpacing: 34, verticalSpacing: 10) {
                GridRow {
                    Text("")
                    Text("Native")
                    Text("Juno")
                }
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)

                tableRow("Decode throughput", native: throughput(comparison.native), juno: throughput(comparison.juno))
                tableRow("Decode time", native: elapsed(comparison.native), juno: elapsed(comparison.juno))

                if let nativeEnergy = comparison.native.energy, let junoEnergy = comparison.juno.energy {
                    tableRow("Average power", native: watts(nativeEnergy), juno: watts(junoEnergy))
                    tableRow("Run energy", native: energy(nativeEnergy), juno: energy(junoEnergy))
                }

                if comparison.native.q2KDispatchCount > 0 || comparison.juno.q2KDispatchCount > 0 {
                    tableRow(
                        "Q2_K dispatches",
                        native: comparison.native.q2KDispatchCount.formatted(),
                        juno: comparison.juno.q2KDispatchCount.formatted()
                    )
                }

                if comparison.native.iq2SDispatchCount > 0 || comparison.juno.iq2SDispatchCount > 0 {
                    tableRow(
                        "IQ2_S dispatches",
                        native: comparison.native.iq2SDispatchCount.formatted(),
                        juno: comparison.juno.iq2SDispatchCount.formatted()
                    )
                }

                if comparison.native.iq3XXSDispatchCount > 0 || comparison.juno.iq3XXSDispatchCount > 0 {
                    tableRow(
                        "IQ3_XXS dispatches",
                        native: comparison.native.iq3XXSDispatchCount.formatted(),
                        juno: comparison.juno.iq3XXSDispatchCount.formatted()
                    )
                }

                if comparison.native.iq3SDispatchCount > 0 || comparison.juno.iq3SDispatchCount > 0 {
                    tableRow(
                        "IQ3_S dispatches",
                        native: comparison.native.iq3SDispatchCount.formatted(),
                        juno: comparison.juno.iq3SDispatchCount.formatted()
                    )
                }

                if comparison.native.iq4XSDispatchCount > 0 || comparison.juno.iq4XSDispatchCount > 0 {
                    tableRow(
                        "IQ4_XS dispatches",
                        native: comparison.native.iq4XSDispatchCount.formatted(),
                        juno: comparison.juno.iq4XSDispatchCount.formatted()
                    )
                }
            }
            .monospacedDigit()

            if comparison.energyStable != nil {
                Text("Power and energy include prompt processing and generation.")
                    .font(.caption)
                    .foregroundStyle(.tertiary)
            }
        }
    }

    private var proofLine: some View {
        HStack(spacing: 14) {
            Label(
                outputMatchTitle,
                systemImage: comparison.outputsMatch ? "checkmark.circle.fill" : "arrow.left.arrow.right"
            )
            .foregroundStyle(comparison.outputsMatch ? Color.green : Color.secondary)

            Label(
                comparison.junoDispatchVerified ? "SME2 verified" : "SME2 not verified",
                systemImage: comparison.junoDispatchVerified ? "checkmark.circle.fill" : "xmark.circle.fill"
            )
            .foregroundStyle(comparison.junoDispatchVerified ? Color.green : Color.red)

            if let measurementStatus {
                Label(
                    measurementStatus.title,
                    systemImage: measurementStatus.valid ? "checkmark.circle.fill" : "exclamationmark.triangle.fill"
                )
                .foregroundStyle(measurementStatus.valid ? Color.green : Color.orange)
            }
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
        let response = run.response.trimmingCharacters(in: .whitespacesAndNewlines)
        let hasResponse = run.responseTokens > 0 && !response.isEmpty

        return VStack(alignment: .leading, spacing: 7) {
            HStack {
                Text(hasResponse ? "\(title) · \(run.responseTokens) tokens" : "No response generated")
                    .font(.caption)
                    .foregroundStyle(.secondary)

                Spacer()

                Text(String(run.outputSHA256.prefix(12)))
                    .font(.caption.monospaced())
                    .foregroundStyle(.tertiary)
            }

            Text(hasResponse ? response : "The model stopped before producing text. Benchmark measurements remain valid.")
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

    private var speedSummary: String {
        if comparison.throughputStable == false {
            return "Performance results varied"
        }
        let change = comparison.speedChange
        let percentage = abs(change * 100).formatted(.number.precision(.fractionLength(1)))
        let direction = change >= 0 ? "faster" : "slower"
        return "Juno ran \(percentage)% \(direction)"
    }

    private var energySummary: String? {
        if comparison.energyStable == false {
            return "Energy result was inconclusive"
        }
        guard let change = comparison.energyChange else {
            return nil
        }
        let percentage = abs(change * 100).formatted(.number.precision(.fractionLength(1)))
        let direction = change <= 0 ? "less" : "more"
        return "with \(percentage)% \(direction) energy per token"
    }

    private var impactSummary: String {
        if comparison.throughputStable == false {
            return "Performance changed between repeated runs. Avoid heavy work and run the benchmark again."
        }
        if comparison.energyStable == false {
            return "Throughput repeated consistently, but system power changed during the run."
        }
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

    private var measurementStatus: (title: String, valid: Bool)? {
        guard let throughputStable = comparison.throughputStable else {
            return nil
        }
        if !throughputStable {
            return ("Performance varied", false)
        }
        if comparison.energyStable == false {
            return ("Energy varied", false)
        }
        return ("Measurements agree", true)
    }

    private var outputMatchTitle: String {
        if comparison.outputsMatch,
           comparison.native.responseTokens == 0,
           comparison.juno.responseTokens == 0 {
            return "Matching early stop"
        }
        return comparison.outputsMatch ? "Exact output match" : "Output varied"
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
