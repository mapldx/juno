import SwiftUI

struct BenchmarkRaceView: View {
    let replay: BenchmarkReplay
    let completed: Bool
    let finished: () -> Void

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var startedAt = Date()

    private let maximumPlaybackSeconds = 6.0

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30.0)) { timeline in
            let realElapsed = max(0, timeline.date.timeIntervalSince(startedAt))
            let elapsed = completed
                ? replay.elapsedSeconds
                : min(replay.elapsedSeconds, realElapsed * playbackRate)

            VStack(alignment: .leading, spacing: 18) {
                if !completed {
                    ProgressView(value: elapsed, total: max(replay.elapsedSeconds, 0.001))
                }

                HStack(alignment: .top, spacing: 16) {
                    runCard(title: "Native", run: replay.native, elapsed: elapsed)
                    runCard(title: "Juno", run: replay.juno, elapsed: elapsed)
                }

                Text("Accelerated replay; final metrics use the original isolated measurements.")
                .font(.caption)
                .foregroundStyle(.tertiary)
            }
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .task(id: completed) {
            guard !completed else {
                return
            }
            guard !reduceMotion else {
                finished()
                return
            }
            let delay = playbackDuration + 0.45
            try? await Task.sleep(nanoseconds: UInt64(delay * 1_000_000_000))
            guard !Task.isCancelled else {
                return
            }
            finished()
        }
    }

    private func runCard(
        title: String,
        run: BenchmarkReplayRun,
        elapsed: Double
    ) -> some View {
        let frame = run.frame(at: elapsed)
        let complete = elapsed >= run.elapsedSeconds
        let visibleElapsed = min(elapsed, run.elapsedSeconds)
        let response = frame?.response ?? ""

        return VStack(alignment: .leading, spacing: 14) {
            HStack {
                Text(title)
                    .font(.title3.weight(.semibold))

                Spacer()

                Label(
                    complete ? "Finished" : "Running",
                    systemImage: complete ? "checkmark.circle.fill" : "circle.dotted"
                )
                .font(.caption.weight(.medium))
                .foregroundStyle(complete ? Color.green : Color.secondary)
            }

            ScrollViewReader { proxy in
                ScrollView {
                    VStack(alignment: .leading, spacing: 0) {
                        Text(response.isEmpty ? "Waiting for the first token…" : response)
                            .foregroundStyle(frame == nil ? .secondary : .primary)
                            .frame(maxWidth: .infinity, alignment: .topLeading)

                        Color.clear
                            .frame(height: 1)
                            .id("\(title)-response-end")
                    }
                }
                .frame(height: 190)
                .onChange(of: response) {
                    proxy.scrollTo("\(title)-response-end", anchor: .bottom)
                }
            }

            Divider()

            HStack {
                Text("\(frame?.tokens ?? 0) tokens")
                Spacer()
                Text(visibleElapsed.formatted(.number.precision(.fractionLength(2))) + " s")
            }
            .font(.caption.monospacedDigit())
            .foregroundStyle(.secondary)
        }
        .padding(18)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .background(.quaternary.opacity(0.4), in: RoundedRectangle(cornerRadius: 12))
    }

    private var playbackRate: Double {
        max(1, replay.elapsedSeconds / maximumPlaybackSeconds)
    }

    private var playbackDuration: Double {
        replay.elapsedSeconds / playbackRate
    }
}
