import Darwin
import Foundation
import SwiftUI

struct ContentView: View {
    private let available: Bool
    private let vectorLength: Int
    private let chip: String
    private let memory: String
    private let systemVersion: String

    init() {
        let available = juno_sme2_available() != 0
        self.available = available
        self.vectorLength = available ? Int(juno_sme_vector_length()) : 0
        self.chip = Self.systemValue("machdep.cpu.brand_string") ?? "Unknown"
        self.memory = ByteCountFormatter.string(
            fromByteCount: Int64(ProcessInfo.processInfo.physicalMemory),
            countStyle: .memory
        )

        let version = ProcessInfo.processInfo.operatingSystemVersion
        self.systemVersion = "\(version.majorVersion).\(version.minorVersion).\(version.patchVersion)"
    }

    var body: some View {
        HStack(spacing: 0) {
            destinations
                .frame(width: 280)

            Divider()

            hardware
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .frame(minWidth: 720, minHeight: 440)
    }

    private var destinations: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 10) {
                Image("JunoMark")
                    .resizable()
                    .scaledToFit()
                    .frame(width: 32, height: 32)

                VStack(alignment: .leading, spacing: 1) {
                    Text("Juno")
                        .font(.title3.weight(.semibold))

                    Text("Efficient low-bit AI with SME2")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }
            .padding(.horizontal, 10)
            .padding(.bottom, 18)

            Text("SYSTEM")
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.secondary)
                .padding(.horizontal, 10)
                .padding(.bottom, 4)

            HStack(spacing: 12) {
                Image(systemName: "cpu")
                    .font(.system(size: 15, weight: .medium))
                    .frame(width: 20)

                VStack(alignment: .leading, spacing: 2) {
                    Text("Hardware details")
                        .font(.body.weight(.medium))

                    Text("SME2 and vector width")
                        .font(.caption)
                        .foregroundStyle(.white.opacity(0.7))
                }

                Spacer()
            }
            .foregroundStyle(.white)
            .padding(.horizontal, 10)
            .padding(.vertical, 9)
            .background(Color.accentColor, in: RoundedRectangle(cornerRadius: 8))

            Spacer()
        }
        .padding(12)
        .padding(.top, 12)
    }

    private var hardware: some View {
        VStack(alignment: .leading, spacing: 28) {
            Image(systemName: available ? "checkmark.circle.fill" : "cpu")
                .font(.system(size: 44, weight: .regular))
                .foregroundStyle(available ? Color.green : Color.secondary)

            VStack(alignment: .leading, spacing: 7) {
                Text(available ? "SME2 available" : "SME2 unavailable")
                    .font(.title.weight(.semibold))

                Text(available
                     ? "This Mac provides the hardware Juno uses."
                     : "This Mac does not provide SME2 hardware.")
                    .foregroundStyle(.secondary)
            }

            Grid(alignment: .leading, horizontalSpacing: 42, verticalSpacing: 14) {
                GridRow {
                    Text("Chip")
                        .foregroundStyle(.secondary)
                    Text(chip)
                        .fontWeight(.medium)
                }

                GridRow {
                    Text("Unified memory")
                        .foregroundStyle(.secondary)
                    Text(memory)
                        .fontWeight(.medium)
                }

                GridRow {
                    Text("Architecture")
                        .foregroundStyle(.secondary)
                    Text(architecture)
                        .fontWeight(.medium)
                }

                GridRow {
                    Text("macOS")
                        .foregroundStyle(.secondary)
                    Text(systemVersion)
                        .fontWeight(.medium)
                        .monospacedDigit()
                }

                GridRow {
                    Text("SME2")
                        .foregroundStyle(.secondary)
                    Text(available ? "Available" : "Unavailable")
                        .fontWeight(.medium)
                }

                GridRow {
                    Text("Vector width")
                        .foregroundStyle(.secondary)
                    Text(available ? "\(vectorLength * 8)-bit" : "—")
                        .fontWeight(.medium)
                        .monospacedDigit()
                }
            }

            Spacer()
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .padding(40)
    }

    private var architecture: String {
#if arch(arm64)
        "arm64"
#elseif arch(x86_64)
        "x86_64"
#else
        "Unknown"
#endif
    }

    private static func systemValue(_ name: String) -> String? {
        var size = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else {
            return nil
        }

        var value = [CChar](repeating: 0, count: size)
        guard sysctlbyname(name, &value, &size, nil, 0) == 0 else {
            return nil
        }

        return String(cString: value)
    }

}

#Preview {
    ContentView()
}
