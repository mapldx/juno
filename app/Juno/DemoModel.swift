import CryptoKit
import Foundation

enum DemoModel {
    static let name = "Llama 3.2 1B Instruct"
    static let detail = "Q2_K · 554 MiB"
    static let fileName = "Llama-3.2-1B-Instruct-Q2_K.gguf"
    static let sourceURL = URL(string: "https://huggingface.co/second-state/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q2_K.gguf?download=true")!
    static let expectedSHA256 = "a870730e0fff8e6c4656e4f611faa16bde7b16f33c059292167a174bf15e5b2e"

    static var localURL: URL {
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return support.appending(path: "Juno/Models/").appending(path: fileName)
    }

    static var isDownloaded: Bool {
        FileManager.default.fileExists(atPath: localURL.path)
    }

    static func download() async throws -> URL {
        let destination = localURL
        if FileManager.default.fileExists(atPath: destination.path) {
            guard try sha256(destination) == expectedSHA256 else {
                throw DemoModelError.invalidCachedModel
            }
            return destination
        }

        let (temporaryURL, response) = try await URLSession.shared.download(from: sourceURL)
        guard let response = response as? HTTPURLResponse, response.statusCode == 200 else {
            throw DemoModelError.downloadFailed
        }
        guard try sha256(temporaryURL) == expectedSHA256 else {
            throw DemoModelError.checksumMismatch
        }

        try FileManager.default.createDirectory(
            at: destination.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try FileManager.default.moveItem(at: temporaryURL, to: destination)
        return destination
    }

    private static func sha256(_ url: URL) throws -> String {
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }

        var hash = SHA256()
        while let data = try file.read(upToCount: 1024 * 1024), !data.isEmpty {
            hash.update(data: data)
        }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

enum DemoModelError: LocalizedError {
    case downloadFailed
    case checksumMismatch
    case invalidCachedModel

    var errorDescription: String? {
        switch self {
        case .downloadFailed:
            "Juno could not download the demo model."
        case .checksumMismatch:
            "The downloaded model did not pass verification."
        case .invalidCachedModel:
            "The saved demo model did not pass verification."
        }
    }
}
