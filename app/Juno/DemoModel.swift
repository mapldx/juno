import CryptoKit
import Foundation

struct DemoModelDownloadProgress: Sendable {
    let bytesWritten: Int64
    let totalBytes: Int64

    var fraction: Double {
        guard totalBytes > 0 else {
            return 0
        }
        return min(1, Double(bytesWritten) / Double(totalBytes))
    }
}

enum DemoModel {
    static let name = "Llama 3.2 1B Instruct"
    static let detail = "Q2_K · 581 MB"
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

    static func removeDownloaded() throws {
        if isDownloaded {
            try FileManager.default.removeItem(at: localURL)
        }
    }

    static func download(
        progress: @escaping @Sendable (DemoModelDownloadProgress) -> Void
    ) async throws -> URL {
        let destination = localURL
        if FileManager.default.fileExists(atPath: destination.path) {
            guard try sha256(destination) == expectedSHA256 else {
                throw DemoModelError.invalidCachedModel
            }
            return destination
        }

        let delegate = DemoModelDownloadDelegate(progress: progress)
        let temporaryURL: URL
        let response: URLResponse
        do {
            (temporaryURL, response) = try await delegate.download(from: sourceURL)
        } catch let error as URLError where error.code == .cancelled {
            throw CancellationError()
        }
        defer { try? FileManager.default.removeItem(at: temporaryURL) }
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

private final class DemoModelDownloadDelegate: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    private let progress: @Sendable (DemoModelDownloadProgress) -> Void
    private let lock = NSLock()
    private var continuation: CheckedContinuation<(URL, URLResponse), Error>?
    private var session: URLSession?
    private var task: URLSessionDownloadTask?
    private var downloadedURL: URL?
    private var fileError: Error?

    init(progress: @escaping @Sendable (DemoModelDownloadProgress) -> Void) {
        self.progress = progress
    }

    func download(from url: URL) async throws -> (URL, URLResponse) {
        try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                if Task.isCancelled {
                    continuation.resume(throwing: CancellationError())
                    return
                }

                let session = URLSession(configuration: .default, delegate: self, delegateQueue: nil)
                let task = session.downloadTask(with: url)

                lock.lock()
                self.continuation = continuation
                self.session = session
                self.task = task
                lock.unlock()

                task.resume()
            }
        } onCancel: {
            lock.lock()
            let task = self.task
            lock.unlock()
            task?.cancel()
        }
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        progress(DemoModelDownloadProgress(
            bytesWritten: totalBytesWritten,
            totalBytes: totalBytesExpectedToWrite
        ))
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        let downloadedURL = FileManager.default.temporaryDirectory
            .appending(path: "Juno-\(UUID().uuidString).download")

        do {
            try FileManager.default.moveItem(at: location, to: downloadedURL)
            lock.lock()
            self.downloadedURL = downloadedURL
            lock.unlock()
        } catch {
            lock.lock()
            fileError = error
            lock.unlock()
        }
    }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        didCompleteWithError error: Error?
    ) {
        lock.lock()
        let continuation = self.continuation
        let downloadedURL = self.downloadedURL
        let fileError = self.fileError
        self.continuation = nil
        self.session = nil
        self.task = nil
        lock.unlock()

        session.finishTasksAndInvalidate()

        if let error {
            if let downloadedURL {
                try? FileManager.default.removeItem(at: downloadedURL)
            }
            continuation?.resume(throwing: error)
        } else if let fileError {
            continuation?.resume(throwing: fileError)
        } else if let downloadedURL, let response = task.response {
            continuation?.resume(returning: (downloadedURL, response))
        } else {
            continuation?.resume(throwing: DemoModelError.downloadFailed)
        }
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
