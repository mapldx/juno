import Foundation

enum RecentModels {
    private static let key = "recent-model-bookmarks"
    private static let limit = 5

    static func load() -> [URL] {
        let bookmarks = UserDefaults.standard.array(forKey: key) as? [Data] ?? []
        return bookmarks.compactMap { bookmark in
            var stale = false
            return try? URL(
                resolvingBookmarkData: bookmark,
                options: .withSecurityScope,
                relativeTo: nil,
                bookmarkDataIsStale: &stale
            )
        }
    }

    static func remember(_ url: URL) -> [URL] {
        let urls = [url] + load().filter {
            $0.standardizedFileURL != url.standardizedFileURL
        }
        let recent = Array(urls.prefix(limit))
        let bookmarks = recent.compactMap {
            try? $0.bookmarkData(
                options: .withSecurityScope,
                includingResourceValuesForKeys: nil,
                relativeTo: nil
            )
        }
        UserDefaults.standard.set(bookmarks, forKey: key)
        return recent
    }
}
