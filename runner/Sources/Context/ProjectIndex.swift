import Core
import Foundation

/// The model-language files of one project, relative to its root, in path order.
public struct ProjectListing: Equatable, Sendable {
    /// A new number for each finished walk. Caches use it as a key.
    public let version: Int
    public let files: [String]
    /// False when the walk stopped at its visit limit, so files can be missing.
    public let complete: Bool
    let set: Set<String>

    init(version: Int, files: [String], complete: Bool) {
        self.version = version
        self.files = files.sorted()
        self.complete = complete
        set = Set(self.files)
    }
}

/// The result of a project walk.
public struct WalkResult: Equatable, Sendable {
    public var files: [String]
    /// False when the walk stopped at its visit limit.
    public var complete: Bool

    public init(files: [String], complete: Bool = true) {
        self.files = files
        self.complete = complete
    }
}

/// The root path without a final `/`. The root `/` stays `/`.
public func normalizedRoot(_ root: String) -> String {
    var r = Substring(root)
    while r.count > 1 && r.hasSuffix("/") { r = r.dropLast() }
    return String(r)
}

/// The root path with one final `/`: the prefix of the absolute paths in the root.
public func rootPrefix(_ root: String) -> String {
    let r = normalizedRoot(root)
    return r == "/" ? r : r + "/"
}

/// True when a path relative to a root is in a folder that a walk skips.
func inSkippedFolder(_ rel: String) -> Bool {
    rel.split(separator: "/").dropLast().contains { $0.hasPrefix(".") || skippedFolders.contains(String($0)) }
}

/// The folder names that a project walk does not enter. Hidden folders are skipped too.
private let skippedFolders: Set<String> = ["node_modules", "build", "dist", "target", "vendor"]

/// The model-language files under `root`, relative to it, in path order.
///
/// The walk skips hidden folders (`.git`, `.build`) and the folders in `skippedFolders`. It stops
/// after `maxVisited` entries (files and folders), so a huge folder cannot make it slow.
public func walkProject(root: String, maxVisited: Int = 50_000) -> WalkResult {
    guard let e = FileManager.default.enumerator(atPath: root) else { return WalkResult(files: []) }
    var files: [String] = []
    var visited = 0
    var complete = true
    while let rel = e.nextObject() as? String {
        if visited == maxVisited {
            complete = false
            break
        }
        visited += 1
        let name = basename(rel)
        if (e.fileAttributes?[.type] as? FileAttributeType) == .typeDirectory {
            if name.hasPrefix(".") || skippedFolders.contains(name) { e.skipDescendants() }
            continue
        }
        if fileLang(rel) != nil { files.append(rel) }
    }
    return WalkResult(files: files.sorted(), complete: complete)
}

/// The file listings of the projects, made in the background.
///
/// A reader never waits for a walk: `listing` gives the last finished listing, or nil. One walk
/// runs at a time for each root. A listing that is older than `lifetime` seconds starts a new
/// walk when it is read with `refresh: true`. A `buffer` message for a new file can start one too
/// (`noteFile`), at most once for each root in `noteInterval` seconds. Roots are normalized
/// (`normalizedRoot`). The class is thread safe.
public final class ProjectIndex: @unchecked Sendable {
    public typealias Walker = @Sendable (String) -> WalkResult

    /// The index that the server shares between its connections.
    public static let shared = ProjectIndex()

    private let walker: Walker
    private let lifetime: TimeInterval
    private let noteInterval: TimeInterval
    /// The time of the last walk that `noteFile` started, for each root.
    private var noteWalks: [String: Date] = [:]
    private let lock = NSLock()
    private var listings: [String: (time: Date, listing: ProjectListing)] = [:]
    private var walks: [String: Task<Void, Never>] = [:]
    private var nextVersion = 1

    public init(walker: @escaping Walker = { walkProject(root: $0) }, lifetime: TimeInterval = 30,
                noteInterval: TimeInterval = 30) {
        self.walker = walker
        self.lifetime = lifetime
        self.noteInterval = noteInterval
    }

    /// The last finished listing of `root`, or nil when no walk has ended yet. With `refresh`, a
    /// missing or old listing starts a walk in the background. The call does not wait for it.
    public func listing(root: String, refresh: Bool) -> ProjectListing? {
        let root = normalizedRoot(root)
        lock.lock()
        let entry = listings[root]
        lock.unlock()
        if refresh, entry.map({ Date().timeIntervalSince($0.time) >= lifetime }) ?? true {
            self.refresh(root: root)
        }
        return entry?.listing
    }

    /// Starts a walk of `root`, or gives the walk that runs now. Tests wait for its task.
    @discardableResult
    public func refresh(root: String) -> Task<Void, Never> {
        let root = normalizedRoot(root)
        lock.lock()
        defer { lock.unlock() }
        if let running = walks[root] { return running }
        return startWalk(root)
    }

    /// Starts a walk when `path` is a new model-language file of a project that has a listing.
    ///
    /// No walk starts for a path in a skipped folder (a walk never lists it), for a listing that
    /// stopped at its visit limit, or when this call started a walk of the same root less than
    /// `noteInterval` seconds ago. Thus a file that no walk lists (for example, a new file that
    /// is not saved) cannot start a walk for each `buffer` message.
    public func noteFile(_ path: String) {
        guard fileLang(path) != nil else { return }
        lock.lock()
        defer { lock.unlock() }
        guard let root = listings.keys.filter({ path.hasPrefix(rootPrefix($0)) }).max(by: { $0.count < $1.count }),
              let listing = listings[root]?.listing, listing.complete else { return }
        let rel = String(path.dropFirst(rootPrefix(root).count))
        if listing.set.contains(rel) || inSkippedFolder(rel) || walks[root] != nil { return }
        if let last = noteWalks[root], Date().timeIntervalSince(last) < noteInterval { return }
        noteWalks[root] = Date()
        startWalk(root)
    }

    /// Starts a walk of `root`. The caller holds the lock.
    @discardableResult
    private func startWalk(_ root: String) -> Task<Void, Never> {
        let walker = self.walker
        let task = Task.detached(priority: .utility) { [self] in
            finish(root: root, result: walker(root))
        }
        walks[root] = task
        return task
    }

    private func finish(root: String, result: WalkResult) {
        lock.lock()
        listings[root] = (Date(), ProjectListing(version: nextVersion, files: result.files, complete: result.complete))
        nextVersion += 1
        walks[root] = nil
        lock.unlock()
    }
}
