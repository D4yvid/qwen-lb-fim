import Foundation

/// The error of a test that needs a fixture file that does not exist.
public struct MissingFixture: Error, CustomStringConvertible {
    public let name: String
    public var description: String {
        "missing fixture \(name): run uv run python runner/fixtures/make_fixtures.py"
    }
}

/// Paths to the generated test fixtures in `runner/Tests/Fixtures/generated/`.
public enum Fixtures {
    /// The folder of the generated fixtures.
    public static let root: URL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()  // TestSupport
        .deletingLastPathComponent()  // Sources
        .deletingLastPathComponent()  // runner
        .appendingPathComponent("Tests/Fixtures/generated", isDirectory: true)

    /// Returns the URL of a generated fixture. Throws `MissingFixture` when the file does not exist.
    public static func url(_ relative: String) throws -> URL {
        let url = root.appendingPathComponent(relative)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw MissingFixture(name: relative)
        }
        return url
    }
}
