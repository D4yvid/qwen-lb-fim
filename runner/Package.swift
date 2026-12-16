// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "lbfim-runner",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "lbfim-server", targets: ["lbfim-server"]),
        .executable(name: "lbfim-bench", targets: ["lbfim-bench"]),
    ],
    dependencies: [
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.0.0"),
        .package(url: "https://github.com/ChimeHQ/SwiftTreeSitter", from: "0.25.0"),
        .package(url: "https://github.com/tree-sitter/tree-sitter-c", from: "0.23.0"),
        .package(url: "https://github.com/tree-sitter/tree-sitter-typescript", from: "0.23.2"),
    ],
    targets: [
        .target(name: "Core"),
        .target(name: "LBF", dependencies: ["Core"]),
        .target(name: "Runner", dependencies: ["LBF", "Core"], resources: [.copy("Metal")]),
        .target(name: "Prompt", dependencies: ["Core", .product(name: "Tokenizers", package: "swift-transformers")]),
        .target(name: "Context", dependencies: ["Prompt"]),
        .target(name: "Rules", dependencies: [
            "Prompt",
            .product(name: "SwiftTreeSitter", package: "SwiftTreeSitter"),
            .product(name: "TreeSitterC", package: "tree-sitter-c"),
            .product(name: "TreeSitterTypeScript", package: "tree-sitter-typescript"),
        ]),
        .target(name: "Server", dependencies: ["Runner", "Prompt", "Context", "Rules"]),
        .target(name: "TestSupport", dependencies: ["Core", "LBF", "Runner", "Prompt", "Rules"]),
        .executableTarget(name: "lbfim-server", dependencies: ["Server", "Runner", "Prompt", "LBF"]),
        .executableTarget(name: "lbfim-bench", dependencies: ["Runner", "Prompt", "LBF"]),
        .testTarget(name: "LBFTests", dependencies: ["LBF", "Core", "TestSupport"]),
        .testTarget(name: "PromptTests", dependencies: ["Prompt", "TestSupport"]),
        .testTarget(name: "RunnerTests", dependencies: ["Runner", "Prompt", "TestSupport"]),
        .testTarget(name: "ServerTests", dependencies: ["Server", "Core", "Prompt", "Runner", "TestSupport"]),
        .testTarget(name: "ContextTests", dependencies: ["Context", "TestSupport"]),
        .testTarget(name: "RulesTests", dependencies: ["Rules", "TestSupport"]),
    ],
    swiftLanguageModes: [.v5]
)
