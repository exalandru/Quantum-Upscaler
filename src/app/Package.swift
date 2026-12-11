// swift-tools-version: 6.0
import PackageDescription

// SwiftPM executable + library, same layout as the menubar app package of the suite: QUCore holds everything testable without a
// window (models, pipeline maths, queue, job store, engine runner); QU is SwiftUI views only; QUCLI is a headless
// driver of the same queue (used for end-to-end verification and overnight scripting).
// Swift 6 language mode (the tools-version default): the queue is a main-actor object plus a couple of helper threads whose
// shared state sits behind locks (OSAllocatedUnfairLock / NSLock in synchronous helpers).
let package = Package(
    name: "QU",
    platforms: [.macOS(.v14)],
    dependencies: [
        // The shared model store client and the in-app Models sheet (AppModels, ModelsSheet); Upscaler is an app of the suite. Consumed by path in development.
        .package(path: "../../../QuantumKit"),
    ],
    targets: [
        // Resources: the SeedVR2 positive text embedding (bf16 safetensors, Apache-2.0), quantum-requirements.json and the third-party notice. The app bundle carries
        // them in Contents/Resources (Makefile); SwiftPM builds (tests, swift run) read them from the resource bundle.
        .target(name: "QUCore", dependencies: [.product(name: "QuantumStore", package: "QuantumKit"), .product(name: "QuantumModels", package: "QuantumKit")], path: "Sources/QUCore", resources: [.copy("Resources")]),
        .executableTarget(name: "QU", dependencies: ["QUCore", .product(name: "QuantumModels", package: "QuantumKit"), .product(name: "QuantumUI", package: "QuantumKit"), .product(name: "QuantumUpdates", package: "QuantumKit")], path: "Sources/QU"),
        .executableTarget(name: "QUCLI", dependencies: ["QUCore"], path: "Sources/QUCLI"),
        .testTarget(name: "QUCoreTests", dependencies: ["QUCore", .product(name: "QuantumStore", package: "QuantumKit"), .product(name: "QuantumModels", package: "QuantumKit")], path: "Tests/QUCoreTests"),
    ]
)
