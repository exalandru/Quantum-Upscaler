// swift-tools-version: 6.0
//
// QVU engine — SeedVR2 (video super-resolution) on MLX Swift plus the Hone, stabilise and final stages, for QVU.
// Ground truth: numz/ComfyUI-SeedVR2_VideoUpscaler @ 4490bd1 (PyTorch); the Python worker for the other stages. Parity tests
// compare against frozen goldens ($QVU_GOLDENS).
import PackageDescription

let package = Package(
    name: "SeedVR2MLX",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "SeedVR2MLX", targets: ["SeedVR2MLX"]),
        .library(name: "QVUStages", targets: ["QVUStages"]),
        .library(name: "KandinskyMLX", targets: ["KandinskyMLX"]),
        .library(name: "Imaging", targets: ["Imaging"]),
        .library(name: "ImageStages", targets: ["ImageStages"]),
        .executable(name: "qvu-engine", targets: ["QVUEngine"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", exact: "0.33.0"),
    ],
    targets: [
        .target(
            name: "SeedVR2MLX",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ]
        ),
        // Kandinsky 6.0 VSR 2.0 (diffusers 12d5c7a): K-VAE now; the latent upscaler, DiT and pipeline land in K2..K4.
        // Reuses SeedVR2MLX's WeightStore (safetensors loader that fails on unused keys) and parity helpers.
        .target(
            name: "KandinskyMLX",
            dependencies: [
                "SeedVR2MLX",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
            ]
        ),
        // The non-SeedVR2 stages (Hone, stabilise, final), native ports of the former Python worker.
        // Optimised in debug builds too: the CPU optical flow (DISFlow.swift) is ~20x slower at -Onone, which made the
        // stabiliser parity tests take tens of minutes.
        .target(
            name: "QVUStages",
            dependencies: [
                "SeedVR2MLX",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
            ],
            swiftSettings: [.unsafeFlags(["-O"], .when(configuration: .debug))]
        ),
        // DRCT-L and VOSR 2.0 ports (image super-resolution). Weights are loaded from explicit file URLs through
        // SeedVR2MLX's loadSafetensors (store blobs have no extension).
        .target(
            name: "DRCTMLX",
            dependencies: [
                "SeedVR2MLX",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
            ]
        ),
        .target(
            name: "VOSRMLX",
            dependencies: [
                "SeedVR2MLX",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ]
        ),
        // Still-image file I/O (decode / encode, 16-bit), tile plan and tile blender.
        .target(name: "Imaging", dependencies: [.product(name: "MLX", package: "mlx-swift")]),
        // Image jobs: request protocol, server, model router, the SeedVR2 / DRCT / VOSR image runners and the
        // publish-time `convert drct|vosr` converters.
        .target(
            name: "ImageStages",
            dependencies: ["SeedVR2MLX", "Imaging", "DRCTMLX", "VOSRMLX", "QVUStages", .product(name: "MLX", package: "mlx-swift")]
        ),
        // Test-only helpers (synthetic clips, an independent QuickTime atom reader); not a product.
        .target(name: "MediaTestSupport", dependencies: ["SeedVR2MLX"]),
        // Test-only: MLXTestCase base class (MLX cache limit + clearCache per test); not a product.
        .target(name: "MLXTestSupport", dependencies: [.product(name: "MLX", package: "mlx-swift")]),
        .executableTarget(
            name: "QVUEngine",
            dependencies: ["SeedVR2MLX", "QVUStages", "ImageStages", "Imaging", "DRCTMLX", "VOSRMLX", .product(name: "MLX", package: "mlx-swift")]
        ),
        .testTarget(
            name: "SeedVR2MLXTests",
            dependencies: ["MLXTestSupport", "SeedVR2MLX", "MediaTestSupport", .product(name: "MLX", package: "mlx-swift")],
            exclude: ["Fixtures"]           // key tables, read through #filePath
        ),
        .testTarget(
            name: "KandinskyMLXTests",
            dependencies: ["MLXTestSupport", "KandinskyMLX", "SeedVR2MLX", .product(name: "MLX", package: "mlx-swift")]
        ),
        .testTarget(
            name: "QVUStagesTests",
            dependencies: ["MLXTestSupport", "QVUStages", "SeedVR2MLX", "MediaTestSupport", .product(name: "MLX", package: "mlx-swift")]
        ),
        .testTarget(
            name: "DRCTMLXTests",
            dependencies: ["MLXTestSupport", "DRCTMLX", "SeedVR2MLX", .product(name: "MLX", package: "mlx-swift"), .product(name: "MLXRandom", package: "mlx-swift")]
        ),
        .testTarget(
            name: "VOSRMLXTests",
            dependencies: ["MLXTestSupport", "VOSRMLX", "SeedVR2MLX", .product(name: "MLX", package: "mlx-swift")]
        ),
        .testTarget(name: "ImagingTests", dependencies: ["MLXTestSupport", "Imaging", .product(name: "MLX", package: "mlx-swift")]),
        .testTarget(
            name: "ImageStagesTests",
            dependencies: ["MLXTestSupport", "ImageStages", "Imaging", "SeedVR2MLX", "DRCTMLX", "VOSRMLX", "QVUStages", .product(name: "MLX", package: "mlx-swift")],
            resources: [.copy("Fixtures")]
        ),
    ]
)
