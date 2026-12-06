import MLX
import XCTest

/// Base class for every test class in the MLX test targets.
///
/// Without a cache limit MLX keeps every freed buffer, so a test run's physical footprint grows without bound
/// (measured: the VAE tests were killed by the footprint guard at 25, 42 and 61 GB). This caps the buffer cache
/// before the first test of each class (default 2 GB, env `QVU_TEST_MLX_CACHE_GB`) and clears it after every test.
open class MLXTestCase: XCTestCase {
    public static var cacheLimitBytes: Int {
        let gb = Double(ProcessInfo.processInfo.environment["QVU_TEST_MLX_CACHE_GB"] ?? "") ?? 2.0
        return Int(gb * 1024 * 1024 * 1024)
    }

    override open class func setUp() {
        super.setUp()
        Memory.cacheLimit = cacheLimitBytes
    }

    override open func tearDown() {
        Memory.clearCache()
        super.tearDown()
    }
}
