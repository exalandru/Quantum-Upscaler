import Foundation
import Imaging

extension ImageFile {
    /// (width, height) of an image file as `ImageFile.read` would deliver them.
    static func readSize(_ path: String) throws -> (Int, Int) {
        let d = try ImageFile.read(URL(fileURLWithPath: path))
        return (d.width, d.height)
    }
}
