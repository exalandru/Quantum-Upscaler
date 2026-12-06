import Cmlx
import Foundation
import MLX

/// Loads a safetensors file as name -> array, whatever the file is called.
///
/// `MLX.loadArrays(url:)` picks the format from `url.pathExtension` and rejects anything but `.safetensors`, but QuantumStore
/// blobs are named by their SHA-256 (`blobs/sha256/<2>/<64>`, no extension). This calls the same C entry point
/// (`mlx_load_safetensors`) directly, so the path extension is irrelevant. Arrays are lazy, as with `MLX.loadArrays`.
public func loadSafetensors(_ url: URL) throws -> [String: MLXArray] {
    precondition(url.isFileURL)
    let path = url.path(percentEncoded: false)

    var arrays = mlx_map_string_to_array_new()
    var metadata = mlx_map_string_to_string_new()
    defer {
        mlx_map_string_to_array_free(arrays)
        mlx_map_string_to_string_free(metadata)
    }
    _ = try withError {
        mlx_load_safetensors(&arrays, &metadata, path, StreamOrDevice.cpu.ctx)
    }

    var out = [String: MLXArray]()
    let iterator = mlx_map_string_to_array_iterator_new(arrays)
    defer { mlx_map_string_to_array_iterator_free(iterator) }
    var key: UnsafePointer<CChar>?
    var value = mlx_array_new()
    defer { mlx_array_free(value) }
    while mlx_map_string_to_array_iterator_next(&key, &value, iterator) == 0 {
        guard let key else { continue }
        var owned = mlx_array_new()
        mlx_array_set(&owned, value)
        out[String(cString: key)] = MLXArray(owned)
    }
    return out
}
