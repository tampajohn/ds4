import Foundation
import CoreAI

// Each message carries one packed batch of DS4's FP32 mixed states.
// Return only proposed token IDs. Verification is always done by the trunk.
let args = CommandLine.arguments
let batch = Int(args[2])!
let rows = Int(args[3])!
let input = FileHandle.standardInput
let output = FileHandle.standardOutput
let model = try await AIModel(contentsOf: URL(fileURLWithPath: args[1]),
    options: .init(preferredComputeUnitKind: .neuralEngine))
let head = try model.loadFunction(named: "main")!
let bytes = batch * 2048 * 4
var x = NDArray(shape: [batch,2048], scalarType: .float16, strides: [2048,1])
while true {
    var data = Data()
    while data.count < bytes {
        guard let d = try input.read(upToCount: bytes-data.count), !d.isEmpty else {
            exit(data.isEmpty ? 0 : 1)
        }
        data.append(d)
    }
    x.mutableView(as: Float16.self).withUnsafeMutablePointer { dst,_,_ in
        data.withUnsafeBytes { buf in
            let src = buf.bindMemory(to: Float.self)
            for i in 0..<src.count { dst[i] = Float16(src[i]) }
        }
    }
    var result = try await head.run(inputs: ["x":x])
    let out = result.remove(result.names.first!)!.ndArray!
    let v = out.view(as: Float16.self)
    var ids = [Int32](repeating: -1, count: batch)
    v.withUnsafePointer { ptr, shape, stride in
        precondition(shape.count == 3 && shape[0] == batch && shape[1] == rows/128 && shape[2] == 2)
        for i in 0..<batch {
            var best = -Float16.infinity
            for j in 0..<(rows/128) {
                let p = i * stride[0] + j * stride[1]
                let value = ptr[p]
                let id = ptr[p + stride[2]]
                guard value.isFinite && id >= 0 && id < 128 && id.rounded() == id else {
                    ids[i] = -1
                    break
                }
                if value > best {
                    best = value
                    ids[i] = Int32(j * 128 + Int(id))
                }
            }
        }
    }
    try ids.withUnsafeBytes { try output.write(contentsOf: $0) }
}
