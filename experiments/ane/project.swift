import Foundation
import CoreAI

// One fixed-size FP32 batch per request, returned in tensor-major order.
let args = CommandLine.arguments
let batch = Int(args[2])!
let cols = Int(args[3])!
let widths = args[4].split(separator:",").map { Int($0)! }
let input = FileHandle.standardInput
let output = FileHandle.standardOutput
let model = try await AIModel(contentsOf: URL(fileURLWithPath: args[1]),
    options: .init(preferredComputeUnitKind: args.last == "gpu" ? .gpu : .neuralEngine))
let head = try model.loadFunction(named: "main")!
let bytes = batch * cols * 4
var x = NDArray(shape: [batch,cols], scalarType: .float16, strides: [cols,1])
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
    var y = [Float](repeating:0,count:batch * widths.reduce(0,+))
    v.withUnsafePointer { ptr,shape,stride in
        precondition(shape.count == 2 && shape[0] == batch && shape[1] == widths.reduce(0,+))
        var start = 0
        for width in widths {
            for i in 0..<batch {
                for j in 0..<width {
                    y[start*batch+i*width+j] = Float(ptr[i*stride[0]+(start+j)*stride[1]])
                }
            }
            start += width
        }
    }
    try y.withUnsafeBytes { try output.write(contentsOf: $0) }
}
