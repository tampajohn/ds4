import CoreAI
import Foundation

func now() -> Double {
    var t = timespec()
    clock_gettime(CLOCK_MONOTONIC, &t)
    return Double(t.tv_sec) + Double(t.tv_nsec) * 1e-9
}

// Shared FP32 embedding, key and value planes. The producer waits for the
// completion stamps before consuming outputs or submitting another pack.
let args = CommandLine.arguments
let base = mmap(nil, 48 << 20, PROT_READ | PROT_WRITE, MAP_SHARED, Int32(args[2])!, 0)!
precondition(base != MAP_FAILED)
let a = base.assumingMemoryBound(to: Float.self)
let model = try await AIModel(contentsOf: URL(fileURLWithPath: args[1]),
                             options: .init(preferredComputeUnitKind: .neuralEngine))
let forward = try model.loadFunction(named: "main")!
var x = NDArray(shape: [128,2048], scalarType: .float16, strides: [2048,1])
while let msg = try FileHandle.standardInput.read(upToCount: 1), let n = msg.first {
    precondition((1...8).contains(n))
    let begin = now()
    var compute = 0.0
    for k in 0..<Int(n) {
        x.mutableView(as: Float16.self).withUnsafeMutablePointer { p,_,_ in
            for j in 0..<262144 { p[j] = Float16(a[k*262144+j]) }
        }
        let start = now()
        var result = try await forward.run(inputs: ["x": x])
        let y = result.remove(result.names.first!)!.ndArray!
        y.view(as: Float16.self).withUnsafePointer { p,shape,s in
            precondition(shape[0] == 128 && shape[1] == 10240 && s[1] == 1)
            compute += now() - start
            for i in 0..<128 {
                let r = k*128+i
                for j in 0..<8192 { a[2097152+r*8192+j] = Float(p[i*s[0]+j]) }
                for j in 0..<2048 { a[10485760+r*2048+j] = Float(p[i*s[0]+8192+j]) }
            }
        }
    }
    try [begin, now(), compute].withUnsafeBytes { try FileHandle.standardOutput.write(contentsOf:$0) }
}
