import Foundation
import CoreAI

func now() -> Double {
    var t = timespec()
    clock_gettime(CLOCK_MONOTONIC, &t)
    return Double(t.tv_sec) + Double(t.tv_nsec) * 1e-9
}
let args = CommandLine.arguments
let dir = URL(fileURLWithPath: args[1])
let base = mmap(nil, 24 << 20, PROT_READ | PROT_WRITE, MAP_SHARED, Int32(args[2])!, 0)!
precondition(base != MAP_FAILED)
let a = base.assumingMemoryBound(to: Float.self)
let expert = args.count > 3
let rows = expert ? 512 : 128
let cols = expert ? 2048 : 4096
let radix = expert ? 2 : 8
var functions = [InferenceFunction]()
var models = [AIModel]()
var x = NDArray(shape: [rows,2048], scalarType: .float16, strides: [2048,1])
x.mutableView(as: Float16.self).withUnsafeMutablePointer { p,_,_ in
    p.initialize(repeating: 0, count: (rows*2048))
}
for i in 0..<40 where expert || i % 4 != 3 {
    let model = try await AIModel(contentsOf: dir.appendingPathComponent("\(i).aimodel"),
                                 options: .init(preferredComputeUnitKind: .neuralEngine))
    models.append(model)
    let fn = try model.loadFunction(named: "main")!
    functions.append(fn)
    _ = try await fn.run(inputs:["x":x])
}
try FileHandle.standardOutput.write(contentsOf: Data([UInt8(functions.count)]))
while let msg = try FileHandle.standardInput.read(upToCount:1), let code = msg.first {
    let begin = now()
    let index = Int(code)/radix, count = Int(code)%radix + 1
    var run = 0.0
    for k in 0..<count {
        x.mutableView(as: Float16.self).withUnsafeMutablePointer { p,_,_ in
            for j in 0..<(rows*2048) { p[j] = Float16(a[k*(rows*2048)+j]) }
        }
        let start = now()
        var result = try await functions[index].run(inputs:["x":x])
        let y = result.remove(result.names.first!)!.ndArray!
        y.view(as: Float16.self).withUnsafePointer { p,shape,s in
            precondition(shape[0] == rows && shape[1] == cols && s[1] == 1)
            run += now()-start
            for i in 0..<rows {
                let r = 2097152 + (k*rows+i)*cols
                for j in 0..<cols { a[r+j] = Float(p[i*s[0]+j]) }
            }
        }
    }
    try [begin, now(), run].withUnsafeBytes { try FileHandle.standardOutput.write(contentsOf:$0) }
}
