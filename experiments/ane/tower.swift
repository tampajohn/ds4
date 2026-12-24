import CoreAI
import Foundation

let args = CommandLine.arguments
let dir = URL(fileURLWithPath: args[1])
let ple = args[2] == "ple"
let width = ple ? 2048 : 768
let count = ple ? 1 : 29
var functions = [InferenceFunction]()
var models = [AIModel]()
for i in 0..<count {
    let file = ple ? "ple.aimodel" : "image\(i).aimodel"
    let model = try await AIModel(contentsOf: dir.appendingPathComponent(file),
        options: .init(preferredComputeUnitKind: .neuralEngine))
    models.append(model)
    functions.append(try model.loadFunction(named:"main")!)
}
let data = try Data(contentsOf:dir.appendingPathComponent(ple ? "ple.in" : "patches.bin"))
precondition(data.count == 4 * 256 * width)
@MainActor func run() async throws -> NDArray {
    var x = NDArray(shape:[256,width], scalarType:.float16, strides:[width,1])
    x.mutableView(as:Float16.self).withUnsafeMutablePointer { dst,_,_ in
        data.withUnsafeBytes { raw in
            let a = raw.bindMemory(to: Float.self)
            for i in 0..<a.count { dst[i] = Float16(a[i]) }
        }
    }
    for f in functions {
        var out = try await f.run(inputs:["x":x])
        x = out.remove(out.names.first!)!.ndArray!
    }
    return x
}
func save(_ x: borrowing NDArray) throws {
    let v = x.view(as:Float16.self)
    var buf = Data()
    v.withUnsafePointer { p,shape,stride in
        precondition(stride[1] == 1 && shape[0] == (ple ? 256 : 64) && shape[1] == (ple ? 10240 : 2048))
        for i in 0..<shape[0] {
            buf.append(UnsafeRawPointer(p.advanced(by:i*stride[0])).assumingMemoryBound(to:UInt8.self),count:shape[1]*2)
        }
    }
    try buf.write(to:dir.appendingPathComponent(ple ? "ple.out" : "image.out"))
}
let warm = try await run()
try save(warm)
var times = [Double]()
let iterations = args.count > 3 ? Int(args[3])! : (ple ? 100 : 12)
for _ in 0..<iterations {
    let start=DispatchTime.now().uptimeNanoseconds
    let y = try await run()
    withExtendedLifetime(y) {}
    times.append(Double(DispatchTime.now().uptimeNanoseconds-start)/1e6)
}
print(times.sorted()[times.count/2])
