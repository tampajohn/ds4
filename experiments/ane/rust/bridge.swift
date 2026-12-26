import CoreAI
import Foundation

// One producer, one persistent async consumer. The semaphores transfer
// ownership of the request fields and buffers across the Swift runtime.
private final class Gate: @unchecked Sendable {
    let requests = AsyncStream<Int>.makeStream()
    let done = DispatchSemaphore(value: 0)
    var index = 0
    var convert = false
    var input: UnsafeRawPointer!
    var output: UnsafeMutablePointer<Float>!
    var runtime = 0.0

    func serve(_ dir: URL) async throws {
        var models = [AIModel]()
        var functions = [InferenceFunction]()
        var x = NDArray(shape: [128,2048], scalarType: .float16, strides: [2048,1])
        for i in 0..<40 where i % 4 != 3 {
            let model = try await AIModel(contentsOf: dir.appendingPathComponent("\(i).aimodel"),
                options: .init(preferredComputeUnitKind: .neuralEngine))
            models.append(model)
            functions.append(try model.loadFunction(named: "main")!)
        }
        done.signal()
        for await _ in requests.stream {
            if index < 0 { break }
            x.mutableView(as: Float16.self).withUnsafeMutablePointer { p,_,_ in
                if convert {
                    let src = input.assumingMemoryBound(to: Float.self)
                    for j in 0..<262144 { p[j] = Float16(src[j]) }
                } else {
                    p.update(from: input.assumingMemoryBound(to: Float16.self), count: 262144)
                }
            }
            let start = DispatchTime.now().uptimeNanoseconds
            var result = try await functions[index].run(inputs:["x":x])
            let y = result.remove(result.names.first!)!.ndArray!
            y.view(as: Float16.self).withUnsafePointer { p,shape,s in
                precondition(shape[0] == 128 && shape[1] == 4096 && s[1] == 1)
                runtime = Double(DispatchTime.now().uptimeNanoseconds - start) * 1e-9
                let dst = output!
                if convert {
                    for i in 0..<128 {
                        for j in 0..<4096 { dst[i*4096+j] = Float(p[i*s[0]+j]) }
                    }
                } else {
                    for i in 0..<128 {
                        convertRow(p+i*s[0], dst+i*4096)
                    }
                }
            }
            done.signal()
        }
        withExtendedLifetime(models) {}
        done.signal()
    }
}

// Contiguous loop with disjoint source and destination.
private func convertRow(_ src: UnsafePointer<Float16>, _ dst: UnsafeMutablePointer<Float>) {
    for j in 0..<4096 { dst[j] = Float(src[j]) }
}
private let gate = Gate()
@_cdecl("gate_init")
public func gateInit(_ path: UnsafePointer<CChar>) {
    let dir = URL(fileURLWithPath: String(cString: path))
    Task.detached { try! await gate.serve(dir) }
    gate.done.wait()
}
@_cdecl("gate_start")
public func gateStart(_ index: Int32, _ convert: Int32, _ input: UnsafeRawPointer, _ output: UnsafeMutablePointer<Float>) {
    gate.index = Int(index)
    gate.convert = convert != 0
    gate.input = input
    gate.output = output
    gate.requests.continuation.yield(0)
}
@_cdecl("gate_wait")
public func gateWait() -> Double {
    gate.done.wait()
    return gate.runtime
}
