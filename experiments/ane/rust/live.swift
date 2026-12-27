import CoreAI
import Foundation

// The calling Rust thread owns each pack until the async job signals done.
private final class Projector: @unchecked Sendable {
    let queue = AsyncStream<Int>.makeStream()
    let done = DispatchSemaphore(value: 0)
    var planes: UnsafeMutablePointer<Float>!
    var core = 0.0

    func run(_ url: URL) async throws {
        let model = try await AIModel(contentsOf: url,
            options: .init(preferredComputeUnitKind: .neuralEngine))
        let forward = try model.loadFunction(named: "main")!
        var x = NDArray(shape: [128,2048], scalarType: .float16, strides: [2048,1])
        x.mutableView(as: Float16.self).withUnsafeMutablePointer { p,_,_ in
            p.initialize(repeating: 0, count: 262144)
        }
        _ = try await forward.run(inputs: ["x": x])
        done.signal()
        for await n in queue.stream {
            if n == 0 { break }
            let a = planes!
            core = 0
            for k in 0..<n {
                x.mutableView(as: Float16.self).withUnsafeMutablePointer { p,_,_ in
                    let src = a + k*262144
                    for i in 0..<262144 { p[i] = Float16(src[i]) }
                }
                let start = DispatchTime.now().uptimeNanoseconds
                var result = try await forward.run(inputs: ["x": x])
                let y = result.remove(result.names.first!)!.ndArray!
                y.view(as: Float16.self).withUnsafePointer { p,shape,s in
                    precondition(shape[0] == 128 && shape[1] == 10240 && s[1] == 1)
                    core += Double(DispatchTime.now().uptimeNanoseconds - start) * 1e-9
                    for i in 0..<128 {
                        let src = p + i*s[0]
                        let key = a + 2097152 + (128*k+i)*8192
                        let val = a + 10485760 + (128*k+i)*2048
                        for j in 0..<8192 { key[j] = Float(src[j]) }
                        for j in 0..<2048 { val[j] = Float(src[8192+j]) }
                    }
                }
            }
            done.signal()
        }
        withExtendedLifetime(model) {}
        done.signal()
    }
}
private let projector = Projector()
@_cdecl("live_open")
public func liveOpen(_ path: UnsafePointer<CChar>) {
    let url = URL(fileURLWithPath: String(cString: path))
    Task.detached { try! await projector.run(url) }
    projector.done.wait()
}
@_cdecl("live_project")
public func liveProject(_ n: Int32, _ data: UnsafeMutablePointer<Float>) -> Double {
    projector.planes = data
    projector.queue.continuation.yield(Int(n))
    projector.done.wait()
    return projector.core
}
