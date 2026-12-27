import CoreAI
import Foundation

// The Rust queue owns the pack during front execution. After collection,
// the DS4 thread owns the scan output and can submit the dependent tail.
private final class Block: @unchecked Sendable {
    let queue = AsyncStream<Int>.makeStream()
    let done = DispatchSemaphore(value: 0)
    var planes: UnsafeMutablePointer<Float>!
    var first = 0
    var planeRows = 1024
    var intervals = [Double](repeating: 0, count: 64)
    var core = 0.0

    func run(_ dir: URL) async throws {
        var models = [AIModel]()
        var fns = [InferenceFunction]()
        var inputs = [NDArray]()
        for (name, width) in [("front",2048), ("tail",6148)] {
            let model = try await AIModel(contentsOf: dir.appendingPathComponent(name+".aimodel"),
                options: .init(preferredComputeUnitKind: .neuralEngine))
            models.append(model)
            let fn = try model.loadFunction(named: "main")!
            fns.append(fn)
            var x = NDArray(shape: [128,width], scalarType: .float16, strides: [width,1])
            x.mutableView(as: Float16.self).withUnsafeMutablePointer { p,_,_ in
                p.initialize(repeating: 0, count: 128*width)
            }
            _ = try await fn.run(inputs: ["x":x])
            inputs.append(x)
        }
        done.signal()
        for await count in queue.stream {
            if count == 0 { break }
            let tail = count < 0
            let index = tail ? 1 : 0
            let a = planes!
            core = 0
            for k in 0..<abs(count) {
                inputs[index].mutableView(as: Float16.self).withUnsafeMutablePointer { p,_,s in
                    for i in 0..<128 {
                        let r = (first+k)*128+i
                        let dst = p+i*s[0]
                        let x = a+r*2048
                        for j in 0..<2048 { dst[j] = Float16(x[j]) }
                        if tail {
                            let y = a+14528*planeRows+r*4096
                            for j in 0..<4096 { dst[2048+j] = Float16(y[j]) }
                            let inj = a+14400*planeRows+r*128
                            for j in 0..<4 { dst[6144+j] = Float16(inj[j]) }
                        }
                    }
                }
                let start = DispatchTime.now().uptimeNanoseconds
                intervals[2*k] = Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) * 1e-9
                var result = try await fns[index].run(inputs: ["x":inputs[index]])
                let y = result.remove(result.names.first!)!.ndArray!
                y.view(as: Float16.self).withUnsafePointer { p,shape,s in
                    precondition(shape[0] == 128 && shape[1] == (tail ? 12292 : 12356) && s[1] == 1)
                    intervals[2*k+1] = Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) * 1e-9
                    core += Double(DispatchTime.now().uptimeNanoseconds - start) * 1e-9
                    for i in 0..<128 {
                        let r = (first+k)*128+i
                        let src = p+i*s[0]
                        func store(_ plane: Int, _ width: Int, _ first: Int) {
                            let dst = a+plane*planeRows+r*width
                            for j in 0..<width { dst[j] = Float(src[first+j]) }
                        }
                        if tail {
                            store(18624,8192,0)
                            store(26816,2048,8192)
                            store(28864,2048,10240)
                        } else {
                            store(2048,8192,0)
                            store(10240,4096,8192)
                            store(14336,32,12288)
                            store(14368,32,12320)
                        }
                        // Metal sums 32 partial vectors. The other 31 stay zero.
                        let inj = a+14400*planeRows+r*128
                        for j in 0..<4 { inj[j] = Float(src[(tail ? 12288 : 12352)+j]) }
                    }
                }
            }
            done.signal()
        }
        withExtendedLifetime(models) {}
        done.signal()
    }
}
private let block = Block()
@_cdecl("live_open")
public func liveOpen(_ path: UnsafePointer<CChar>) {
    blockOpen(path, 1024)
}
@_cdecl("block_open")
public func blockOpen(_ path: UnsafePointer<CChar>, _ rows: UInt32) {
    precondition(rows == 1024 || rows == 2048 || rows == 4096)
    block.planeRows = Int(rows)
    let url = URL(fileURLWithPath: String(cString: path))
    Task.detached {
        do { try await block.run(url) }
        catch { fatalError("Core AI block failed: \(error)") }
    }
    block.done.wait()
}
@_cdecl("live_project")
public func liveProject(_ n: Int32, _ data: UnsafeMutablePointer<Float>) -> Double {
    precondition(abs(Int(n)) <= block.planeRows / 128)
    block.first = 0
    block.planes = data
    block.queue.continuation.yield(Int(n))
    block.done.wait()
    return block.core
}

// Exactly one outstanding tail. The caller keeps its rows immutable until
// collection and can use the other rows for a separate Metal batch.
@_cdecl("pipe_start")
public func pipeStart(_ first: Int32, _ count: Int32, _ data: UnsafeMutablePointer<Float>) {
    precondition(first >= 0 && count > 0 && first + count <= block.planeRows / 128)
    block.first = Int(first)
    block.planes = data
    block.queue.continuation.yield(-Int(count))
}
@_cdecl("pipe_join")
public func pipeJoin() -> Double {
    block.done.wait()
    return block.core
}
@_cdecl("pipe_wait")
public func pipeWait(_ times: UnsafeMutablePointer<Double>) -> Double {
    block.done.wait()
    block.intervals.withUnsafeBufferPointer { times.update(from: $0.baseAddress!, count: 16) }
    return block.core
}
