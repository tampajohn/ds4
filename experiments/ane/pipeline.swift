import CoreAI
import Foundation

let args = CommandLine.arguments
let dir = URL(fileURLWithPath: args[1])
let batch = Int(args[2])!
let slotBytes = 8 * 1024 * 1024
let map = mmap(nil, 2 * slotBytes, PROT_READ, MAP_SHARED, Int32(args[3])!, 0)!
precondition(map != MAP_FAILED && [4, 8, 16].contains(batch))
let names = ["pre", "att", "route", "post", "draft-16"] + (0..<16).map { "bank\($0*16)" }
var functions = [InferenceFunction]()
var models = [AIModel]()
for name in names {
  let model = try await AIModel(
    contentsOf: dir.appendingPathComponent(name + ".aimodel"),
    options: .init(preferredComputeUnitKind: .neuralEngine))
  models.append(model)
  functions.append(try model.loadFunction(named: "main")!)
}
func array(_ n: Int, _ m: Int) -> NDArray {
  NDArray(shape: [n, m], scalarType: .float16, strides: [m, 1])
}
func packed(_ a: borrowing NDArray, _ n: Int, _ m: Int) -> [Float16] {
  var y = [Float16](repeating: 0, count: n * m)
  a.view(as: Float16.self).withUnsafePointer { p, s, t in
    precondition(s[0] == n && s[1] == m && t[1] == 1)
    y.withUnsafeMutableBufferPointer { b in
      for i in 0..<n { b.baseAddress!.advanced(by: i * m).update(from: p + i * t[0], count: m) }
    }
  }
  return y
}
func fill(_ x: inout NDArray, _ data: [Float16], _ width: Int, _ offset: Int) {
  x.mutableView(as: Float16.self).withUnsafeMutablePointer { p, s, t in
    data.withUnsafeBufferPointer { a in
      for i in 0..<s[0] {
        (p + i * t[0]).update(from: a.baseAddress! + i * width + offset, count: s[1])
      }
    }
  }
}
var kv0 = NDArray(shape: [16, 192, 1024], scalarType: .float16, strides: [192 * 1024, 1024, 1])
var kv1 = NDArray(shape: [16, 192, 1024], scalarType: .float16, strides: [192 * 1024, 1024, 1])
let seedANE = ProcessInfo.processInfo.environment["DS4_ANE_SEED"] != nil
let gate = ProcessInfo.processInfo.environment["DS4_DRAFT_MARGIN"] != nil
let skip = ProcessInfo.processInfo.environment["DS4_SKIP_BANKS"] != nil
let stats = ProcessInfo.processInfo.environment["DS4_BANK_STATS"] != nil
var activeBanks = 0
var measured = 0
var bankTime = 0.0
var prefixTime = 0.0
var outputTime = 0.0
let input = FileHandle.standardInput
let output = FileHandle.standardOutput
@MainActor func infer(_ slot: Int, _ cache: inout NDArray) async throws -> [Int32] {
  let start = now()
  let base = map.advanced(by: slot * slotBytes)
  let meta = base.assumingMemoryBound(to: Int32.self)
  let src = base.advanced(by: 4096).assumingMemoryBound(to: Float.self)
  let seed = base.advanced(by: 2 * 1024 * 1024).assumingMemoryBound(to: Float16.self)
  var x = array(32, 10304)
  x.mutableView(as: Float16.self).withUnsafeMutablePointer { p, _, _ in
    for i in 0..<(32 * 10304) { p[i] = Float16(src[i]) }
  }
  var pre = try await functions[0].run(inputs: ["x": x])
  let states = packed(pre.remove(pre.names.first!)!.ndArray!, 32, 17412)
  var chosen = [Float16](repeating: 0, count: 16 * 17412)
  var mask = array(16, 192)
  cache.mutableView(as: Float16.self).withUnsafeMutablePointer { p, _, _ in
    mask.mutableView(as: Float16.self).withUnsafeMutablePointer { m, _, _ in
      for i in 0..<16 {
        let pos = Int(meta[i * 2])
        let n = Int(meta[i * 2 + 1])
        precondition(pos >= 0 && n >= 0 && n <= 2 && pos + n <= 192)
        if (pos == 128 && !seedANE) || n == 0 {
          for t in 0..<192 {
            let row = p + (i * 192 + t) * 1024
            if t < 128 && n > 0 {
              let k = seed + i * 131072 + t * 512
              row.update(from: k, count: 512)
              (row + 512).update(from: k + 65536, count: 512)
            } else {
              row.update(repeating: 0, count: 1024)
            }
          }
        }
        for t in 0..<192 { m[i * 192 + t] = t < pos + n ? 0 : -60000 }
        states.withUnsafeBufferPointer { a in
          for j in 0..<n {
            let r = a.baseAddress! + (2 * i + j) * 17412
            (p + (i * 192 + pos + j) * 1024).update(from: r + 16388, count: 1024)
            if j + 1 == n {
              chosen.withUnsafeMutableBufferPointer { b in
                (b.baseAddress! + i * 17412).update(from: r, count: 17412)
              }
            }
          }
        }
      }
    }
  }
  var q = array(16, 4096)
  var last = array(16, 17412)
  fill(&q, chosen, 17412, 8196)
  fill(&last, chosen, 17412, 0)
  var att = try await functions[1].run(inputs: ["q": q, "kv": cache, "mask": mask])
  let o = att.remove(att.names.first!)!.ndArray!
  var route = try await functions[2].run(inputs: ["x": last, "o": o])
  let r = packed(route.remove(route.names.first!)!.ndArray!, 16, 12548)
  var z = array(16, 4352)
  var residual = array(16, 8196)
  fill(&z, r, 12548, 0)
  fill(&residual, r, 12548, 4352)
  let middle = now()
  let record = stats && meta[0] >= 130
  var active: UInt16 = 0
  if skip || record {
    // A masked bank contributes exactly zero for all live rows.
    for i in 0..<batch {
      let b = i * 12548 + 2048
      for expert in 0..<256 where r[b + expert] != 0 {
        active |= UInt16(1) << (expert / 16)
      }
    }
  }
  for (bank, f) in functions.dropFirst(5).enumerated() {
    if skip && active & (UInt16(1) << bank) == 0 { continue }
    var result = try await f.run(inputs: ["x": z])
    z = result.remove(result.names.first!)!.ndArray!
  }
  let endBanks = now()
  var post = try await functions[3].run(inputs: ["x": residual, "z": z])
  let h = post.remove(post.names.first!)!.ndArray!
  var result = try await functions[4].run(inputs: ["x": h])
  let rows = 32768
  let out = result.remove(result.names.first!)!.ndArray!
  let v = out.view(as: Float16.self)
  var ids = [Int32](repeating: -1, count: batch)
  v.withUnsafePointer { ptr, shape, stride in
    precondition(shape.count == 3 && shape[0] == 16 && shape[1] == rows / 128 && shape[2] == 2)
    for i in 0..<batch {
      var best = -Float16.infinity
      var second = best
      for j in 0..<(rows / 128) {
        let p = i * stride[0] + j * stride[1]
        let value = ptr[p]
        let id = ptr[p + stride[2]]
        guard value.isFinite && id >= 0 && id < 128 && id.rounded() == id else {
          ids[i] = -1
          break
        }
        if value > best {
          second = best
          best = value
          ids[i] = Int32(j * 128 + Int(id))
        } else if value > second {
          second = value
        }
      }
      // Return the FP16 gap between the two best 128-token blocks.
      // The true runner-up can be inside the winning block.
      if gate && ids[i] >= 0 {
        let gap = best - second
        precondition(gap.isFinite && gap >= 0)
        ids[i] |= Int32(gap.bitPattern) << 16
      }
    }
  }
  if record {
    measured += 1
    activeBanks += active.nonzeroBitCount
    prefixTime += middle - start
    bankTime += endBanks - middle
    outputTime += now() - endBanks
  }
  return ids
}
func now() -> Double {
  var ts = timespec()
  clock_gettime(CLOCK_MONOTONIC, &ts)
  return Double(ts.tv_sec) + Double(ts.tv_nsec) * 1e-9
}
// The prompt path needs K and V only. Use the existing projection graph
// four times with consecutive rows. No attention or MoE on historical rows.
@MainActor func seed(_ base: UnsafeMutableRawPointer, _ cache: inout NDArray) async throws {
  let row = Int(base.assumingMemoryBound(to: Int32.self)[1])
  precondition(row >= 0 && row < batch)
  let src = base.advanced(by: 4096).assumingMemoryBound(to: Float.self)
  for block in 0..<4 {
    var x = array(32, 10304)
    x.mutableView(as: Float16.self).withUnsafeMutablePointer { p, _, _ in
      for i in 0..<(32 * 10304) { p[i] = Float16(src[block * 32 * 10304 + i]) }
    }
    var pre = try await functions[0].run(inputs: ["x": x])
    let states = packed(pre.remove(pre.names.first!)!.ndArray!, 32, 17412)
    cache.mutableView(as: Float16.self).withUnsafeMutablePointer { p, _, _ in
      states.withUnsafeBufferPointer { a in
        for i in 0..<32 {
          let dst = p + (row * 192 + block * 32 + i) * 1024
          dst.update(from: a.baseAddress! + i * 17412 + 16388, count: 1024)
        }
      }
    }
  }
}
while let d = try input.read(upToCount: 1), !d.isEmpty {
  let s = Int(d[0])
  if s == 2 || s == 3 {
    precondition(seedANE)
    let base = map.advanced(by: (s - 2) * slotBytes)
    let group = base.assumingMemoryBound(to: Int32.self)[0]
    let begin = now()
    if group == 0 {
      try await seed(base, &kv0)
    } else {
      precondition(group == 1)
      try await seed(base, &kv1)
    }
    try [begin, now()].withUnsafeBytes { try output.write(contentsOf: $0) }
    continue
  }
  precondition(s < 2)
  let start = now()
  let ids = s == 0 ? try await infer(0, &kv0) : try await infer(1, &kv1)
  let times = [start, now()]
  try ids.withUnsafeBytes { try output.write(contentsOf: $0) }
  try times.withUnsafeBytes { try output.write(contentsOf: $0) }
}

if stats {
  let totals: [String: Double] = [
    "calls": Double(measured), "active_banks": Double(activeBanks), "prefix_s": prefixTime,
    "banks_s": bankTime, "output_s": outputTime, "skip": skip ? 1 : 0,
  ]
  let json = try JSONSerialization.data(withJSONObject: totals, options: [.sortedKeys])
  FileHandle.standardError.write(Data("worker_stats ".utf8) + json + Data([10]))
}
