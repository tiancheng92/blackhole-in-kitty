// 从含长弧队列的项目根目录运行 swift testdata/arc_queue.swift。
import Foundation
import Metal

let ringTable: Data = try {
    let generator = Process(), output = Pipe()
    generator.executableURL = URL(fileURLWithPath: "/bin/sh")
    generator.arguments = ["testdata/ring_coefficients.sh"]
    generator.standardOutput = output
    try generator.run()
    let data = output.fileHandleForReading.readDataToEndOfFile()
    generator.waitUntilExit()
    precondition(generator.terminationStatus == 0 && !data.isEmpty)
    return data
}()

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
var source = "#include <metal_stdlib>\n#include <metal_raytracing>\n"
for name in ["kerr_api.h", "kerr_core.h", "infall.h", "ellis.h", "shaders/ellis_rf.metal", "shaders/kerr.metal", "shaders/ship.metal"] {
    source += try String(contentsOfFile: name, encoding: .utf8) + "\n"
}
source += """
kernel void setupArcRegression(device Params &p [[buffer(0)]], constant float4 &view [[buffer(1)]],
                               device uint4 &layout [[buffer(2)]], constant float &solarDays [[buffer(3)]]) {
    p = {}; p.width = int(view.x); p.height = int(view.y);
    p.radial = .34f; p.ce = 1; p.yaw = view.z; p.scale = view.w; p.solarDays = solarDays;
    p.wormhole = 1; p.destX = 1; p.kerrObserver = 146; p.diskLatitude = -.339322033f;
    layout = uint4(MAX_ELLIS_ARC_PIXELS, sizeof(ArcPixel), sizeof(Params), sizeof(PassageOptics));
}
kernel void arcRegressionMasks(device DustTileInfo *tiles [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    tiles[i].segments = allDustSegments;
    for (uint j=0; j<14; j++) tiles[i].cells[j] = -1;
}
kernel void arcRegressionSizes(device uint4 *out [[buffer(0)]]) {
    out[0] = uint4(sizeof(DustTileInfo), DUST_TILE, DEST_ANGLES, DEST_RADII);
    out[1] = uint4(sizeof(Path), SOLAR_EPHEMERIS_BYTES, PASSAGE_ANGLE_STEPS + 1, destinationCaptured);
}
"""
let library = try device.makeLibrary(source: source, options: nil)
func pipeline(_ name: String) throws -> MTLComputePipelineState {
    try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
}
let setup = try pipeline("setupArcRegression"), mapAngles = try pipeline("mapPassageAngles")
let initMasks = try pipeline("arcRegressionMasks")
let solar = try pipeline("mapSolarEphemeris"), produce = try pipeline("queueEllisArcs")
let size = try pipeline("sizeEllisArcs"), finish = try pipeline("finishEllisArcs")
func shared(_ bytes: Int) -> MTLBuffer { device.makeBuffer(length: bytes, options: .storageModeShared)! }
let one = MTLSize(width: 1, height: 1, depth: 1)
func commit(_ cmd: MTLCommandBuffer) {
    cmd.commit()
    cmd.waitUntilCompleted()
    precondition(cmd.status == .completed, "\(String(describing: cmd.error))")
}

// 喉内的径向临界方向为 μ=0，两个出口各占像素的一部分；远端用无辐射捕获格作固定边界。
let sizes = shared(32), sizesCmd = queue.makeCommandBuffer()!, sizesEncoder = sizesCmd.makeComputeCommandEncoder()!
sizesEncoder.setComputePipelineState(try pipeline("arcRegressionSizes")); sizesEncoder.setBuffer(sizes, offset: 0, index: 0)
sizesEncoder.dispatchThreads(one, threadsPerThreadgroup: one); sizesEncoder.endEncoding(); commit(sizesCmd)
let values = sizes.contents().assumingMemoryBound(to: UInt32.self)
let tileBytes = Int(values[0]), tile = Int(values[1]), angles = Int(values[2]), radii = Int(values[3])
let flags = angles * (radii + 1) * Int(values[4]), ephemeris = flags + angles * radii + 16
let orbitBytes = Int(values[5]), angleCount = Int(values[6]), grid = shared(ephemeris + orbitBytes + ringTable.count)
memset(grid.contents(), 0, grid.length)
ringTable.copyBytes(to: grid.contents().advanced(by: ephemeris + orbitBytes).assumingMemoryBound(to: UInt8.self), count: ringTable.count)
memset(grid.contents().advanced(by: flags), Int32(values[7]), angles * radii)
let rf = try Data(contentsOf: URL(fileURLWithPath: "shaders/ellis_rf.f32"))
let optics = shared(16 + rf.count + angleCount * 4)
memset(optics.contents(), 0, 16)
rf.copyBytes(to: optics.contents().advanced(by: 16).assumingMemoryBound(to: UInt8.self), count: rf.count)
let initCmd = queue.makeCommandBuffer()!, initEncoder = initCmd.makeComputeCommandEncoder()!
var radial: Float = 0.34, solarDays: Float = 4.0 / 24
initEncoder.setComputePipelineState(mapAngles)
initEncoder.setBytes(&radial, length: 4, index: 0)
initEncoder.setBuffer(optics, offset: 0, index: 1)
initEncoder.dispatchThreads(.init(width: angleCount,height: 1,depth: 1), threadsPerThreadgroup: .init(width: 64,height: 1,depth: 1))
initEncoder.setComputePipelineState(solar)
initEncoder.setBytes(&solarDays, length: 4, index: 0)
initEncoder.setBuffer(grid, offset: ephemeris, index: 1)
initEncoder.dispatchThreads(.init(width: orbitBytes/16,height: 1,depth: 1), threadsPerThreadgroup: one)
initEncoder.endEncoding()
commit(initCmd)

func check(_ width: Int, _ height: Int, _ yaw: Float, _ scale: Float, containsLongArcs: Bool) {
    let params = shared(256), layout = shared(16), count = shared(4), dims = shared(16)
    var camera = SIMD4<Float>(Float(width),Float(height),yaw,scale)
    let cmd = queue.makeCommandBuffer()!, e = cmd.makeComputeCommandEncoder()!
    e.setComputePipelineState(setup); e.setBuffer(params, offset: 0, index: 0)
    e.setBytes(&camera, length: 16, index: 1); e.setBuffer(layout, offset: 0, index: 2)
    e.setBytes(&solarDays, length: 4, index: 3)
    e.dispatchThreads(one, threadsPerThreadgroup: one); e.endEncoding()
    let depthDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth32Float, width: width, height: height, mipmapped: false)
    depthDesc.usage = [.renderTarget,.shaderRead]; depthDesc.storageMode = .private
    let depth = device.makeTexture(descriptor: depthDesc)!
    let clear = MTLRenderPassDescriptor()
    clear.depthAttachment.texture = depth; clear.depthAttachment.clearDepth = 1
    clear.depthAttachment.loadAction = .clear; clear.depthAttachment.storeAction = .store
    cmd.makeRenderCommandEncoder(descriptor: clear)!.endEncoding()
    commit(cmd)
    let limits = layout.contents().assumingMemoryBound(to: UInt32.self)
    let capacity = Int(limits[0]), stride = Int(limits[1])
    precondition(Int(limits[2]) <= params.length && Int(limits[3]) == optics.length)
    let tiles = ((width+tile-1)/tile)*((height+tile-1)/tile)
    let jobs = shared(capacity * stride), masks = shared(tiles * tileBytes)
    let maskCmd = queue.makeCommandBuffer()!, maskEncoder = maskCmd.makeComputeCommandEncoder()!
    maskEncoder.setComputePipelineState(initMasks); maskEncoder.setBuffer(masks,offset: 0,index: 0)
    maskEncoder.dispatchThreads(.init(width: tiles,height: 1,depth: 1),threadsPerThreadgroup: one)
    maskEncoder.endEncoding();commit(maskCmd)
    let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: width, height: height, mipmapped: false)
    desc.usage = [.shaderRead,.shaderWrite]; desc.storageMode = .shared
    let hdr = device.makeTexture(descriptor: desc)!
    let fieldDesc = MTLTextureDescriptor()
    fieldDesc.textureType = .type3D; fieldDesc.width = 1; fieldDesc.height = 1; fieldDesc.depth = 1
    fieldDesc.pixelFormat = .rgba16Float; fieldDesc.storageMode = .shared; fieldDesc.usage = .shaderRead
    let field = device.makeTexture(descriptor: fieldDesc)!
    var incident = SIMD4<Float16>(0.17,0.23,0.31,1)
    field.replace(region: MTLRegionMake3D(0,0,0,1,1,1), mipmapLevel: 0, slice: 0, withBytes: &incident, bytesPerRow: 8, bytesPerImage: 8)
    var reference: [UInt16]?
    var expectedAttempts: Int?
    // 首轮把队列预填至上限以强制原地着色，再分别只留一个和全部槽位。
    for seed in [capacity, capacity-1, 0] {
        count.contents().storeBytes(of: UInt32(seed), as: UInt32.self)
        var sentinel = [UInt16](repeating: Float16.nan.bitPattern, count: width * height * 4)
        hdr.replace(region: MTLRegionMake2D(0,0,width,height),mipmapLevel: 0,withBytes: &sentinel,bytesPerRow: width*8)
        var masked: UInt32 = containsLongArcs ? 1 : 0
        let cmd = queue.makeCommandBuffer()!, e = cmd.makeComputeCommandEncoder()!
        e.setComputePipelineState(produce)
        for (index, buffer) in [(0,params),(2,grid),(3,optics),(6,masks),(8,count),(9,jobs)] {
            e.setBuffer(buffer, offset: 0, index: index)
        }
        e.setBytes(&masked,length: 4,index: 7)
        e.setTexture(depth, index: 0); e.setTexture(hdr, index: 2); e.setTexture(field,index: 3)
        e.dispatchThreads(.init(width: width,height: height,depth: 1), threadsPerThreadgroup: .init(width: 8,height: 8,depth: 1))
        e.setComputePipelineState(size); e.setBuffer(dims,offset: 0,index: 10)
        e.dispatchThreads(one, threadsPerThreadgroup: one); e.endEncoding()
        commit(cmd)
        let attempts = Int(count.contents().load(as: UInt32.self)) - seed
        if let expectedAttempts { precondition(attempts == expectedAttempts) } else { expectedAttempts = attempts }
        precondition(containsLongArcs ? attempts >= 2 : attempts == 0, "视图 \(width)×\(height)，入队尝试 \(attempts)")
        let clipped = Int(dims.contents().load(as: UInt32.self))
        precondition(clipped == min(capacity,seed+attempts))
        // 只消费本轮新写入的槽位，包含零工作组的实际间接派发。
        dims.contents().storeBytes(of: UInt32(clipped-seed), as: UInt32.self)
        let done = queue.makeCommandBuffer()!, f = done.makeComputeCommandEncoder()!
        f.setComputePipelineState(finish); f.setBuffer(params,offset: 0,index: 0); f.setBuffer(grid,offset: 0,index: 2)
        f.setBuffer(jobs,offset: clipped == seed ? 0 : seed*stride,index: 9); f.setTexture(hdr,index: 2)
        let lanes = finish.threadExecutionWidth
        f.setThreadgroupMemoryLength(lanes*16,index: 0)
        f.dispatchThreadgroups(indirectBuffer: dims,indirectBufferOffset: 0,threadsPerThreadgroup: .init(width: lanes,height: 1,depth: 1))
        f.endEncoding();commit(done)
        var pixels = [UInt16](repeating: 0, count: width*height*4)
        hdr.getBytes(&pixels,bytesPerRow: width*8,from: MTLRegionMake2D(0,0,width,height),mipmapLevel: 0)
        precondition(pixels.allSatisfy { Float16(bitPattern: $0).isFinite })
        if let reference {
            if let k = pixels.indices.first(where: { pixels[$0] != reference[$0] }) {
                preconditionFailure("剩余 \(capacity-seed) 槽，第 \(k/4) 像素的通道 \(k%4) 不同：\(Float16(bitPattern: reference[k])) / \(Float16(bitPattern: pixels[k]))")
            }
        } else { reference = pixels }
    }
    print("\(width)×\(height)，长弧像素 \(expectedAttempts!)，三种剩余容量的 HDR 逐位相同")
}
check(63,35,Float.pi/2,1.2,containsLongArcs: true)
check(23,17,0,0.01,containsLongArcs: false)
