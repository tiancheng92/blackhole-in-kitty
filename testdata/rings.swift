// 在项目根目录运行 swift testdata/rings.swift，直接取样太阳系画面使用的径向环剖面。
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
for file in ["kerr_api.h", "kerr_core.h", "infall.h", "ellis.h", "shaders/ellis_rf.metal", "shaders/kerr.metal", "shaders/ship.metal"] {
    source += try String(contentsOfFile: file, encoding: .utf8) + "\n"
}
source += """
kernel void sampleRingProfile(device const float4 *probes [[buffer(0)]], device float4 *out [[buffer(1)]],
                              constant float &days [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    float4 p = probes[i];
    float3 radial = normalize(cos(p.z) * kSaturnEqU + sin(p.z) * kSaturnEqV);
    float3 hit = radial * (p.x / 60268.f);
    SaturnRingTransfer view = saturnRingOpticalDepth<true>(hit, p.y/60268.f, days, kSaturnEqU, p.w, .43f);
    SaturnRingTransfer shadow = saturnRingOpticalDepth<false>(hit, p.y/60268.f, days, kSaturnEqU, p.w, .43f);
    out[i] = float4(view.opacity, view.sunScatter.r, view.diffuseOpacity.r, shadow.opacity);
}
kernel void sampleMultipleScatter(device const float4 *probes [[buffer(0)]], device float4 *out [[buffer(1)]],
                                  constant float &azimuth [[buffer(2)]], device const float *table [[buffer(3)]],
                                  uint i [[thread_position_in_grid]]) {
    float4 p=probes[i];
    float cosPhase=p.y*p.z + sqrt(max(0.f,(1.f-p.y*p.y)*(1.f-p.z*p.z)))*cos(azimuth);
    out[i]=float4(saturnRingMultipleScatter(table,p.x,p.y,p.z,cosPhase,p.w*float3(1.f,.5f,0.f)),0.f);
}
"""
let library = try device.makeLibrary(source: source, options: nil)
let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "sampleRingProfile")!)
typealias Probe = SIMD4<Float>
let coefficients = ringTable.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count)! }
let multiplePipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "sampleMultipleScatter")!)
func sample(_ probes: [Probe], days: Float = 0, using program: MTLComputePipelineState = pipeline) -> [Probe] {
    let bytes = probes.count * MemoryLayout<Probe>.stride
    let input = device.makeBuffer(bytes: probes, length: bytes)!
    let output = device.makeBuffer(length: bytes, options: .storageModeShared)!
    let command = queue.makeCommandBuffer()!, encoder = command.makeComputeCommandEncoder()!
    var time = days
    encoder.setComputePipelineState(program)
    encoder.setBuffer(input, offset: 0, index: 0)
    encoder.setBuffer(output, offset: 0, index: 1)
    encoder.setBytes(&time, length: 4, index: 2)
    if program === multiplePipeline { encoder.setBuffer(coefficients, offset: 0, index: 3) }
    encoder.dispatchThreads(MTLSize(width: probes.count, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: min(32, probes.count), height: 1, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    precondition(command.status == .completed)
    return Array(UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: Probe.self), count: probes.count))
}
func close(_ a: Float, _ b: Float, _ tol: Float, line: UInt = #line) {
    precondition(abs(a - b) <= tol, "第 \(line) 行：\(a) 对 \(b)，允许误差 \(tol)")
}

for (inner, outer): (Float, Float) in [(133423, 133745), (136487, 136522)] {
    let center = (inner + outer) / 2
    for mu: Float in [0.06, 0.4, -0.85] {
        let r = sample([inner-1, inner+1, center, outer-1, outer+1].map { Probe($0, 0.125, 0, mu) })
        precondition(r[0].x > 0.25 && r[4].x > 0.25 && r[1].x == 0 && r[2].x == 0 && r[3].x == 0)
        // 超出缝宽的足迹：对射线方向的非线性透射做面积平均，可恢复缺掉的物理宽度。
        let width = (outer-inner) * 2
        let coarse = sample([Probe(center, width, 0, mu)])[0]
        let a = center / 60268
        let tau = 0.48 + 0.085*sin(108*a) + 0.055*sin(340*a) / (1 + 180*width/60268)
        let solid = 1 - exp(-tau / abs(mu))
        close(width * (1-coarse.x/solid), outer-inner, 0.12)
        close(coarse.w, coarse.x, 1e-6)
    }
}

for day: Float in [0, 8] {
    let apsis = (8.8 + 2.7052*day) * .pi/180
    for (angle, sign): (Float, Float) in [(apsis, -1), (apsis + .pi, 1)] {
        let core = Float(140223.92) * (1 + sign*0.0023636)
        for mu: Float in [0.06, 0.5, -0.85] {
            let resolved = sample([Probe(core, 0.2, angle, mu), Probe(core+20, 0.2, angle, mu),
                                   Probe(core+55, 0.2, angle, mu)], days: day)
            close(resolved[0].x, 1-exp(-0.6/abs(mu)), 1e-5)
            close(resolved[1].x, 1-exp(-0.05/abs(mu)), 1e-5)
            close(resolved[2].x, 0, 1e-5)
            // 像素中心偏离核心时，跨所有像素积分后仍为 10 km 核心加 90 km 稀薄尘带。
            for width: Float in [25, 300, 1000] {
                let offsets = (-3...3).map { (Float($0)+0.37)*width }.filter { abs($0) < 50 + width/2 }
                let probes = offsets.map { Probe(core + $0, width, angle, mu) }
                let sum = sample(probes, days: day).reduce(Probe.zero, +) * width
                let expected = 10*resolved[0] + 90*resolved[1]
                for channel in 0..<4 { close(sum[channel], expected[channel], 0.035) }
            }
        }
    }
}

// 同一个大像素包住部分 A 环、整条基勒缝、环外空隙及 F 环的窄材料，检验覆盖合成。
for mu: Float in [0.06, 0.5, -0.85] {
    let r: Float = 138400, width: Float = 4600, a: Float = 136770 / 60268
    let fine = 1 / (1 + 180*width/60268)
    let tauA = 0.48 + 0.085*sin(108*a) + 0.055*fine*sin(340*a)
    let occupiedA: Float = 136770 - (r-width/2) - 35
    let sum = occupiedA*(1-exp(-tauA/abs(mu))) + 10*(1-exp(-0.6/abs(mu))) + 90*(1-exp(-0.05/abs(mu)))
    let coarse = sample([Probe(r,width,0,mu)])[0]
    close(coarse.x*width, sum, 0.04)
    close(coarse.w, coarse.x, 1e-6)
}

// 同一半径上的不同经度分处土卫一共振形变边界两侧，B 环与惠更斯缝在像素内各占一半。
let b = sample([Probe(117570, 1, 0, 0.35), Probe(117570, 1, .pi/2, 0.35),
                Probe(117570-71.2, 20, 0, 0.35), Probe(117570-71.2-12, 1, 0, 0.35)])
precondition(b[0].x == 0 && b[1].x > 0.7)
close(b[2].x/b[3].x, 0.5, 0.01)
print("已验证恩克缝 322 km、基勒缝 35 km、偏心 F 环和 B 环变形边缘的面积过滤。")

// 独立连续空间蒙特卡洛，逐粒子按相函数抽取散射角，碰撞后向观察者估计逸出辐亮度。
// 重现命令见 testdata/ring_mc.cc；第二组参数为 1500000 1.8 .62 .18 .82。
// 每组 150 万入射光子。四个方位角从指向太阳的水平投影算起，依次为 0、π/2、π 和 1.640。
let azimuths: [Float] = [0, .pi/2, .pi, 1.640]
let benchmarks: [(Float,Float,Float,Float,[Float],[Float])] = [
    (1.2,0.54,0.449785,0.517, [0.01511123,0.02244560,0.03651132,0.02317062],
                               [0.00991469,0.01404801,0.02207505,0.01444960]),
    (1.8,0.62,0.18,0.82, [0.00988960,0.01314798,0.01834248,0.01343763],
                          [0.00313282,0.00365327,0.00456463,0.00370228])
]
var worstRelative: Float = 0, reciprocity: Float = 0
for (tau, albedo, sun, view, lit, dark) in benchmarks {
    for (k, azimuth) in azimuths.enumerated() {
        let p = [Probe(tau,view,sun,albedo),Probe(tau,-view,sun,albedo),
                 Probe(tau,sun,view,albedo),Probe(tau,-sun,view,albedo)]
        let value = sample(p, days: azimuth, using: multiplePipeline)
        for face in 0..<2 {
            let expected = face == 0 ? lit[k] : dark[k]
            worstRelative = max(worstRelative,abs(value[face].x/expected-1))
            reciprocity = max(reciprocity,abs((value[face].x/sun)/(value[face+2].x/view)-1))
            precondition(value[face].x > value[face].y && value[face].y > 0 && value[face].z == 0)
        }
    }
}
precondition(worstRelative < 0.018 && reciprocity < 2e-5)
print(String(format:"逐次各向异性散射：16 个蒙特卡洛亮面/背面对照最大相对差 %.2f%%，源/视向交换的 BRDF 最大相对差 %.7f。",100*worstRelative,reciprocity))

// 出射半球同时积分一次与多次散射，并加回未碰撞直射分量。相函数 P 的方位积分独立计算。
let energyDepths: [Float] = [0.02,0.5,1.2,2,5,32]
let energyAlbedos: [Float] = [0,0.6,1]
let energySuns: [Float] = [0.18,0.449785,0.82]
let ordinates = 64, azimuthCount = 16
var beams: [Probe] = []
for tau in energyDepths { for albedo in energyAlbedos { for sun in energySuns {
    for i in 0..<(2*ordinates) {
        let mu = (Float(i%ordinates)+0.5)/Float(ordinates)
        beams.append(Probe(tau, i < ordinates ? mu : -mu, sun, albedo))
    }
} } }
var flux = [Double](repeating: 0, count: beams.count/(2*ordinates))
for a in 0..<azimuthCount {
    let phi = (Float(a)+0.5)*2*Float.pi/Float(azimuthCount)
    let higher = sample(beams, days: phi, using: multiplePipeline)
    for (i,p) in beams.enumerated() {
        let tau=Double(p.x), view=Double(p.y), sun=Double(p.z)
        let cosPhase=view*sun+sqrt((1-view*view)*(1-sun*sun))*cos(Double(phi))
        let phase=0.13022929*pow(acos(max(-1,min(1,-cosPhase))),3.301)
        let tv=tau/abs(view), ts=tau/sun, span=view>0 ? tv+ts : abs(tv-ts)
        let mean=span>1e-10 ? -expm1(-span)/span : 1
        let single=Double(p.w)*phase*0.25*tv*mean*(view>0 ? 1 : exp(-min(tv,ts)))
        flux[i/(2*ordinates)] += (single+Double(higher[i].x))*2*abs(view)/(sun*Double(ordinates*azimuthCount))
    }
}
var conservativeError=0.0
for i in flux.indices {
    let p=beams[i*2*ordinates], escaped=flux[i]+exp(-Double(p.x/p.z))
    if p.w==1 { conservativeError=max(conservativeError,abs(escaped-1)) }
    else { precondition(escaped >= 0 && escaped <= 1.0001) }
}
precondition(conservativeError < 0.004)
print(String(format:"τ=0.02–32，无吸收层全角积分最大通量偏差 %.3f%%。",100*conservativeError))
