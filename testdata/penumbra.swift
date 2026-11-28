// 在项目根目录运行 swift testdata/penumbra.swift。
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
import simd

let gpu = MTLCreateSystemDefaultDevice()!
let queue = gpu.makeCommandQueue()!
var source = "#include <metal_stdlib>\n#include <metal_raytracing>\n"
for path in ["kerr_api.h", "kerr_core.h", "infall.h", "ellis.h", "shaders/ellis_rf.metal", "shaders/kerr.metal", "shaders/ship.metal"] {
    source += try String(contentsOfFile: path, encoding: .utf8) + "\n"
}
source += """
// Adjacent pixels either side of the optical critical direction at R≈4.
kernel void checkCriticalPixels(constant float &l [[buffer(0)]], device const PassageOptics &optics [[buffer(1)]],
                                device float2 *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    float mu = (float(i+4161)+.5f)/131072.f-1.f;
    EllisRay ray = cameraPassage(l, mu, optics);
    out[i] = float2(ray.angle, float(ray.side));
}
kernel void setInfallObserver(device Params &p [[buffer(0)]], constant float &radius [[buffer(1)]]) {
    p={};p.radius=radius;p.isco=6;
}
kernel void checkPassage(constant float2 &input [[buffer(0)]], device const PassageOptics &optics [[buffer(1)]],
                         device float2 &output [[buffer(2)]]) {
    EllisRay ray = cameraPassage(input.x, input.y, optics);
    output = float2(ray.angle, float(ray.side));
}
// 在偏离像素中心的四种日面采样尺度下积分，末组使用尘埃天图的等面积网格。
kernel void checkSolarFlux(device float *out [[buffer(0)]], uint2 ij [[thread_position_in_grid]]) {
    float2 cell=float2(int(ij.x%48)-24,int(ij.x/48)-24)+float2(.18f,.37f);
    const float2 widths[]={float2(.15f,.21f),float2(1.1f,.6f),float2(42.f,2.f)};
    float3 n,t;
    float2 beam;
    if(ij.y<3) {
        beam=sunRadius*widths[ij.y];
        float3 east=normalize(cross(float3(0,0,1),sunDirection)), up=cross(sunDirection,east);
        n=normalize(sunDirection+east*cell.x*beam.x+up*cell.y*beam.y);
        t=normalize(east-n*dot(n,east));
    } else {
        float2 skySize=float2(1024,512);
        float2 at=float2(.5f+atan2(sunDirection.y,sunDirection.x)/tau,.5f+.5f*sunDirection.z);
        float2 uv=(floor(at*skySize)+float2(int(ij.x%48)-24,int(ij.x/48)-24)+.5f)/skySize;
        float az=tau*(uv.x-.5f), z=2*uv.y-1, sn=sqrt(1-z*z);
        n=float3(sn*cos(az),sn*sin(az),z);
        t=float3(-z*cos(az),-z*sin(az),sn);
        beam=float2(2.f/(skySize.y*sn),tau*sn/skySize.x);
    }
    out[ij.y*48*48+ij.x]=solarCoverage(n,t,beam.x,beam.y)*beam.x*beam.y;
}
kernel void setSpectralSample(device Params &p [[buffer(0)]],device Path *grid [[buffer(1)]]) {
    p={};p.destX=1;
    Path sample={};sample.first=float4(10,0,0,.85f);sample.diskNormalMomentum=6.f;
    grid[0]=grid[1]=grid[DEST_ANGLES]=grid[DEST_ANGLES+1]=sample;
    grid[2]=grid[DEST_ANGLES+2]=sample;
    grid[2].firstOrder++;
    Path sky={}; sky.sky=float4(1,0,0,1); sky.skyEnergy=1.f;
    Path captured={};
    // 单独覆盖第二个命中存在的情形，避免分类依赖命中顺序。
    Path second={}; second.second=sample.first;
    for (uint row=0;row<2;row++) {
        device Path *cells=grid+row*DEST_ANGLES;
        cells[3]=cells[4]=sky;
        cells[5]=cells[6]=captured;
        cells[7]=cells[8]=second;
    }
}
kernel void checkShift(constant Params &p [[buffer(0)]],device const Path *grid [[buffer(1)]],device float4 *out [[buffer(2)]]) {
    float3 n=float3(1,0,0),t=float3(0,1,0);
    float3 disk=ellisSky(p,n,t,-1,.001f,.001f,grid,1.f);
    out[0]=float4(ellisSky(p,n,t,-1,.001f,.001f,grid,1.05f)/disk,0);
    Path sky={};sky.sky=float4(n,1.f);sky.skyEnergy=1.f/1.05f;
    out[1]=float4(sceneRadiance(sky,p,0,.001f).sky/stars(n,0,.001f),0);
}
kernel void checkFirstEmission(device float2 *out [[buffer(0)]],uint i [[thread_position_in_grid]]) {
    const float3 look[3]={float3(.12474623,.00153094,-.99218750),float3(-.93249220,.34661704,-.10156250),
                          float3(-.95381296,.27660063,-.11718750)};
    Params p={};p.radius=10;
    Path ray=infallDirection(p,look[i].x,look[i].y,look[i].z);
    out[i]=float2(ray.firstOrder,ray.first.x);
}
// 生成观测参数，独立抽取原生像素内的探针并核查各积分段。
kernel void checkDustCandidates(device int4 *out [[buffer(0)]]) {
    float4 sphere = dustCellSphere(int3(0), dustCellHash(int3(0)));
    float3 p = sphere.xyz * .22f, dx = float3(.001f, 0, 0);
    DustExtent a = {p - dx, 0, 0}, b = {p + dx, 0, 0};
    int single = uniqueDustCell(a,b);
    bool hit = single >= 0 && dustSegment(a.q,b.q,single) > 0 && dustSegment(a.q,b.q,single) == dustSegment(a.q,b.q);
    out[1] = int4(single, as_type<int>(dustSegment(a.q,b.q,single)), as_type<int>(dustSegment(a.q,b.q)),0);
    float offset = (sphere.w + .02f) * .22f;
    a.q.y += offset; b.q.y += offset;
    a.radius = b.radius = .021f * .22f;
    bool tangency = uniqueDustCell(a,b) == single;
    a = {float3(0,2,2),0,0}; b = {float3(.01f,2,2),0,0};
    bool empty = uniqueDustCell(a,b) == -2;
    b.q.x = 2.f;
    bool overflow = uniqueDustCell(a,b) == -1;
    out[0] = int4(hit, tangency, empty, overflow);
}
kernel void checkArcOverflow(constant Params &p [[buffer(0)]], device const PassageOptics &optics [[buffer(1)]],
                             device const Path *grid [[buffer(2)]], device ArcPixel *jobs [[buffer(3)]],
                             device atomic_uint *count [[buffer(4)]], device float4 *out [[buffer(5)]], texture3d<half> field [[texture(0)]]) {
    float3 look = normalize(float3(.001f,1.f,0.f)), beam = float3(.001f,.0009f,.0011f);
    atomic_store_explicit(count, MAX_ELLIS_ARC_PIXELS, memory_order_relaxed);
    ArcWriter writer = {jobs,count,0xffffffffu,0,false};
    float3 direct = ellisDirection(p,look,.002f,grid,field,optics,beam,1,0,true);
    float3 overflow = ellisDirection(p,look,.002f,grid,field,optics,beam,1,0,true,&writer);
    out[0] = float4(direct,float(MAX_ELLIS_ARC_PIXELS));
    out[1] = float4(overflow,float(writer.jobs == nullptr && !writer.deferred));
}
kernel void setDustMaskCase(device Params &p [[buffer(0)]], constant float *v [[buffer(1)]]) {
    p={}; p.width=int(v[0]); p.height=int(v[1]); p.scale=v[2]/min(v[1],.65f*v[0]); p.radial=v[3];
    p.yaw=v[4]; p.ce=cos(v[5]); p.se=sin(v[5]); p.observerAngle=v[6]; p.observerLatitude=v[7];
    p.beta=v[8]; p.tangentBeta=v[9]; p.latitudeBeta=v[10];
}
kernel void checkDustMask(constant Params &p [[buffer(0)]], device const DustTileInfo *masks [[buffer(1)]],
                          device uint4 *out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint x=dustHash(i)%uint(p.width), y=dustHash(i+23417u)%uint(p.height);
    if ((i&15u)==0u) x=0; else if ((i&15u)==1u) x=p.width-1;
    if ((i&15u)==2u) y=0; else if ((i&15u)==3u) y=p.height-1;
    float2 pos=float2(x,y)+float2((i&1u)?.01f:.99f,(i&2u)?.01f:.99f);
    float2 film=(pos-.5f*float2(p.width,p.height))*(.028f*p.scale);
    float cy=cos(p.yaw),sy=sin(p.yaw);
    float3 look=normalize(float3(-cy*p.ce,sy*p.ce,p.se)+film.x*float3(sy,cy,0)-film.y*float3(cy*p.se,-sy*p.se,p.ce));
    float3 vel=float3(p.beta,p.tangentBeta,p.latitudeBeta);
    float ig=sqrt(1.f-dot(vel,vel)),proj=dot(vel,look);
    float3 local=(ig*look+(proj/(1.f+ig)-1.f)*vel)/(1.f-proj);
    float mu=clamp(local.x,-1.f,1.f), l=p.radial, phi=0;
    float2 t=local.yz/max(1.e-10f,length(local.yz)), mer=float2(cos(p.observerAngle),sin(p.observerAngle));
    // 一半探针保持原方向，其余探针沿相同方位在掩码允许的极角范围内正反移动。
    // 直接逐段检查这些偏移光线上的物质，可以检验临界条带复用块掩码的几何界限。
    if ((i&4u)!=0u) {
        float pxScale=.028f*p.scale;
        float margin=min(.5f,pxScale);
        float delta=2.f*asin(.5f*.999f*margin)*((i&8u)!=0u ? 1.f : -1.f);
        float theta=clamp(atan2(length(local.yz),mu)+delta,0.f,.5f*tau);
        mu=cos(theta);
    }
    float sl=sin(p.observerLatitude),cl=cos(p.observerLatitude);
    float3 pole=float3(mer*cl,sl),plane=float3(-mer.y*t.x,mer.x*t.x,cl*t.y);
    plane.xy-=mer*(sl*t.y);
    float3 dir=pole;
    float b=throatRadiusSlope(l).x*sqrt(max(0.f,1.f-mu*mu));
    uint index=(y/DUST_TILE)*((p.width+DUST_TILE-1)/DUST_TILE)+x/DUST_TILE;
    uint mask=masks[index].segments;
    uint4 counts=uint4(0,0,0,28-popcount(mask));
    for (uint j=0;j<14;j++) {
        float2 rm=throatRadiusSlope(l+.14f*mu);
        float turn=(1.f-mu*mu)*rm.y/rm.x;
        float nextMu=clamp(mu+.28f*turn/(1.f+mu*turn*.28f/max(1.e-5f,1.f-mu*mu)),-1.f,1.f);
        float nextL=l+.14f*(mu+nextMu);
        phi+=.28f*b/(rm.x*rm.x);
        float3 nextDir=cos(phi)*pole+sin(phi)*plane;
        if (abs(.5f*(l+nextL))<4.65f && max(dir.x,nextDir.x)>-.05f) {
            float3 a=float3(l,dustChart(dir)), c=float3(nextL,dustChart(nextDir));
            // Check positive material before attenuation or output quantisation can round it away.
            float original=dustSegment(a,c);
            if (mask & (1u<<j)) counts.x+=uint(original!=dustSegment(a,c,masks[index].cells[j]));
            bool grain=original>0.f, strand=crossingFilament(a,c)>0.f;
            counts.x+=uint(grain && !(mask&(1u<<j)))+uint(strand && !(mask&(1u<<(14+j))));
            counts.y+=uint(grain); counts.z+=uint(strand);
        }
        l=nextL;mu=nextMu;dir=nextDir;
    }
    out[i]=counts;
}
kernel void checkDustRay(texture3d<half> field [[texture(0)]], device float4 *out [[buffer(0)]],
                         uint i [[thread_position_in_grid]]) {
    if (i>=3) {
        float theta = i==3 ? 0.f : .80f;
        out[i]=float4(throatTransmission(.8f), throatDensityScale(i==3 ? 1.f : 2.5f, theta));
    } else if (i==1) out[i]=passageDust(6.f,1.f,float3(1,0,0),float3(0,0,1),field);
    else {
        float angle=i==0 ? 0.f : .65f;
        out[i]=passageDust(.73f,-.877f,float3(cos(angle),sin(angle),0),float3(0,0,1),field);
    }
}
// 在临界方向两侧按二倍间距划分径向余弦，积分三道窄盘像的全天通量，
// 用于核验渲染器的对数采样网格。
kernel void referenceFlux(constant Params &p [[buffer(0)]], device float4 *result [[buffer(1)]],
                          uint2 ij [[thread_position_in_grid]]) {
    const uint radial=64, shells=21, azimuth=384;
    uint index=ij.y%(radial*shells), shell=index/radial;
    float sign=ij.y>=radial*shells ? 1.f : -1.f, critical=criticalCosine(p.radius);
    float hi=exp2(float(shell)-float(shells-1))*(1.f-sign*critical);
    float lo=shell==0 ? 0.f : hi*.5f;
    float mu=critical+sign*mix(lo,hi,(float(index%radial)+.5f)/radial);
    float phi=tau*((float(ij.x)+.5f)/azimuth-.5f), t=sqrt(max(0.f,1.f-mu*mu));
    Path ray=infallDirection(p,mu,t*cos(phi),t*sin(phi));
    float3 values=0;
    if(ray.firstOrder>=2 || ray.secondOrder>=2) {
        float trans;
        RayLight parts=diskRadiance(ray,p,0.f,trans);
        for(uint hit=0;hit<2;hit++) {
            int order=hit==0 ? ray.firstOrder : ray.secondOrder;
            if(order>=2 && order<=4) {
                float3 rgb=hit==0 ? parts.first : parts.second;
                values[order-2]+=dot(rgb,float3(.2126,.7152,.0722));
            }
        }
    }
    result[ij.y*azimuth+ij.x]=float4(values*((hi-lo)/(2.f*azimuth*radial)),0);
}
kernel void checkGas(device float *out [[buffer(0)]]) {
    out[0]=gasDensity(619.f/2048.f,8.f/512.f);
    out[1]=gasDensity(-.25f,.54f)-gasDensity(.75f,.54f);
}
kernel void sampleRingScatter(device const float4 *samples [[buffer(0)]], device float2 *result [[buffer(1)]],
                              uint i [[thread_position_in_grid]]) {
    float4 s = samples[i];
    result[i] = float2(saturnRingSingleScatter(s.x, s.y, s.z), saturnRingPhase(s.w));
}
kernel void sampleDiskAtmosphere(device float2 *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    Params p = {}; p.isco = 6;
    float mu = float(i) / 64.f;
    Path ray = {}; ray.first = float4(12, .3, 0, .9);
    float trans;
    float base = diskRadiance(ray, p, 0, trans).first.x;
    ray.diskNormalMomentum = mu * ray.first.x / ray.first.w;
    float intensity = diskRadiance(ray, p, 0, trans).first.x;
    // 取固定自由落体视角的四个象限。参考值由测试端用三维角动量投影独立求出。
    p.radius = 10;
    float az = tau * (float(i) + .5f) / 65.f;
    Path fall = infallDirection(p, -.8f, .6f * cos(az), .6f * sin(az));
    out[i] = float2(.5f * intensity / base, fall.diskNormalMomentum);
}
kernel void sampleSaturnShadow(device const float4 *samples [[buffer(0)]], device float *result [[buffer(1)]],
                               uint i [[thread_position_in_grid]]) {
    float3 away = normalize(kSaturnPole * dot(kSaturnPole, sunDirection) - sunDirection);
    result[i] = saturnShadowVisibility(samples[i].xyz, 1.f / (1.f - .09796f), samples[i].w * away,
                                       1.3f * samples[i].w * away);
}
kernel void eclipseSilhouette(device SolarEphemeris &orbits [[buffer(0)]], device float2 &result [[buffer(1)]]) {
    orbits = {};
    orbits.moon[0] = float4(-3.0786f * sunDirection, 0);
    float3 ray = normalize(kSaturnDir / .051f + orbits.moon[0].xyz);
    float3 beside = normalize(ray + .001f * normalize(cross(ray, sunDirection)));
    result = float2(solarSystemSky(ray, 1.f, 1.e-5f, 0.f, 1.f, orbits).x,
                    solarSystemSky(beside, 1.f, 1.e-5f, 0.f, 1.f, orbits).x);
}
kernel void sampleBEdge(constant float2 &epoch [[buffer(0)]], device float *out [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    float phi = tau * float(i) / 64.f;
    float3 radial = cos(phi)*kSaturnEqU + sin(phi)*kSaturnEqV;
    float3 mimas = cos(epoch.y)*kSaturnEqU + sin(epoch.y)*kSaturnEqV;
    out[i] = saturnBOuterRadius(1.95f * radial, epoch.x, 3.0786f * mimas);
}
kernel void sampleSaturnClouds(constant float4 &view [[buffer(0)]], device float4 *out [[buffer(1)]],
                              uint i [[thread_position_in_grid]]) {
    float lon = view.y + tau * float(i) / 96.f;
    out[i] = float4(saturnCloudAlbedo(view.x, lon, view.z, view.w), saturnPolarBoundary(lon));
}
vertex float4 blocker(uint i [[vertex_id]], constant float &depth [[buffer(0)]]) {
    const float2 p[3]={float2(-1,-1),float2(3,-1),float2(-1,3)};
    return float4(p[i],depth,1);
}
kernel void profile(constant Hemisphere *probe [[buffer(0)]], device float *out [[buffer(1)]], device const float2 *bounds [[buffer(2)]],
                    depth2d_array<float> shadow [[texture(0)]], uint i [[thread_position_in_grid]]) {
    float x=(float(i)-512)*.0005f;
    float3 point=shadowRight(probe[6].direction.xyz)*x;
    out[i]=hullVisibility(point,probe[6].direction.xyz,probe[6].direction.xyz,probe[6],0,shadow);
    out[1025+i]=hullVisibility(point,probe[6].direction.xyz,probe[6].direction.xyz,probe[6],0,shadow,bounds);
}
"""
let library = try gpu.makeLibrary(source: source, options: nil)
func checkDiskAtmosphere() throws {
    let n = 65, samples = gpu.makeBuffer(length: 65 * 8, options: .storageModeShared)!
    let cmd = queue.makeCommandBuffer()!, encoder = cmd.makeComputeCommandEncoder()!
    encoder.setComputePipelineState(try gpu.makeComputePipelineState(function: library.makeFunction(name: "sampleDiskAtmosphere")!))
    encoder.setBuffer(samples, offset: 0, index: 0)
    encoder.dispatchThreads(.init(width: n, height: 1, depth: 1), threadsPerThreadgroup: .init(width: 32, height: 1, depth: 1))
    encoder.endEncoding(); cmd.commit(); cmd.waitUntilCompleted(); precondition(cmd.status == .completed)
    let values = samples.contents().assumingMemoryBound(to: SIMD2<Float>.self)
    let rad = Double.pi / 15, observer = SIMD3<Double>(cos(rad), 0, sin(rad))
    let north = SIMD3<Double>(-sin(rad), 0, cos(rad)), east = SIMD3<Double>(0, 1, 0)
    var flux = 0.0
    for i in 0..<n {
        let mu = Double(i) / 64, intensity = Double(values[i].x)
        precondition(abs(intensity - (0.5 + 0.75 * mu)) < 1e-5)
        let az = 2 * Double.pi * (Double(i) + 0.5) / Double(n)
        let angular = simd_cross(observer * 10, (east * cos(az) + north * sin(az)) * 0.6)
        precondition(abs(Double(values[i].y) - hypot(angular.x, angular.y)) < 3e-6)
        let weight = (i == 0 || i == 64) ? 1 : (i.isMultiple(of: 2) ? 2 : 4)
        flux += Double(weight) * 2 * mu * intensity / (3 * 64)
    }
    precondition(abs(flux - 1) < 1e-5, "吸积盘大气角度积分后应保留通量：\(flux)")
    print("盘面共动出射角、四象限自由落体角动量与归一化辐射通量核验通过")
}
try checkDiskAtmosphere()
if CommandLine.arguments.contains("--disk-atmosphere") { exit(0) }
func checkRingScattering() throws {
    let pipeline = try gpu.makeComputePipelineState(function: library.makeFunction(name: "sampleRingScatter")!)
    // 包括薄层、厚层、同角、近同角、掠射，以及南北翻转。
    let cases: [SIMD4<Float>] = [
        [0, 0.5, 0.5, 1], [1e-6, 0.4, -0.2, -1], [0.35, 0.5, 0.5, 0], [0.35, 0.5, -0.5, 0.4],
        [0.35, -0.5, 0.500001, -0.4], [0.35, -0.5, -0.5, 0.2], [0.02, 0.001, -0.0019, 0.8],
        [0.07, 0.6, 0.001, -0.8], [0.08, 0.001, 0.4, 0.95], [5, 0.25, -0.45, -0.95], [5, 0.25, 0.45, 0]
    ]
    let samples = cases.withUnsafeBytes { gpu.makeBuffer(bytes: $0.baseAddress!, length: $0.count)! }
    let buffer = gpu.makeBuffer(length: cases.count * MemoryLayout<SIMD2<Float>>.stride, options: .storageModeShared)!
    let command = queue.makeCommandBuffer()!, encoder = command.makeComputeCommandEncoder()!
    encoder.setComputePipelineState(pipeline)
    encoder.setBuffer(samples, offset: 0, index: 0); encoder.setBuffer(buffer, offset: 0, index: 1)
    encoder.dispatchThreads(.init(width: cases.count, height: 1, depth: 1), threadsPerThreadgroup: .init(width: cases.count, height: 1, depth: 1))
    encoder.endEncoding(); command.commit(); command.waitUntilCompleted(); precondition(command.status == .completed)
    let result = buffer.contents().assumingMemoryBound(to: SIMD2<Float>.self)
    let n = 16384
    var phaseIntegral = 0.0
    for j in 0..<n {
        let alpha = Double.pi * (Double(j) + 0.5) / Double(n)
        phaseIntegral += pow(Double.pi - alpha, 3.301) * sin(alpha) * Double.pi / (2 * Double(n))
    }
    for (i, s) in cases.enumerated() {
        let tau = Double(s.x), mu = abs(Double(s.y)), mu0 = abs(Double(s.z))
        var radiance = 0.0
        for j in 0..<n {
            let depth = tau * (Double(j) + 0.5) / Double(n)
            let toObserver = s.y * s.z > 0 ? depth : tau - depth
            radiance += exp(-depth / mu0 - toObserver / mu) * tau / (4 * mu * Double(n))
        }
        let phase = pow(acos(-Double(s.w)), 3.301) / phaseIntegral
        precondition(abs(Double(result[i].x) - radiance) < 2e-5 * max(radiance, 1e-5), "光环散射积分不符：\(s)")
        precondition(abs(Double(result[i].y) - phase) < 2e-5 * max(phase, 1e-5), "光环相函数不符：\(s)")
    }
    print("土星环单次散射的正反面、掠射和相函数通过独立积分核验")
}
try checkRingScattering()
if CommandLine.arguments.contains("--saturn-ring-scatter") { exit(0) }
func checkSaturnShadow() throws {
    typealias V = SIMD3<Double>
    let sun = simd_normalize(V(0.578239052, -0.508451580, 0.638056885))
    let pole = simd_normalize(V(0.465857804, 0.532251656, 0.706883669))
    let away = simd_normalize(simd_dot(pole, sun) * pole - sun)
    func scaled(_ v: V) -> V { v + (1 / (1 - 0.09796) - 1) * simd_dot(v, pole) * pole }
    let a = scaled(away), s = scaled(sun)
    let edge = 1 / simd_length(a - s * (simd_dot(a, s) / simd_dot(s, s)))
    var samples: [SIMD4<Float>] = []
    for offset in [-0.004, -0.001, 0, 0.001, 0.004] {
        for width: Float in [0, 0.005] {
            samples.append(SIMD4(SIMD3<Float>((edge + offset) * away), width))
        }
    }
    // 另取远离环面的斜掠方向和日面之前的点接收器。
    let q = simd_normalize(simd_cross(s, away))
    let tangent = q + (1 - 0.09796 - 1) * simd_dot(q, pole) * pole
    samples.append(SIMD4(SIMD3<Float>(tangent - 18 * sun), 0))
    samples.append(SIMD4(SIMD3<Float>(2 * sun), 0))

    let u = simd_normalize(simd_cross(sun, pole)), v = simd_cross(sun, u)
    let count = 32768
    var directions: [V] = []
    for j in 0..<count {
        let r = 0.000489523 * sqrt((Double(j) + 0.5) / Double(count))
        let az = Double(j) * Double.pi * (3 - sqrt(5.0))
        directions.append(simd_normalize(scaled(sun + r * (cos(az) * u + sin(az) * v))))
    }
    let inputs = samples.withUnsafeBytes { gpu.makeBuffer(bytes: $0.baseAddress!, length: $0.count)! }
    let outputs = gpu.makeBuffer(length: samples.count * 4, options: .storageModeShared)!
    let orbits = gpu.makeBuffer(length: 13 * 16 + ringTable.count, options: .storageModeShared)!, silhouette = gpu.makeBuffer(length: 8, options: .storageModeShared)!
    ringTable.copyBytes(to: orbits.contents().advanced(by: 13 * 16).assumingMemoryBound(to: UInt8.self), count: ringTable.count)
    let cmd = queue.makeCommandBuffer()!, encoder = cmd.makeComputeCommandEncoder()!
    func dispatch(_ name: String, _ input: MTLBuffer, _ output: MTLBuffer, _ n: Int) throws {
        encoder.setComputePipelineState(try gpu.makeComputePipelineState(function: library.makeFunction(name: name)!))
        encoder.setBuffer(input, offset: 0, index: 0); encoder.setBuffer(output, offset: 0, index: 1)
        encoder.dispatchThreads(.init(width: n, height: 1, depth: 1), threadsPerThreadgroup: .init(width: n, height: 1, depth: 1))
    }
    try dispatch("sampleSaturnShadow", inputs, outputs, samples.count)
    try dispatch("eclipseSilhouette", orbits, silhouette, 1)
    encoder.endEncoding(); cmd.commit(); cmd.waitUntilCompleted(); precondition(cmd.status == .completed)
    let values = outputs.contents().assumingMemoryBound(to: Float.self)
    for (i, sample) in samples.enumerated() {
        // 独立射线与椭球求交，均匀日面及接收像素均在积分中采样。
        let slices = sample.w == 0 ? 1 : 32
        var visible = 0
        for k in 0..<slices {
            let dr = ((Double(k) + 0.5) / Double(slices) - 0.5) * Double(sample.w) * hypot(1, 1.3)
            let p = scaled(V(Double(sample.x), Double(sample.y), Double(sample.z)) + dr * away)
            let c = simd_length_squared(p) - 1
            for d in directions {
                let b = simd_dot(p, d)
                if b >= 0 || b * b < c { visible += 1 }
            }
        }
        let reference = Double(visible) / Double(slices * count)
        precondition(abs(Double(values[i]) - reference) < 0.002, "土星半影 \(i)：\(values[i]) 对 \(reference)")
    }
    let pair = silhouette.contents().assumingMemoryBound(to: SIMD2<Float>.self).pointee
    precondition(pair.x < 1e-5 && pair.y > 0.99, "本影内已分辨的卫星应遮住背景：\(pair)")
    print("土星半影通过有限日面射线积分，处于全食的冰卫星仍遮挡背景")
}
try checkSaturnShadow()
if CommandLine.arguments.contains("--saturn-shadow") { exit(0) }
func checkBEdge() throws {
    let pipe = try gpu.makeComputePipelineState(function: library.makeFunction(name: "sampleBEdge")!)
    let out = gpu.makeBuffer(length: 64 * MemoryLayout<Float>.stride, options: .storageModeShared)!
    let beatDays = 5.36 * 365.25
    for day in [0.0, 8.0 / 24.0, beatDays / 4, beatDays / 2] {
        let moon = (0.32 + 2 * Double.pi * day / 0.942).truncatingRemainder(dividingBy: 2 * .pi)
        var epoch = SIMD2<Float>(Float(day), Float(moon))
        let cmd = queue.makeCommandBuffer()!, e = cmd.makeComputeCommandEncoder()!
        e.setComputePipelineState(pipe); e.setBytes(&epoch, length: 8, index: 0); e.setBuffer(out, offset: 0, index: 1)
        e.dispatchThreads(.init(width: 64, height: 1, depth: 1), threadsPerThreadgroup: .init(width: 32, height: 1, depth: 1))
        e.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
        precondition(cmd.status == .completed)
        let radii = out.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<64 {
            let angle = 2 * (Double(i) * 2 * .pi / 64 - moon)
            let km = 117570 - 33.6 * cos(angle) - 37.6 * cos(angle - 2 * .pi * day / beatDays)
            precondition(abs(Double(radii[i]) * 60268 - km) < 0.03)
        }
    }
    print("B 环外缘在四个历元、64 个方位与双精度双模半径相差小于 30 米")
}
try checkBEdge()
func checkSaturnClouds() throws {
    let pipeline = try gpu.makeComputePipelineState(function: library.makeFunction(name: "sampleSaturnClouds")!)
    let buffer = gpu.makeBuffer(length: 96 * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared)!
    func samples(_ lat: Float, _ lon: Float, _ days: Float) -> [SIMD4<Float>] {
        var view = SIMD4<Float>(lat, lon, days, 0.001)
        let cmd = queue.makeCommandBuffer()!, e = cmd.makeComputeCommandEncoder()!
        e.setComputePipelineState(pipeline); e.setBytes(&view, length: 16, index: 0); e.setBuffer(buffer, offset: 0, index: 1)
        e.dispatchThreads(.init(width: 96, height: 1, depth: 1), threadsPerThreadgroup: .init(width: 32, height: 1, depth: 1))
        e.endEncoding(); cmd.commit(); cmd.waitUntilCompleted(); precondition(cmd.status == .completed)
        return Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: SIMD4<Float>.self), count: 96))
    }
    let dt: Float = 18000, rotation = 2 * Float.pi * dt / (10*3600 + 39*60 + 23.01)
    let wind = dt * 447 / 59_900_000
    let start = samples(0, 0, 0), transported = samples(0, rotation + wind, dt/86400)
    let body = samples(0.7, 0, 0), rotated = samples(0.7, rotation, dt/86400)
    let rigid = samples(0, rotation, dt/86400)
    var windContrast: Float = 0
    for i in start.indices {
        for c in 0..<3 {
            precondition(abs(start[i][c] - transported[i][c]) < 2e-5 && abs(body[i][c] - rotated[i][c]) < 2e-5)
            precondition(start[i][c] > 0 && start[i][c] < 1)
            windContrast = max(windContrast, abs(start[i][c] - rigid[i][c]))
        }
        precondition(abs(start[i].w - start[(i+16)%96].w) < 1e-6)
    }
    let span = (start.map(\.w).max()! - start.map(\.w).min()!) * 180 / .pi
    precondition(span > 1.7 && span < 2.3 && windContrast > 0.01)
    print("土星北极六阶波纬度跨度", span, "度，验证赤道云迹相对东移", wind * 180 / .pi, "度")
}
try checkSaturnClouds()
if CommandLine.arguments.contains("--saturn-clouds") { exit(0) }
// 参考角由双精度求积 ∫ (dl/dR) b/(R√(R²−b²)) dR 和圆柱喉内的精确转角相加。
func checkPassageAngles() throws {
    let kernel = try gpu.makeComputePipelineState(function: library.makeFunction(name: "checkPassage")!)
    let map = try gpu.makeComputePipelineState(function: library.makeFunction(name: "mapPassageAngles")!)
    let pixelKernel = try gpu.makeComputePipelineState(function: library.makeFunction(name: "checkCriticalPixels")!)
    let data = try Data(contentsOf: URL(fileURLWithPath: "shaders/ellis_rf.f32"))
    typealias Ray = (mu: Float, angle: Float, side: Float)
    let groups: [(l: Float, optics: SIMD4<Float>, rays: [Ray])] = [
        (6, [5.56943655, 0.98426020, 1.7665899e-8, 0],
         [(-0.998, 1.61050071, -1), (-0.8, 2.51987676, 1), (0.3, 1.26883781, 1)]),
        (0.34, .zero, [(-0.47, 3.97069978, -1), (0.47, 2.69365048, 1)]),
        (0, .zero, [(0, 0, 0), (-0.8, 1.56122543, -1)]),
        // R≈4，向内光线位于临界 b 的两侧（b≈0.99990 / 1.00010）。
        (4.329354763, [3.87298346, 0.968245864, -2.5889504e-8, 0],
         [(-0.968252301216, 153.85848555, -1), (-0.968239367008, 5.49485233, 1),
          (-0.968246459961, 484.61970878, -1), (-0.968245208263, 6.24020519, 1)])
    ]
    precondition(data.count == 4096 * 4)
    for (l, header, rays) in groups {
        for sign: Float in [1, -1] {
            var optics = header
            optics.x *= sign
            var bytes = withUnsafeBytes(of: &optics) { Data($0) }
            bytes.append(data)
            bytes.append(Data(count: (65536+1)*4))
            let input = bytes.withUnsafeBytes { gpu.makeBuffer(bytes: $0.baseAddress!, length: $0.count)! }
            let criticalPixels = l == 4.329354763 && sign > 0
            let output = gpu.makeBuffer(length: 8 * (rays.count + (criticalPixels ? 2 : 0)), options: .storageModeShared)!
            let cmd = queue.makeCommandBuffer()!
            let mapper = cmd.makeComputeCommandEncoder()!
            var radial = l * sign
            mapper.setComputePipelineState(map)
            mapper.setBytes(&radial, length: 4, index: 0)
            mapper.setBuffer(input, offset: 0, index: 1)
            mapper.dispatchThreads(.init(width: 65537, height: 1, depth: 1), threadsPerThreadgroup: .init(width: 128, height: 1, depth: 1))
            mapper.endEncoding()
            let encoder = cmd.makeComputeCommandEncoder()!
            encoder.setComputePipelineState(kernel)
            encoder.setBuffer(input, offset: 0, index: 1)
            for (i, ray) in rays.enumerated() {
                var camera = SIMD2<Float>(l * sign, ray.mu * sign)
                encoder.setBytes(&camera, length: 8, index: 0)
                encoder.setBuffer(output, offset: 8*i, index: 2)
                encoder.dispatchThreads(.init(width: 1, height: 1, depth: 1), threadsPerThreadgroup: .init(width: 1, height: 1, depth: 1))
            }
            if criticalPixels {
                encoder.setComputePipelineState(pixelKernel)
                encoder.setBytes(&radial, length: 4, index: 0)
                encoder.setBuffer(output, offset: 8*rays.count, index: 2)
                encoder.dispatchThreads(.init(width: 2, height: 1, depth: 1), threadsPerThreadgroup: .init(width: 2, height: 1, depth: 1))
            }
            encoder.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            precondition(cmd.status == .completed)
            let result = output.contents().assumingMemoryBound(to: SIMD2<Float>.self)
            if criticalPixels {
                let crossing = result[rays.count], turning = result[rays.count+1]
                precondition(crossing.y == -1 && abs(crossing.x - 184.69886107) < 0.0001)
                precondition(turning.y == 1 && abs(turning.x - 5.72082565) < 0.000004)
            }
            for (i, ray) in rays.enumerated() {
                precondition(result[i].y == ray.side * sign && abs(result[i].x - ray.angle) < max(2e-6, ray.angle * 6e-7),
                             "虫洞光线不符 l=\(l * sign) μ=\(ray.mu * sign) 实测 \(result[i]) 预期 \(ray.angle), \(ray.side * sign)")
            }
        }
    }
}
try checkPassageAngles()
// 核对启程、四小时和八小时时行星、内卫星和土卫六的相位、基底以及缓存中的排列。
func checkSolarEphemeris() throws {
    typealias Vector = SIMD3<Double>
    let solarX = Vector(0.578239052, -0.508451580, 0.638056885)
    let solarY = Vector(0.782660365, 0.124845304, -0.609799862)
    let normal = Vector(0.230395302, 0.851991951, 0.470135361)
    let saturnX = Vector(0.782660604, 0.124845326, -0.609800041)
    let saturnY = Vector(-0.412818193, 0.837330103, -0.358412236)
    let pipe = try gpu.makeComputePipelineState(function: library.makeFunction(name: "mapSolarEphemeris")!)
    let buffer = gpu.makeBuffer(length: 13 * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared)!
    for hours: Double in [0, 4, 8] {
        var solarDays = Float(hours / 24)
        let cmd = queue.makeCommandBuffer()!, enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pipe)
        enc.setBytes(&solarDays, length: MemoryLayout<Float>.stride, index: 0)
        enc.setBuffer(buffer, offset: 0, index: 1)
        let size = MTLSize(width: 13, height: 1, depth: 1)
        enc.dispatchThreads(size, threadsPerThreadgroup: size)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        precondition(cmd.status == .completed)
        let samples = buffer.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        for (i, radius, phase, period, inclination) in [
            (0,0.38710,1.05,87.97,0.1222), (6,30.0699,-2.62,60182.0,0.0309),
            (7,3.0786,0.32,0.942,0.0), (11,8.7461,2.58,4.518,0.0), (12,20.2739,2.66,15.945,0.0)
        ] {
            let angle = phase + 2.0 * Double.pi * hours / (24 * period)
            let x = i < 7 ? solarX : saturnX, y = i < 7 ? solarY : saturnY
            let reference = cos(inclination) * (cos(angle) * x + sin(angle) * y) + sin(inclination) * normal
            for k in 0..<3 {
                precondition(abs(Double(samples[i][k]) / radius - reference[k]) < 1e-5)
            }
        }
    }
}
try checkSolarEphemeris()
// 与日面立体角和普朗克谱比分别核对。
func checkSolarSpectrum() throws {
    let flux = try gpu.makeComputePipelineState(function: library.makeFunction(name: "checkSolarFlux")!)
    let setup = try gpu.makeComputePipelineState(function: library.makeFunction(name: "setSpectralSample")!)
    let classifyCells = try gpu.makeComputePipelineState(function: library.makeFunction(name: "classifyDestination")!)
    let shift = try gpu.makeComputePipelineState(function: library.makeFunction(name: "checkShift")!)
    let params = gpu.makeBuffer(length: 256)!
    let flagOffset = 512 * (384 + 1) * 64
    let grid = gpu.makeBuffer(length: flagOffset + 512 * 384 + MemoryLayout<Float>.stride, options: .storageModeShared)!
    let count = 48*48
    let output = gpu.makeBuffer(length: 4*count*4, options: .storageModeShared)!
    let spectra = gpu.makeBuffer(length: 32, options: .storageModeShared)!
    let cmd = queue.makeCommandBuffer()!
    func run(_ pipe: MTLComputePipelineState, _ buffers: [MTLBuffer], _ width: Int, _ height: Int) {
        let encoder = cmd.makeComputeCommandEncoder()!
        encoder.setComputePipelineState(pipe)
        for (index, buffer) in buffers.enumerated() { encoder.setBuffer(buffer, offset: 0, index: index) }
        encoder.dispatchThreads(.init(width: width,height: height,depth: 1),
                                threadsPerThreadgroup: .init(width: min(width,32),height: 1,depth: 1))
        encoder.endEncoding()
    }
    run(flux,[output],count,4)
    run(setup,[params,grid],1,1)
    run(classifyCells,[params,grid],8,1)
    run(shift,[params,grid,spectra],1,1)
    cmd.commit()
    cmd.waitUntilCompleted()
    precondition(cmd.status == .completed)
    let flags = grid.contents().advanced(by: flagOffset).assumingMemoryBound(to: UInt8.self)
    let expected: [UInt8] = [1, 0, 0, 2, 0, 3, 0, 1]
    precondition(Array(UnsafeBufferPointer(start: flags, count: expected.count)) == expected,
                 "远端网格应分清盘面、天光、捕获和不同分支之间的边界")
    let values = output.contents().assumingMemoryBound(to: Float.self)
    let radius = 695700.0/(9.5*149597870.7)
    let solidAngle = 2 * Double.pi * (1-sqrt(1-radius*radius))
    let areas = (0..<4).map { j in (0..<count).reduce(0.0) { $0 + Double(values[j*count+$1]) } / solidAngle }
    print("日面覆盖积分 / 解析立体角", areas)
    precondition(areas.allSatisfy { abs($0-1) < 0.002 })
    let samples = spectra.contents().assumingMemoryBound(to: SIMD4<Float>.self)
    let diskTemperature = 11100 * pow(6.0/10,0.75) * pow(1-sqrt(2.023593/10),0.25) * 0.85
    for (j, temperature) in [diskTemperature,5800].enumerated() {
        print("多普勒 1.05 时三个波段的辐亮度比", samples[j])
        for (k, wavelength) in [660.0,545,445].enumerated() {
            let x = 1.438777e7/(wavelength*temperature)
            precondition(abs(Double(samples[j][k]) - expm1(x)/expm1(x/1.05)) < 0.0001)
        }
    }
}
try checkSolarSpectrum()
// 用两个等立体角采样的天球图层检验飞行时使用的光照和辐射转移积分。
func checkDustTransfer() throws {
    let pipe = try gpu.makeComputePipelineState(function: library.makeFunction(name: "checkDustRay")!)
    let integrate = try gpu.makeComputePipelineState(function: library.makeFunction(name: "mapDustLight")!)
    let width = 128, height = 64
    let skyDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: width, height: height, mipmapped: true)
    skyDesc.textureType = .type2DArray
    skyDesc.arrayLength = 2
    skyDesc.storageMode = .shared
    let sky = gpu.makeTexture(descriptor: skyDesc)!
    let desc = MTLTextureDescriptor()
    desc.textureType = .type3D
    desc.width = 25
    desc.height = 9
    desc.depth = 9
    desc.usage = [.shaderRead, .shaderWrite]
    desc.pixelFormat = .rgba16Float
    desc.storageMode = .shared
    let field = gpu.makeTexture(descriptor: desc)!
    let output = gpu.makeBuffer(length: 5 * MemoryLayout<SIMD4<Float>>.stride, options: .storageModeShared)!
    let rays = MTLSize(width: 5, height: 1, depth: 1)
    func sample(_ near: SIMD4<Float16>, _ far: SIMD4<Float16>) -> SIMD4<Float> {
        for (layer, color) in [near,far].enumerated() {
            let pixels = Array(repeating: color, count: width*height)
            sky.replace(region: MTLRegionMake2D(0,0,width,height), mipmapLevel: 0, slice: layer,
                        withBytes: pixels, bytesPerRow: width*8, bytesPerImage: width*height*8)
        }
        let cmd = queue.makeCommandBuffer()!
        let blit = cmd.makeBlitCommandEncoder()!
        blit.generateMipmaps(for: sky)
        blit.endEncoding()
        let map = cmd.makeComputeCommandEncoder()!
        map.setComputePipelineState(integrate)
        map.setTexture(sky, index: 0)
        map.setTexture(field, index: 2)
        map.dispatchThreadgroups(.init(width: field.width, height: field.height, depth: field.depth),
                                 threadsPerThreadgroup: .init(width: integrate.threadExecutionWidth, height: 1, depth: 1))
        map.endEncoding()
        let e = cmd.makeComputeCommandEncoder()!
        e.setComputePipelineState(pipe)
        e.setTexture(field, index: 0)
        e.setBuffer(output, offset: 0, index: 0)
        e.dispatchThreads(rays, threadsPerThreadgroup: rays)
        e.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        precondition(cmd.status == .completed)
        let result = output.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        precondition(result[1] == .zero, "真空中的光深与散射光应为零")
        precondition(abs(result[2].w-result[0].w)>0.03, "沿喉部横移后，光线应穿过不同的尘埃柱")
        let section = [3.77871384, 4.89107384, 6.21759767]  // D03 消光截面，单位为 10⁻²² cm²/H。
        for c in 0..<3 { precondition(abs(Double(result[3][c])-exp(-0.8*section[c]/section[1])) < 1e-6) }
        precondition(result[3].w == 1 && abs(Double(result[4].w)*2.5*2.5*sin(0.8)/0.8-1) < 1e-6,
                     "同一坐标单元的颗粒总数应与洞口的面积半径无关")
        return result[0]
    }
    let white = SIMD4<Float16>(repeating: 1)
    let dark = sample(.zero,.zero), unit = sample(white,white)
    precondition(dark.x == 0 && dark.y == 0 && dark.z == 0 && dark.w > 0)
    let near = sample(white,.zero), far = sample(.zero,white)
    // 这条光线穿过圆柱形喉部内的致密尘丝，两侧入口在此各占 2π 球面度。
    for c in 0..<3 {
        let k = [0.77257346, 1, 1.27121321][c], albedo = [0.67216177, 0.67735987, 0.66721876][c]
        precondition(abs(Double(unit[c]) - albedo * (1-exp(-Double(dark.w)*k))) < 1e-5, "均匀辐射场中的分波段散射强度不符")
        precondition(abs(near[c] - unit[c]/2) < 0.001 && abs(far[c] - unit[c]/2) < 0.001)
        precondition(abs(unit[c]-near[c]-far[c]) < 1e-4, "两侧入口的散射光应按线性辐亮度相加")
    }
    precondition(dark.w == unit.w && dark.w == near.w && dark.w == far.w)
    let transmission = [0.77257346, 1, 1.27121321].map { exp(-Double(dark.w) * $0) }
    print("同一尘丝红、绿、蓝波段的透射率", transmission, "近端、远端与双端的红波段散射辐亮度", near.x, far.x, unit.x)
}

func checkDustMask() throws {
    func pipeline(_ name: String) throws -> MTLComputePipelineState {
        try gpu.makeComputePipelineState(function: library.makeFunction(name: name)!)
    }
    let fill = try pipeline("mapDustDistance"), setup = try pipeline("setDustMaskCase")
    let tile = try pipeline("mapDustTiles"), check = try pipeline("checkDustMask")
    let extent = MTLSize(width: 337, height: 113, depth: 113)
    let distances = gpu.makeBuffer(length: extent.width * extent.height * extent.depth, options: .storageModePrivate)!
    let params = gpu.makeBuffer(length: 512, options: .storageModePrivate)!
    let count = 32768
    let result = gpu.makeBuffer(length: count * MemoryLayout<SIMD4<UInt32>>.stride, options: .storageModeShared)!
    let initCmd = queue.makeCommandBuffer()!, enc = initCmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(fill); enc.setBuffer(distances, offset: 0, index: 0)
    enc.dispatchThreads(extent, threadsPerThreadgroup: MTLSize(width: 4, height: 8, depth: 4))
    enc.endEncoding(); initCmd.commit(); initCmd.waitUntilCompleted()
    precondition(initCmd.status == .completed)
    // width, height, FOV parameter, l/a, look yaw/pitch, observer longitude/latitude, local three-velocity.
    let cases: [[Float]] = [
        [64,63,80,6,0,0,0,0,0,0,0], [145,79,1.2,1.05001,0,0,0.15,-0.35,0,0,0],
        [1281,721,36,3.6,0.055,0.035,0.2,0,0.0001,0,0],
        [3554,2024,72.4757,1.04,0.592754,-0.223574,0.268492,0,-0.000123,0.000033,0],
        [3554,2024,36,0,1.6,0.17,0.8,0.4,-0.00012,0,0.00006],
        [4096,2305,65,-1.05,-0.2,-0.65,1.1,-0.55,0.0001,-0.00006,0.00002],
        [1027,799,41,-2.2,2.1,0.4,-1.3,0.1,0,0.00007,-0.00005],
        [1901,1001,36,-6,3.14159,0,0.45,-0.2,0,0,0],
        [73,41,36,0.15,1.55,0,0.3,0,0,0,0]
    ]
    var totals = SIMD4<UInt64>(repeating: 0)
    for view in cases {
        let width = (Int(view[0])+11)/12, height = (Int(view[1])+11)/12
        let mask = gpu.makeBuffer(length: width * height * 60, options: .storageModePrivate)!
        let cmd = queue.makeCommandBuffer()!, camera = cmd.makeComputeCommandEncoder()!
        camera.setComputePipelineState(setup); camera.setBuffer(params, offset: 0, index: 0)
        view.withUnsafeBytes { camera.setBytes($0.baseAddress!, length: $0.count, index: 1) }
        let one = MTLSize(width: 1, height: 1, depth: 1)
        camera.dispatchThreads(one, threadsPerThreadgroup: one); camera.endEncoding()
        let map = cmd.makeComputeCommandEncoder()!
        map.setComputePipelineState(tile); map.setBuffer(params, offset: 0, index: 0)
        map.setBuffer(distances, offset: 0, index: 1); map.setBuffer(mask, offset: 0, index: 2)
        map.dispatchThreads(MTLSize(width: width, height: height, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
        map.endEncoding()
        let verify = cmd.makeComputeCommandEncoder()!
        verify.setComputePipelineState(check); verify.setBuffer(params, offset: 0, index: 0)
        verify.setBuffer(mask, offset: 0, index: 1); verify.setBuffer(result, offset: 0, index: 2)
        verify.dispatchThreads(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        verify.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
        precondition(cmd.status == .completed)
        let rows = result.contents().assumingMemoryBound(to: SIMD4<UInt32>.self)
        for i in 0..<count { totals &+= SIMD4<UInt64>(truncatingIfNeeded: rows[i]) }
    }
    print("尘埃块核验（漏算、尘团命中、尘丝命中、跳过的积分项）", totals)
    precondition(totals.x == 0 && totals.y > 0 && totals.z > 0 && totals.w > 0)
}
try checkDustMask()

func checkDustAndArcBounds() throws {
    func pipeline(_ name: String) throws -> MTLComputePipelineState {
        try gpu.makeComputePipelineState(function: library.makeFunction(name: name)!)
    }
    let params = gpu.makeBuffer(length: 512, options: .storageModeShared)!
    memset(params.contents(), 0, params.length)
    var coeff = Data(count: 16)
    coeff.append(try Data(contentsOf: URL(fileURLWithPath: "shaders/ellis_rf.f32")))
    coeff.append(Data(count: 65537 * 4))
    let optics = coeff.withUnsafeBytes { gpu.makeBuffer(bytes: $0.baseAddress!, length: $0.count)! }
    let end = 512 * 385 * 64 + 512 * 384 + 16
    let destination = gpu.makeBuffer(length: end + 208 + ringTable.count, options: .storageModeShared)!
    ringTable.copyBytes(to: destination.contents().advanced(by: end + 208).assumingMemoryBound(to: UInt8.self), count: ringTable.count)
    let capacity = 65536, stride = 416
    let jobs = gpu.makeBuffer(length: (capacity + 1) * stride, options: .storageModeShared)!
    let guardStart = jobs.contents().advanced(by: capacity * stride)
    memset(guardStart, 0x5a, stride)
    let count = gpu.makeBuffer(length: 4, options: .storageModeShared)!
    let dims = gpu.makeBuffer(length: 12, options: .storageModeShared)!
    let dust = gpu.makeBuffer(length: 32, options: .storageModeShared)!
    let light = gpu.makeBuffer(length: 32, options: .storageModeShared)!
    let desc = MTLTextureDescriptor(); desc.textureType = .type3D; desc.pixelFormat = .rgba16Float
    desc.width = 1; desc.height = 1; desc.depth = 1
    let field = gpu.makeTexture(descriptor: desc)!
    let cmd = queue.makeCommandBuffer()!
    let one = MTLSize(width: 1, height: 1, depth: 1)
    func invoke(_ name: String, width: Int = 1, _ bind: (MTLComputeCommandEncoder) -> Void) throws {
        let encoder = cmd.makeComputeCommandEncoder()!
        encoder.setComputePipelineState(try pipeline(name)); bind(encoder)
        encoder.dispatchThreads(.init(width: width, height: 1, depth: 1), threadsPerThreadgroup: one); encoder.endEncoding()
    }
    try invoke("checkDustCandidates") { $0.setBuffer(dust, offset: 0, index: 0) }
    try invoke("mapSolarEphemeris", width: 13) { encoder in
        var solarDays: Float = 0
        encoder.setBytes(&solarDays, length: 4, index: 0); encoder.setBuffer(destination, offset: end, index: 1)
    }
    try invoke("checkArcOverflow") { encoder in
        for (i, buffer) in [params,optics,destination,jobs,count,light].enumerated() {
            encoder.setBuffer(buffer, offset: 0, index: i)
        }
        encoder.setTexture(field, index: 0)
    }
    try invoke("sizeEllisArcs") { encoder in
        encoder.setBuffer(count, offset: 0, index: 8); encoder.setBuffer(dims, offset: 0, index: 10)
    }
    cmd.commit(); cmd.waitUntilCompleted(); precondition(cmd.status == .completed)
    let flags = dust.contents().load(as: SIMD4<Int32>.self)
    precondition(flags == SIMD4(repeating: 1), "尘埃边界用例结果 \(flags) \(dust.contents().assumingMemoryBound(to: SIMD4<Int32>.self)[1])")
    let result = light.contents().assumingMemoryBound(to: SIMD4<Float>.self)
    precondition(result[0].w == Float(capacity) && result[1].w == 1)
    for channel in 0..<3 {
        precondition(result[0][channel] > 0 && abs(result[0][channel]-result[1][channel]) <= 1e-6 * result[0][channel])
    }
    let n = count.contents().load(as: UInt32.self), dispatch = dims.contents().assumingMemoryBound(to: UInt32.self)
    precondition(n == capacity + 1 && dispatch[0] == capacity && dispatch[1] == 1 && dispatch[2] == 1)
    precondition(UnsafeRawBufferPointer(start:guardStart,count:stride).allSatisfy { $0 == 0x5a })
    print("尘团唯一格、切线、空段与 DDA 上限通过，光弧容量溢出后逐通道辐亮度与直接积分相符")
}
try checkDustAndArcBounds()

try checkDustTransfer()

// 这三条测地线分别在第一、第二和第三次穿越盘面时首次遇到发光气体。
let classify = try gpu.makeComputePipelineState(function: library.makeFunction(name: "checkFirstEmission")!)
let hits = gpu.makeBuffer(length: 6*4, options: .storageModeShared)!
let rayCommand = queue.makeCommandBuffer()!
let rays = rayCommand.makeComputeCommandEncoder()!
rays.setComputePipelineState(classify)
rays.setBuffer(hits, offset: 0, index: 0)
rays.dispatchThreads(.init(width: 3,height: 1,depth: 1), threadsPerThreadgroup: .init(width: 3,height: 1,depth: 1))
rays.endEncoding()
rayCommand.commit()
rayCommand.waitUntilCompleted()
precondition(rayCommand.status == .completed)
let hitData = hits.contents().assumingMemoryBound(to: Float.self)
for (order,radius) in [Float(11.572),25.788,21.879].enumerated() {
    precondition(hitData[2*order] == Float(order) && abs(hitData[2*order+1]-radius) < 0.1)
}

// 对实时气体密度场独立积分，核验各阶盘像的通量。
func checkHigherImages(at radius: Float) throws {
    let initParams = try gpu.makeComputePipelineState(function: library.makeFunction(name: "setInfallObserver")!)
    let high = try gpu.makeComputePipelineState(function: library.makeFunction(name: "mapHigherImages")!)
    let params = gpu.makeBuffer(length: 256)!
    let ref = try gpu.makeComputePipelineState(function: library.makeFunction(name: "referenceFlux")!)
    let gasCheck = try gpu.makeComputePipelineState(function: library.makeFunction(name: "checkGas")!)
    let azimuth = 384, strips = 2*21*64
    let samples = gpu.makeBuffer(length: azimuth*strips*16, options: .storageModeShared)!
    let densities = gpu.makeBuffer(length: 8, options: .storageModeShared)!
    let width=64, height=32
    let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: width, height: height, mipmapped: false)
    desc.textureType = .type2DArray
    desc.arrayLength = 10
    desc.storageMode = .shared
    desc.usage = [.shaderRead,.shaderWrite]
    let map = gpu.makeTexture(descriptor: desc)!
    let cmd = queue.makeCommandBuffer()!
    let setup = cmd.makeComputeCommandEncoder()!
    setup.setComputePipelineState(initParams)
    setup.setBuffer(params, offset: 0, index: 0)
    var observerRadius = radius
    setup.setBytes(&observerRadius, length: MemoryLayout<Float>.size, index: 1)
    let single = MTLSize(width: 1,height: 1,depth: 1)
    setup.dispatchThreadgroups(single, threadsPerThreadgroup: single)
    setup.endEncoding()
    let trace = cmd.makeComputeCommandEncoder()!
    trace.setComputePipelineState(high)
    trace.setBuffer(params, offset: 0, index: 0)
    trace.setTexture(map, index: 2)
    trace.dispatchThreadgroups(.init(width: width,height: height,depth: 1),
                               threadsPerThreadgroup: .init(width: high.threadExecutionWidth,height: 1,depth: 1))
    trace.endEncoding()
    let integrate = cmd.makeComputeCommandEncoder()!
    integrate.setComputePipelineState(ref)
    integrate.setBuffer(params, offset: 0, index: 0)
    integrate.setBuffer(samples, offset: 0, index: 1)
    integrate.dispatchThreads(.init(width: azimuth, height: strips, depth: 1), threadsPerThreadgroup: .init(width: 16, height: 8, depth: 1))
    integrate.endEncoding()
    let sampleGas = cmd.makeComputeCommandEncoder()!
    sampleGas.setComputePipelineState(gasCheck)
    sampleGas.setBuffer(densities, offset: 0, index: 0)
    sampleGas.dispatchThreads(single, threadsPerThreadgroup: single)
    sampleGas.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()
    precondition(cmd.status == .completed)
    let density = densities.contents().assumingMemoryBound(to: Float.self)
    precondition(abs(density[0]-0.87451607) < 1e-5 && abs(density[1]) < 1e-6)
    let samplesPtr = samples.contents().assumingMemoryBound(to: SIMD4<Float>.self)
    var reference = SIMD3<Double>(repeating: 0)
    for i in 0..<azimuth*strips {
        let row = samplesPtr[i]
        reference += SIMD3(Double(row.x),Double(row.y),Double(row.z))
    }
    var pixels = [Float16](repeating: 0, count: width*height*4)
    for layer in 3...5 {
        map.getBytes(&pixels, bytesPerRow: width*8, bytesPerImage: width*height*8, from: MTLRegionMake2D(0,0,width,height), mipmapLevel: 0, slice: layer)
        var flux: Double = 0
        for j in stride(from: 0,to: pixels.count,by: 4) {
            flux += Double(pixels[j])*0.2126 + Double(pixels[j+1])*0.7152 + Double(pixels[j+2])*0.0722
            precondition(abs(Float(pixels[j+3])) <= 0.501)
        }
        let mean = flux/Double(width*height)
        print("落体半径", radius, "盘像阶次与平均辐亮度", layer-1, mean, "独立积分结果", reference[layer-3])
        precondition(abs(mean/reference[layer-3]-1) < (layer == 5 ? 0.20 : 0.06))
    }
}
for radius: Float in [10, 3, 2, 0.8] { try checkHigherImages(at: radius) }

let measure = try gpu.makeComputePipelineState(function: library.makeFunction(name: "measureShipLight")!)
let reduceShadow = try gpu.makeComputePipelineState(function: library.makeFunction(name: "shipShadowBounds")!)
let profile = try gpu.makeComputePipelineState(function: library.makeFunction(name: "profile")!)
let config = MTLRenderPipelineDescriptor()
config.depthAttachmentPixelFormat = .depth16Unorm
config.vertexFunction = library.makeFunction(name: "blocker")
let caster = try gpu.makeRenderPipelineState(descriptor: config)
let ds = MTLDepthStencilDescriptor()
ds.isDepthWriteEnabled = true
ds.depthCompareFunction = .always
let writeDepth = gpu.makeDepthStencilState(descriptor: ds)!
let envDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: 128, height: 64, mipmapped: false)
envDesc.textureType = .type2DArray
envDesc.arrayLength = 3
let environment = gpu.makeTexture(descriptor: envDesc)!
let texture = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .depth16Unorm, width: 768, height: 768, mipmapped: false)
texture.textureType = .type2DArray
texture.storageMode = .private
texture.usage = [.renderTarget, .shaderRead]
let shadow = gpu.makeTexture(descriptor: texture)!
let light = gpu.makeBuffer(length: 13*48, options: .storageModeShared)!
let output = gpu.makeBuffer(length: 2*1025*4, options: .storageModeShared)!
let tileCount = shadow.width / 16
let shadowBounds = gpu.makeBuffer(length: tileCount*tileCount*8, options: .storageModePrivate)!

func shadowWidth(angle: Double, gap: Float, thin: Bool = false, on shadowMap: MTLTexture = shadow) -> (width: Float, center: Float) {
    var map = [Float](repeating: 0, count: 128*64*4)
    var secondary = map
    for y in 0..<64 {
        for x in 0..<128 {
            let z = 2*(Double(y)+0.5)/64-1, phi = 2*Double.pi*((Double(x)+0.5)/128-0.5)
            let lit: Float = sqrt(1-z*z)*cos(phi) > cos(angle*Double.pi/180) ? 1 : 0
            let tilted = sqrt(1-z*z)*cos(phi-0.70) > cos(0.105)
            for k in 0..<3 {
                map[(128*y+x)*4+k] = lit
                secondary[(128*y+x)*4+k] = tilted ? 0.3 : 0
            }
        }
    }
    environment.replace(region: MTLRegionMake2D(0,0,128,64), mipmapLevel: 0, slice: 1, withBytes: map, bytesPerRow: 128*16, bytesPerImage: 128*64*16)
    environment.replace(region: MTLRegionMake2D(0,0,128,64), mipmapLevel: 0, slice: 2, withBytes: secondary, bytesPerRow: 128*16, bytesPerImage: 128*64*16)
    let cmd = queue.makeCommandBuffer()!
    let probe = cmd.makeComputeCommandEncoder()!
    // Params 全为零时选取输入天光中的盘面辐射通道。
    let params = [UInt8](repeating: 0, count: 256)
    probe.setComputePipelineState(measure)
    probe.setBytes(params, length: params.count, index: 0)
    probe.setBuffer(light, offset: 0, index: 1)
    probe.setTexture(environment, index: 0)
    probe.dispatchThreadgroups(.init(width: 13,height: 1,depth: 1), threadsPerThreadgroup: .init(width: 128,height: 1,depth: 1))
    probe.endEncoding()

    let pass = MTLRenderPassDescriptor()
    pass.depthAttachment.texture = shadowMap
    pass.depthAttachment.loadAction = .clear
    pass.depthAttachment.clearDepth = 0.5
    pass.depthAttachment.storeAction = .store
    let draw = cmd.makeRenderCommandEncoder(descriptor: pass)!
    draw.setRenderPipelineState(caster)
    draw.setDepthStencilState(writeDepth)
    var depth: Float = 0.5-gap/3.1
    draw.setVertexBytes(&depth, length: 4, index: 0)
    draw.setScissorRect(.init(x: thin ? shadowMap.width/2-4 : 0, y: 0, width: thin ? 8 : shadowMap.width/2, height: shadowMap.height))
    draw.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    draw.endEncoding()

    if shadowMap.width == shadowMap.height && shadowMap.width % 16 == 0 {
        let reduce = cmd.makeComputeCommandEncoder()!
        reduce.setComputePipelineState(reduceShadow)
        reduce.setTexture(shadowMap, index: 0)
        reduce.setBuffer(shadowBounds, offset: 0, index: 0)
        reduce.dispatchThreadgroups(.init(width: shadowMap.width / 16, height: shadowMap.height / 16, depth: 1),
                                    threadsPerThreadgroup: .init(width: reduceShadow.threadExecutionWidth, height: 1, depth: 1))
        reduce.endEncoding()
    }

    let scan = cmd.makeComputeCommandEncoder()!
    scan.setComputePipelineState(profile)
    scan.setBuffer(light, offset: 0, index: 0)
    scan.setBuffer(output, offset: 0, index: 1)
    scan.setBuffer(shadowBounds, offset: 0, index: 2)
    scan.setTexture(shadowMap, index: 0)
    scan.dispatchThreads(.init(width: 1025,height: 1,depth: 1), threadsPerThreadgroup: .init(width: 32,height: 1,depth: 1))
    scan.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()
    precondition(cmd.status == .completed)
    let probes = light.contents().assumingMemoryBound(to: Float.self)
    let primary = 6*12, second = 12*12
    precondition(probes[primary] > probes[second] && probes[second] > 0)
    precondition(abs(probes[primary+5]) < 0.01 && probes[second+5] > 0.6)
    precondition(probes[primary+8] > probes[second+8])
    let samples = UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: Float.self), count: 1025)
    precondition(samples.allSatisfy { $0.isFinite && (0...1).contains($0) })
    let accelerated = UnsafeBufferPointer(start: samples.baseAddress! + 1025, count: 1025)
    precondition(samples.elementsEqual(accelerated), "深度界优化改变了半影样本")
    let low = samples.firstIndex { $0 >= 0.1 }!
    let high = samples.firstIndex { $0 >= 0.9 }!
    return (Float(high-low)*0.0005, samples[512])
}

let small = shadowWidth(angle: 8, gap: 0.10).width
let broad = shadowWidth(angle: 24, gap: 0.10).width
let distant = shadowWidth(angle: 24, gap: 0.20).width
let attached = shadowWidth(angle: 24, gap: 0.012, thin: true).center
let detached = shadowWidth(angle: 24, gap: 0.20, thin: true).center
print("10%–90% 半影宽度（船体单位）", small, broad, distant, "细支柱影心的透光比例", attached, detached)
precondition(broad > 2.4*small && broad < 3.8*small)
precondition(distant > 1.7*broad && distant < 2.3*broad)
precondition(attached < 0.05 && detached > 0.6)

// 非整块的小图仍与逐探针比较逐点相等。
texture.width = 47
texture.height = 47
_ = shadowWidth(angle: 24, gap: 0.20, on: gpu.makeTexture(descriptor: texture)!)
