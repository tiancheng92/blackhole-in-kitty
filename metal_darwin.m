#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <simd/simd.h>
#include <math.h>
#include "kerr_api.h"
extern void saturnRingCoefficients(float *table);

#define BLOOM_LEVELS 5

extern float kerrDiskCone(float radius, float latitudeSin);
extern void setPassageCamera(PassageOptics *optics, float radial);

typedef struct {
    float x, y, z, rotating;
    float nx, ny, nz, metal;
    float r, g, b, emission;
    float e0, e1, e2, e3;
} HostShipVertex;

typedef struct {
    uint32_t index;
    float y, z, ny, nz;
} RestBladeVertex;

@interface KerrDevice : NSObject {
  @public
    id<MTLDevice> gpu;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> queueEllisArcs, sizeEllisArcs, finishEllisArcs;
    id<MTLBuffer> arcJobs, arcCount, arcDims, ringCoefficients;
    bool mouthRingUploaded, destinationRingUploaded;
    id<MTLComputePipelineState> mapRays, illuminate, fallRays, flightLight, environmentMap, higherImages, irradiance, shadowBounds;
    id<MTLComputePipelineState> mapDustDistance, mapDustTiles, mapPassageAngles, mapSolarEphemeris, mapDestination, classifyDestination, mapDustBoundaryNear, mapDustBoundaryFar, mapDustLightNear, mapDustLightDynamic;
    id<MTLComputePipelineState> bloomDown, bloomUp, expose;
    id<MTLTexture> hdr, bloom[BLOOM_LEVELS], environment, wormholeEnvironment, dustBoundary, dustNearStatic, dustLight;
    id<MTLBuffer> dustDistances, dustMasks, destinationGrid, mouthGrid, grid, tileHasDisk, output, hullVertices, hullIndices, shipLight, shadowRanges, passageOptics;
    id<MTLRenderPipelineState> hullPipeline, passageHullPipeline, shadowPipeline;
    id<MTLRenderPipelineState> singleHullPipeline;
    id<MTLDepthStencilState> depthTest;
    id<MTLComputePipelineState> panelFlux;
    id<MTLBuffer> panelFluxSums;
    id<MTLTexture> depth, shadow;
    // M5 硬件光线追踪加速结构（旋转环舱、对接适配器、指令艇外壳与座舱内部）
    id<MTLAccelerationStructure> partBLAS[3], cockpitBLAS, baseShipTLAS, shipTLAS;
    id<MTLBuffer> rtScratch, rtInstances, rtFaceMap;
    MTLPrimitiveAccelerationStructureDescriptor *hullRefit;
    NSData *bladeRest[2];
    float bladeOpening[2];
    uint32_t rtBaseOffsets[4];
    NSUInteger hullIndexCount, stationPrefixCount;
    int width, height;
    Params dustMouth, lastScene;
    float lastKerrRadius, lastDiskLatitude, lastPanoramaYaw;
    bool mouthReady, dustDistancesReady, tileHasDiskValid, shadowRangesReady;
}
@end
@implementation KerrDevice
@end

static id<MTLComputePipelineState> scenePipeline(id<MTLDevice> gpu, id<MTLLibrary> lib,
                                                 NSString *name, bool flight, NSError **error) {
    MTLFunctionConstantValues *values = [MTLFunctionConstantValues new];
    [values setConstantValue:&flight type:MTLDataTypeBool atIndex:0];
    id<MTLFunction> function = [lib newFunctionWithName:name constantValues:values error:error];
    return function ? [gpu newComputePipelineStateWithFunction:function error:error] : nil;
}
static id<MTLRenderPipelineState> shipPipeline(id<MTLDevice> gpu, id<MTLLibrary> lib,
                                               bool shadow, bool passage, bool solo, NSError **error) {
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
    d.depthAttachmentPixelFormat = MTLPixelFormatDepth16Unorm;
    d.vertexFunction = [lib newFunctionWithName:shadow ? @"shipShadowVertex" : @"shipVertexMain"];
    if (!shadow) {
        d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
        MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
        [constants setConstantValue:&passage type:MTLDataTypeBool atIndex:1];
        [constants setConstantValue:&solo type:MTLDataTypeBool atIndex:2];
        d.fragmentFunction = [lib newFunctionWithName:@"shipFragment" constantValues:constants error:error];
        if (!d.fragmentFunction) return nil;
    }
    return [gpu newRenderPipelineStateWithDescriptor:d error:error];
}

// 与 shaders/ship.metal 中 bodyPoint / bodyVector 完全一致的刚体变换矩阵构造。
static simd_float3 hostRotateXY(simd_float3 v, float a) {
    float c = cosf(a), s = sinf(a);
    return simd_make_float3(c * v.x - s * v.y, s * v.x + c * v.y, v.z);
}
static simd_float3 hostOrient(simd_float3 v, float yaw, float pitch) {
    float cp = cosf(pitch), sp = sinf(pitch);
    float y1 = cp * v.y - sp * v.z, z1 = sp * v.y + cp * v.z;
    float cy = cosf(yaw), sy = sinf(yaw);
    float z2 = cy * z1 - sy * v.x, x2 = sy * z1 + cy * v.x;
    return simd_make_float3(x2, y1, z2);
}
static simd_float3 hostStationOffset(Params p) {
    simd_float3 boatCenter = simd_make_float3(0.f, 0.f, .295f);
    simd_float3 gap = simd_make_float3(1.48f * p.gap * p.gap, .56f * p.gap * p.gap, -1.65f * p.gap);
    if (!p.wormhole) return gap;
    simd_float3 direction = simd_make_float3(p.stationDirection[0], p.stationDirection[1], p.stationDirection[2]);
    return boatCenter + hostOrient(gap - boatCenter, p.berthHeading, p.berthPitch) + fmaxf(0.f, p.stationRange) * direction;
}
static MTLPackedFloat4x3 hostBodyTransform(float part, Params p) {
    float angle = (part > 0.f || (p.wormhole && part < 0.f)) ? p.ringAngle : p.boatAngle;
    simd_float3 pivot = (p.wormhole && part == 0.f) ? simd_make_float3(0.f, 0.f, .295f) : simd_make_float3(0.f, 0.f, 0.f);
    simd_float3 basis[3] = {
        simd_make_float3(1.f, 0.f, 0.f),
        simd_make_float3(0.f, 1.f, 0.f),
        simd_make_float3(0.f, 0.f, 1.f),
    };
    for (int k = 0; k < 3; k++) {
        simd_float3 v = hostRotateXY(basis[k], angle);
        if (p.wormhole) {
            v = (part == 0.f) ? hostOrient(v, p.heading, p.pitch) : hostOrient(v, p.berthHeading, p.berthPitch);
        }
        basis[k] = v;
    }
    simd_float3 negPivot = hostRotateXY(-pivot, angle);
    if (p.wormhole) {
        negPivot = (part == 0.f) ? hostOrient(negPivot, p.heading, p.pitch) : hostOrient(negPivot, p.berthHeading, p.berthPitch);
    }
    simd_float3 trans = negPivot + pivot + (part != 0.f ? hostStationOffset(p) : simd_make_float3(0.f, 0.f, 0.f));
    MTLPackedFloat4x3 m;
    m.columns[0] = MTLPackedFloat3Make(basis[0].x, basis[0].y, basis[0].z);
    m.columns[1] = MTLPackedFloat3Make(basis[1].x, basis[1].y, basis[1].z);
    m.columns[2] = MTLPackedFloat3Make(basis[2].x, basis[2].y, basis[2].z);
    m.columns[3] = MTLPackedFloat3Make(trans.x, trans.y, trans.z);
    return m;
}

static simd_float4x3 hullWorldToLocal(Params p) {
    // 从 TLAS 实际使用的 float 矩阵求逆，使旋转中心与实例的平移完全相同。
    MTLPackedFloat4x3 m = hostBodyTransform(0.f, p);
    simd_float3 basis[4];
    for (int i = 0; i < 4; i++) basis[i] = simd_make_float3(m.columns[i].x, m.columns[i].y, m.columns[i].z);
    simd_float3x3 inverse = simd_inverse((simd_float3x3){basis[0], basis[1], basis[2]});
    return (simd_float4x3){inverse.columns[0], inverse.columns[1], inverse.columns[2], -simd_mul(inverse, basis[3])};
}

static bool soloShip(KerrDevice *r, Params p) {
    return p.wormhole && p.stationRange < 0.f && r->singleHullPipeline;
}

static id<MTLAccelerationStructure> buildPrimitiveBLAS(id<MTLDevice> gpu, id<MTLCommandQueue> queue,
                                                       id<MTLBuffer> vertexBuf, const uint32_t *subIndices,
                                                       NSUInteger triCount, MTLPrimitiveAccelerationStructureDescriptor * __strong *refit) {
    id<MTLBuffer> idxBuf = [gpu newBufferWithBytes:subIndices length:triCount * 3 * sizeof(uint32_t) options:MTLResourceStorageModeShared];
    if (!idxBuf) return nil;
    MTLAccelerationStructureTriangleGeometryDescriptor *geom = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    geom.vertexBuffer = vertexBuf;
    geom.vertexStride = sizeof(HostShipVertex);
    geom.indexBuffer = idxBuf;
    geom.indexType = MTLIndexTypeUInt32;
    geom.triangleCount = triCount;
    geom.opaque = YES;

    MTLPrimitiveAccelerationStructureDescriptor *desc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    desc.geometryDescriptors = @[geom];
    if (refit) { desc.usage = MTLAccelerationStructureUsageRefit; *refit = desc; }
    MTLAccelerationStructureSizes sizes = [gpu accelerationStructureSizesWithDescriptor:desc];
    id<MTLAccelerationStructure> blas = [gpu newAccelerationStructureWithSize:sizes.accelerationStructureSize];
    id<MTLBuffer> scratch = [gpu newBufferWithLength:MAX(sizes.buildScratchBufferSize, 256UL) options:MTLResourceStorageModePrivate];
    if (!blas || !scratch) return nil;

    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLAccelerationStructureCommandEncoder> enc = [cmd accelerationStructureCommandEncoder];
    if (!enc) return nil;
    [enc buildAccelerationStructure:blas descriptor:desc scratchBuffer:scratch scratchBufferOffset:0];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    return cmd.status == MTLCommandBufferStatusCompleted ? blas : nil;
}

void *kerrOpen(const char *source, Params mouth, const void *rf, size_t rfBytes, char *error) {
    @autoreleasepool {
        KerrDevice *r = [KerrDevice new];
        r->dustMouth = mouth;
        r->gpu = MTLCreateSystemDefaultDevice();
        if (!r->gpu) {
            strcpy(error, "找不到支持 Metal 的图形处理器");
            return NULL;
        }
        if (!rf || rfBytes != sizeof(((PassageOptics *)0)->rf)) {
            strcpy(error, "虫洞光线系数表尺寸有误");
            return NULL;
        }
        r->passageOptics = [r->gpu newBufferWithLength:sizeof(PassageOptics) options:MTLResourceStorageModeShared];
        if (!r->passageOptics) { strcpy(error, "无法分配虫洞光线系数表"); return NULL; }
        PassageOptics *optics = r->passageOptics.contents;
        memcpy(optics->rf, rf, rfBytes);
        r->queue = [r->gpu newCommandQueue];
        NSError *err = nil;
        id<MTLLibrary> lib = [r->gpu newLibraryWithSource:[NSString stringWithUTF8String:source]
                                                  options:nil
                                                    error:&err];
        if (lib) {
            r->queueEllisArcs = [r->gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"queueEllisArcs"] error:&err];
            r->sizeEllisArcs = [r->gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"sizeEllisArcs"] error:&err];
            r->finishEllisArcs = [r->gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"finishEllisArcs"] error:&err];
            r->shadowPipeline = shipPipeline(r->gpu, lib, true, false, false, &err);
            r->hullPipeline = shipPipeline(r->gpu, lib, false, false, false, &err);
            r->passageHullPipeline = shipPipeline(r->gpu, lib, false, true, false, &err);
            r->singleHullPipeline = shipPipeline(r->gpu, lib, false, true, true, NULL);
            r->mapRays = scenePipeline(r->gpu, lib, @"mapRays", false, &err);
            r->fallRays = scenePipeline(r->gpu, lib, @"mapRays", true, &err);
            r->illuminate = scenePipeline(r->gpu, lib, @"illuminate", false, &err);
            r->flightLight = scenePipeline(r->gpu, lib, @"illuminate", true, &err);
            r->panelFlux = [r->gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"measurePanelFlux"] error:&err];
            r->environmentMap = [r->gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mapShipEnvironment"] error:&err];
            r->mapDustDistance = [r->gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mapDustDistance"] error:&err];
            r->mapDustTiles = [r->gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mapDustTiles"] error:&err];
            r->mapSolarEphemeris = [r->gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mapSolarEphemeris"] error:&err];
            r->mapPassageAngles = [r->gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mapPassageAngles"] error:&err];
            r->mapDestination = [r->gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mapDestination"] error:&err];
            r->classifyDestination = [r->gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"classifyDestination"] error:&err];
            r->mapDustBoundaryNear = [r->gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mapDustBoundaryNear"] error:&err];
            r->mapDustBoundaryFar = [r->gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mapDustBoundaryFar"] error:&err];
            r->mapDustLightNear = [r->gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mapDustLightNear"] error:&err];
            r->mapDustLightDynamic = [r->gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mapDustLightDynamic"] error:&err];
            r->higherImages = [r->gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"mapHigherImages"] error:&err];
            r->shadowBounds = [r->gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"shipShadowBounds"] error:&err];
            r->irradiance = [r->gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"measureShipLight"] error:&err];
            r->bloomDown = [r->gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bloomDownsample"] error:&err];
            r->bloomUp = [r->gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bloomUpsample"] error:&err];
            r->expose = [r->gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"expose"] error:&err];
        }
        if (!r->queue || !r->hullPipeline || !r->passageHullPipeline || !r->shadowPipeline || !r->mapRays || !r->illuminate || !r->fallRays ||
            !r->flightLight || !r->mapPassageAngles || !r->mapSolarEphemeris || !r->panelFlux || !r->environmentMap || !r->mapDestination || !r->classifyDestination || !r->mapDustBoundaryNear || !r->mapDustBoundaryFar ||
            !r->mapDustLightNear || !r->mapDustLightDynamic || !r->higherImages || !r->irradiance || !r->bloomDown ||
            !r->bloomUp || !r->expose) {
            snprintf(error, 2048, "无法初始化渲染管线（%s，错误码 %ld：%s）",
                     err.domain.UTF8String ?: "Metal", (long)err.code,
                     err.localizedDescription.UTF8String ?: "");
            return NULL;
        }
        MTLTextureDescriptor *mouths = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                          width:512 height:256 mipmapped:YES];
        mouths.textureType = MTLTextureType2DArray;
        mouths.arrayLength = 2;
        mouths.storageMode = MTLStorageModePrivate;
        mouths.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        r->dustBoundary = [r->gpu newTextureWithDescriptor:mouths];

        MTLTextureDescriptor *dust = [MTLTextureDescriptor new];
        dust.textureType = MTLTextureType3D;
        dust.pixelFormat = MTLPixelFormatRGBA16Float;
        dust.width = DUST_RADII;
        dust.height = dust.depth = DUST_ANGLES;
        dust.storageMode = MTLStorageModePrivate;
        dust.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        r->dustNearStatic = [r->gpu newTextureWithDescriptor:dust];
        r->dustLight = [r->gpu newTextureWithDescriptor:dust];
        if (!r->dustBoundary || !r->dustNearStatic || !r->dustLight) {
            strcpy(error, "无法分配照明缓冲区");
            return NULL;
        }
        return (__bridge_retained void *)r;
    }
}
static void dispatchOn(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> pipe, int w, int h, int groupWidth) {
    [e setComputePipelineState:pipe];
    [e dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(groupWidth, 8, 1)];
}
static void dispatch(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> pipe, int w, int h, int groupWidth) {
    dispatchOn(e, pipe, w, h, groupWidth);
    [e endEncoding];
}
// 可选缓冲区不足时，着色器仍可逐条光线积分所有尘埃段。
static bool prepareDustTiles(KerrDevice *r, id<MTLComputeCommandEncoder> e, Params p) {
    if (!r->mapDustDistance || !r->mapDustTiles) return false;
    MTLSize volume = MTLSizeMake(DUST_DISTANCE_WIDTH,DUST_DISTANCE_HEIGHT,DUST_DISTANCE_HEIGHT);
    if (!r->dustDistances)
        r->dustDistances = [r->gpu newBufferWithLength:volume.width * volume.height * volume.depth options:MTLResourceStorageModePrivate];
    int width = (p.width + DUST_TILE - 1) / DUST_TILE, height = (p.height + DUST_TILE - 1) / DUST_TILE;
    NSUInteger bytes = (NSUInteger)width * height * sizeof(DustTileInfo);
    if (r->dustMasks.length != bytes)
        r->dustMasks = [r->gpu newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    if (!r->dustDistances || !r->dustMasks) return false;
    if (!r->dustDistancesReady) {
        [e setComputePipelineState:r->mapDustDistance];
        [e setBuffer:r->dustDistances offset:0 atIndex:0];
        [e dispatchThreads:volume threadsPerThreadgroup:MTLSizeMake(4,8,4)];
    }
    [e setBytes:&p length:sizeof(p) atIndex:0];
    [e setBuffer:r->dustDistances offset:0 atIndex:1];
    [e setBuffer:r->dustMasks offset:0 atIndex:2];
    dispatchOn(e, r->mapDustTiles, width, height, 8);
    return true;
}
static id<MTLBuffer> ringSkyGrid(KerrDevice *r, id<MTLCommandBuffer> cmd, NSUInteger gridBytes, id<MTLBuffer> grid) {
    if (!r->ringCoefficients) {
        r->ringCoefficients = [r->gpu newBufferWithLength:RING_TABLE_BYTES options:MTLResourceStorageModeShared];
        if (!r->ringCoefficients) return nil;
        saturnRingCoefficients(r->ringCoefficients.contents);
    }
    if (!grid) grid = [r->gpu newBufferWithLength:gridBytes + RING_TABLE_BYTES options:MTLResourceStorageModePrivate];
    if (!grid) return nil;
    id<MTLBlitCommandEncoder> copy = [cmd blitCommandEncoder];
    if (!copy) return nil;
    [copy copyFromBuffer:r->ringCoefficients sourceOffset:0 toBuffer:grid destinationOffset:gridBytes size:RING_TABLE_BYTES];
    [copy endEncoding];
    return grid;
}

static void mapSky(KerrDevice *r, id<MTLComputeCommandEncoder> e, Params p, id<MTLBuffer> grid) {
    [e setBytes:&p length:sizeof(p) atIndex:0];
    [e setBuffer:grid offset:0 atIndex:1];
    float diskCone = kerrDiskCone(p.kerrObserver, p.diskLatitude);
    [e setBytes:&diskCone length:sizeof(diskCone) atIndex:2];
    dispatchOn(e, r->mapDestination, DEST_ANGLES, DEST_RADII + 1, 16);
    [e setBytes:&p length:sizeof(p) atIndex:0];
    [e setBuffer:grid offset:0 atIndex:1];
    dispatchOn(e, r->classifyDestination, DEST_ANGLES, DEST_RADII, 16);
}

const char *kerrShipMesh(void *ctx, const void *vertices, size_t bytes, const void *indices, size_t count, size_t exteriorCount) {
    @autoreleasepool {
        KerrDevice *r = (__bridge KerrDevice *)ctx;
        r->hullVertices = [r->gpu newBufferWithBytes:vertices length:bytes options:MTLResourceStorageModeShared];
        r->hullIndices = [r->gpu newBufferWithBytes:indices length:count * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        if (!r->hullVertices || !r->hullIndices) return "无法分配飞船顶点或索引缓冲区";

        // 拆分旋转环舱、对接适配器、指令艇外壳与座舱内部网格，构建硬件光线追踪加速结构（BLAS + TLAS）。
        const HostShipVertex *verts = (const HostShipVertex *)vertices;
        NSMutableData *blades[2] = {[NSMutableData data], [NSMutableData data]};
        for (NSUInteger i = 0; i < bytes / sizeof(*verts); ++i) {
            HostShipVertex v = verts[i];
            if (v.e0 != -2.f && v.e0 != -3.f) continue;
            RestBladeVertex rest = {(uint32_t)i, v.y - v.e1, v.z - v.e2, v.ny, v.nz};
            [blades[v.e0 == -3.f] appendBytes:&rest length:sizeof(rest)];
        }
        for (int bank = 0; bank < 2; ++bank) {
            r->bladeRest[bank] = blades[bank];
            r->bladeOpening[bank] = 0.f;
        }
        r->lastScene.width = 0;
        const uint32_t *idx = (const uint32_t *)indices;
        NSUInteger totalTris = count / 3, extTris = exteriorCount / 3, cabinTris = totalTris - extTris;
        NSMutableData *partIdx[3] = {[NSMutableData data], [NSMutableData data], [NSMutableData data]};
        NSMutableData *partFaces[3] = {[NSMutableData data], [NSMutableData data], [NSMutableData data]};
        r->stationPrefixCount = 0;
        for (NSUInteger t = 0; t < extTris; t++) {
            uint32_t f = (uint32_t)(t * 3);
            float rot = verts[idx[f]].rotating;
            // 记录完全属于站体的前缀。空间站隐藏时，阴影通道可以跳过这些三角形。
            if (f == r->stationPrefixCount && rot != 0.f &&
                verts[idx[f + 1]].rotating != 0.f && verts[idx[f + 2]].rotating != 0.f)
                r->stationPrefixCount += 3;
            int bucket = rot > 0.f ? 0 : (rot < 0.f ? 1 : 2);
            [partIdx[bucket] appendBytes:&idx[f] length:3 * sizeof(uint32_t)];
            [partFaces[bucket] appendBytes:&f length:sizeof(uint32_t)];
        }
        NSMutableData *allFaces = [NSMutableData dataWithCapacity:totalTris * sizeof(uint32_t)];
        for (int b = 0; b < 3; b++) {
            r->rtBaseOffsets[b] = (uint32_t)(allFaces.length / sizeof(uint32_t));
            [allFaces appendData:partFaces[b]];
            NSUInteger tris = partFaces[b].length / sizeof(uint32_t);
            r->partBLAS[b] = buildPrimitiveBLAS(r->gpu, r->queue, r->hullVertices, partIdx[b].bytes, tris, b == 2 ? &r->hullRefit : NULL);
            if (!r->partBLAS[b]) return "无法构建船体光追加速结构";
        }
        r->rtBaseOffsets[3] = (uint32_t)(allFaces.length / sizeof(uint32_t));
        for (NSUInteger t = extTris; t < totalTris; t++) {
            uint32_t f = (uint32_t)(t * 3);
            [allFaces appendBytes:&f length:sizeof(uint32_t)];
        }
        r->cockpitBLAS = buildPrimitiveBLAS(r->gpu, r->queue, r->hullVertices, &idx[exteriorCount], cabinTris, NULL);
        if (!r->cockpitBLAS) return "无法构建座舱光追加速结构";
        r->rtFaceMap = [r->gpu newBufferWithBytes:allFaces.bytes length:allFaces.length options:MTLResourceStorageModeShared];
        r->rtInstances = [r->gpu newBufferWithLength:3 * sizeof(MTLAccelerationStructureInstanceDescriptor)
                                             options:MTLResourceStorageModeShared];

        MTLAccelerationStructureInstanceDescriptor *initInst = (MTLAccelerationStructureInstanceDescriptor *)r->rtInstances.contents;
        if (!initInst || !r->rtFaceMap) return "无法分配飞船光追实例或面索引缓冲区";
        for (int i = 0; i < 3; i++) {
            memset(&initInst[i], 0, sizeof(initInst[i]));
            initInst[i].transformationMatrix = hostBodyTransform(i == 0 ? 1.f : (i == 1 ? -1.f : 0.f), r->dustMouth);
            initInst[i].options = MTLAccelerationStructureInstanceOptionOpaque;
            initInst[i].mask = 0xffu;
            initInst[i].accelerationStructureIndex = (uint32_t)i;
        }
        MTLInstanceAccelerationStructureDescriptor *tlasDesc = [MTLInstanceAccelerationStructureDescriptor descriptor];
        tlasDesc.usage = MTLAccelerationStructureUsageRefit;
        tlasDesc.instancedAccelerationStructures = @[r->partBLAS[0], r->partBLAS[1], r->partBLAS[2]];
        tlasDesc.instanceCount = 3;
        tlasDesc.instanceDescriptorBuffer = r->rtInstances;
        MTLAccelerationStructureSizes tlasSizes = [r->gpu accelerationStructureSizesWithDescriptor:tlasDesc];
        r->baseShipTLAS = [r->gpu newAccelerationStructureWithSize:tlasSizes.accelerationStructureSize];
        r->shipTLAS = [r->gpu newAccelerationStructureWithSize:tlasSizes.accelerationStructureSize];
        NSUInteger scratchLen = MAX(MAX(tlasSizes.buildScratchBufferSize, tlasSizes.refitScratchBufferSize), 4096UL);
        scratchLen = MAX(scratchLen, [r->gpu accelerationStructureSizesWithDescriptor:r->hullRefit].refitScratchBufferSize);
        r->rtScratch = [r->gpu newBufferWithLength:scratchLen options:MTLResourceStorageModePrivate];
        if (!r->baseShipTLAS || !r->shipTLAS || !r->rtScratch) return "无法分配飞船顶层光追加速结构";
        id<MTLCommandBuffer> initCmd = [r->queue commandBuffer];
        id<MTLAccelerationStructureCommandEncoder> initEnc = [initCmd accelerationStructureCommandEncoder];
        if (!initEnc) return "无法创建飞船顶层光追构建命令";
        [initEnc buildAccelerationStructure:r->baseShipTLAS descriptor:tlasDesc scratchBuffer:r->rtScratch scratchBufferOffset:0];
        [initEnc endEncoding];
        [initCmd commit];
        [initCmd waitUntilCompleted];
        if (initCmd.status != MTLCommandBufferStatusCompleted) return "飞船顶层光追加速结构构建失败";

        MTLTextureDescriptor *environment = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                                               width:128 height:64 mipmapped:YES];
        environment.textureType = MTLTextureType2DArray;
        environment.arrayLength = 1 + DISK_IMAGE_ORDERS;
        environment.storageMode = MTLStorageModePrivate;
        environment.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        r->environment = [r->gpu newTextureWithDescriptor:environment];
        // 虫洞环境光只写和采样第 0 层。其余九层在自由落体中才存放各阶盘像。
        r->wormholeEnvironment = [r->environment newTextureViewWithPixelFormat:environment.pixelFormat
                                      textureType:MTLTextureType2DArray levels:NSMakeRange(0, environment.mipmapLevelCount)
                                           slices:NSMakeRange(0, 1)];
        r->panelFluxSums = [r->gpu newBufferWithLength:2 * PANEL_FLUX_GROUPS * sizeof(float) options:MTLResourceStorageModeShared];
        r->shipLight = [r->gpu newBufferWithLength:(CANOPY_PROBE + 1) * 3 * 4 * sizeof(float) options:MTLResourceStorageModePrivate];
        r->hullIndexCount = exteriorCount;

        MTLDepthStencilDescriptor *depth = [MTLDepthStencilDescriptor new];
        depth.depthCompareFunction = MTLCompareFunctionLess;
        depth.depthWriteEnabled = YES;
        r->depthTest = [r->gpu newDepthStencilStateWithDescriptor:depth];

        if (!r->depthTest || !r->panelFluxSums || !r->shipLight || !r->environment) return "无法分配飞船光照或深度资源";
        return NULL;
    }
}

static void activeShadowRange(Params p, NSUInteger *firstSlice, NSUInteger *sliceCount) {
    if (p.wormhole) { *firstSlice = 0; *sliceCount = 6; return; }
    switch (p.shadowImage) {
        case 1: *firstSlice = 6;  *sliceCount = 6;  return;
        case 2: *firstSlice = 12; *sliceCount = 6;  return;
        case 3: *firstSlice = 18; *sliceCount = CANOPY_PROBE - 18; return;
        case 4: *firstSlice = 6;  *sliceCount = 12; return;
        default: *firstSlice = 6; *sliceCount = CANOPY_PROBE - 6; return;
    }
}

static bool sameShipLighting(Params previous, Params scene) {
    // 仅排除观察相机参数。场景时间、航段、船姿及盘像模式均须参与比较。
    previous.yaw = scene.yaw;
    previous.se = scene.se;
    previous.ce = scene.ce;
    previous.sr = scene.sr;
    previous.cr = scene.cr;
    previous.scale = scene.scale;
    previous.closeView = scene.closeView;
    return memcmp(&previous, &scene, sizeof(scene)) == 0;
}

// kerrFrame waits for completion before returning, so only completed frames share these vertices.
static bool poseLouvers(KerrDevice *r, Params p) {
    HostShipVertex *vertices = r->hullVertices.contents;
    bool moved = false;
    for (int bank = 0; bank < 2; ++bank) {
        float opening = fminf(1.f, fmaxf(0.f, p.louverOpen[bank]));
        if (opening == r->bladeOpening[bank]) continue;
        float angle = opening * (75.f * (float)M_PI / 180.f);
        float cs = cosf(angle), sn = sinf(angle);
        NSData *data = r->bladeRest[bank];
        const RestBladeVertex *rest = data.bytes;
        for (NSUInteger i = 0; i < data.length / sizeof(*rest); ++i) {
            RestBladeVertex b = rest[i];
            HostShipVertex *v = vertices + b.index;
            v->y = v->e1 + cs*b.y - sn*b.z;
            v->z = v->e2 + sn*b.y + cs*b.z;
            v->ny = cs*b.ny - sn*b.nz;
            v->nz = sn*b.ny + cs*b.nz;
        }
        moved |= data.length != 0;
        r->bladeOpening[bank] = opening;
    }
    return moved;
}

static void updateHardwareTLAS(KerrDevice *r, id<MTLCommandBuffer> cmd, Params p) {
    MTLAccelerationStructureInstanceDescriptor *inst = (MTLAccelerationStructureInstanceDescriptor *)r->rtInstances.contents;
    const float parts[3] = {1.f, -1.f, 0.f};
    for (int i = 0; i < 3; i++) {
        memset(&inst[i], 0, sizeof(inst[i]));
        inst[i].transformationMatrix = hostBodyTransform(parts[i], p);
        inst[i].options = MTLAccelerationStructureInstanceOptionOpaque;
        inst[i].mask = (parts[i] != 0.f && p.stationRange < 0.f) ? 0u : 0xffu;
        inst[i].accelerationStructureIndex = (uint32_t)i;
    }
    MTLInstanceAccelerationStructureDescriptor *tlasDesc = [MTLInstanceAccelerationStructureDescriptor descriptor];
    tlasDesc.usage = MTLAccelerationStructureUsageRefit;
    tlasDesc.instancedAccelerationStructures = @[r->partBLAS[0], r->partBLAS[1], r->partBLAS[2]];
    tlasDesc.instanceCount = 3;
    tlasDesc.instanceDescriptorBuffer = r->rtInstances;
    id<MTLAccelerationStructureCommandEncoder> enc = [cmd accelerationStructureCommandEncoder];
    [enc refitAccelerationStructure:r->baseShipTLAS descriptor:tlasDesc destination:r->shipTLAS scratchBuffer:r->rtScratch scratchBufferOffset:0];
    [enc endEncoding];
}

static void encodeSky(KerrDevice *r, id<MTLComputeCommandEncoder> encoder, Params p, id<MTLBuffer> skyGrid,
                      bool flight, bool parallelArcs, uint32_t tileMode, uint32_t masked, bool skyFirst) {
    [encoder setBytes:&p length:sizeof(p) atIndex:0];
    [encoder setBuffer:r->grid offset:0 atIndex:1];
    if (flight) [encoder setTexture:r->depth atIndex:0];
    [encoder setTexture:r->hdr atIndex:2];
    [encoder setTexture:r->dustLight atIndex:3];
    [encoder setBuffer:skyGrid offset:0 atIndex:2];
    [encoder setBuffer:r->passageOptics offset:0 atIndex:3];
    [encoder setBuffer:r->tileHasDisk offset:0 atIndex:4];
    [encoder setBytes:&tileMode length:sizeof(tileMode) atIndex:5];
    [encoder setBuffer:(masked ? r->dustMasks : r->passageOptics) offset:0 atIndex:6];
    uint32_t skyFlags = (masked ? SKY_USE_DUST_TILES : 0) | (skyFirst ? SKY_BEFORE_HULL : 0);
    [encoder setBytes:&skyFlags length:sizeof(skyFlags) atIndex:7];
    if (parallelArcs) {
        [encoder setBuffer:r->arcCount offset:0 atIndex:8];
        [encoder setBuffer:r->arcJobs offset:0 atIndex:9];
    }
    [encoder setComputePipelineState:parallelArcs ? r->queueEllisArcs : flight ? r->flightLight : r->illuminate];
    [encoder dispatchThreads:MTLSizeMake(p.width, p.height, 1)
        threadsPerThreadgroup:MTLSizeMake(RAY_GRID_STRIDE, RAY_GRID_STRIDE, 1)];

    if (parallelArcs) {
        [encoder setComputePipelineState:r->sizeEllisArcs];
        [encoder setBuffer:r->arcDims offset:0 atIndex:10];
        [encoder dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        [encoder setComputePipelineState:r->finishEllisArcs];
        NSUInteger lanes = r->finishEllisArcs.threadExecutionWidth;
        [encoder setThreadgroupMemoryLength:lanes * 16 atIndex:0];
        [encoder dispatchThreadgroupsWithIndirectBuffer:r->arcDims indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(lanes,1,1)];
    }
}

static void drawShip(KerrDevice *r, id<MTLCommandBuffer> cmd, Params p, bool shadow, id<MTLBuffer> skyGrid, bool skyFirst) {
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.depthAttachment.texture = shadow ? r->shadow : r->depth;
    NSUInteger firstSlice = 0, sliceCount = 1;
    if (shadow) {
        activeShadowRange(p, &firstSlice, &sliceCount);
        pass.renderTargetArrayLength = firstSlice + sliceCount;
    }
    pass.depthAttachment.loadAction = MTLLoadActionClear;
    pass.depthAttachment.storeAction = MTLStoreActionStore;
    pass.depthAttachment.clearDepth = 1;
    if (!shadow) {
        pass.colorAttachments[0].texture = r->hdr;
        pass.colorAttachments[0].loadAction = skyFirst ? MTLLoadActionLoad : MTLLoadActionDontCare;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    }
    id<MTLRenderCommandEncoder> e = [cmd renderCommandEncoderWithDescriptor:pass];
    bool solo = !shadow && soloShip(r, p);
    id<MTLRenderPipelineState> hull = solo ? r->singleHullPipeline : p.wormhole ? r->passageHullPipeline : r->hullPipeline;
    [e setRenderPipelineState:shadow ? r->shadowPipeline : hull];
    [e setDepthStencilState:r->depthTest];
    [e setVertexBytes:&p length:sizeof(p) atIndex:0];
    [e setVertexBuffer:r->hullVertices offset:0 atIndex:1];
    if (shadow) {
        [e setVertexBuffer:r->shipLight offset:0 atIndex:2];
    } else {
        if (!solo) {
            [e useResource:r->partBLAS[0] usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
            [e useResource:r->partBLAS[1] usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
            [e useResource:r->partBLAS[2] usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
        }
        [e useResource:r->cockpitBLAS usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
        [e setFragmentTexture:r->environment atIndex:3];
        [e setFragmentTexture:r->dustLight atIndex:4];
        [e setFragmentBuffer:skyGrid offset:0 atIndex:6];
        [e setFragmentBuffer:r->passageOptics offset:0 atIndex:11];
        [e setFragmentTexture:r->shadow atIndex:0];
        if (p.wormhole) {
            uint32_t hasBounds = r->shadowRangesReady;
            [e setFragmentBuffer:(hasBounds ? r->shadowRanges : r->passageOptics) offset:0 atIndex:12];
            [e setFragmentBytes:&hasBounds length:sizeof(hasBounds) atIndex:13];
        }
        [e setFragmentBytes:&p length:sizeof(p) atIndex:0];
        [e setFragmentBuffer:r->hullVertices offset:0 atIndex:1];
        [e setFragmentBuffer:r->hullIndices offset:0 atIndex:2];
        [e setFragmentBuffer:r->shipLight offset:0 atIndex:5];
        if (solo) {
            simd_float4x3 inverse = hullWorldToLocal(p);
            [e setFragmentAccelerationStructure:r->partBLAS[2] atBufferIndex:14];
            [e setFragmentBytes:&inverse length:sizeof(inverse) atIndex:15];
        } else {
            [e setFragmentAccelerationStructure:r->shipTLAS atBufferIndex:7];
        }
        [e setFragmentAccelerationStructure:r->cockpitBLAS atBufferIndex:8];
        [e setFragmentBuffer:r->rtFaceMap offset:0 atIndex:9];
        [e setFragmentBytes:r->rtBaseOffsets length:sizeof(r->rtBaseOffsets) atIndex:10];
    }
    NSUInteger firstIndex = shadow && p.stationRange < 0.f ? r->stationPrefixCount : 0;
    [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:r->hullIndexCount - firstIndex
                   indexType:MTLIndexTypeUInt32 indexBuffer:r->hullIndices indexBufferOffset:firstIndex * sizeof(uint32_t)
               instanceCount:sliceCount baseVertex:0 baseInstance:firstSlice];
    [e endEncoding];
}

static void *finishCommandBuffer(KerrDevice *r, id<MTLCommandBuffer> cmd, id<MTLBuffer> target, char *error) {
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) {
        r->lastScene.width = 0;
        r->lastKerrRadius = 0;
        r->bladeOpening[0] = r->bladeOpening[1] = NAN;
        r->mouthReady = false;
        r->tileHasDiskValid = false;
        snprintf(error, 2048, "图形处理器执行渲染指令失败（%s，错误码 %ld）",
                 cmd.error.domain.UTF8String ?: "Metal", (long)cmd.error.code);
        return NULL;
    }
    return target.contents;
}

void kerrPanelFlux(void *ctx, float flux[2]) {
    KerrDevice *r = (__bridge KerrDevice *)ctx;
    const float *sums = r->panelFluxSums.contents;
    for (int side = 0; side < 2; side++) {
        float watts = 0;
        for (int i = 0; i < PANEL_FLUX_GROUPS; i++) watts += sums[side * PANEL_FLUX_GROUPS + i];
        flux[side] = watts;
    }
}

static void *exposeFrame(KerrDevice *r, id<MTLCommandBuffer> cmd, Params p, id<MTLBuffer> target, char *error) {
    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    [e setBytes:&p length:sizeof(p) atIndex:0];
    [e setBuffer:target offset:0 atIndex:1];
    [e setTexture:r->hdr atIndex:0];
    [e setTexture:r->bloom[0] atIndex:1];
    dispatch(e, r->expose, p.width, p.height, 16);
    return finishCommandBuffer(r, cmd, target, error);
}

void *kerrFrame(void *ctx, Params p, int remap, void *shared, size_t sharedSize, char *error) {
    @autoreleasepool {
        KerrDevice *r = (__bridge KerrDevice *)ctx;
        int gw = (p.width + RAY_GRID_STRIDE - 1) / RAY_GRID_STRIDE + 1;
        int gh = (p.height + RAY_GRID_STRIDE - 1) / RAY_GRID_STRIDE + 1;
        if (p.width != r->width || p.height != r->height) {
            r->lastScene.width = 0;
            r->tileHasDiskValid = false;
            r->width = 0; // 任一分配失败后，下次按实际尺寸重建全部帧资源。
            MTLTextureDescriptor *d =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                   width:p.width
                                                                  height:p.height
                                                               mipmapped:NO];
            d.storageMode = MTLStorageModePrivate;
            d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
            r->depth = nil;
            r->hdr = [r->gpu newTextureWithDescriptor:d];
            bool ok = r->hdr != nil;
            int bw = p.width, bh = p.height;
            for (int lvl = 0; lvl < BLOOM_LEVELS; lvl++) {
                bw = MAX(1, (bw + 1) / 2);
                bh = MAX(1, (bh + 1) / 2);
                MTLTextureDescriptor *bd =
                    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                                       width:bw
                                                                      height:bh
                                                                   mipmapped:NO];
                bd.storageMode = MTLStorageModePrivate;
                bd.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                r->bloom[lvl] = [r->gpu newTextureWithDescriptor:bd];
                ok = ok && (r->bloom[lvl] != nil);
            }
            r->grid = [r->gpu newBufferWithLength:(NSUInteger)PATH_BYTES * gw * gh options:MTLResourceStorageModePrivate];
            NSUInteger lanes = r->illuminate.threadExecutionWidth;
            NSUInteger groups = (RAY_GRID_STRIDE * RAY_GRID_STRIDE + lanes - 1) / lanes;
            r->tileHasDisk = [r->gpu newBufferWithLength:(NSUInteger)gw * gh * groups options:MTLResourceStorageModePrivate];
            r->output = nil;
            if (!ok || !r->grid || !r->tileHasDisk) {
                strcpy(error, "无法分配帧缓冲区");
                return NULL;
            }
            r->width = p.width;
            r->height = p.height;
            remap = 1;
        }
        bool flight = p.wormhole || p.radius > 0;
        if (flight && !r->depth) {
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth16Unorm
                                                                                         width:p.width height:p.height mipmapped:NO];
            d.storageMode = MTLStorageModePrivate;
            d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            r->depth = [r->gpu newTextureWithDescriptor:d];
            if (!r->depth) { strcpy(error, "无法分配飞船深度缓冲区"); return NULL; }
        }
        id<MTLBuffer> target;
        if (shared) {
            target = [r->gpu newBufferWithBytesNoCopy:shared length:sharedSize
                                              options:MTLResourceStorageModeShared deallocator:nil];
        } else {
            if (!r->output) r->output = [r->gpu newBufferWithLength:4UL * p.width * p.height
                                                            options:MTLResourceStorageModeShared];
            target = r->output;
        }
        if (!target) { strcpy(error, "无法分配像素输出缓冲区"); return NULL; }

        id<MTLCommandBuffer> cmd = [r->queue commandBuffer];
        Params scene = p;
        scene.gain = 1.f; // 曝光只影响最后的色调映射，HDR 与泛光可原样复用。
        if (memcmp(&scene, &r->lastScene, sizeof(scene)) == 0) {
            return exposeFrame(r, cmd, p, target, error);
        }
        NSUInteger firstSlice = 0, sliceCount = 1;
        activeShadowRange(p, &firstSlice, &sliceCount);
        NSUInteger shadowLayers = firstSlice + sliceCount;
        if (flight && shadowLayers > r->shadow.arrayLength) {
            MTLTextureDescriptor *shadow = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth16Unorm
                                                                                              width:768 height:768 mipmapped:NO];
            shadow.textureType = MTLTextureType2DArray;
            shadow.arrayLength = shadowLayers;
            shadow.storageMode = MTLStorageModePrivate;
            shadow.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            id<MTLTexture> texture = [r->gpu newTextureWithDescriptor:shadow];
            if (!texture) { strcpy(error, "无法分配飞船阴影纹理"); return NULL; }
            r->shadowRangesReady = false;
            r->shadow = texture;
            r->lastScene.width = 0;
        }

        id<MTLBuffer> skyGrid = r->grid;
        if (p.wormhole) {
            NSUInteger bytes = (NSUInteger)DEST_ANGLES * (DEST_RADII + 1) * PATH_BYTES + DEST_ANGLES * DEST_RADII + 16 + SOLAR_EPHEMERIS_BYTES;
            if (!r->mouthRingUploaded) r->mouthGrid = ringSkyGrid(r, cmd, bytes, r->mouthGrid);
            if (!r->mouthGrid) { strcpy(error, "无法为虫洞入口分配光线网格"); return NULL; }
            if (p.kerrObserver != r->dustMouth.kerrObserver || p.diskLatitude != r->dustMouth.diskLatitude) {
                if (!r->destinationRingUploaded) r->destinationGrid = ringSkyGrid(r, cmd, bytes, r->destinationGrid);
                if (!r->destinationGrid) { strcpy(error, "无法为虫洞远端分配光线网格"); return NULL; }
                skyGrid = r->destinationGrid;
            } else {
                skyGrid = r->mouthGrid;
            }
        }

        bool needShipLight = flight && !sameShipLighting(r->lastScene, scene);
        bool skyFirst = needShipLight && p.wormhole && r->lastScene.width && r->lastScene.wormhole &&
            !r->lastScene.beta && !r->lastScene.tangentBeta && !r->lastScene.latitudeBeta &&
            (p.beta || p.tangentBeta || p.latitudeBeta);
        bool updatedDust = p.wormhole && (!r->mouthReady || fabsf(p.time - r->dustMouth.time) >= 1.2f);
        if (p.wormhole && !r->arcJobs) {
            r->arcJobs = [r->gpu newBufferWithLength:MAX_ELLIS_ARC_PIXELS * ELLIS_ARC_PIXEL_BYTES options:MTLResourceStorageModePrivate];
            r->arcCount = [r->gpu newBufferWithLength:16 options:MTLResourceStorageModeShared];
            r->arcDims = [r->gpu newBufferWithLength:16 options:MTLResourceStorageModePrivate];
        }
        bool parallelArcs = p.wormhole && r->queueEllisArcs && r->sizeEllisArcs && r->finishEllisArcs && r->arcJobs && r->arcCount && r->arcDims;
        if (parallelArcs) *(uint32_t*)r->arcCount.contents = 0;
        uint32_t masked = 0;
        uint32_t tileMode = 0;
        if (!flight) {
            if (remap || !r->tileHasDiskValid) {
                tileMode = 1u;
            } else if (p.yaw == r->lastPanoramaYaw) {
                tileMode = 2u;
            }
        } else {
            // 将多个预处理计算核函数合并至单一命令编码器，减少 GPU 屏障开销并允许无依赖任务并发填充核心。
            id<MTLComputeCommandEncoder> pre = [cmd computeCommandEncoder];
            if (p.wormhole) {
                if (!r->mouthReady) mapSky(r, pre, r->dustMouth, r->mouthGrid);
                if (skyGrid == r->destinationGrid && (p.kerrObserver != r->lastKerrRadius || p.diskLatitude != r->lastDiskLatitude)) {
                    mapSky(r, pre, p, skyGrid);
                }
                [pre setComputePipelineState:r->mapSolarEphemeris];
                [pre setBytes:&p.solarDays length:sizeof(p.solarDays) atIndex:0];
                [pre setBuffer:skyGrid offset:skyGrid.length - SOLAR_EPHEMERIS_BYTES - RING_TABLE_BYTES atIndex:1];
                [pre dispatchThreads:MTLSizeMake(13,1,1) threadsPerThreadgroup:MTLSizeMake(13,1,1)];
                if (!r->mouthReady && skyGrid != r->mouthGrid) {
                    [pre setBuffer:r->mouthGrid offset:r->mouthGrid.length - SOLAR_EPHEMERIS_BYTES - RING_TABLE_BYTES atIndex:1];
                    [pre dispatchThreads:MTLSizeMake(13,1,1) threadsPerThreadgroup:MTLSizeMake(13,1,1)];
                }
                if (!r->lastScene.width || !r->lastScene.wormhole || p.radial != r->lastScene.radial) {
                    setPassageCamera(r->passageOptics.contents, p.radial);
                    [pre setComputePipelineState:r->mapPassageAngles];
                    [pre setBytes:&p.radial length:sizeof(p.radial) atIndex:0];
                    [pre setBuffer:r->passageOptics offset:0 atIndex:1];
                    [pre dispatchThreads:MTLSizeMake(PASSAGE_ANGLE_STEPS+1,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                }
                if (updatedDust) {
                    Params source = r->dustMouth;
                    source.time = p.time;
                    source.solarDays = p.solarDays;
                    if (!r->mouthReady) {
                        [pre setBytes:&source length:sizeof(source) atIndex:0];
                        [pre setBuffer:r->mouthGrid offset:0 atIndex:1];
                        [pre setTexture:r->dustBoundary atIndex:2];
                        dispatchOn(pre, r->mapDustBoundaryNear, (int)r->dustBoundary.width, (int)r->dustBoundary.height, 8);
                    }
                    [pre setBytes:&source length:sizeof(source) atIndex:0];
                    [pre setBuffer:r->mouthGrid offset:0 atIndex:1];
                    [pre setTexture:r->dustBoundary atIndex:2];
                    dispatchOn(pre, r->mapDustBoundaryFar, (int)r->dustBoundary.width, (int)r->dustBoundary.height, 8);
                }
                masked = prepareDustTiles(r, pre, p);
            } else if (remap) {
                [pre setBytes:&p length:sizeof(p) atIndex:0];
                [pre setBuffer:r->grid offset:0 atIndex:1];
                dispatchOn(pre, r->fallRays, gw, gh, 16);
            }
            if (needShipLight && !updatedDust) {
                [pre setBytes:&p length:sizeof(p) atIndex:0];
                [pre setTexture:r->environment atIndex:2];
                [pre setTexture:r->dustLight atIndex:3];
                [pre setBuffer:skyGrid offset:0 atIndex:1];
                [pre setBuffer:r->passageOptics offset:0 atIndex:2];
                dispatchOn(pre, r->environmentMap, (int)r->environment.width, (int)r->environment.height, 8);
                if (!p.wormhole) {
                    [pre setComputePipelineState:r->higherImages];
                    [pre setBytes:&p length:sizeof(p) atIndex:0];
                    [pre setTexture:r->environment atIndex:2];
                    [pre dispatchThreadgroups:MTLSizeMake(r->environment.width, r->environment.height, 1)
                        threadsPerThreadgroup:MTLSizeMake(r->higherImages.threadExecutionWidth, 1, 1)];
                }
            }
            [pre endEncoding];

            if (updatedDust) {
                id<MTLBlitCommandEncoder> levels = [cmd blitCommandEncoder];
                [levels generateMipmapsForTexture:r->dustBoundary];
                [levels endEncoding];

                id<MTLComputeCommandEncoder> dust = [cmd computeCommandEncoder];
                if (!r->mouthReady) {
                    [dust setComputePipelineState:r->mapDustLightNear];
                    [dust setTexture:r->dustBoundary atIndex:0];
                    [dust setTexture:r->dustNearStatic atIndex:2];
                    [dust dispatchThreadgroups:MTLSizeMake(DUST_RADII, DUST_ANGLES, DUST_ANGLES)
                         threadsPerThreadgroup:MTLSizeMake(r->mapDustLightNear.threadExecutionWidth, 1, 1)];
                }
                [dust setComputePipelineState:r->mapDustLightDynamic];
                [dust setTexture:r->dustBoundary atIndex:0];
                [dust setTexture:r->dustNearStatic atIndex:1];
                [dust setTexture:r->dustLight atIndex:2];
                [dust dispatchThreadgroups:MTLSizeMake(DUST_RADII, DUST_ANGLES, DUST_ANGLES)
                     threadsPerThreadgroup:MTLSizeMake(r->mapDustLightDynamic.threadExecutionWidth, 1, 1)];
                if (needShipLight) {
                    [dust setBytes:&p length:sizeof(p) atIndex:0];
                    [dust setTexture:r->environment atIndex:2];
                    [dust setTexture:r->dustLight atIndex:3];
                    [dust setBuffer:skyGrid offset:0 atIndex:1];
                    [dust setBuffer:r->passageOptics offset:0 atIndex:2];
                    dispatchOn(dust, r->environmentMap, (int)r->environment.width, (int)r->environment.height, 8);
                }
                [dust endEncoding];
            }

            if (needShipLight) {
                if (poseLouvers(r, p)) {
                    id<MTLAccelerationStructureCommandEncoder> blades = [cmd accelerationStructureCommandEncoder];
                    [blades refitAccelerationStructure:r->partBLAS[2] descriptor:r->hullRefit destination:nil
                                          scratchBuffer:r->rtScratch scratchBufferOffset:0];
                    [blades endEncoding];
                }
                if (!soloShip(r, p)) updateHardwareTLAS(r, cmd, p);
                id<MTLBlitCommandEncoder> levels = [cmd blitCommandEncoder];
                [levels generateMipmapsForTexture:p.wormhole && r->wormholeEnvironment ? r->wormholeEnvironment : r->environment];
                [levels endEncoding];
                id<MTLComputeCommandEncoder> probe = [cmd computeCommandEncoder];
                [probe setComputePipelineState:r->irradiance];
                [probe setBytes:&p length:sizeof(p) atIndex:0];
                [probe setBuffer:r->shipLight offset:0 atIndex:1];
                [probe setTexture:r->environment atIndex:0];
                int sides = p.wormhole ? 6 : CANOPY_PROBE;
                [probe dispatchThreadgroups:MTLSizeMake(sides + 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [probe setComputePipelineState:r->panelFlux];
                [probe setBuffer:r->panelFluxSums offset:0 atIndex:1];
                [probe setAccelerationStructure:soloShip(r, p) ? r->baseShipTLAS : r->shipTLAS atBufferIndex:2];
                [probe setAccelerationStructure:r->partBLAS[2] atBufferIndex:3];
                if (!soloShip(r, p)) {
                    for (int i = 0; i < 3; i++) [probe useResource:r->partBLAS[i] usage:MTLResourceUsageRead];
                }
                [probe dispatchThreadgroups:MTLSizeMake(PANEL_FLUX_GROUPS, 2, 1)
                      threadsPerThreadgroup:MTLSizeMake(r->panelFlux.threadExecutionWidth, 1, 1)];
                // 停泊后的首个运动帧在阴影前算完整天空，随后由不透明船体覆盖遮挡区。
                if (skyFirst) encodeSky(r, probe, p, skyGrid, true, parallelArcs, tileMode, masked, true);
                [probe endEncoding];
                drawShip(r, cmd, p, true, skyGrid, false);
                r->shadowRangesReady = false;
                if (p.wormhole && r->shadowBounds && r->shadow.width == r->shadow.height && r->shadow.width % 16 == 0) {
                    NSUInteger tiles = r->shadow.width / 16;
                    if (!r->shadowRanges) {
                        r->shadowRanges = [r->gpu newBufferWithLength:sliceCount * tiles * tiles * sizeof(simd_float2)
                                                              options:MTLResourceStorageModePrivate];
                        if (!r->shadowRanges) r->shadowBounds = nil;
                    }
                    if (r->shadowRanges) {
                        id<MTLComputeCommandEncoder> ranges = [cmd computeCommandEncoder];
                        [ranges setComputePipelineState:r->shadowBounds];
                        [ranges setTexture:r->shadow atIndex:0];
                        [ranges setBuffer:r->shadowRanges offset:0 atIndex:0];
                        [ranges dispatchThreadgroups:MTLSizeMake(tiles, tiles, sliceCount)
                               threadsPerThreadgroup:MTLSizeMake(r->shadowBounds.threadExecutionWidth, 1, 1)];
                        [ranges endEncoding];
                        r->shadowRangesReady = ranges != nil;
                    }
                }
            }
            drawShip(r, cmd, p, false, skyGrid, skyFirst);
        }

        // 常规帧在同一编码器内完成可见背景、泛光与色调映射。
        id<MTLComputeCommandEncoder> post = [cmd computeCommandEncoder];
        if (!flight && remap) {
            [post setBytes:&p length:sizeof(p) atIndex:0];
            [post setBuffer:r->grid offset:0 atIndex:1];
            dispatchOn(post, r->mapRays, gw, gh, 16);
        }
        if (!skyFirst) encodeSky(r, post, p, skyGrid, flight, parallelArcs, tileMode, masked, false);
        for (int lvl = 0; lvl < BLOOM_LEVELS; lvl++) {
            uint32_t firstPass = (lvl == 0) ? 1u : 0u;
            id<MTLTexture> srcTex = (lvl == 0) ? r->hdr : r->bloom[lvl - 1];
            id<MTLTexture> dstTex = r->bloom[lvl];
            [post setBytes:&firstPass length:sizeof(firstPass) atIndex:0];
            [post setTexture:srcTex atIndex:0];
            [post setTexture:dstTex atIndex:1];
            dispatchOn(post, r->bloomDown, (int)dstTex.width, (int)dstTex.height, 16);
        }
        const float weights[BLOOM_LEVELS - 1] = {.55f, .62f, .70f, .78f};
        for (int lvl = BLOOM_LEVELS - 1; lvl > 0; lvl--) {
            float w = weights[BLOOM_LEVELS - 1 - lvl];
            id<MTLTexture> lowTex = r->bloom[lvl];
            id<MTLTexture> highTex = r->bloom[lvl - 1];
            [post setBytes:&w length:sizeof(w) atIndex:0];
            [post setTexture:lowTex atIndex:0];
            [post setTexture:highTex atIndex:1];
            dispatchOn(post, r->bloomUp, (int)highTex.width, (int)highTex.height, 16);
        }
        [post setBytes:&p length:sizeof(p) atIndex:0];
        [post setBuffer:target offset:0 atIndex:1];
        [post setTexture:r->hdr atIndex:0];
        [post setTexture:r->bloom[0] atIndex:1];
        dispatch(post, r->expose, p.width, p.height, 16);

        void *pixels = finishCommandBuffer(r, cmd, target, error);
        if (!pixels) return NULL;
        if (masked) r->dustDistancesReady = true;
        r->lastScene = scene;
        if (flight) {
            r->tileHasDiskValid = false;
        } else {
            r->tileHasDiskValid = true;
            r->lastPanoramaYaw = p.yaw;
        }
        if (p.wormhole) {
            r->mouthRingUploaded = true;
            if (skyGrid == r->destinationGrid) {
                r->destinationRingUploaded = true;
                r->lastKerrRadius = p.kerrObserver;
                r->lastDiskLatitude = p.diskLatitude;
            }
            r->mouthReady = true;
            if (updatedDust) r->dustMouth.time = p.time;
        }
        return pixels;
    }
}
void kerrClose(void *ctx) { CFBridgingRelease(ctx); }
