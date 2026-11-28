// 宿主程序会把共用的克尔光线追踪代码放在本文件之前。
constant uint stride = RAY_GRID_STRIDE;
constant bool flightMode [[function_constant(0)]];
inline Path sceneRay(Params p, float x, float y) {
    return flightMode ? infallRay(p, x, y) : geodesic(p, x, y);
}
kernel void mapRays(constant Params &p [[buffer(0)]], device Path *grid [[buffer(1)]],
                    uint2 ij [[thread_position_in_grid]]) {
    uint pitch = (p.width + stride - 1) / stride + 1;
    grid[ij.y * pitch + ij.x] = sceneRay(p, ij.x * stride + .5f, ij.y * stride + .5f);
}
constant float tau = 6.28318530718f;
float wrap(float v) { return v - tau * round(v / tau); }
bool sameHit(float4 a, float4 b, float isco) {
    // 靠近最内稳定圆轨道（ISCO + 1.4 M）的内盘边缘曲率与温度梯度极大，禁止跨 8x8 网格线性插值以消除多边形折线。
    if ((a.x > 0.f) != (b.x > 0.f)) return false;
    if (a.x > 0.f && min(a.x, b.x) < isco + 1.4f) return false;
    return abs(a.x - b.x) < max(.65f, a.x * .08f) && abs(wrap(a.y - b.y)) < .20f;
}
bool sameBranch(Path a, Path b, float isco) {
    return a.firstOrder == b.firstOrder && a.secondOrder == b.secondOrder && a.sky.w == b.sky.w &&
           dot(a.sky.xyz - b.sky.xyz, a.sky.xyz - b.sky.xyz) < .0022f &&
           sameHit(a.first, b.first, isco) && sameHit(a.second, b.second, isco);
}
float4 blendHit(float4 a, float4 b, float t) {
    float4 v = mix(a, b, t);
    v.y = a.y + wrap(b.y - a.y) * t;
    return v;
}
float4 blendSky(float4 a, float4 b, float t) {
    float4 sky = mix(a, b, t);
    float len2 = dot(sky.xyz, sky.xyz);
    if (len2 > 1.e-12f) sky.xyz *= rsqrt(len2);
    return sky;
}
Path blend(Path a, Path b, float t) {
    float4 sky = blendSky(a.sky, b.sky, t);
    return {blendHit(a.first, b.first, t), blendHit(a.second, b.second, t), sky,
            mix(a.skyEnergy, b.skyEnergy, t), a.firstOrder, a.secondOrder, mix(a.diskNormalMomentum, b.diskNormalMomentum, t)};
}

float hashCell(uint2 cell) {
    uint a = cell.x * 0x9e3779b1u + cell.y * 0x85ebca77u;
    a ^= a >> 16;
    a *= 0x7feb352du;
    a ^= a >> 15;
    a *= 0x846ca68bu;
    a ^= a >> 16;
    return float(a) * 2.3283064e-10f;
}
float densityNoise(float2 point, uint period) {
    int2 cell = int2(floor(point));
    uint2 a = as_type<uint2>(cell);
    uint x0 = a.x & (period - 1), x1 = (a.x + 1) & (period - 1);
    float2 f = fract(point);
    f = f * f * (3.f - 2.f * f);
    return mix(mix(hashCell(uint2(x0, a.y)), hashCell(uint2(x1, a.y)), f.x),
               mix(hashCell(uint2(x0, a.y + 1)), hashCell(uint2(x1, a.y + 1)), f.x), f.y);
}

// 在发射点直接计算随吸积盘旋转的物质密度。
float gasDensity(float az, float radius) {
    float x = fract(az), y = saturate(radius);
    float warp = .058f * densityNoise(float2(4 * x, 7 * y), 4) + .008f * densityNoise(float2(16 * x + 4 * y, 24 * y), 16);
    float r = y + warp;
    float cloud = densityNoise(float2(8 * x + 5 * y, 13 * y), 8);
    float filament = .50f * densityNoise(float2(16 * x + 18 * y, 67 * r), 16)
                   + .30f * densityNoise(float2(32 * x - 25 * y, 156 * r), 32)
                   + .20f * densityNoise(float2(128 * x, 360 * r), 128);
    return exp((cloud - .5f) * .69f + (filament - .5f) * 1.25f);
}

float3 stars(float3 n, float yaw, float footprint) {
    float lon = atan2(n.y, n.x) + yaw, lat = asin(clamp(normalize(n).z, -1.f, 1.f));
    float2 uv = float2(fract(lon / tau + .5f), lat / (tau * .5f) + .5f);
    float3 c = float3(.00065f);
    float2 xy = uv * float2(4096, 2048);
    uint2 cell = uint2(xy);
    float seed = hashCell(cell);
    if (seed < .17f) {
        float2 d = (fract(xy) -
                    (.18f + .64f * float2(hashCell(cell + uint2(0, 5123)), hashCell(cell - uint2(0, 3121))))) *
                   float2(cos(lat), 1);
        float rad = .021f + .019f * hashCell(cell + uint2(0, 123));
        float sigma = min(.16f, footprint * 274.f);
        float v = rad * rad + sigma * sigma;
        float lum = (.12f + 3.5f * pow(seed / .17f, 6.f)) * rad * rad / v * exp(-.5f * dot(d, d) / v);
        float tint = hashCell(cell - uint2(0, 421));
        c += lum * float3(.70f + .46f * tint, .89f, 1.12f - .49f * tint);
    }
    return c;
}

// 对稀释的热连续谱，I_ν/ν³ 保持不变，因此 T_obs = T_emit/E。
constant float3 kExpm1At5800K = float3(41.8866507f, 93.7888111f, 262.616233f);
float3 stellarBandRatio(float energy, float kelvin) {
    if (energy == 1.f) return float3(1);
    float3 x = 1.438777e7f / (float3(660, 545, 445) * kelvin);
    float3 y = min(float3(80.f), x * energy);
    float3 denominator = select(exp(y) - 1.f, y * (1.f + .5f * y), y < .001f);
    float3 num = kelvin == 5800.f ? kExpm1At5800K : (exp(x) - 1.f);
    return num / denominator;
}

// 按恒星有效温度计算黑体色度（归一化至 5800 K 白点）。
float3 blackbodyChromaticity(float kelvin) {
    float3 x = 1.438777e7f / (float3(660, 545, 445) * clamp(kelvin, 1800.f, 32000.f));
    float3 rel = kExpm1At5800K / max(exp(x) - 1.f, float3(1.e-5f));
    return rel / max(dot(rel, float3(.2126f, .7152f, .0722f)), 1.e-5f);
}

constant float3 sunDirection = float3(.578239052f, -.508451580f, .638056885f);
constant float3 kSaturnDir = float3(-0.884224653f, -0.432287633f, 0.17684494f);
constant float3 kEclNormal = float3(0.230395302f, 0.851991951f, 0.470135361f);
constant float3 kSaturnPole = float3(0.465857804f, 0.532251656f, 0.706883669f);
constant float3 kEclY = float3(0.782660365f, 0.124845304f, -0.609799862f);
constant float3 kSaturnEqU = float3(0.782660604f, 0.124845326f, -0.609800041f);
constant float3 kSaturnEqV = float3(-0.412818193f, 0.837330103f, -0.358412236f);
// 太阳半径 695,700 km，土星侧场景的日距取 9.5 AU (1 AU = 149,597,870.7 km)。
constant float sunRadius = .000489523f;
constant float auKm = 149597870.7f;
// 在 9.5 AU 处与土星云顶照度严格自洽的太阳圆面辐亮度（积分照度 E_sun = π r_sun² L_sun ≈ 1.70）。
constant float3 solarDiskRadiance = float3(2.36e6f, 2.24e6f, 2.04e6f);
constant float3 solarIrradianceAtSaturn = float3(1.777f, 1.686f, 1.536f);

// 球面等立体角恒星目录与屏幕像素雅可比协方差滤波：
// 1. 乘以球极立方体投影立体角雅可比 |v_x|³ = (1+u²+v²)^(-3/2)，严格消除立方体八角 5.2 倍星数堆积，保证天球各向同性；
// 2. 在单位球面局部正交切平面 (e_1, e_2) 中直接度量角偏移与光线雅可比，精确满足广义相对论引力透镜放大率 μ = |det J|^-1 与温伯格平均面亮度守恒；
// 3. 视通量服从三维欧氏空间平方反比计数律 N(>S) ∝ S^(-3/2)，有效温度耦合赫罗图主序星（76%）与红巨星/超巨星支（24%）。
float3 catalogueStars(float3 nIn, float3 dx, float3 dy, uint salt, float frequency,
                      float occupancy, float lumScale, float energy, float3 shift5800, float galacticBoost) {
    float3 n = normalize(nIn);
    float3 an = abs(n), v = n, gx = dx, gy = dy;
    uint face = 0;
    if (an.y > an.x && an.y >= an.z) { v = n.yzx; gx = dx.yzx; gy = dy.yzx; face = 2; }
    else if (an.z > an.x && an.z > an.y) { v = n.zxy; gx = dx.zxy; gy = dy.zxy; face = 4; }
    if (v.x < 0.f) { face++; v.x = -v.x; gx.x = -gx.x; gy.x = -gy.x; }

    float invVx = 1.f / max(v.x, .57f);
    float2 uv = v.yz * invVx;
    float solidJacobian = v.x * v.x * v.x;
    float occCenter = clamp(1.62f * occupancy * galacticBoost, .015f, .88f);
    float occCell = occCenter * solidJacobian;

    // 由正交完备性 |j_x|² = |g_x|² − (g_x·v)² 先求切向跨度，在约 85% 的无星格点上省去正交标架构造。
    float gvX = dot(gx, v), gvY = dot(gy, v);
    float jxLen2 = max(0.f, dot(gx, gx) - gvX * gvX);
    float jyLen2 = max(0.f, dot(gy, gy) - gvY * gvY);

    float cellRad = 2.f / frequency;
    float cellSolid = cellRad * cellRad;
    float span = sqrt(max(jxLen2, jyLen2)) / cellRad;

    // 积分通量严格守恒的未分辨恒星总辐射场（ISRF，计入大质量早型星 L ∝ M^3.5 光度权重与引力透镜平均面亮度不变定理）。
    const float fluxScale = .00165f;
    const float meanStrengthUnit = 1.22f;
    float3 mean = (occCenter * lumScale * fluxScale * meanStrengthUnit) * float3(.94f, .99f, 1.07f) * shift5800;
    float resolved = 1.f - smoothstep(.78f, 2.25f, span);
    if (resolved <= 0.f) return mean;

    float2 xy = (uv * .5f + .5f) * frequency;
    uint2 id = uint2(floor(xy)) + uint2(salt, face * 17471u);
    float seed = hashCell(id);
    if (seed > occCell) return (1.f - resolved) * mean;

    float3 e1 = normalize(float3(-v.y, v.x, 0.f));
    float3 e2 = cross(v, e1);
    float2 jx = float2(dot(gx, e1), dot(gx, e2));
    float2 jy = float2(dot(gy, e1), dot(gy, e2));

    float2 starCell = .16f + .68f * float2(hashCell(id + uint2(0, 5123)), hashCell(id + uint2(3203, 0)));
    float2 uvStar = ((floor(xy) + starCell) / frequency) * 2.f - 1.f;
    float3 sDir = normalize(float3(1.f, uvStar.x, uvStar.y));
    float2 delta = float2(dot(sDir, e1), dot(sDir, e2));

    float r = (.0034f + .0018f * hashCell(id + uint2(33, 789))) * cellRad, r2 = r * r;
    const float psfVar = .34f;
    float xx = r2 + psfVar * (jx.x * jx.x + jy.x * jy.x);
    float yy = r2 + psfVar * (jx.y * jx.y + jy.y * jy.y);
    float xyCov = psfVar * (jx.x * jx.y + jy.x * jy.y);
    float det = max(xx * yy - xyCov * xyCov, r2 * r2 * .25f);
    float quad = .5f * (yy * delta.x * delta.x + xx * delta.y * delta.y - 2.f * xyCov * delta.x * delta.y) / det;
    if (quad > 8.5f) return (1.f - resolved) * mean;
    float profile = min((fluxScale * cellSolid / tau) * rsqrt(det), 24.f) * exp(-quad);

    // 三维均匀空间平方反比视星等定律 S(u) ∝ (1 - c u)^(-2/3)（即 log10 N(<m) = 0.6 m）与赫罗图双星族采样。
    float u = saturate(seed / max(occCell, 1.e-6f));
    float strength = lumScale * .085f * pow(1.f - .965f * u, -.6666667f);
    float popSeed = hashCell(id + uint2(91, 7));
    float massSeed = hashCell(id + uint2(211, 53));
    float kelvin;
    if (popSeed < .76f) {
        // 主序星支（M–O 型，马姆奎斯特偏置使亮端富集早型蓝白主序星，暗端以红黄矮星为主）
        float msRank = saturate(.35f * massSeed + .65f * pow(u, 1.6f));
        kelvin = 2950.f + 3400.f * msRank + 16500.f * pow(msRank, 4.2f);
    } else {
        // 红巨星与橙巨星支（K0III–M2III/I，低温但高光度）
        kelvin = 3450.f + 1500.f * massSeed;
        strength *= 1.35f + 1.15f * u;
    }
    float3 color = blackbodyChromaticity(kelvin) * (energy == 1.f ? float3(1.f) : stellarBandRatio(energy, kelvin));
    return mix(mean, strength * profile * color, resolved);
}

// 银河/宿主星系盘面与星际尘埃消光（Cardelli–Clayton–Mathis R_V = 3.1 波长选择性消光律）。
constant float3 kGalPosPole = float3(-0.469483852f, 0.619319141f, 0.629308164f);
constant float3 kGalPosCenter = float3(-0.421886444f, 0.468762726f, -0.776062727f);
constant float3 kGalPosEast = float3(-0.775626719f, -0.6298455f, 0.0412058197f);
constant float3 kGalNegPole = float3(0.540405452f, 0.380285323f, 0.750563145f);
constant float3 kGalNegCenter = float3(-0.794392765f, -0.0634017736f, 0.604086339f);
constant float3 kGalNegEast = float3(0.277312189f, -0.922693491f, 0.267833233f);

float3 galacticBand(float3 n, int side, float energy, float3 shift5800, thread float &starDensityBoost, thread float &outDustTau) {
    float3 galPole = side > 0 ? kGalPosPole : kGalNegPole;
    float3 galCenter = side > 0 ? kGalPosCenter : kGalNegCenter;
    float3 galEast = side > 0 ? kGalPosEast : kGalNegEast;
    float sinB = clamp(dot(n, galPole), -1.f, 1.f);
    float absSinB = abs(sinB);
    float thickDisk = exp(-absSinB / .14f);
    // 高银纬（|sin b| > 0.62，约占全天 38%）处银盘消光与薄盘辉光均衰减至零，省去多层噪声与指数计算。
    if (absSinB > .62f) {
        outDustTau = 0.f;
        starDensityBoost = .42f + .85f * thickDisk;
        float hostScale = side > 0 ? .82f : 1.05f;
        float3 diskShift = energy == 1.f ? float3(1.f) : shift5800;
        return (hostScale * .00085f * thickDisk) * float3(.86f, .94f, 1.14f) * diskShift;
    }
    float lon = atan2(dot(n, galEast), dot(n, galCenter));
    float uLon = fract(lon / tau + .5f);

    float thinDisk = exp(-absSinB / .058f);
    float wrapLon = wrap(lon) / .55f;
    float bulge = exp(-absSinB / .10f) * exp(-wrapLon * wrapLon);

    float cloud1 = densityNoise(float2(uLon * 8.f, sinB * 6.f + 3.f), 8);
    float cloud2 = densityNoise(float2(uLon * 24.f + .3f, sinB * 18.f - 1.7f), 24);
    float starClouds = (.55f + .75f * cloud1) * (.70f + .55f * cloud2);

    float dustTau = 0.f;
    if (absSinB < .16f) {
        float dustWarp = sinB + .024f * (cloud1 - .5f) + .009f * (cloud2 - .5f);
        float wRatio = dustWarp / .028f;
        float dustLane = exp(-wRatio * wRatio) * smoothstep(.38f, .82f, .58f * cloud1 + .42f * cloud2);
        dustTau = (side > 0 ? 1.75f : 1.40f) * dustLane;
    }
    outDustTau = dustTau;

    float cluster = smoothstep(.55f, .88f, cloud2);
    starDensityBoost = .42f + .85f * thickDisk + 1.85f * thinDisk * (.55f + .85f * cluster);

    float hostScale = side > 0 ? .82f : 1.05f;
    float3 diskShift = energy == 1.f ? float3(1.f) : shift5800;
    float3 diskGlow = hostScale * (
        (.0028f * thinDisk * starClouds + .00085f * thickDisk) * float3(.86f, .94f, 1.14f) +
        (.0034f * bulge * (.7f + .5f * cloud1)) * float3(1.22f, .95f, .70f)
    ) * diskShift;
    if (dustTau <= 1.e-5f) return diskGlow;
    float dustTrans = exp(-dustTau);
    float3 extinction = float3(exp(-.78f * dustTau), dustTrans, exp(-1.31f * dustTau));
    float3 scatter = hostScale * .00042f * thinDisk * (1.f - dustTrans) * float3(1.10f, .95f, .80f) * diskShift;
    return diskGlow * extinction + scatter;
}

float3 dustSlabTransmission(float3 tau) {
    return select((1.f - exp(-tau)) / max(tau, float3(1.e-4f)), 1.f - .5f * tau, tau < .02f);
}

// 多距离层全天恒星目录 + 分层星际消光红化 + 河外背景光（EBL）与外太阳系黄道尘埃散射光。
float3 celestialLightSpectrum(float3 celestial, float3 dx, float3 dy, int side, float energy) {
    uint seed = side < 0 ? 1481u : 7919u;
    float3 shift5800 = stellarBandRatio(energy, 5800.f);
    float boost = 1.f, dustTau = 0.f;
    float3 mw = galacticBand(celestial, side, energy, shift5800, boost, dustTau);

    // 河外背景光（EBL）与银晕未分辨暗星综合辐射底；土星侧额外叠加黄道面行星际尘埃散射光（Zodiacal Light）。
    float3 bg = float3(.00048f, .00050f, .00054f) * shift5800;
    if (side > 0) {
        float sinBeta = abs(dot(celestial, kEclNormal));
        float sunElong = saturate(.35f + .65f * dot(celestial, sunDirection));
        float zodiacal = .00018f * exp(-sinBeta / .16f) * (.35f + 1.4f * sunElong * sunElong);
        bg += zodiacal * float3(1.04f, 1.00f, .92f) * shift5800;
    }

    // CCM (R_V = 3.1) 波长选择性星际消光系数 A_λ / A_V = (0.78, 1.00, 1.31)：无尘区直接取 1 省去 9 次指数运算。
    float3 extNear = 1.f, extMid = 1.f, extFar = 1.f;
    if (dustTau > 1.e-5f) {
        const float3 ccm = float3(.78f, 1.00f, 1.31f);
        extNear = exp(-.16f * dustTau * ccm);
        extMid = dustSlabTransmission(.70f * dustTau * ccm);
        extFar = exp(-.32f * dustTau * ccm) * dustSlabTransmission(.95f * dustTau * ccm);
    }

    float foot = max(length(dx), length(dy));
    float3 s0 = extNear * catalogueStars(celestial, dx, dy, seed, 210.f, .16f, 2.4f, energy, shift5800, .70f + .30f * boost);
    float3 s1 = extMid * catalogueStars(celestial.yzx, dx.yzx, dy.yzx, seed + 613u, 600.f, .22f, .85f, energy, shift5800, boost);
    if (foot > .0028f) {
        float occ2 = clamp(1.62f * .26f * boost, .015f, .88f);
        float occ3 = clamp(1.62f * .30f * max(0.f, boost - .40f), .015f, .88f);
        float3 meanFine = extFar * ((occ2 * .26f + occ3 * .10f) * (.00165f * 1.22f)) * float3(.94f, .99f, 1.07f) * shift5800;
        return bg + mw + s0 + s1 + meanFine;
    }
    float3 s2 = extFar * catalogueStars(celestial.zxy, dx.zxy, dy.zxy, seed + 1463u, 1500.f, .26f, .26f, energy, shift5800, boost);
    if (foot > .0013f || boost < .65f) {
        return bg + mw + s0 + s1 + s2;
    }
    float3 s3 = extFar * catalogueStars(celestial, dx, dy, seed + 3571u, 3200.f, .30f, .10f, energy, shift5800, boost - .40f);
    return bg + mw + s0 + s1 + s2 + s3;
}

float3 celestialLight(float3 celestial, float3 dx, float3 dy, int side) {
    return celestialLightSpectrum(celestial, dx, dy, side, 1.f);
}

struct RayLight { float3 first, second, sky; };
RayLight diskRadiance(Path ray, Params p, float skyYaw, thread float &trans, float observerDoppler = 1.f) {
    RayLight parts = {};
    trans = 1;
    for (int k = 0; k < 2; k++) {
        float4 hit = k == 0 ? ray.first : ray.second;
        float r = hit.x;
        if (r <= 0)
            break;
        float temp = 11100 * pow(6.f / r, .75f) * pow(max(0.f, 1 - sqrt(p.isco / r)), .25f) * hit.w * observerDoppler;
        float3 wavelengths = float3(660, 545, 445);
        float3 light = float3(1.22, .94, .78) * 95 * pow(550.f / wavelengths, 5.f) /
                       (exp(1.438777e7f / (wavelengths * max(temp, 1.f))) - 1);
        float om = 1 / (r * sqrt(r) + p.spin);
        float az = (hit.y + skyYaw) / tau;
        float y = log(r / p.isco) / log(58.f / p.isco);
        float q = fract((p.time - hit.z) / 180.f);
        float v1 = gasDensity(az - q * 180 * om / tau, y);
        float v2 = gasDensity(az - fract(q + .5f) * 180 * om / tau, y);
        float v = mix(v2, v1, smoothstep(0.f, 1.f, 1 - abs(2 * q - 1)));
        float opacity = smoothstep(0.f, 1.f, (58 - r) / 24);
        // 发射气体共动系的 μ=|p_θ|/(r E_em)；灰色散射大气的角律满足 2∫μΥ dμ=1。
        float mu = saturate(ray.diskNormalMomentum * hit.w / r);
        float3 emission = light * ((.5f + .75f * mu) * v * v * opacity * trans);
        if (k == 0) parts.first = emission; else parts.second = emission;
        trans *= 1 - opacity;
    }
    return parts;
}
RayLight sceneRadiance(Path ray, Params p, float skyYaw, float footprint) {
    float trans;
    RayLight parts = diskRadiance(ray, p, skyYaw, trans);
    if (ray.sky.w > 0) {
        parts.sky = trans * stars(ray.sky.xyz, skyYaw, footprint) * stellarBandRatio(ray.skyEnergy, 5800.f);
    }
    return parts;
}

float3 rotateSkyYaw(float3 v, float yaw) {
    float c = cos(yaw), s = sin(yaw);
    return float3(c * v.x - s * v.y, s * v.x + c * v.y, v.z);
}
RayLight sceneRadianceJacobian(Path ray, Params p, float skyYaw, float3 dxSky, float3 dySky) {
    float trans;
    RayLight parts = diskRadiance(ray, p, skyYaw, trans);
    if (ray.sky.w > 0 && trans > 0.f) {
        float3 n = normalize(rotateSkyYaw(ray.sky.xyz, skyYaw));
        float3 dx = rotateSkyYaw(dxSky, skyYaw), dy = rotateSkyYaw(dySky, skyYaw);
        parts.sky = trans * celestialLightSpectrum(n, dx, dy, -1, ray.skyEnergy);
    }
    return parts;
}
float3 shadeJacobian(Path ray, Params p, float skyYaw, float3 dxSky, float3 dySky) {
    RayLight parts = sceneRadianceJacobian(ray, p, skyYaw, dxSky, dySky);
    return parts.first + parts.second + parts.sky;
}
float3 shade(Path ray, Params p, float skyYaw, float footprint) {
    float3 n = normalize(ray.sky.xyz);
    float3 ref = abs(n.z) < .9f ? float3(0, 0, 1) : float3(1, 0, 0);
    float3 u = normalize(cross(ref, n)), v = cross(n, u);
    return shadeJacobian(ray, p, skyYaw, u * footprint, v * footprint);
}

// 单位圆中从原点到 (x,y) 的有向矩形面积。四角作差即为像素覆盖的日面面积。
float solarQuadrant(float x, float y) {
    float2 p = min(abs(float2(x, y)), 1.f);
    float t = min(p.x, sqrt(max(0.f, 1.f - p.y * p.y)));
    float arc = .5f * (asin(p.x) - asin(t) + p.x * sqrt(max(0.f, 1.f - p.x * p.x)) - t * sqrt(max(0.f, 1.f - t * t)));
    return copysign(t * p.y + arc, x * y);
}
float solarCoverage(float3 ray, float3 tangent, float width, float height) {
    float2 halfSize = max(.5f * float2(width, height) / sunRadius, .001f);
    float3 delta = sunDirection - ray;
    float bound = sunRadius * (1.f + length(halfSize));
    if (dot(delta, delta) > bound * bound) return 0;
    float2 center = float2(dot(delta, tangent), dot(delta, cross(ray, tangent))) / sunRadius;
    float2 nearest = max(abs(center) - halfSize, 0.f), furthest = abs(center) + halfSize;
    if (dot(nearest, nearest) >= 1.f) return 0;
    if (dot(furthest, furthest) <= 1.f) return 1;
    float2 lo = center - halfSize, hi = center + halfSize;
    float area = solarQuadrant(hi.x, hi.y) - solarQuadrant(lo.x, hi.y) - solarQuadrant(hi.x, lo.y) + solarQuadrant(lo.x, lo.y);
    return saturate(area / (4.f * halfSize.x * halfSize.y));
}

// ---------------- 真实物理尺度的太阳系、扁球体土星、环系光学厚度及卫星系统 ----------------

// B 环外缘的两支 m=2 模式取自卡西尼掩星拟合。模拟零时刻约定自由模与土卫一同相。
float saturnBOuterRadius(float3 ringHitRS, float days, float3 mimasRS) {
    float3 radial = normalize(ringHitRS), moon = normalize(mimasRS);
    float c = dot(moon, radial), s = dot(kSaturnPole, cross(moon, radial));
    float2 harmonic = float2(c*c - s*s, 2.f*c*s);
    float beat = tau * fract(days / (5.36f * 365.25f));
    float freeMode = dot(harmonic, float2(cos(beat), sin(beat)));
    return (117570.f - 33.6f * harmonic.x - 37.6f * freeMode) / 60268.f;
}

// 均匀粒子层的单次散射 I/F 系数，另乘单颗粒散射反照率和相函数。
// cosView、cosSun 都从环面向外取向。同侧为反射，异侧为穿过整层后的漫透射。
float saturnRingSingleScatter(float tauN, float cosView, float cosSun) {
    if (tauN <= 0.f || cosView == 0.f || cosSun == 0.f) return 0.f;
    float viewDepth = tauN / abs(cosView), sunDepth = tauN / abs(cosSun);
    bool reflection = cosView * cosSun > 0.f;
    float span = reflection ? viewDepth + sunDepth : abs(viewDepth - sunDepth);
    // 光深接近时用 (1−exp(−x))/x 在零点的展开，等角透射极限为 ¼ t exp(−t)。
    float mean = span < .02f ? 1.f + span * (-.5f + span * (1.f / 6.f - span / 24.f))
                             : (1.f - exp(-span)) / span;
    return .25f * viewDepth * mean * (reflection ? 1.f : exp(-min(viewDepth, sunDepth)));
}

// Nicholson 等（2008）式 5 的木卫四型主环颗粒相函数；全天平均为 1。
float saturnRingPhase(float cosPhase) {
    float scatteringAngle = acos(clamp(-cosPhase, -1.f, 1.f));
    return .13022929f * pow(scatteringAngle, 3.301f);
}

// 数值表保存二次及以上散射的互易 BRDF / ω²。入射和出射方向都参与插值。
constant float ringMu[RING_MU] = {.009219683f,.047941372f,.115048663f,.206341023f,.316084251f,.437383296f,
                                 .562616704f,.683915749f,.793658977f,.884951337f,.952058628f,.990780317f};
float ringMuIndex(float mu) {
    uint i=0;
    while (i+2<RING_MU && mu>ringMu[i+1]) ++i;
    return float(i) + saturate((mu-ringMu[i])/(ringMu[i+1]-ringMu[i]));
}
float3 saturnRingMultipleScatter(device const float *table, float tauN, float cosView, float cosSun,
                                 float cosPhase, float3 albedo) {
    float view=abs(cosView), sun=abs(cosSun);
    if (tauN<=0.f || view==0.f || sun==0.f) return 0.f;
    float z=clamp(20.f + 4.f*log2(tauN),0.f,float(RING_DEPTHS-1));
    float sv=ringMuIndex(view), ss=ringMuIndex(sun);
    uint iv=min(uint(sv),uint(RING_MU-2)), is=min(uint(ss),uint(RING_MU-2)), iz=min(uint(z),uint(RING_DEPTHS-2));
    // Fourier 基底的方位角沿光子入射方向计；指向太阳的水平向量方向相反。
    float horizontal=sqrt(max(0.f,(1.f-view*view)*(1.f-sun*sun)));
    float c=clamp((cosView*cosSun-cosPhase)/max(1.e-7f,horizontal),-1.f,1.f);
    // 极方向的非轴对称谐波按 sin(θ)^m 消失。
    float polar=min(1.f,sqrt(max(0.f,(1.f-view*view)/(1.f-ringMu[RING_MU-1]*ringMu[RING_MU-1]))))
               *min(1.f,sqrt(max(0.f,(1.f-sun*sun)/(1.f-ringMu[RING_MU-1]*ringMu[RING_MU-1]))));
    float mode[RING_MODES]; mode[0]=1.f;
    float prev=1.f, current=c, amplitude=2.f;
    for (uint m=1;m<RING_MODES;m++) {
        amplitude*=polar; mode[m]=amplitude*current;
        float next=2.f*c*current-prev; prev=current; current=next;
    }
    float3 aw=saturate(albedo)*float(RING_ALBEDOS-1);
    uint3 ia=min(uint3(aw),uint3(RING_ALBEDOS-2));
    uint face=uint(cosSun*cosView<0.f);
    float3 value=0.f;
    for (uint d=0;d<2;d++) for (uint s=0;s<2;s++) for (uint v=0;v<2;v++) {
        uint hi=max(iv+v,is+s), lo=min(iv+v,is+s), pair=hi*(hi+1)/2+lo;
        float wt=(d?z-iz:1.f-(z-iz))*(s?ss-is:1.f-(ss-is))*(v?sv-iv:1.f-(sv-iv));
        for (uint ch=0;ch<3;ch++) {
            uint base=((((iz+d)*RING_ALBEDOS+ia[ch])*2+face)*RING_PAIRS+pair)*RING_MODES;
            float low=0.f, high=0.f;
            for (uint m=0;m<RING_MODES;m++) {
                low+=mode[m]*table[base+m];
                high+=mode[m]*table[base+2*RING_PAIRS*RING_MODES+m];
            }
            value[ch]+=wt*mix(low,high,aw[ch]-ia[ch]);
        }
    }
    float thin=min(1.f,32.f*tauN);
    return sun*albedo*albedo*thin*thin*max(value,0.f);
}

// 区间与径向像素足迹的重合比例。相减后再除以宽度，保留小足迹的精度。
float ringBandFraction(float rKm, float widthKm, float innerKm, float outerKm) {
    float lo = max(innerKm - rKm, -.5f * widthKm), hi = min(outerKm - rKm, .5f * widthKm);
    return saturate((hi - lo) / widthKm);
}

// Cooper 等（2013）表 3 联合 ISS 轨道；模拟起点的近心方向取本地赤道基底作参考。
float saturnFCoreRadiusKm(float3 radial, float days) {
    const float e = .0023636f;
    float apsis = tau * fract((8.8f + 2.7052f * days) / 360.f);
    float3 peri = cos(apsis) * kSaturnEqU + sin(apsis) * kSaturnEqV;
    return 140223.92f * (1.f - e*e) / (1.f + e * dot(radial, peri));
}

struct SaturnRingTransfer { float opacity; float3 sunScatter, diffuseOpacity, bAlbedo; float bTau, bFraction; };

template<bool scatter>
void addRingBand(thread SaturnRingTransfer &ring, float fraction, float tauN, float3 reflectance, float cosView, float cosSun) {
    if (fraction <= 0.f) return;
    float opacity = fraction * (1.f - exp(-tauN / max(abs(cosView), 1.e-7f)));
    ring.opacity += opacity;
    if (scatter) {
        ring.sunScatter += reflectance * (fraction * saturnRingSingleScatter(tauN, cosView, cosSun));
        ring.diffuseOpacity += reflectance * opacity;
    }
}

// 先对各材料求斜向透射和单次散射，再按所占面积平均；空缝所占面积直接透过背景光。
template<bool scatter>
SaturnRingTransfer saturnRingOpticalDepth(float3 hit, float pixelDr, float days, float3 mimasRS, float cosView, float cosSun) {
    const float rsKm = 60268.f;
    float r = length(hit), rKm = r * rsKm;
    float width = max(.001f, pixelDr * rsKm);
    float lo = rKm - .5f * width, hi = rKm + .5f * width;
    SaturnRingTransfer ring = {};
    if (hi <= 74491.f || lo >= 140620.f) return ring;
    float fineAtten = 1.f / (1.f + 180.f * pixelDr);

    if (hi > 74491.f && lo < 91975.f) {
        float c = clamp(r, 74491.f / rsKm, 91975.f / rsKm);
        float waves = .085f + .032f * sin(94.f * c) + fineAtten * .022f * sin(260.f * c);
        float rings = .18f * exp(-pow((c - 1.292f) / .005f, 2.f)) + .22f * exp(-pow((c - 1.452f) / .006f, 2.f));
        float cover = ringBandFraction(rKm, width, 74491.f, 91975.f);
        addRingBand<scatter>(ring, cover, max(.01f, waves + rings), .52f * float3(.44f,.41f,.37f), cosView, cosSun);
    }
    if (hi > 91975.f && lo < 122050.f) {
        // 只有接近边界的足迹才需要按经度计算土卫一共振位移。
        float edge = 117570.f;
        if (hi >= edge - 100.f && lo <= edge + 100.f) edge = saturnBOuterRadius(hit, days, mimasRS) * rsKm;
        float cover = ringBandFraction(rKm, width, 91975.f, edge);
        if (cover > 0.f) {
            float b = clamp(r, 91975.f / rsKm, edge / rsKm);
            float structure = 1.18f + .36f * sin(58.f*b + .4f) + .22f * sin(147.f*b)
                            + fineAtten * (.15f * sin(390.f*b) + .09f * cos(820.f*b));
            float3 tint = mix(float3(.73f,.63f,.47f), float3(.81f,.73f,.58f), .5f + .5f * sin(41.f*b));
            float tauB = max(.15f, structure);
            addRingBand<scatter>(ring, cover, tauB, .78f * tint, cosView, cosSun);
            if (scatter) { ring.bTau=tauB; ring.bAlbedo=.78f*tint; ring.bFraction=cover; }
        }
        // 惠更斯缝延伸至 117930 km，窄环体占 117806–117824 km。
        float3 dusty = .56f * float3(.48f,.45f,.40f);
        addRingBand<scatter>(ring, ringBandFraction(rKm,width,117806.f,117824.f), 1.5f, dusty, cosView, cosSun);
        addRingBand<scatter>(ring, ringBandFraction(rKm,width,117930.f,122050.f), .022f, dusty, cosView, cosSun);
    }
    if (hi > 122050.f && lo < 136770.f) {
        // PDS：恩克缝 322 km、基勒缝 35 km；高分辨时为透明环缝，低分辨时保留实际所占比例。
        float cover = ringBandFraction(rKm,width,122050.f,136770.f)
                    - ringBandFraction(rKm,width,133423.f,133745.f)
                    - ringBandFraction(rKm,width,136487.f,136522.f);
        float a = clamp(r, 122050.f / rsKm, 136770.f / rsKm);
        float waves = .48f + .085f * sin(108.f*a) + fineAtten * .055f * sin(340.f*a);
        addRingBand<scatter>(ring, cover, waves, .74f * float3(.69f,.63f,.53f), cosView, cosSun);
    }
    if (hi > 139830.f && lo < 140620.f) {
        // UVIS 核心典型 FWHM 约 10 km；用等宽常密度核心和十倍宽的稀薄尘带近似局部遮掩剖面。
        float core = saturnFCoreRadiusKm(hit / max(r, 1.e-7f), days);
        float dense = ringBandFraction(rKm,width,core-5.f,core+5.f);
        float dusty = ringBandFraction(rKm,width,core-50.f,core+50.f) - dense;
        float3 tint = .72f * float3(.72f,.68f,.60f);
        addRingBand<scatter>(ring, dense, .6f, tint, cosView, cosSun);
        addRingBand<scatter>(ring, dusty, .05f, tint, cosView, cosSun);
    }
    return ring;
}

// 环面交点半径对入射方向的局部导数；沿长轴与短轴观察时各自使用实际投影足迹。
float3 ringRadialGradient(float3 hit, float3 dir, float cosRay) {
    float3 radial = hit / max(length(hit), 1.e-7f);
    return radial - kSaturnPole * (dot(radial, dir) / cosRay);
}

// 椭球缩放算子：沿自转极轴将扁球体 (R_eq, R_pol = (1-f)R_eq) 变换为单位球。
float3 spheroidScale(float3 v, float3 pole, float invOneMinusF) {
    return v + (invOneMinusF - 1.f) * dot(v, pole) * pole;
}

// 通用椭球体本影与半影遮挡因子（posRel 与 radiusEq 同单位，用于木星及地月食相计算）。
float spheroidShadowVisibility(float3 posRel, float radiusEq, float3 toSunDir, float sunAngRad, float3 pole, float invPolar) {
    float3 ps = spheroidScale(posRel, pole, invPolar) / radiusEq;
    float3 ds = normalize(spheroidScale(toSunDir, pole, invPolar));
    float proj = -dot(ps, ds);
    if (proj <= 0.f) return 1.f;
    float3 perp = ps + proj * ds;
    float d = length(perp);
    float penumbra = proj * sunAngRad + .0045f;
    return smoothstep(1.f - penumbra, 1.f + penumbra, d);
}

// 均匀单位日面被局部直边切割时，可见面积比例及其沿边缘法向的原函数。
float2 solarLimbSegment(float x) {
    if (x <= -1.f) return 0.f;
    if (x >= 1.f) return float2(1.f, x);
    float chord = sqrt(1.f - x * x);
    float area = (acos(-x) + x * chord) / M_PI_F;
    return float2(area, x * area + (2.f / (3.f * M_PI_F)) * chord * chord * chord);
}

float saturnShadowVisibility(float3 posRel, float invPolar, float3 planeDx = float3(0), float3 planeDy = float3(0)) {
    float3 p = spheroidScale(posRel, kSaturnPole, invPolar);
    float3 d = spheroidScale(sunDirection, kSaturnPole, invPolar);
    float t = -dot(p, d) / dot(d, d);
    if (t <= 0.f) return 1.f;
    float3 q = p + t * d;
    float distance = length(q), clearance = distance - 1.f;
    float sunWidth = t * sunRadius;
    float bound = invPolar * (sunWidth + .5f * sqrt(dot(planeDx, planeDx) + dot(planeDy, planeDy)));
    if (abs(clearance) >= bound) return float(clearance > 0.f);

    // 椭球轮廓处的梯度垂直太阳中央光线，日面的投影半径随接收点至切点距离 t 变化。
    float3 normal = spheroidScale(q / max(distance, 1.e-7f), kSaturnPole, invPolar);
    float radius = sunWidth * length(normal);
    float width = .5f * length(float2(dot(normal, planeDx), dot(normal, planeDy)));
    if (clearance >= radius + width) return 1.f;
    if (clearance <= -radius - width) return 0.f;
    float x = clearance / radius, h = width / radius;
    if (h < .002f) return solarLimbSegment(x).x;
    return saturate((solarLimbSegment(x + h).y - solarLimbSegment(x - h).y) / (2.f * h));
}

// Cassini 追踪到北纬约 75°（行星中心纬度）的六阶波。其相位与急流中的气体可以不同。
float saturnPolarBoundary(float longitude) {
    // 极点切平面上六条边的内切半径相同；圆滑处理顶点，避免把六边形画成六瓣星。
    float toCorner = tau / 12.f - abs(wrap(6.f * longitude)) / 6.f;
    float rounded = toCorner < .07f ? .035f + toCorner * toCorner / .14f : toCorner;
    return atan(.25114f / cos(tau / 12.f - rounded)); // tan(14.1°)
}

float3 saturnCloudAlbedo(float lat, float lon, float days, float footprint) {
    // lat 为行星中心纬度的正弦，footprint 为像素在云顶张开的弧度。
    float bodyLon = lon - tau * fract(days * (86400.f / 38363.01f));
    // 低纬云迹采用卡西尼时代北纬 6° 附近测得的 447 m/s 东向速度。
    // 与较高纬度的图样混合，避免将长寿命示踪物无限剪切成细丝。
    float jetLon = bodyLon - tau * fract(days * (86400.f * .447f / (tau * 59900.f)));
    float equatorial = 1.f - smoothstep(.18f, .52f, abs(lat));
    float resolved = 1.f / (1.f + 144.f * footprint * footprint);
    float meander = mix(sin(4.f * bodyLon + 7.f * lat), sin(4.f * jetLon + 7.f * lat), equatorial);
    float l = lat + .015f * resolved * meander;
    float w = footprint * footprint;
    float bands = .82f + .11f * cos(l * 24.f) / (1.f + 48.f * w)
                - .075f * cos(l * 52.f + .6f) / (1.f + 225.f * w)
                + .038f * sin(l * 108.f) / (1.f + 972.f * w) + .018f * sin(l * 210.f) / (1.f + 3675.f * w);
    float3 tint = mix(float3(.69f, .53f, .35f), float3(.84f, .73f, .54f), saturate(bands));
    if (equatorial > 0.f) {
        float cloud = densityNoise(float2(8.f * fract(jetLon / tau), 13.f * lat + .7f * meander), 8);
        tint *= 1.f + .12f * equatorial * resolved * (2.f * cloud - 1.f);
    }
    tint = mix(tint, float3(.48f, .51f, .52f), .46f * smoothstep(.66f, .92f, abs(lat)));
    if (lat > .90f) {
        float colat = acos(min(lat, 1.f));
        float distance = saturnPolarBoundary(bodyLon) - colat;
        float width = .012f + .5f * footprint;
        float cap = smoothstep(-width, width, distance);
        float contrast = 1.f / (1.f + 256.f * w);
        // 云顶霾层的反照率在喷流两侧不同。过渡随像素足迹展宽，极区不额外发光。
        // 急流图样随六边形转动；气体云迹另以约 100 m/s 沿极区急流平流。
        float polarLon = bodyLon - tau * fract(days * (86400.f * .1f / (tau * 14400.f)));
        float wisps = densityNoise(float2(8.f * fract(polarLon / tau + .9f * colat), 27.f * colat), 8);
        float mottling = (wisps - .5f) * .14f * smoothstep(.02f, .10f, colat);
        float eyeRadius = 1000.f / 54364.f; // 约 2000 km 直径的北极气旋眼。
        float eyeWidth = .004f + .5f * footprint;
        float eye = 1.f - smoothstep(eyeRadius - eyeWidth, eyeRadius + eyeWidth, colat);
        float3 polarTint = tint * (float3(.78f, .92f, .98f) + mottling) * (1.f - .24f * eye);
        tint = mix(tint, polarTint, smoothstep(.90f, .94f, lat) * contrast * cap);
    }
    return tint;
}

// 通用真实尺度行星/卫星渲染：
// 严格区分能量守恒的球面反照率（≤ 0.85，满足热力学第一定律）与零相角相干背向散射冲日峰，
// 并对闵纳尔特双向反射分布函数乘以精确积分归一化系数 (k + 0.5)，保证远近变焦辐射通量连续守恒。
void addSolarBody(float3 ray, float pixelWidth, float3 posObserverVec, float radiusUnit,
                  float flattening, float3 spinPole, float3 sunFromBody, float3 incidentIrrad,
                  float diffuseAlbedo, float oppositionSurge, float3 baseTint, int bodyKind,
                  thread float &nearestDepth, thread float3 &accumSky) {
    float dist = length(posObserverVec);
    if (dist <= radiusUnit) return;
    float3 dir = posObserverVec / dist;
    float along = dot(ray, dir);
    if (along <= 0.f) return;
    float3 perpVec = ray - dir * along;
    float angDist = length(perpVec);
    float angRad = radiusUnit / dist;
    float sigmaPx = max(.55f * pixelWidth, 1.e-6f);
    if (angDist > angRad * 1.18f + 4.2f * sigmaPx) return;

    if (dist > nearestDepth && angRad <= .65f * pixelWidth) return;

    float3 toSun = normalize(sunFromBody);
    float cosAlpha = clamp(dot(toSun, -dir), -1.f, 1.f);
    float alpha = acos(cosAlpha);
    float surge = 1.f + oppositionSurge * exp(-alpha / .075f);
    float effAlbedo = clamp(diffuseAlbedo, 0.f, .92f) * surge;

    if (angRad < .55f * pixelWidth) {
        float phase = (sin(alpha) + (3.14159265f - alpha) * cosAlpha) / 3.14159265f;
        float var = sigmaPx * sigmaPx + .5f * angRad * angRad;
        float solidRatio = (.5f * angRad * angRad / var) * exp(-.5f * angDist * angDist / var);
        accumSky += (incidentIrrad / 3.14159265f) * effAlbedo * baseTint * phase * solidRatio;
        return;
    }

    float invPol = 1.f / (1.f - flattening);
    float3 ds = spheroidScale(ray, spinPole, invPol);
    float3 cs = spheroidScale(posObserverVec, spinPole, invPol);
    float a = dot(ds, ds), b = dot(ds, cs), c = dot(cs, cs) - radiusUnit * radiusUnit;
    float disc = b * b - a * c;

    float3 hazeGlow = 0.f;
    if (bodyKind == 4) {
        float rHaze = radiusUnit * 1.085f;
        float discH = b * b - a * (dot(cs, cs) - rHaze * rHaze);
        if (discH > 0.f) {
            float tH = (b - sqrt(discH)) / a;
            if (tH < nearestDepth) {
                float3 pH = tH * ray - posObserverVec;
                float3 nH = normalize(pH);
                float forward = .35f + .65f * pow(saturate(.5f + .5f * dot(ray, toSun)), 3.f);
                float sunLit = smoothstep(-.22f, .35f, dot(nH, toSun));
                float chord = 2.f * sqrt(discH) / (a * radiusUnit);
                float limbOnly = disc > 0.f ? smoothstep(.0f, .16f, 1.f - abs(dot(normalize(tH * ray - posObserverVec), -ray))) : 1.f;
                hazeGlow = incidentIrrad * float3(.16f, .34f, .68f) *
                           saturate(chord * .85f) * sunLit * forward * limbOnly * .18f;
            }
        }
    }

    if (disc <= 0.f) {
        accumSky += hazeGlow;
        return;
    }
    float tHit = (b - sqrt(disc)) / a;
    if (tHit <= 0.f || tHit >= nearestDepth) return;

    float3 localHit = tHit * ray - posObserverVec;
    float3 n = normalize(spheroidScale(spheroidScale(localHit, spinPole, invPol), spinPole, invPol));
    float muV = saturate(-dot(n, ray));
    float mu0 = dot(n, toSun);
    float lat = clamp(dot(normalize(localHit), spinPole), -1.f, 1.f);
    float3 eqX = normalize(cross(spinPole, abs(spinPole.z) < .9f ? float3(0, 0, 1) : float3(1, 0, 0)));
    float lon = atan2(dot(localHit, cross(spinPole, eqX)), dot(localHit, eqX));

    float3 surfColor = baseTint;
    if (bodyKind == 1) {
        float belts = .84f + .16f * cos(lat * 22.f) - .11f * cos(lat * 46.f + .5f) + .05f * sin(lat * 95.f + 2.f * sin(lon * 3.f));
        surfColor = mix(float3(.66f, .46f, .31f), float3(.88f, .81f, .69f), saturate(belts));
        float2 grs = float2(wrap(lon - .85f) * .55f, lat + .37f);
        float spot = exp(-dot(grs / float2(.13f, .075f), grs / float2(.13f, .075f)));
        surfColor = mix(surfColor, float3(.78f, .31f, .18f), .75f * spot);
    } else if (bodyKind == 2) {
        float uLon = fract(lon / tau + .5f);
        float cont = smoothstep(.48f, .60f, densityNoise(float2(uLon * 4.f, lat * 2.5f + 2.f), 4));
        float clouds = smoothstep(.46f, .78f, densityNoise(float2(uLon * 8.f + .3f, lat * 5.f - 1.f), 8));
        float ice = smoothstep(.78f, .90f, abs(lat));
        surfColor = mix(float3(.07f, .24f, .58f), float3(.24f, .36f, .18f), cont);
        surfColor = mix(surfColor, float3(.90f, .93f, .96f), max(clouds * .72f, ice));
    } else if (bodyKind == 3) {
        float uLon = fract(lon / tau + .5f);
        float dark = smoothstep(.45f, .72f, densityNoise(float2(uLon * 4.f + 1.1f, lat * 3.f), 4));
        float cap = smoothstep(.84f, .93f, abs(lat));
        surfColor = mix(float3(.76f, .36f, .17f), float3(.36f, .21f, .14f), .55f * dark);
        surfColor = mix(surfColor, float3(.92f, .90f, .88f), cap);
    } else if (bodyKind == 4) {
        float hood = smoothstep(.55f, .88f, lat);
        surfColor = mix(float3(.84f, .54f, .24f), float3(.62f, .39f, .19f), .42f * hood);
    }

    // 满足亥姆霍兹互易律且半球积分归一化的闵纳尔特散射：(k + 0.5) * μ_0^k * μ_v^(k-1)，k = 0.82。
    const float kMinnaert = .82f;
    float lit = (kMinnaert + .5f) * pow(max(0.f, mu0), kMinnaert) * pow(max(.08f, muV), kMinnaert - 1.f);
    if (bodyKind == 4 || bodyKind == 2) {
        lit = max(lit, .16f * smoothstep(-.16f, .25f, mu0));
    }
    float3 radiance = (incidentIrrad / 3.14159265f) * effAlbedo * surfColor * lit + hazeGlow;

    float rimAA = saturate((angRad - angDist) / max(pixelWidth, 1.e-6f) + .5f);
    accumSky = mix(accumSky, radiance, rimAA);
    if (rimAA > .95f) nearestDepth = tHit;
}

// 无开方、无除法的保守平方视锥快速剔除：在进入天体食相与表面着色前滤除 99.99% 的未命中视线。
inline bool nearSolarBodyCone(float3 ray, float rayLen2, float3 posObs, float radiusUnit, float sigmaPx) {
    float proj = dot(ray, posObs);
    if (proj <= 0.f) return false;
    float d2 = dot(posObs, posObs);
    if (d2 <= radiusUnit * radiusUnit) return false;
    float maxLin2 = (2.80f * radiusUnit * radiusUnit) + (35.4f * sigmaPx * sigmaPx + 1.e-6f) * d2;
    return d2 * rayLen2 - proj * proj <= maxLin2;
}

struct PlanetSpec {
    float aAU, radiusKm, flat, inclRad, obliquityRad, lon0, periodDays, albedo;
    float3 tint;
    int kind;
};
// 严格采用真实黄赤交角/自转轴倾角（含天王星 97.77° 躺倒自转、地球 23.44°、火星 25.19°、木星 3.13°、海王星 28.32°）。
constant PlanetSpec planets[7] = {
    {.38710f, 2439.7f, 0.f,     .1222f, .0006f,  1.05f, 87.97f,   .11f, float3(.62f, .58f, .54f), 0},
    {.72333f, 6051.8f, 0.f,     .0592f, 3.096f, -1.28f, 224.70f,  .69f, float3(.95f, .90f, .76f), 0},
    {1.00000f, 6371.0f, .00335f, 0.f,   .4091f,  1.42f, 365.25f,  .37f, float3(.36f, .62f, 1.05f), 2},
    {1.52368f, 3389.5f, .00589f, .0323f, .4396f, -1.48f, 686.98f,  .17f, float3(.86f, .42f, .22f), 3},
    {5.20260f, 71492.f, .06487f, .0228f, .0546f,  1.18f, 4332.59f, .52f, float3(.84f, .75f, .58f), 1},
    {19.1892f, 25559.f, .0229f,  .0135f, 1.7064f, 2.76f, 30688.5f, .49f, float3(.56f, .84f, .88f), 0},
    {30.0699f, 24764.f, .0171f,  .0309f, .4943f, -2.62f, 60182.f,  .44f, float3(.32f, .52f, .94f), 0},
};

struct MoonSpec { float aRS, radRS, periodDays, phase0, diffuseAlbedo, surge; float3 tint; };
constant MoonSpec moons[5] = {
    {3.0786f, .003289f, 0.942f, 0.32f, .62f, .55f, float3(.86f, .85f, .83f)},
    {3.9482f, .004183f, 1.370f, 2.78f, .81f, .70f, float3(.94f, .96f, 1.0f)},
    {4.8885f, .008812f, 1.888f, 2.45f, .76f, .60f, float3(.90f, .89f, .86f)},
    {6.2620f, .009315f, 2.737f, 2.92f, .66f, .52f, float3(.85f, .83f, .80f)},
    {8.7461f, .012673f, 4.518f, 2.58f, .64f, .48f, float3(.84f, .82f, .78f)},
};

// 同一时刻的日心位置和土星系相对位置只取决于模拟时间，与光线、像素尺度和多普勒频移无关。
struct SolarEphemeris { float4 planet[7], moon[5], titan; };
static_assert(sizeof(SolarEphemeris) == SOLAR_EPHEMERIS_BYTES, "SolarEphemeris layout");
inline device const SolarEphemeris &solarEphemeris(device const Path *grid) {
    device const uchar *end = reinterpret_cast<device const uchar *>(grid + DEST_ANGLES * (DEST_RADII + 1));
    return *reinterpret_cast<device const SolarEphemeris *>(end + DEST_ANGLES * DEST_RADII + 16);
}
kernel void mapSolarEphemeris(constant float &days [[buffer(0)]], device SolarEphemeris &out [[buffer(1)]],
                              uint i [[thread_position_in_grid]]) {
    if (i < 7) {
        PlanetSpec p = planets[i];
        float lam = p.lon0 + tau * days / p.periodDays;
        float cl = cos(lam), sl = sin(lam), ci = cos(p.inclRad), si = sin(p.inclRad);
        out.planet[i] = float4(p.aAU * (cl * ci * sunDirection + sl * ci * kEclY + si * kEclNormal), 0);
    } else if (i < 12) {
        MoonSpec m = moons[i-7];
        float phi = m.phase0 + tau * days / m.periodDays;
        out.moon[i-7] = float4(m.aRS * (cos(phi) * kSaturnEqU + sin(phi) * kSaturnEqV), 0);
    } else {
        float phi = 2.66f + tau * days / 15.945f;
        out.titan = float4(20.2739f * (cos(phi) * kSaturnEqU + sin(phi) * kSaturnEqV), 0);
    }
}

// 完整太阳系场景：直接在入射太阳辐照度上施加相对论多普勒频移，确保行星与光环遮挡背景星光时严格不透光。
// 保留独立调用，避免 Metal 把行星着色内联到临界环积分后同一像素多次重绘出现偏差。
__attribute__((noinline)) float3 solarSystemSky(float3 ray, float3 sky, float pixelWidth, float days, float3 sunShift,
                                                device const SolarEphemeris &orbits, float3 pixelDx, float3 pixelDy) {
    const float3 saturnDir = kSaturnDir;
    const float3 eclNormal = kEclNormal;
    const float3 saturnPole = kSaturnPole;
    const float saturnAngRad = .051f; // R_S / d_S = 60,268 km / 1,181,725 km
    const float saturnDistRS = 1.f / saturnAngRad; // 19.60784 R_S
    const float saturnFlat = .09796f;
    const float invSatPol = 1.f / (1.f - saturnFlat);
    float3 shiftedSaturnSun = solarIrradianceAtSaturn * sunShift;
    float sigmaPx = max(.55f * pixelWidth, 1.e-6f);
    float rayLen2 = dot(ray, ray);

    float nearestRS = 1.e9f;

    float3 eclX = sunDirection;
    float3 eclY = kEclY;
    float eclLat = abs(dot(ray, eclNormal));
    if (eclLat < .12f) {
        const float rsInAU = 60268.f / auKm;
        float nearestAU = 1.e6f;
        float3 sunPosAU = 9.5f * sunDirection;
        float sunCos = dot(ray, sunDirection);
        int firstP = sunCos > .80f ? 0 : 5;
        for (int i = firstP; i < 7; i++) {
            PlanetSpec P = planets[i];
            float3 helioAU = orbits.planet[i].xyz;
            float3 obsVecAU = sunPosAU + helioAU;
            float rAU = P.radiusKm / auKm;
            bool checkPlanet = nearSolarBodyCone(ray, rayLen2, obsVecAU, rAU, sigmaPx);
            bool checkMoons = (i == 2 && nearSolarBodyCone(ray, rayLen2, obsVecAU, 400000.f / auKm, sigmaPx)) ||
                              (i == 4 && dot(ray, normalize(obsVecAU)) > .9992f);
            if (!checkPlanet && !checkMoons) continue;

            float3 bodyPole = cos(P.obliquityRad) * eclNormal + sin(P.obliquityRad) * eclX;
            float fluxScale = (9.5f * 9.5f) / (P.aAU * P.aAU);
            float3 irrad = shiftedSaturnSun * fluxScale;
            float sunAngAtP = (695700.f / auKm) / P.aAU;
            if (checkPlanet) {
                addSolarBody(ray, pixelWidth, obsVecAU, rAU, P.flat, bodyPole,
                             -helioAU, irrad, P.albedo, .08f, P.tint, P.kind, nearestAU, sky);
            }
            if (i == 2 && checkMoons) {
                float mAng = 0.85f + tau * days / 27.32166f;
                float3 moonRel = (384400.f / auKm) * (cos(mAng) * eclX + sin(mAng) * eclY + .089f * sin(mAng) * eclNormal);
                if (nearSolarBodyCone(ray, rayLen2, obsVecAU + moonRel, 1737.4f / auKm, sigmaPx)) {
                    float lunarEclipse = spheroidShadowVisibility(moonRel, rAU, normalize(-helioAU), sunAngAtP, bodyPole, 1.f / (1.f - P.flat));
                    if (lunarEclipse > .002f) {
                        addSolarBody(ray, pixelWidth, obsVecAU + moonRel, 1737.4f / auKm, 0.f, eclNormal,
                                     -(helioAU + moonRel), irrad * lunarEclipse, .12f, .22f, float3(.74f, .73f, .70f), 0, nearestAU, sky);
                    }
                }
            }
            if (i == 4 && checkMoons) {
                float3 jupEqU = normalize(cross(bodyPole, eclY)), jupEqV = cross(bodyPole, jupEqU);
                // 伽利略四卫星：精确满足拉普拉斯 1:2:4 轨道共振（λ_Io − 3λ_Eu + 2λ_Ga = π），杜绝非物理的三卫同向合相。
                const float4 galilean[4] = {
                    float4(421700.f, 1821.6f, 1.769138f, .62f),
                    float4(671034.f, 1560.8f, 3.551181f, .64f),
                    float4(1070412.f, 2634.1f, 7.154553f, .42f),
                    float4(1882709.f, 2410.3f, 16.689018f, .20f)
                };
                const float gPhase0[4] = {.42f, 2.05f, 4.435796f, 1.18f};
                const float3 gTints[4] = {
                    float3(.95f, .78f, .36f), float3(.88f, .86f, .80f),
                    float3(.68f, .64f, .58f), float3(.52f, .48f, .44f)
                };
                for (int m = 0; m < 4; m++) {
                    float mPhi = gPhase0[m] + tau * days / galilean[m].z;
                    float3 mOff = (galilean[m].x / auKm) * (cos(mPhi) * jupEqU + sin(mPhi) * jupEqV);
                    if (!nearSolarBodyCone(ray, rayLen2, obsVecAU + mOff, galilean[m].y / auKm, sigmaPx)) continue;
                    float jupEclipse = spheroidShadowVisibility(mOff, rAU, normalize(-helioAU), sunAngAtP, bodyPole, 1.f / (1.f - P.flat));
                    if (jupEclipse > .002f) {
                        addSolarBody(ray, pixelWidth, obsVecAU + mOff, galilean[m].y / auKm, 0.f, bodyPole,
                                     -(helioAU + mOff), irrad * jupEclipse, galilean[m].w, .15f, gTints[m], 0, nearestAU, sky);
                    }
                }
            }
        }
        nearestRS = min(nearestRS, nearestAU / rsInAU);
    }

    float3 satCenterRS = saturnDistRS * saturnDir;
    float3 eqU = kSaturnEqU;
    float3 eqV = kSaturnEqV;

    // 土卫六（Titan，轨道半径 20.2739 R_S > 观测距离 19.6078 R_S）可环绕全天方位角，须在土星视锥裁剪前独立检测。
    float3 titanRelRS = orbits.titan.xyz;
    if (nearSolarBodyCone(ray, rayLen2, satCenterRS + titanRelRS, .042721f, sigmaPx)) {
        float titanEclipse = saturnShadowVisibility(titanRelRS, invSatPol);
        addSolarBody(ray, pixelWidth, satCenterRS + titanRelRS, .042721f, 0.f, saturnPole,
                     sunDirection, shiftedSaturnSun * titanEclipse, .27f, .08f, float3(.86f, .56f, .25f), 4, nearestRS, sky);
    }

    float satCos = dot(ray, saturnDir);
    if (satCos < .88f - 2.5f * pixelWidth) return sky;

    float saturnT = 1.e9f;
    float3 bgBeforeSaturn = sky;
    float3 saturnColor = sky;
    float saturnEdgeAA = 0.f;

    if (satCos > .9982f - 2.5f * pixelWidth) {
        float3 ds = spheroidScale(ray, saturnPole, invSatPol);
        float3 cs = spheroidScale(satCenterRS, saturnPole, invSatPol);
        float qa = dot(ds, ds), qb = dot(ds, cs), qc = dot(cs, cs) - 1.f;
        float disc = qb * qb - qa * qc;
        if (disc > 0.f) {
            float tHit = (qb - sqrt(disc)) / qa;
            if (tHit > 0.f && tHit < nearestRS) {
                saturnT = tHit;
                float3 rel = tHit * ray - satCenterRS;
                float3 n = normalize(spheroidScale(spheroidScale(rel, saturnPole, invSatPol), saturnPole, invSatPol));
                float lat = clamp(dot(normalize(rel), saturnPole), -1.f, 1.f);
                float lon = atan2(dot(rel, eqV), dot(rel, eqU));

                float footprint = pixelWidth * tHit / max(.02f, -dot(n, ray) * length(rel));
                float3 zoneTint = saturnCloudAlbedo(lat, lon, days, footprint);

                float ringSunTrans = 1.f;
                float sunDotPole = dot(sunDirection, saturnPole);
                if (abs(sunDotPole) > 1.e-4f) {
                    float uSun = -dot(rel, saturnPole) / sunDotPole;
                    if (uSun > 0.f) {
                        float3 hit = rel + uSun * sunDirection;
                        float3 grad = ringRadialGradient(hit, sunDirection, sunDotPole);
                        float3 surfaceGrad = grad - n * (dot(grad, ray) / min(-.001f, dot(n, ray)));
                        // 均匀日面沿一个轴的标准差为角半径的一半，以等方差盒近似日面和接收像素的联合足迹。
                        float2 projected = tHit * float2(dot(surfaceGrad, pixelDx), dot(surfaceGrad, pixelDy));
                        float width = length(float3(projected, 1.73205f * sunRadius * uSun * length(grad)));
                        ringSunTrans = 1.f - saturnRingOpticalDepth<false>(hit, width, days, orbits.moon[0].xyz, sunDotPole, 0.f).opacity;
                    }
                }

                float mu0 = max(0.f, dot(n, sunDirection));
                float muV = max(.04f, -dot(n, ray));
                float minnaert = 1.28f * pow(mu0, .78f) * pow(muV, -.22f);
                float limbHaze = pow(1.f - muV, 3.2f) * smoothstep(-.08f, .45f, dot(n, sunDirection));
                float ringShine = .016f * (1.f - abs(lat)) * (1.f - mu0);
                saturnColor = (shiftedSaturnSun / 3.14159265f) * (
                    zoneTint * (.68f * ringSunTrans * minnaert + ringShine) +
                    float3(.46f, .58f, .76f) * .11f * limbHaze
                );
                float limbDist = sqrt(disc) / qa;
                saturnEdgeAA = saturate(limbDist / max(pixelWidth * tHit * .85f, 1.e-5f));
                sky = mix(sky, saturnColor, saturnEdgeAA);
                if (saturnEdgeAA > .95f) nearestRS = saturnT;
            }
        }
    }

    // 内侧五大冰卫星（球面反照率严格 ≤ 0.82，土卫二冲日峰由相干背向散射给出）。
    for (int m = 0; m < 5; m++) {
        MoonSpec M = moons[m];
        float3 relRS = orbits.moon[m].xyz;
        if (!nearSolarBodyCone(ray, rayLen2, satCenterRS + relRS, M.radRS, sigmaPx)) continue;
        float eclipse = saturnShadowVisibility(relRS, invSatPol);
        addSolarBody(ray, pixelWidth, satCenterRS + relRS, M.radRS, 0.f, saturnPole,
                     sunDirection, shiftedSaturnSun * eclipse, M.diffuseAlbedo, M.surge, M.tint, 0, nearestRS, sky);
    }

    if (satCos > .9920f - 2.5f * pixelWidth) {
        float denom = dot(ray, saturnPole);
        if (abs(denom) > 1.e-4f) {
            float tRing = dot(satCenterRS, saturnPole) / denom;
            if (tRing > 0.f && tRing < nearestRS) {
                float3 relRing = tRing * ray - satCenterRS;
                float r = length(relRing);
                float3 grad = ringRadialGradient(relRing, ray, denom);
                float pixelDr = tRing * length(float2(dot(grad, pixelDx), dot(grad, pixelDy)));
                float cosSun = dot(sunDirection, saturnPole);
                SaturnRingTransfer ring = saturnRingOpticalDepth<true>(relRing, pixelDr, days, orbits.moon[0].xyz, -denom, cosSun);
                if (ring.opacity > 0.f) {
                    float transV = 1.f - ring.opacity;
                    float3 viewOverPole = ray / denom;
                    float3 planeDx = tRing * (pixelDx - viewOverPole * dot(pixelDx, saturnPole));
                    float3 planeDy = tRing * (pixelDy - viewOverPole * dot(pixelDy, saturnPole));
                    float sunVis = saturnShadowVisibility(relRing, invSatPol, planeDx, planeDy);
                    float cosPhase = dot(-ray, sunDirection);
                    float phase = saturnRingPhase(cosPhase);
                    float3 higher = 0.f;
                    if (ring.bFraction > 0.f) {
                        device const float *table = reinterpret_cast<device const float *>(&orbits + 1);
                        higher = ring.bFraction * saturnRingMultipleScatter(table, ring.bTau, -denom, cosSun, cosPhase, ring.bAlbedo);
                    }
                    float planetShine = .0085f * pow(1.f / max(r, 1.2f), 3.f);
                    float3 ringLight = (shiftedSaturnSun / 3.14159265f) *
                        (sunVis * (phase * ring.sunScatter + higher) + planetShine * ring.diffuseOpacity);
                    if (tRing > saturnT && saturnEdgeAA > 0.f) {
                        // 后侧光环穿过土星抗锯齿边缘背后时，仅在未被土星本体遮挡的子像素分数内透射叠加。
                        sky = mix(bgBeforeSaturn * transV + ringLight, saturnColor, saturnEdgeAA);
                    } else {
                        sky = sky * transV + ringLight;
                    }
                }
            }
        }
    }
    return sky;
}

// 方形像素的独立太阳系取景使用正交天球基；穿越画面使用实际透镜映射的两个线元。
float3 solarSystemSky(float3 ray, float3 sky, float pixelWidth, float days, float3 sunShift, device const SolarEphemeris &orbits) {
    float3 right = normalize(cross(ray, abs(ray.z) < .9f ? float3(0,0,1) : float3(0,1,0)));
    return solarSystemSky(ray, sky, pixelWidth, days, sunShift, orbits, right * pixelWidth, cross(ray, right) * pixelWidth);
}

constant float3 diskAxis = float3(0.339322033f, -0.279441674f, 0.898205382f);
Params destinationCamera(Params p) {
    p.spin = DEST_SPIN;
    p.isco = 2.023593f;
    p.se = p.diskLatitude;
    p.ce = sqrt(1.f - p.se * p.se);
    return p;
}

// 全天极坐标网格在黑洞附近更密。方位角首尾相接，各条经线共用两个极点。
kernel void mapDestination(constant Params &p [[buffer(0)]], device Path *grid [[buffer(1)]], constant float &diskCone [[buffer(2)]],
                           uint2 ij [[thread_position_in_grid]]) {
    float u = float(ij.y) / DEST_RADII, theta = .5f * tau * u * (.25f + .75f * u);
    float az = tau * ij.x / DEST_ANGLES, sn = ij.y == DEST_RADII ? 0.f : sin(theta);
    Params camera = destinationCamera(p);
    float3 dir = float3(sn * cos(az), sn * sin(az), cos(theta));
    grid[ij.y * DEST_ANGLES + ij.x] = kerrDirection(camera, dir.x, dir.y, dir.z, sn * sn <= diskCone);
    if (ij.x == 0 && ij.y == 0) {
        device uchar *cells = reinterpret_cast<device uchar *>(grid + DEST_ANGLES * (DEST_RADII + 1));
        *reinterpret_cast<device float *>(cells + DEST_ANGLES * DEST_RADII) = diskCone;
    }
}

enum DestinationCell : uchar {
    destinationBoundary, destinationDisk, destinationSky, destinationCaptured
};
// 分支分类只依赖相机与光线，在每次重建远端表时计算一次。
kernel void classifyDestination(constant Params &p [[buffer(0)]], device Path *grid [[buffer(1)]],
                                uint2 ij [[thread_position_in_grid]]) {
    uint i = ij.x, j = ij.y, next = (i + 1) % DEST_ANGLES;
    Path a = grid[j * DEST_ANGLES + i], b = grid[j * DEST_ANGLES + next];
    Path c = grid[(j + 1) * DEST_ANGLES + i], d = grid[(j + 1) * DEST_ANGLES + next];
    float isco = destinationCamera(p).isco;
    device uchar *smooth = reinterpret_cast<device uchar *>(grid + DEST_ANGLES * (DEST_RADII + 1));
    bool smoothCell = sameBranch(a, b, isco) && sameBranch(a, c, isco) && sameBranch(a, d, isco);
    // 同分支的四角命中情况一致，可给纯天光或无辐射的捕获格直接分类。
    DestinationCell kind = destinationBoundary;
    if (smoothCell) {
        if (a.first.x > 0.f || a.second.x > 0.f) kind = destinationDisk;
        else kind = a.sky.w > 0.f ? destinationSky : destinationCaptured;
    }
    smooth[j * DEST_ANGLES + i] = kind;
}

// 用该相机的盘面可达范围分别判断子像素光线，保留原有临界边缘采样。
inline Path destinationRay(Params camera, float3 local, device const uchar *cells) {
    float diskCone = *reinterpret_cast<device const float *>(cells + DEST_ANGLES * DEST_RADII);
    return kerrDirection(camera, local.x, local.y, local.z, dot(local.xy, local.xy) <= diskCone);
}

float3 ellisSky(constant Params &p, float3 celestial, float3 tangent, int side, float radialWidth, float azimuthWidth,
                device const Path *grid, float doppler) {
    float3 dx = tangent * radialWidth, dy = cross(celestial, tangent) * azimuthWidth;
    if (side > 0) {
        float invDoppler = 1.f / doppler;
        float3 sunShift = stellarBandRatio(invDoppler, 5800.f);
        float3 baseStars = celestialLightSpectrum(celestial, dx, dy, side, invDoppler);
        float pxWidth = max(radialWidth, azimuthWidth);
        float cov = solarCoverage(celestial, tangent, radialWidth, azimuthWidth);
        if (cov > 0.f) {
            // 望远镜放大解析日面时应用爱丁顿光球临边昏暗 I(μ)/I_mean = 0.5 + 0.75μ（全盘积分严格为 1）。
            float limbFactor = 1.f;
            if (pxWidth < .4f * sunRadius) {
                float sinPsi2 = dot(celestial - sunDirection, celestial - sunDirection) / (sunRadius * sunRadius);
                float muSun = sqrt(saturate(1.f - sinPsi2));
                limbFactor = .5f + .75f * muSun;
            }
            baseStars = baseStars * (1.f - cov) + solarDiskRadiance * sunShift * (cov * limbFactor);
        }
        bool nearSolarZone = abs(dot(celestial, kEclNormal)) < .12f || dot(celestial, kSaturnDir) >= .88f - 2.5f * pxWidth;
        if (!nearSolarZone) {
            float satPoleCos = dot(celestial, kSaturnPole);
            if (satPoleCos > -.96f - 2.5f * pxWidth && satPoleCos < -.24f + 2.5f * pxWidth) {
                float3 titanPos = (1.f / .051f) * kSaturnDir + solarEphemeris(grid).titan.xyz;
                nearSolarZone = nearSolarBodyCone(celestial, dot(celestial, celestial), titanPos, .042721f, max(.55f * pxWidth, 1.e-6f));
            }
        }
        return nearSolarZone ? solarSystemSky(celestial, baseStars, pxWidth, p.solarDays, sunShift, solarEphemeris(grid), dx, dy) : baseStars;
    }

    float3 center = float3(p.destX, p.destY, p.destZ);
    float3 east = normalize(cross(diskAxis, -center)), up = cross(-center, east);
    float3 local = float3(dot(celestial, east), dot(celestial, up), dot(celestial, center));
    float sn = length(local.xy), theta = atan2(sn, local.z);
    float q = theta / (.5f * tau), u = 2.f * q / (.25f + sqrt(.0625f + 3.f * q));
    float2 plane = sn > 1.e-7f ? local.xy / sn : float2(1, 0);
    float2 cell = float2(fract(atan2(plane.y, plane.x) / tau) * DEST_ANGLES, u * DEST_RADII);
    uint i = uint(cell.x) % DEST_ANGLES, j = min(uint(cell.y), uint(DEST_RADII - 1)), next = (i + 1) % DEST_ANGLES;
    float2 f = float2(fract(cell.x), saturate(cell.y - j));
    Path a = grid[j * DEST_ANGLES + i], b = grid[j * DEST_ANGLES + next];
    Path c = grid[(j + 1) * DEST_ANGLES + i], d = grid[(j + 1) * DEST_ANGLES + next];
    Params camera = destinationCamera(p);
    Path ray;
    device const uchar *smooth = reinterpret_cast<device const uchar *>(grid + DEST_ANGLES * (DEST_RADII + 1));
    uchar cellType = smooth[j * DEST_ANGLES + i];
    if (cellType == destinationCaptured) return float3(0);
    if (cellType == destinationSky) {
        ray = {};
        ray.sky = blendSky(blendSky(a.sky, b.sky, f.x), blendSky(c.sky, d.sky, f.x), f.y);
        ray.skyEnergy = mix(mix(a.skyEnergy, b.skyEnergy, f.x), mix(c.skyEnergy, d.skyEnergy, f.x), f.y);
    } else if (cellType == destinationDisk) {
        ray = blend(blend(a, b, f.x), blend(c, d, f.x), f.y);
    } else if (radialWidth < .0028f) {
        // 远端黑洞阴影与光子环跳变边缘采用双采样消除锯齿。
        float3 off1 = normalize(celestial - .25f * (dx + dy)), off2 = normalize(celestial + .25f * (dx + dy));
        Path r1 = destinationRay(camera, float3(dot(off1, east), dot(off1, up), dot(off1, center)), smooth);
        Path r2 = destinationRay(camera, float3(dot(off2, east), dot(off2, up), dot(off2, center)), smooth);
        float t1, t2;
        RayLight d1 = diskRadiance(r1, camera, p.diskAzimuth, t1, doppler);
        RayLight d2 = diskRadiance(r2, camera, p.diskAzimuth, t2, doppler);
        float3 sumDisk = .5f * (d1.first + d1.second + d2.first + d2.second);
        float3x3 worldM = float3x3(cross(east, diskAxis), east, diskAxis);
        float3 sLight = 0;
        if (r1.sky.w > 0 && t1 > 0) sLight += .5f * t1 * celestialLightSpectrum(normalize(worldM * r1.sky.xyz), dx, dy, -1, r1.skyEnergy / doppler);
        if (r2.sky.w > 0 && t2 > 0) sLight += .5f * t2 * celestialLightSpectrum(normalize(worldM * r2.sky.xyz), dx, dy, -1, r2.skyEnergy / doppler);
        return sumDisk + sLight;
    } else {
        ray = destinationRay(camera, local, smooth);
    }
    float trans = 1.f;
    float3 light = 0.f;
    if (cellType != destinationSky) {
        RayLight disk = diskRadiance(ray, camera, p.diskAzimuth, trans, doppler);
        light = disk.first + disk.second;
        if (ray.sky.w <= 0 || trans <= 0) return light;
    }

    // 先让像素的两条轴经过克尔光线映射，再计算源天球的亮度。
    float3 along = plane.x * east + plane.y * up, et = local.z * along - sn * center, ep = plane.x * up - plane.y * east;
    float3 dt = mix(c.sky.xyz - a.sky.xyz, d.sky.xyz - b.sky.xyz, f.x) * (DEST_RADII / (.5f * tau * (.25f + 1.5f * u)));
    float3 dp = mix(b.sky.xyz - a.sky.xyz, d.sky.xyz - c.sky.xyz, f.y) * (DEST_ANGLES / (tau * max(sn, .0001f)));
    float3x3 world = float3x3(cross(east, diskAxis), east, diskAxis);
    float3 sky = normalize(world * ray.sky.xyz);
    float3 sx = world * (dt * dot(dx, et) + dp * dot(dx, ep)), sy = world * (dt * dot(dy, et) + dp * dot(dy, ep));
    return light + trans * celestialLightSpectrum(sky, sx, sy, -1, ray.skyEnergy / doppler);
}

// 经度与 z 均匀分格后，每格对应相同的立体角。
kernel void mapDustBoundary(constant Params &p [[buffer(0)]], device const Path *grid [[buffer(1)]],
                            texture2d_array<half, access::write> skies [[texture(2)]], uint3 ijk [[thread_position_in_grid]]) {
    float2 size = float2(skies.get_width(), skies.get_height());
    int end = ijk.z == 0 ? 1 : -1;
    float3 sum = 0;
    for (uint j = 0; j < 2; j++) for (uint i = 0; i < 2; i++) {
        float2 uv = (float2(ijk.xy) + .5f * (float2(i, j) + .5f)) / size;
        float az = tau * (uv.x - .5f), z = 2.f * uv.y - 1.f, sn = sqrt(max(1.e-6f, 1.f - z * z));
        float3 n = float3(sn * cos(az), sn * sin(az), z);
        float3 tangent = float3(-z * cos(az), -z * sin(az), sn);
        sum += ellisSky(p, n, tangent, end, 1.f / (size.y * sn), .5f * tau * sn / size.x, grid, 1.f);
    }
    skies.write(half4(half3(min(.25f * sum, float3(60000.f))), 1), ijk.xy, ijk.z);
}

// 初始化静态土星近端天图（slice 0）。
kernel void mapDustBoundaryNear(constant Params &p [[buffer(0)]], device const Path *grid [[buffer(1)]],
                                texture2d_array<half, access::write> skies [[texture(2)]], uint2 ij [[thread_position_in_grid]]) {
    float2 size = float2(skies.get_width(), skies.get_height());
    float3 sum = 0;
    for (uint j = 0; j < 2; j++) for (uint i = 0; i < 2; i++) {
        float2 uv = (float2(ij) + .5f * (float2(i, j) + .5f)) / size;
        float az = tau * (uv.x - .5f), z = 2.f * uv.y - 1.f, sn = sqrt(max(1.e-6f, 1.f - z * z));
        float3 n = float3(sn * cos(az), sn * sin(az), z);
        float3 tangent = float3(-z * cos(az), -z * sin(az), sn);
        sum += ellisSky(p, n, tangent, 1, 1.f / (size.y * sn), .5f * tau * sn / size.x, grid, 1.f);
    }
    skies.write(half4(half3(min(.25f * sum, float3(60000.f))), 1), ij, 0);
}

// 统一更新黑洞远端图层（slice 1），保证首帧与任意时刻回退渲染逐位一致，并省去重复追踪土星侧天图。
kernel void mapDustBoundaryFar(constant Params &p [[buffer(0)]], device const Path *grid [[buffer(1)]],
                               texture2d_array<half, access::write> skies [[texture(2)]], uint2 ij [[thread_position_in_grid]]) {
    float2 size = float2(skies.get_width(), skies.get_height());
    float3 sum = 0;
    for (uint j = 0; j < 2; j++) for (uint i = 0; i < 2; i++) {
        float2 uv = (float2(ij) + .5f * (float2(i, j) + .5f)) / size;
        float az = tau * (uv.x - .5f), z = 2.f * uv.y - 1.f, sn = sqrt(max(1.e-6f, 1.f - z * z));
        float3 n = float3(sn * cos(az), sn * sin(az), z);
        float3 tangent = float3(-z * cos(az), -z * sin(az), sn);
        sum += ellisSky(p, n, tangent, -1, 1.f / (size.y * sn), .5f * tau * sn / size.x, grid, 1.f);
    }
    skies.write(half4(half3(min(.25f * sum, float3(60000.f))), 1), ij, 1);
}

float3 dustBoundaryBeam(texture2d_array<half> skies, uint layer, float3 n, float3 radial, float3 arc) {
    float r2 = max(.000001f, dot(n.xy, n.xy));
    float3 lon = float3(-n.y, n.x, 0) / (tau * r2);
    float2 uv = float2(.5f + atan2(n.y, n.x) / tau, .5f + .5f * n.z);
    float2 dx = float2(dot(radial, lon), .5f * radial.z), dy = float2(dot(arc, lon), .5f * arc.z);
    constexpr sampler beam(coord::normalized, s_address::repeat, t_address::clamp_to_edge,
                           filter::linear, mip_filter::linear, max_anisotropy(8));
    return float3(skies.sample(beam, uv, layer, gradient2d(dx, dy)).rgb);
}

float3 integrateDustSide(texture2d_array<half> skies, uint layer, uint3 ijk, uint lane, uint lanes, uint azimuths) {
    float3 unit = float3(ijk) / float3(DUST_RADII - 1, DUST_ANGLES - 1, DUST_ANGLES - 1);
    float3 q = (unit - .5f) * float3(9, 3, 3);
    float phi = length(q.yz);
    float2 u = phi > 0.f ? q.yz / phi : float2(1, 0);
    float3 pole = float3(cos(phi), sin(phi) * u);
    float3 east = float3(-sin(phi) * u.x, float2(1, 0) + (cos(phi) - 1.f) * u.x * u);
    float3 north = cross(pole, east);
    float exterior = mouthEllisPosition(copysign(max(0.f, abs(q.x) - NECK_HALF_LENGTH), q.x));
    float split = -exterior / sqrt(1.f + exterior * exterior);
    const uint rings = 32;
    int side = layer == 0 ? 1 : -1;
    float extent = float(side) - split;
    float3 mean = 0;
    for (uint ring = 0; ring < rings; ring++) {
        float a = float(ring) / rings, b = float(ring + 1) / rings;
        float lo = split + extent * a * a, hi = split + extent * b * b;
        EllisRay center = passageRay(q.x, exterior, .5f * (lo + hi));
        if (center.side != side) continue;
        float ang1 = passageRay(q.x, exterior, mix(lo, hi, .25f)).angle;
        float ang2 = passageRay(q.x, exterior, mix(lo, hi, .75f)).angle;
        float width = min(tau, 2.f * abs(ang1 - ang2));
        uint steps = uint(clamp(ceil(width / .4f), 1.f, 12.f));
        for (uint az = lane; az < azimuths; az += lanes) {
            float angle = (float(az) + fract(.61803399f * ring)) * tau / azimuths;
            float3 plane = cos(angle) * east + sin(angle) * north, normal = cross(pole, plane);
            float3 light = 0;
            for (uint s = 0; s < steps; s++) {
                float phase = (width >= tau ? 0.f : center.angle) + width * ((float(s) + .5f) / steps - .5f);
                float cs = cos(phase), sn = sin(phase);
                float3 n = cs * pole + sn * plane, tangent = -sn * pole + cs * plane;
                light += dustBoundaryBeam(skies, layer, n, tangent * (width / steps), normal * (sn * tau / azimuths));
            }
            mean += light * (.5f * abs(hi - lo) / (azimuths * steps));
        }
    }
    return simd_sum(mean);
}

// 各向同性散射取入射辐亮度的全天平均值（供独立核验测试与全量初始化使用）。
kernel void mapDustLight(texture2d_array<half> skies [[texture(0)]], texture3d<half, access::write> field [[texture(2)]],
                         uint3 ijk [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                         uint lanes [[threads_per_simdgroup]]) {
    float3 nearMean = integrateDustSide(skies, 0, ijk, lane, lanes, 64);
    float3 farMean = integrateDustSide(skies, 1, ijk, lane, lanes, 64);
    if (lane == 0) field.write(half4(half3(nearMean + farMean), 1), ijk);
}

// 预计算静态土星侧散射场（仅在初始化时执行一次）。
kernel void mapDustLightNear(texture2d_array<half> skies [[texture(0)]], texture3d<half, access::write> nearField [[texture(2)]],
                             uint3 ijk [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                             uint lanes [[threads_per_simdgroup]]) {
    float3 nearMean = integrateDustSide(skies, 0, ijk, lane, lanes, 64);
    if (lane == 0) nearField.write(half4(half3(nearMean), 1), ijk);
}

// 每帧仅积分动态黑洞侧天光，并与静态土星侧散射场在线性辐射空间相加。
kernel void mapDustLightDynamic(texture2d_array<half> skies [[texture(0)]], texture3d<half, access::read> nearField [[texture(1)]],
                                texture3d<half, access::write> field [[texture(2)]],
                                uint3 ijk [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                uint lanes [[threads_per_simdgroup]]) {
    float3 farMean = integrateDustSide(skies, 1, ijk, lane, lanes, 48);
    if (lane == 0) {
        float3 nearMean = float3(nearField.read(ijk).rgb);
        field.write(half4(half3(nearMean + farMean), 1), ijk);
    }
}

// 稀疏尘团在光学上很薄，位置由固定在虫洞上的坐标系给出。
uint dustHash(uint h) {
    h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; return h ^ (h >> 16);
}
float quarticChord(float b, float2 bounds) {
    float lim = sqrt(b);
    float2 z = clamp(bounds, -lim, lim), zz = z * z;
    float2 f = z * (b * b - (2.f / 3.f) * b * zz + .2f * zz * zz);
    return f.y - f.x;
}
float dustStrand(float3 to, float3 dir, float distance, float3 axis, float3 side, float3 thin, float radius) {
    float3 c = float3(dot(to, axis), 2.8f * dot(to, side), 5.f * dot(to, thin));
    float3 v = float3(dot(dir, axis), 2.8f * dot(dir, side), 5.f * dot(dir, thin));
    float stretch = length(v);
    v /= stretch;
    float t = dot(c, v);
    float3 off = c - t * v;
    float b = 1.f - dot(off, off) / (radius * radius);
    if (b <= 0) return 0;
    return quarticChord(b, float2(-t, distance * stretch - t) / radius) / stretch;
}
uint dustCellHash(int3 id) {
    return dustHash(as_type<uint>(id.x) * 0x9e3779b1u ^ as_type<uint>(id.y) * 0x85ebca6bu ^
                    as_type<uint>(id.z) * 0xc2b2ae35u);
}
float4 dustCellSphere(int3 id, uint h) {
    float3 center = float3(id) + .16f + .68f * float3((h >> 4) & 255u, (h >> 12) & 255u, (h >> 20) & 255u) / 255.f;
    return float4(center, .026f + .099f * pow(float(h >> 28) / 15.f, 2.f));
}
float dustCellEnvelope(float3 q) {
    float u = q.y - .30f * sin(1.24f * q.x + .4f);
    float v = q.z + .36f * sin(.89f * q.x - .5f) - .40f * u;
    return saturate(1.f - .90f * u * u - 2.8f * v * v) * (1.f - smoothstep(3.6f, 4.5f, abs(q.x))) *
           (1.f - smoothstep(1.18f, 1.50f, length(q.yz)));
}
float dustCell(int3 id, float3 a, float3 dir, float distance) {
    uint h = dustCellHash(id);
    if ((h & 7u) > 3u)
        return 0;
    float4 sphere = dustCellSphere(id, h);
    float3 center = sphere.xyz;
    float size = sphere.w;
    float3 to = center - a;
    float3 nearest = to - dir * clamp(dot(to, dir), 0.f, distance);
    if (dot(nearest, nearest) > size * size)
        return 0;

    float3 q = center * .22f;
    float envelope = dustCellEnvelope(q);
    if (envelope <= 0.f) return 0;
    float drift = sin(1.85f * q.x + 2.3f * q.z + .4f) + .52f * sin(3.9f * q.y - 3.f * q.z);
    envelope *= .20f + .80f * smoothstep(-.50f, .65f, drift);
    float jitter = float((h >> 9) & 255u) / 255.f - .5f;
    float3 axis = normalize(float3(.50f + .55f * jitter, .80f, .50f * sin(1.45f * q.x) + .37f * jitter));
    float3 side = normalize(cross(axis, float3(0, 0, 1))), thin = cross(axis, side);
    float spine = dustStrand(to, dir, distance, axis, side, thin, size);
    float3 twigDir = .8f * axis + .6f * side;
    float twig = dustStrand(to + .34f * size * twigDir, dir, distance, twigDir, cross(thin, twigDir), thin, .51f * size);
    return (spine + .41f * twig) * (size / .125f) * envelope * envelope * (.42f + .58f * float((h >> 5) & 255u) / 255.f);
}

float dustSegment(float3 from, float3 to, int candidate = -1) {
    // 保守柱状包络剔除：若整条线段位于尘埃非零区域 |q.yz| <= 1.56 或 |q.x| <= 4.56 之外，结果严格为零。
    if (min(abs(from.x), abs(to.x)) > 4.56f && from.x * to.x > 0.f) return 0;
    float2 seg = to.yz - from.yz;
    float seg2 = dot(seg, seg);
    float tClosest = seg2 > 1.e-10f ? saturate(-dot(from.yz, seg) / seg2) : 0.f;
    float2 minYZ = from.yz + tClosest * seg;
    if (dot(minYZ, minYZ) > 2.44f) return 0;

    float3 a = from / .22f, d = to / .22f - a;
    float len = length(d);
    if (len < 1.e-6f) return 0;
    float3 dir = d / len, inc = select(float3(-1.f), float3(1.f), d >= 0.f);
    int3 id = int3(floor(a)), last = int3(floor(a + d));
    if (candidate >= 0) {
        int3 cell = int3((candidate & 63) - 32, ((candidate >> 6) & 31) - 16, ((candidate >> 11) & 31) - 16);
        return dustCell(cell, a, dir, len) / len;
    }
    float3 delta = 1.f / max(abs(d), float3(1.e-8f));
    float3 wall = abs(float3(id) + max(inc, 0.f) - a) * delta;
    float density = 0.f;
    for (int j = 0; j < 7; j++) {
        density += dustCell(id, a, dir, len);
        if (all(id == last)) break;
        float next = min(wall.x, min(wall.y, wall.z));
        bool3 cross = wall <= next;
        id += select(int3(0), int3(inc), cross);
        wall += select(float3(0), delta, cross);
    }
    return density / len;
}

float2 throatRadiusSlope(float l) {
    float e = mouthEllisPosition(max(0.f, abs(l) - NECK_HALF_LENGTH));
    float r = sqrt(1.f + e * e);
    return float2(r, copysign(e / (.68f * e + .32f * r), l));
}

float4 filamentSection(float3 q) {
    float y = q.y;
    float l = .38f + .60f * y + .15f * sin(3.4f * y + .2f) + .036f * sin(9.8f * y);
    float z = .20f + .12f * y + .105f * sin(3.7f * y - .3f) + .023f * sin(11.5f * y + .4f);
    float fork = smoothstep(-.68f, .50f, y);
    float2 residual = q.xz - float2(l, z);
    float2 branch = residual - float2(.065f * sin(5.f * y) + .15f * fork, .038f * cos(6.f * y) + .095f * fork);
    float width = .8f + .2f * sin(5.7f * y + .4f);
    return float4(residual / float2(.135f, .053f), branch / float2(.077f, .028f)) / width;
}
float filamentChord(float2 a, float2 b) {
    float2 d = b - a;
    float len = length(d);
    if (len < .001f) {
        float e = saturate(1.f - dot(a, a)); return e * e;
    }
    float2 v = d / len;
    float t = -dot(a, v);
    float2 nearest = a + clamp(t, 0.f, len) * v;
    if (dot(nearest, nearest) >= 1.f) return 0;
    float2 off = a + t * v;
    return quarticChord(saturate(1.f - dot(off, off)), float2(-t, len - t)) / len;
}

float crossingFilament(float3 a, float3 b) {
    float3 mid = .5f * (a + b);
    if (abs(mid.y) > 1.35f || abs(mid.x - .38f - .60f * mid.y) > .74f || abs(mid.z - .20f - .12f * mid.y) > .52f) return 0;
    float4 start = filamentSection(a), end = filamentSection(b);
    float main = filamentChord(start.xy, end.xy), branch = filamentChord(start.zw, end.zw);
    float y = mid.y;
    float lumps = .60f + .21f * sin(8.5f * y + .3f) + .12f * cos(19.7f * y) + .06f * sin(39.5f * y + .9f);
    float taper = 1.f - smoothstep(.68f, 1.13f, abs(y));
    return taper * lumps * (1.6f * main + .95f * branch);
}

float2 dustChart(float3 n) {
    float sn = length(n.yz);
    return (atan2(sn, n.x) / max(sn, 1.e-8f)) * n.yz;
}
constant uint allDustSegments = (1u << 28) - 1;
// 尘团中心距格面至少 0.16 格，半径最多 0.125 格。一个格距以内的尘团只可能来自相邻格。
kernel void mapDustDistance(device uchar *mask [[buffer(0)]], uint3 ij [[thread_position_in_grid]]) {
    if (any(ij >= uint3(DUST_DISTANCE_WIDTH, DUST_DISTANCE_HEIGHT, DUST_DISTANCE_HEIGHT)))
        return;
    float3 point = float3(ij) / DUST_SUB - float3(21, 7, 7);
    int3 base = int3(floor(point));
    float bound = 1.f;
    for (int x = -1; x <= 1; x++)
        for (int y = -1; y <= 1; y++)
            for (int z = -1; z <= 1; z++) {
                int3 id = base + int3(x, y, z);
                uint h = dustCellHash(id);
                if ((h & 7u) > 3u)
                    continue;
                float4 sphere = dustCellSphere(id, h);
                if (dustCellEnvelope(sphere.xyz * .22f) <= 0.f)
                    continue;
                bound = min(bound, length(sphere.xyz - point) - sphere.w);
            }
    uint idx = (ij.x * (DUST_DISTANCE_HEIGHT) + ij.y) * (DUST_DISTANCE_HEIGHT) + ij.z;
    mask[idx] = uchar(clamp(floor(255.f * (bound - .00001f)), 0.f, 255.f));
}
inline float dustDistance(float3 p, device const uchar *mask) {
    int3 ij = clamp(int3(rint((p + float3(21, 7, 7)) * DUST_SUB)), int3(0), int3(42, 14, 14) * DUST_SUB);
    return float(mask[(ij.x * (DUST_DISTANCE_HEIGHT) + ij.y) * (DUST_DISTANCE_HEIGHT) + ij.z]) * (1.f / 255.f);
}

struct DustExtent {
    float3 q;
    float radius, angleLo;
};
DustExtent dustExtent(float2 l, float2 phi, float planeBound, float3 pole, float3 tangent) {
    float ang = .5f * (phi.x + phi.y), sn = sin(ang);
    float3 n = cos(ang) * pole + sn * tangent;
    float chord = .5f * (phi.y - phi.x) + abs(sn) * planeBound + 1.e-5f;
    float dist = 2.f * asin(min(.5f * chord, 1.f)), theta = acos(clamp(n.x, -1.f, 1.f));
    float limit = theta + dist;
    float chartRadius = limit > 2.5f ? 8.f : dist * max(1.f, limit / max(1.e-7f, sin(limit)));
    return {float3(.5f * (l.x + l.y), dustChart(n)), length(float2(.5f * (l.y - l.x), chartRadius)) + .00001f, theta - dist};
}
inline float segmentDistance(float2 a, float2 b) {
    float2 v = b - a;
    return length(a + v * clamp(-dot(a, v) / max(1.e-12f, dot(v, v)), 0.f, 1.f));
}
uint dustCandidates(DustExtent a, DustExtent b, device const uchar *sdf) {
    float err = max(a.radius, b.radius);
    float3 d = b.q - a.q, mid = .5f * (a.q + b.q);
    if (min(a.angleLo, b.angleLo) > 1.621f || abs(mid.x) > 4.65f + err)
        return 0;
    if (err > .35f)
        return 3;
    uint mask = 0;
    // 到球集合的距离最多随位置移动等量变化。四个子区间的中点误差上界是 |d|/8，
    // 最近体素采样再加半条体素对角线。距离下界向下取整。
    float radius = (length(d) * (1.f / 8.f) + err) / .22f + .866026f / DUST_SUB;
    for (uint k = 0; k < 4; k++) {
        if (dustDistance((a.q + ((k + .5f) * .25f) * d) / .22f, sdf) <= radius) {
            mask = 1;
            break;
        }
    }
    if (abs(mid.y) > 1.13f + err || abs(mid.x - .38f - .60f * mid.y) > .74f + 1.6f * err ||
        abs(mid.z - .20f - .12f * mid.y) > .52f + 1.12f * err)
        return mask;
    float4 aFil = filamentSection(a.q) * (.8f + .2f * sin(5.7f * a.q.y + .4f));
    float4 bFil = filamentSection(b.q) * (.8f + .2f * sin(5.7f * b.q.y + .4f));
    // 按两束尘丝半径归一化后，中心线雅可比的 Frobenius 范数分别小于 28 和 62。
    // 端点宽度在 (0,1] 内，省略按宽度归一化所得的最短距离仍是下界。
    if (segmentDistance(aFil.xy, bFil.xy) <= 1.f + 42.f * err || segmentDistance(aFil.zw, bFil.zw) <= 1.f + 100.f * err)
        mask |= 2;
    return mask;
}
// 端点的保守误差球也包住弦的线性插值。只列举整条弦可能进入的格，剔除与线段误差管不相交的尘团包围球。
// 返回 -2 表示严格为空，-1 表示仍需原来的 DDA，其余值为唯一候选整格坐标。
inline int uniqueDustCell(DustExtent a, DustExtent b) {
    float err = max(a.radius, b.radius) / .22f + .0002f;
    if (err > .85f) return -1;
    float3 start = a.q / .22f, end = b.q / .22f, delta = end - start;
    int3 lo = int3(floor(min(start, end) - err)), hi = int3(floor(max(start, end) + err));
    int3 span = hi - lo;
    // 路径最多穿越 sum(span)+1 个格，不能越过原有的 7 格截断上限。
    if (span.x + span.y + span.z > 6) return -1;
    float denom = dot(delta, delta);
    int found = -2;
    for (int i = lo.x; i <= hi.x; ++i) for (int j = lo.y; j <= hi.y; ++j) for (int k = lo.z; k <= hi.z; ++k) {
        int3 id = int3(i,j,k);
        uint h = dustCellHash(id);
        if ((h & 7u) > 3u) continue;
        float4 sphere = dustCellSphere(id,h);
        float3 offset = sphere.xyz - start;
        float t = denom > 1.e-12f ? saturate(dot(offset,delta) / denom) : 0.f;
        float3 closest = offset - t * delta;
        float limit = sphere.w + err;
        if (dot(closest,closest) > limit*limit || dustCellEnvelope(sphere.xyz*.22f) <= 0.f) continue;
        if (found >= 0 || any(id < int3(-32,-16,-16)) || any(id >= int3(32,16,16))) return -1;
        found = (i+32) | ((j+16)<<6) | ((k+16)<<11);
    }
    return found;
}
kernel void mapDustTiles(constant Params &p [[buffer(0)]], device const uchar *sdf [[buffer(1)]],
                         device DustTileInfo *masks [[buffer(2)]], uint2 xy [[thread_position_in_grid]]) {
    float2 pixel = min((float2(xy) + .5f) * DUST_TILE, float2(p.width, p.height));
    float cy = cos(p.yaw), sy = sin(p.yaw), pxScale = p.scale * .028f;
    float2 film = (pixel - .5f * float2(p.width, p.height)) * pxScale;
    float3 look = normalize(float3(-cy * p.ce, sy * p.ce, p.se) + film.x * float3(sy, cy, 0) -
                            film.y * float3(cy * p.se, -sy * p.se, p.ce));
    float3 vel = float3(p.beta, p.tangentBeta, p.latitudeBeta);
    float ig = sqrt(1.f - dot(vel, vel)), pr = dot(vel, look);
    float3 ray = (ig * look + (pr / (1 + ig) - 1) * vel) / (1 - pr);
    // 用像素块的半对角线和光行差的最大角放大率包住子像素。另留两个像素角宽，供临界条带的径向偏移使用。
    float cone = (.708f * DUST_TILE + 2.f) * pxScale * sqrt((1 + length(vel)) / (1 - length(vel))) + .00001f;
    float th = atan2(length(ray.yz), ray.x);
    float2 theta = clamp(th + float2(-cone, cone), 0.f, .5f * tau);
    uint tileIndex = xy.y * ((p.width + DUST_TILE - 1) / DUST_TILE) + xy.x;
    if (theta.x <= .0001f || theta.y >= .5f * tau - .0001f) {
        masks[tileIndex].segments = allDustSegments;
        for (uint i = 0; i < 14; ++i) masks[tileIndex].cells[i] = -1;
        return;
    }
    float2 mu = clamp(cos(theta.yx) + float2(-.0000004f, .0000004f), -1.f, 1.f);
    float muMinAbs = mu.x * mu.y <= 0.f ? 0.f : min(abs(mu.x), abs(mu.y));
    float muMaxAbs = max(abs(mu.x), abs(mu.y));
    float2 sine = sqrt(max(float2(0), 1.f - float2(muMaxAbs * muMaxAbs, muMinAbs * muMinAbs)));
    float planeBound = min(2.f, cone / max(.0000001f, sine.x));
    float2 meridian = float2(cos(p.observerAngle), sin(p.observerAngle));
    float cl = cos(p.observerLatitude), sl = sin(p.observerLatitude);
    float2 tr = ray.yz / max(1.e-10f, length(ray.yz));
    float3 pole = float3(meridian * cl, sl);
    float3 plane = float3(-meridian.y * tr.x, meridian.x * tr.x, cl * tr.y);
    plane.xy -= meridian * (sl * tr.y);
    float2 l = float2(p.radial), phi = 0, bImpact = throatRadiusSlope(p.radial).x * sine;
    DustExtent a = dustExtent(l, phi, planeBound, pole, plane);
    uint bits = 0;
    for (uint i = 0; i < 14; i++) {
        // R 和 dR/d|l| 随 |l| 单调增加。用带符号的斜率与半径区间包住穿越和折返光线。
        float2 mid = l + .14f * mu;
        float minL = mid.x * mid.y <= 0 ? 0.f : min(abs(mid.x), abs(mid.y)), maxL = max(abs(mid.x), abs(mid.y));
        float2 rm = throatRadiusSlope(minL), rx = throatRadiusSlope(maxL);
        float2 k = float2(rm.y / rx.x, rx.y / rm.x) + float2(-.000002f, .000002f);
        if (mid.y <= 0)
            k = -k.yx;
        else if (mid.x < 0)
            k.x = -k.y;
        float2 nextMu = (mu + .28f * k) / (1 + .28f * mu * k);
        // 接近径向时还要包住原积分器对分母取下限产生的偏差。
        if (max(abs(mu.x), abs(mu.y)) > .99999f) {
            nextMu.x = min(nextMu.x, mu.x - .00001f);
            nextMu.y = max(nextMu.y, mu.y + .00001f);
        }
        nextMu = clamp(nextMu + float2(-.000002f, .000002f), -1.f, 1.f);
        l += .14f * (mu + nextMu) + float2(-.000002f, .000002f);
        phi += .28f * bImpact / float2(rx.x * rx.x, rm.x * rm.x) + float2(-.000002f, .000002f);
        DustExtent b = dustExtent(l, phi, planeBound, pole, plane);
        uint candidates = dustCandidates(a, b, sdf);
        int single = (candidates & 1u) ? uniqueDustCell(a, b) : -2;
        if (single == -2) candidates &= ~1u;
        masks[tileIndex].cells[i] = single;
        bits |= ((candidates & 1u) << i) | ((candidates >> 1u) << (14 + i));
        a = b;
        mu = nextMu;
    }
    masks[tileIndex].segments = bits;
}
// WD01/D03 的 R_V=3.1 碳硅尘粒，在 660、545、445 nm 取样并以绿波段消光截面归一。
constant float3 throatExtinction = float3(.77257346f, 1.f, 1.27121321f);
constant float3 throatAlbedo = float3(.67216177f, .67735987f, .66721876f);
float3 throatTransmission(float greenDepth) {
    return greenDepth > 0.f ? exp(-greenDepth * throatExtinction) : float3(1.f);
}
// 尘团给出每份坐标体积的颗粒数。极点切图的固有体积为 R² sin(θ)/θ dl du dv。
float throatDensityScale(float radius, float theta) {
    float chart = theta < .01f ? 1.f + theta * theta / 6.f : theta / sin(theta);
    return chart / (radius * radius);
}
float4 passageDust(float l, float mu, float3 pole, float3 plane, texture3d<half> field, uint segments = allDustSegments, device const int *cells = nullptr) {
    float4 transfer = 0; // RGB 为散射入视线的辐亮度，w 为累计绿波段光深。
    float3 transmission = 1;
    uint activeMask = (segments & 0x3fffu) | ((segments >> 14) & 0x3fffu);
    if (!activeMask) return transfer;
    // 在 |l| > 1.05 外区向内行进时 |μ(s)| 单调递减（≤ |μ_0|），若 3.92 步长内无法抵达 |l| < 4.65 则严格为零。
    if (abs(l) > 4.65f && (mu * l >= 0.f || abs(l) - 3.92f * abs(mu) >= 4.65f)) return transfer;
    int maxSteps = min(14, int(32u - clz(activeMask)));
    float r = throatRadiusSlope(l).x, b = r * sqrt(max(0.f, 1 - mu * mu));
    float phi = 0;
    float3 n = pole;
    int nStep = 0;
    const float ds = .28f;
    for (int i = 0; i < maxSteps; i++) {
        float2 rm = throatRadiusSlope(l + .5f * ds * mu);
        float turn = (1.f - mu * mu) * rm.y / rm.x;
        float nextMu = clamp(mu + turn * ds / (1.f + mu * turn * ds / max(1.e-5f, 1.f - mu * mu)), -1.f, 1.f);
        float nextL = l + .5f * ds * (mu + nextMu);
        float nextPhi = phi + ds * b / (rm.x * rm.x);
        bool hasCloud = (segments & (1u << i)) != 0;
        bool hasFilament = (segments & (1u << (14 + i))) != 0;
        if ((hasCloud || hasFilament) && abs(.5f * (l + nextL)) < 4.65f) {
            if (nStep != i) n = cos(phi) * pole + sin(phi) * plane;
            float3 nextN = cos(nextPhi) * pole + sin(nextPhi) * plane;
            nStep = i + 1;
            if (max(n.x, nextN.x) > -.05f) {
                float3 a = float3(l, dustChart(n)), c = float3(nextL, dustChart(nextN));
                float opacityDepth = ((hasCloud ? dustSegment(a, c, cells ? cells[i] : -1) / .22f : 0.f) + (hasFilament ? crossingFilament(a, c) : 0.f)) * ds *
                                     (1.f - smoothstep(3.10f, 3.92f, (float(i) + .5f) * ds));
                if (opacityDepth > 0) {
                    constexpr sampler linearField(coord::normalized, address::clamp_to_edge, filter::linear);
                    float3 size = float3(DUST_RADII, DUST_ANGLES, DUST_ANGLES);
                    float3 unit = .5f + .5f * (a + c) / float3(9, 3, 3);
                    float3 incident = float3(field.sample(linearField, (.5f + unit * (size - 1.f)) / size).rgb);
                    transfer.w += opacityDepth * throatDensityScale(rm.x, .5f * length(a.yz + c.yz));
                    float3 nextTransmission = throatTransmission(transfer.w);
                    transfer.rgb += (transmission - nextTransmission) * throatAlbedo * incident;
                    transmission = nextTransmission;
                }
            }
            n = nextN;
        }
        mu = nextMu; l = nextL; phi = nextPhi;
    }
    return transfer;
}

struct TabulatedRF {
    device const float *coefficients;
    float operator()(float x, float y) const { return lookupRF(x, y, coefficients); }
};

// Keep |μ| subtraction rounded here so fast math cannot erase the low critical bits.
inline float passageDelta(float m, device const PassageOptics &optics) {
    float hi = precise::fma(-1.f, m, optics.critical);
    return (hi + optics.criticalTail) * (optics.critical + m) * (1.f + optics.exterior * optics.exterior);
}

inline EllisRay solvePassage(float l, float mu, device const PassageOptics &optics) {
    // 先减去临界方向的高位，再补低位，穿越和折返共用同一个 b²−1。
    float m = abs(mu), e = optics.exterior;
    float delta = passageDelta(m, optics);
    if ((l * mu < 0.f || e == 0.f) && abs(delta) < 1.e-4f)
        return passageRay(l, e, mu, delta, DirectRF{});
    return passageRay(l, e, mu, delta, TabulatedRF{optics.rf});
}

kernel void mapPassageAngles(constant float &l [[buffer(0)]], device PassageOptics &optics [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) {
    if (i > PASSAGE_ANGLE_STEPS) return;
    float mu = float(i) * (2.f / PASSAGE_ANGLE_STEPS) - 1.f;
    optics.angle[i] = solvePassage(l, mu, optics).angle;
}

inline EllisRay cameraPassage(float l, float mu, device const PassageOptics &optics) {
    float m = abs(mu);
    float delta = passageDelta(m, optics);
    bool neck = abs(l) <= NECK_HALF_LENGTH, inward = l*mu < 0.f;
    // Never interpolate a radial endpoint or the critical ring/high-order winding.
    if (m >= .995f || (neck && m < .12f) || ((inward || m < .12f) && abs(delta) < .30f))
        return solvePassage(l, mu, optics);
    float position = (1.f + mu) * (.5f * PASSAGE_ANGLE_STEPS);
    uint i = uint(position);
    float t = position - float(i);
    float b = optics.angle[i], c = optics.angle[i+1], gap = c-b;
    float left = .5f * (c-optics.angle[i-1]), right = .5f * (optics.angle[i+2]-b);
    float angle = b + t*(left + t*(3.f*gap-2.f*left-right + t*(left+right-2.f*gap)));
    int side = neck ? (mu < 0.f ? -1 : 1) : (l < 0.f ? -1 : 1);
    if (!neck && inward && delta < 0.f) side = -side;
    return {angle, side};
}

// 每个像素最多分成四条面积条带。直到首次遇见长弧，所有结果沿用原像素着色器的累加器。
struct ArcPart {
    float4 poleArea, planeCell, dust;
    float4 interval; // offset, span, start, lock
    float4 beam;     // radialWidth, azimuthWidth, Doppler, completeTurns
    float4 tail;     // residualStart, residual, side (短弧为零)
};
struct ArcPixel {
    float4 prefix;
    uint2 pixel;
    uint count, padding;
    ArcPart parts[4];
};
static_assert(sizeof(ArcPixel) == ELLIS_ARC_PIXEL_BYTES, "ArcPixel layout");
struct ArcWriter {
    device ArcPixel *jobs;
    device atomic_uint *count;
    uint index, part;
    bool deferred;
};

float3 ellisDirection(constant Params &p, float3 look, float footprint,
                      device const Path *destination, texture3d<half> field, device const PassageOptics &optics,
                      float3 beamMu = float3(0.f), int beamSide = 0, uint segments = allDustSegments, bool skipDust = false, thread ArcWriter *writer = nullptr, device const int *cells = nullptr) {
    float3 velocity = float3(p.beta, p.tangentBeta, p.latitudeBeta);
    float inverseGamma = sqrt(1.f - dot(velocity, velocity)), projection = dot(velocity, look);
    float divisor = 1.f - projection;
    float3 direction = (inverseGamma * look + (projection / (1.f + inverseGamma) - 1.f) * velocity) / divisor;
    float mu = clamp(direction.x, -1.f, 1.f), sine = length(direction.yz);
    float2 transverse = direction.yz / max(sine, 1.e-10f);
    bool strip = beamSide != 0;
    if (strip) {
        float2 center = float2(mu, sine);
        mu = beamMu.x;
        sine = sqrt(max(0.f, (1.f - mu) * (1.f + mu)));
        // 子光线保持同一方位角。这条弦的弧长在阈值内小于块掩码预留的两个像素角宽。
        float2 chord = float2(mu, sine) - center;
        float margin = min(.5f, p.scale * .028f);
        if (dot(chord, chord) > margin * margin) { segments = allDustSegments; cells = nullptr; }
    }
    float ellisL = optics.exterior;
    EllisRay ray = cameraPassage(p.radial, mu, optics);
    float2 meridian = float2(cos(p.observerAngle), sin(p.observerAngle));
    float3 pole = float3(meridian, 0), plane = float3(-meridian.y * transverse.x, meridian.x * transverse.x, transverse.y);
    if (p.observerLatitude != 0.f) {
        float sl = sin(p.observerLatitude), cl = cos(p.observerLatitude);
        pole = float3(meridian * cl, sl);
        plane = float3(plane.xy - meridian * (sl * transverse.y), cl * transverse.y);
    }
    float doppler = inverseGamma / divisor;
    float4 dust = skipDust ? float4(0) : passageDust(p.radial, mu, pole, plane, field, segments, cells);
    if (!skipDust) dust.rgb *= stellarBandRatio(1.f / doppler, 5800.f);
    bool unresolved = ray.side == 0;
    if (unresolved && !strip) return dust.rgb;
    if (strip) ray.side = beamSide;

    // 保留环境光纹素的真实角跨度（上限 0.08 rad），使日面立体角在船体环境图中完整守恒。
    float step = min(footprint * doppler, .08f);
    float radialWidth;
    if (strip) {
        // 两个内四分位点都在同一出口侧，可处理以临界光线为边界的面积分段。
        EllisRay lo = cameraPassage(p.radial, beamMu.y, optics), hi = cameraPassage(p.radial, beamMu.z, optics);
        // 若分位点舍入到临界线，用这个出口的整圈均值近似不可分辨的周回。
        radialWidth = unresolved || lo.side != beamSide || hi.side != beamSide ? 256.f * tau : 2.f * abs(hi.angle - lo.angle);
    } else {
        EllisRay adjacent = cameraPassage(p.radial, clamp(mu * cos(step) - sine * sin(step), -1.f, 1.f), optics);
        radialWidth = adjacent.side == ray.side ? abs(adjacent.angle - ray.angle) : .25f;
    }
    float azimuthWidth = step * abs(sin(ray.angle)) / max(sine, step);
    float radialTravel = p.shutterTime * abs(velocity.x);
    float inside = clamp((NECK_HALF_LENGTH - abs(p.radial)) / max(radialTravel, 1.e-7f) + .5f, 0.f, 1.f);
    radialWidth = max(radialWidth, inside * radialTravel * sine / max(abs(mu), 1.e-6f));
    // 观察者在快门开启期间沿经纬两个方向移动，局部天球基底随位置旋转。
    float2 skyTravel = p.shutterTime * velocity.yz / sqrt(1.f + ellisL * ellisL);
    radialWidth = max(radialWidth, abs(dot(skyTravel, transverse)));
    float across = skyTravel.y * transverse.x - skyTravel.x * transverse.y;
    float meridianTurn = skyTravel.x * pole.z / max(length(pole.xy), 1.e-6f);
    azimuthWidth = max(azimuthWidth, abs(cos(ray.angle) * across + sin(ray.angle) * meridianTurn));
    // 将完整周回和余弧分别折回首圈；超过 256 圈时余弧权重小于 0.4%。
    float completeTurns = strip ? floor(radialWidth / tau) : 0.f;
    float residual = strip ? fmod(radialWidth, tau) : 0.f;
    float residualStart = fract((ray.angle - .5f * radialWidth) / tau) * tau;
    radialWidth = min(radialWidth, tau);

    // 仅当引力偏折相对本纹素立体角发生实质径向拉伸时启动环弧细分（高分辨率屏幕保持 0.005–0.026 阈值不变，环境图纹素由解析立体角覆盖积分直接守恒）。
    float spanLo = strip ? .005f : max(.005f, 2.2f * step);
    float spanHi = strip ? .026f : max(.026f, 4.5f * step);
    float span = radialWidth * smoothstep(spanLo, spanHi, radialWidth);
    if (span <= 1.e-6f) {
        float c = cos(ray.angle), s = sin(ray.angle);
        return dust.rgb + throatTransmission(dust.w) * ellisSky(p, c * pole + s * plane, -s * pole + c * plane, ray.side,
                                            radialWidth, azimuthWidth, destination, doppler);
    }
    float spacing = ray.side > 0 ? tau / 128.f : tau / 48.f;
    float cell = strip ? min(radialWidth / 8.f, spacing)
                       : max(min(radialWidth / 6.f, tau / 32.f), span / 18.f);
    float start = radialWidth >= tau ? 0.f : ray.angle - .5f * span;
    float offset = -fract(start / cell) * cell;
    float lock = smoothstep(.75f * tau, tau, span);
    if (writer && writer->jobs && span >= 24.f * cell) {
        if (writer->index == 0xffffffffu) {
            writer->index = atomic_fetch_add_explicit(writer->count,1u,memory_order_relaxed);
            if (writer->index >= MAX_ELLIS_ARC_PIXELS) writer->jobs = nullptr;
        }
        if (writer->jobs) {
            device ArcPart &part = writer->jobs[writer->index].parts[writer->part];
            part.poleArea.xyz = pole;
            part.planeCell = float4(plane, cell);
            part.dust = dust;
            part.interval = float4(offset, span, start, lock);
            part.beam = float4(radialWidth, azimuthWidth, doppler, completeTurns);
            part.tail = float4(residualStart, residual, float(ray.side), 0);
            writer->deferred = true;
            return 0;
        }
    }
    float3 light = 0;
    for (int i = 0; i < 130; i++) {
        float left = offset + i * cell, lo = max(left, 0.f), hi = min(left + cell, span);
        if (hi <= lo) break;
        float angle = start + mix(.5f * (lo + hi), left + .5f * cell, lock);
        float width = mix(hi - lo, cell, lock) + radialWidth - span;
        float c = cos(angle), s = sin(angle);
        float weight = hi - lo;
        if (completeTurns >= 1.f && completeTurns < 256.f) {
            weight = foldedBeamBin(lo, hi, tau, completeTurns, residualStart, residual);
        }
        light += weight * ellisSky(p, c * pole + s * plane, -s * pole + c * plane, ray.side,
                                      width, azimuthWidth, destination, doppler);
    }
    return dust.rgb + throatTransmission(dust.w) * light / span;
}

float3 ellisPixel(constant Params &p, float2 pixel, device const Path *destination, texture3d<half> field, device const PassageOptics &optics,uint segments, thread ArcWriter *writer = nullptr, device const int *cells = nullptr) {
    float cy = cos(p.yaw), sy = sin(p.yaw);
    float3 forward = float3(-cy * p.ce, sy * p.ce, p.se);
    float3 right = float3(sy, cy, 0), up = float3(cy * p.se, -sy * p.se, p.ce);
    float pxScale = p.scale * .028f;
    float2 film = (pixel - .5f * float2(p.width, p.height)) * pxScale;
    float3 look = normalize(forward + film.x * right - film.y * up);

    // 先排除远离临界方向的光束；覆盖临界线的低分辨率像素也需分侧。
    float3 velocity = float3(p.beta, p.tangentBeta, p.latitudeBeta);
    float invGamma = sqrt(1.f - dot(velocity, velocity)), proj = dot(velocity, look);
    float3 restDir = (invGamma * look + (proj / (1.f + invGamma) - 1.f) * velocity) / (1.f - proj);
    float ellisL = optics.exterior;
    float rMouth2 = 1.f + ellisL * ellisL;
    float bImpact = sqrt(max(0.f, (1.f - restDir.x * restDir.x) * rMouth2));
    bool nearCritical = (p.radial * restDir.x < 0.f || abs(p.radial) <= NECK_HALF_LENGTH) && abs(bImpact - 1.f) < .085f;
    float critical = -copysign(optics.critical, p.radial);
    float invFilm = rsqrt(1.f + dot(film, film));
    if (!nearCritical && abs(restDir.x - critical) > pxScale * invFilm * invGamma / (1.f - proj)) {
        return ellisDirection(p, look, pxScale, destination, field, optics, float3(0), 0, segments, false, nullptr, cells);
    }
    // 对针孔投影和光行差求导，得到屏幕两轴在静止标架方向余弦 μ 上的投影。
    float mu = restDir.x;
    float3 dMu = (float3(invGamma, 0, 0) + (mu + velocity.x / (1.f + invGamma)) * velocity) / (1.f - proj);
    dMu -= look * dot(dMu, look);
    float2 extent = abs(float2(dot(dMu, right), dot(dMu, up))) * (pxScale * invFilm);
    float a = max(extent.x, extent.y), b = min(extent.x, extent.y);
    float halfWidth = .5f * (a + b);
    float criticalOffset = precise::fma(-1.f, mu, critical) - copysign(1.f, p.radial) * optics.criticalTail;
    float distance = abs(criticalOffset);
    bool inNeck = abs(p.radial) <= NECK_HALF_LENGTH;
    float spanEstimate;
    if (inNeck) {
        // 圆柱喉贡献 D sin(θ)/|μ|，洞口偏折在临界线附近对数发散。
        float neckLength = NECK_HALF_LENGTH - copysign(1.f, mu) * p.radial;
        spanEstimate = (a + b) * (neckLength / max(1.e-10f, distance * distance * length(restDir.yz))
                                  + .32f / max(1.e-6f, distance));
    } else {
        float delta = passageDelta(abs(mu), optics), gap = max(1.e-9f, abs(delta));
        float derivative = .32f / gap;
        if (delta < 0.f) derivative += NECK_HALF_LENGTH / (max(.1f, bImpact) * gap * sqrt(gap));
        spanEstimate = (a + b) * (2.f * abs(mu) * rMouth2) * derivative;
    }
    if (a > 1.e-9f && (distance < halfWidth || spanEstimate > .20f)) {
        float split = projectedPixelArea(criticalOffset, a, b);
        float3 light = 0;
        uint strips = spanEstimate > 1.f && spanEstimate < 3.f * tau ? 2 : 1;
        for (uint side = 0; side < 2; ++side) {
            float start = side == 0 ? 0.f : split;
            float end = side == 0 ? split : 1.f;
            if (end <= start) continue;
            uint count = uint(ceil((end - start) * strips));
            float area = (end - start) / count;
            for (uint j = 0; j < count; ++j) {
                float q = start + (j + .5f) * area;
                float3 beam = mu + float3(projectedPixelQuantile(q, a, b),
                                          projectedPixelQuantile(q - .25f * area, a, b),
                                          projectedPixelQuantile(q + .25f * area, a, b));
                if (writer) writer->deferred = false;
                float3 sample = ellisDirection(p, look, pxScale * invFilm, destination, field, optics, clamp(beam, -1.f, 1.f),
                                               side == 0 ? -1 : 1, segments, false, writer, cells);
                if (writer && writer->jobs && writer->index != 0xffffffffu) {
                    device ArcPixel &job = writer->jobs[writer->index];
                    if (writer->part == 0) job.prefix = float4(light, 0);
                    device ArcPart &part = job.parts[writer->part++];
                    part.poleArea.w = area;
                    if (!writer->deferred) {
                        part.tail.z = 0;
                        part.dust = float4(sample, 0);
                    }
                } else {
                    light += area * sample;
                }
            }
        }
        return light;
    }
    // 像素中心共享同一条局部薄尘视线积分，子像素仅对背景强引力透镜天球执行双采样抗锯齿。
    float4 dust = 0;
    if (segments) {
        float sine = length(restDir.yz);
        float2 tr = restDir.yz / max(sine, 1.e-10f);
        float2 meridian = float2(cos(p.observerAngle), sin(p.observerAngle));
        float3 pole = float3(meridian, 0), plane = float3(-meridian.y * tr.x, meridian.x * tr.x, tr.y);
        if (p.observerLatitude != 0.f) {
            float sl = sin(p.observerLatitude), cl = cos(p.observerLatitude);
            pole = float3(meridian * cl, sl);
            plane = float3(plane.xy - meridian * (sl * tr.y), cl * tr.y);
        }
        dust = passageDust(p.radial, clamp(mu, -1.f, 1.f), pole, plane, field, segments, cells);
        float doppler = invGamma / (1.f - proj);
        dust.rgb *= stellarBandRatio(1.f / doppler, 5800.f);
    }
    const float2 sub[2] = {float2(-.25f, -.25f), float2(.25f, .25f)};
    float3 sum = 0;
    for (uint k = 0; k < 2; k++) {
        float2 subFilm = (pixel + sub[k] - .5f * float2(p.width, p.height)) * pxScale;
        float3 subLook = normalize(forward + subFilm.x * right - subFilm.y * up);
        sum += ellisDirection(p, subLook, pxScale * .7f, destination, field, optics, float3(0), 0, segments, true);
    }
    return dust.rgb + throatTransmission(dust.w) * (.5f * sum);
}

kernel void queueEllisArcs(constant Params &p [[buffer(0)]], device const Path *destination [[buffer(2)]],
                          device const PassageOptics &optics [[buffer(3)]], device const DustTileInfo *masks [[buffer(6)]],
                          constant uint &skyFlags [[buffer(7)]], device atomic_uint *count [[buffer(8)]],
                          device ArcPixel *jobs [[buffer(9)]], depth2d<float, access::read> shipDepth [[texture(0)]],
                          texture2d<half, access::write> hdr [[texture(2)]], texture3d<half> field [[texture(3)]],
                          uint2 xy [[thread_position_in_grid]]) {
    if (xy.x >= uint(p.width) || xy.y >= uint(p.height) || (!(skyFlags & SKY_BEFORE_HULL) && shipDepth.read(xy) < 1.f)) return;
    bool masked = skyFlags & SKY_USE_DUST_TILES;
    uint tile = (xy.y / DUST_TILE) * ((p.width + DUST_TILE - 1) / DUST_TILE) + xy.x / DUST_TILE;
    ArcWriter writer = {jobs, count, 0xffffffffu, 0, false};
    float3 color = ellisPixel(p, float2(xy) + .5f, destination, field, optics, masked ? masks[tile].segments : allDustSegments, &writer, masked ? masks[tile].cells : nullptr);
    if (writer.part) {
        jobs[writer.index].count = writer.part;
        jobs[writer.index].pixel = xy;
    } else {
        hdr.write(half4(half3(min(color, float3(48000.f))), 1), xy);
    }
}

kernel void sizeEllisArcs(device const uint *count [[buffer(8)]], device uint *dims [[buffer(10)]]) {
    dims[0] = min(*count, MAX_ELLIS_ARC_PIXELS); dims[1] = 1; dims[2] = 1;
}

// 每组处理一个像素，各线程并行计算新的天光样本。组内按原始区间顺序累加，保留各条带的尘埃与面积权重。
kernel void finishEllisArcs(constant Params &p [[buffer(0)]], device const Path *destination [[buffer(2)]],
                            device const ArcPixel *jobs [[buffer(9)]], texture2d<half, access::write> hdr [[texture(2)]],
                            threadgroup float4 *samples [[threadgroup(0)]],
                            uint index [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                            uint lanes [[threads_per_simdgroup]]) {
    device const ArcPixel &job = jobs[index];
    float3 total = job.prefix.xyz;
    for (uint partIndex = 0; partIndex < job.count; ++partIndex) {
        ArcPart part = job.parts[partIndex];
        if (!part.tail.z) {
            if (lane == 0) total += part.poleArea.w * part.dust.xyz;
            continue;
        }
        float offset = part.interval.x, span = part.interval.y, start = part.interval.z, lock = part.interval.w;
        float cell = part.planeCell.w, turns = part.beam.w;
        float3 sum = 0;
        for (uint base = 0; base < 130; base += lanes) {
            uint i = base + lane;
            float left = offset + i * cell, lo = max(left, 0.f), hi = min(left + cell, span);
            bool active = i < 130 && hi > lo;
            if (!simd_broadcast_first(uint(active))) break;
            uint n = simd_sum(uint(active));
            if (active) {
                float angle = start + mix(.5f * (lo + hi), left + .5f * cell, lock);
                float width = mix(hi - lo, cell, lock) + part.beam.x - span;
                float c = cos(angle), s = sin(angle);
                float weight = hi - lo;
                if (turns >= 1.f && turns < 256.f) weight = foldedBeamBin(lo, hi, tau, turns, part.tail.x, part.tail.y);
                float3 sky = ellisSky(p, c * part.poleArea.xyz + s * part.planeCell.xyz,
                                       -s * part.poleArea.xyz + c * part.planeCell.xyz, int(part.tail.z),
                                       width, part.beam.y, destination, part.beam.z);
                samples[lane] = float4(sky, weight);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0) {
                for (uint sample = 0; sample < n; ++sample) sum += samples[sample].w * samples[sample].xyz;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (n < lanes) break;
        }
        if (lane == 0) total += part.poleArea.w * (part.dust.rgb + throatTransmission(part.dust.w) * sum / span);
    }
    if (lane == 0) hdr.write(half4(half3(min(total,float3(48000.f))),1),job.pixel);
}

kernel void illuminate(constant Params &p [[buffer(0)]], device const Path *grid [[buffer(1)]],
                       depth2d<float, access::read> shipDepth [[texture(0)]],
                       texture2d<half, access::write> hdr [[texture(2)]], device const Path *destination [[buffer(2)]],
                       texture3d<half> field [[texture(3)]], device const PassageOptics &optics [[buffer(3)]],
                       device uchar *tileHasDisk [[buffer(4)]], constant uint &tileMode [[buffer(5)]],
                       device const DustTileInfo *mask [[buffer(6)]], constant uint &skyFlags [[buffer(7)]],
                       uint2 xy [[thread_position_in_grid]], uint2 tile [[threadgroup_position_in_grid]],
                       uint group [[simdgroup_index_in_threadgroup]], uint lanes [[threads_per_simdgroup]]) {
    if (xy.x >= uint(p.width) || xy.y >= uint(p.height)) return;
    if (flightMode && !(skyFlags & SKY_BEFORE_HULL) && shipDepth.read(xy) < 1.f) return;
    if (flightMode && p.wormhole) {
        bool masked = skyFlags & SKY_USE_DUST_TILES;
        uint tileIndex = (xy.y / DUST_TILE) * ((p.width + DUST_TILE - 1) / DUST_TILE) + xy.x / DUST_TILE;
        float3 c = ellisPixel(p, float2(xy) + .5f, destination, field, optics, masked ? mask[tileIndex].segments : allDustSegments, nullptr, masked ? mask[tileIndex].cells : nullptr);
        hdr.write(half4(half3(min(c, float3(48000.f))), 1), xy);
        return;
    }
    uint pitch = (p.width + stride - 1) / stride + 1;
    uint idx = tile.y * pitch + tile.x;
    // 每个 SIMD 组独占一项，网格边缘的不满组仍拥有独立位置。
    uint diskIndex = idx * ((stride * stride + lanes - 1u) / lanes) + group;
    if (!flightMode && tileMode == 2u && tileHasDisk[diskIndex] == 0u) return;
    Path a = grid[idx], b = grid[idx + 1], c = grid[idx + pitch], d = grid[idx + pitch + 1];
    float2 f = float2(xy % stride) / stride;
    float3 dxSky = mix(b.sky.xyz - a.sky.xyz, d.sky.xyz - c.sky.xyz, f.y) / float(stride);
    float3 dySky = mix(c.sky.xyz - a.sky.xyz, d.sky.xyz - b.sky.xyz, f.x) / float(stride);
    float skyYaw = flightMode ? 0.f : p.yaw;
    float3 light;
    bool hasDisk = false;
    if (sameBranch(a, b, p.isco) && sameBranch(a, c, p.isco) && sameBranch(a, d, p.isco)) {
        hasDisk = (a.first.x > 0.f || b.first.x > 0.f || c.first.x > 0.f || d.first.x > 0.f);
        light = shadeJacobian(blend(blend(a, b, f.x), blend(c, d, f.x), f.y), p, skyYaw, dxSky, dySky);
    } else {
        float2 pos = float2(xy) + .5f;
        Path exact = sceneRay(p, pos.x, pos.y);
        float fallbackScale = flightMode ? (p.scale * .04f * max(exact.skyEnergy, .1f))
                                         : (p.scale / max(p.kerrObserver > 0.f ? p.kerrObserver : 160.f, 1.f));
        if (exact.sky.w > 0 && !(a.sky.w > 0 && b.sky.w > 0 && c.sky.w > 0 && d.sky.w > 0)) {
            Path rx = sceneRay(p, pos.x + 1.f, pos.y);
            Path ry = sceneRay(p, pos.x, pos.y + 1.f);
            dxSky = rx.sky.w > 0 ? (rx.sky.xyz - exact.sky.xyz) : float3(fallbackScale, 0, 0);
            dySky = ry.sky.w > 0 ? (ry.sky.xyz - exact.sky.xyz) : float3(0, fallbackScale, 0);
        }
        // 在黑洞阴影边缘、ISCO 内缘与高阶光子环过渡带执行 4x 旋转网格超采样光追（同时检测全部四角符号/命中差异）。
        float minW = min(min(a.sky.w, b.sky.w), min(c.sky.w, d.sky.w));
        float maxW = max(max(a.sky.w, b.sky.w), max(c.sky.w, d.sky.w));
        bool hitJump = ((a.first.x > 0.f) != (b.first.x > 0.f)) || ((a.first.x > 0.f) != (c.first.x > 0.f)) ||
                       ((a.first.x > 0.f) != (d.first.x > 0.f));
        bool criticalEdge = abs(exact.sky.w) >= 3 || (minW * maxW <= 0.f) || hitJump ||
                            a.firstOrder != d.firstOrder || b.firstOrder != c.firstOrder;
        if (criticalEdge) {
            const float2 rgss[4] = {float2(-.375f, -.125f), float2(.125f, -.375f), float2(.375f, .125f), float2(-.125f, .375f)};
            light = 0;
            for (uint k = 0; k < 4; k++) {
                Path sub = sceneRay(p, pos.x + rgss[k].x, pos.y + rgss[k].y);
                hasDisk = hasDisk || (sub.first.x > 0.f);
                light += shadeJacobian(sub, p, skyYaw, dxSky * .5f, dySky * .5f);
            }
            light *= .25f;
        } else {
            hasDisk = (exact.first.x > 0.f);
            light = shadeJacobian(exact, p, skyYaw, dxSky, dySky);
        }
    }
    if (!flightMode && tileMode == 1u) {
        bool animated = simd_any(hasDisk);
        if (simd_is_first()) tileHasDisk[diskIndex] = uchar(animated);
    }
    hdr.write(half4(half3(min(light, float3(48000.f))), 1), xy);
}

// ---------------- 13-Tap 双重金字塔光学衍射泛光与保色度胶片色调映射 ----------------

float3 softHighlightCompress(float3 c, bool firstPass) {
    if (!firstPass) return c;
    // 对亚像素极端亮尖峰做平滑能量抑制，消除单像素恒星/日面造成的方块闪烁。
    float lum = dot(c, float3(.2126f, .7152f, .0722f));
    if (lum <= 16.f) return c;
    float compressed = 16.f + 16.f * log(lum / 16.f);
    return c * (compressed / lum);
}

kernel void bloomDownsample(texture2d<float, access::sample> src [[texture(0)]],
                            texture2d<half, access::write> dst [[texture(1)]],
                            constant uint &firstPass [[buffer(0)]],
                            uint2 xy [[thread_position_in_grid]]) {
    uint w = dst.get_width(), h = dst.get_height();
    if (xy.x >= w || xy.y >= h) return;
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 texel = 1.f / float2(src.get_width(), src.get_height());
    float2 uv = (float2(xy) + .5f) / float2(w, h);
    bool fp = firstPass != 0;

    // Jimenez 13-tap 双线性重叠采样：严格消除 2x2 盒式缩小的棋盘格与十字伪影。
    float3 a = softHighlightCompress(src.sample(s, uv + texel * float2(-2, -2)).rgb, fp);
    float3 b = softHighlightCompress(src.sample(s, uv + texel * float2( 0, -2)).rgb, fp);
    float3 c = softHighlightCompress(src.sample(s, uv + texel * float2( 2, -2)).rgb, fp);
    float3 d = softHighlightCompress(src.sample(s, uv + texel * float2(-1, -1)).rgb, fp);
    float3 e = softHighlightCompress(src.sample(s, uv).rgb, fp);
    float3 f = softHighlightCompress(src.sample(s, uv + texel * float2( 1, -1)).rgb, fp);
    float3 g = softHighlightCompress(src.sample(s, uv + texel * float2(-2,  0)).rgb, fp);
    float3 h0 = softHighlightCompress(src.sample(s, uv + texel * float2( 2,  0)).rgb, fp);
    float3 i = softHighlightCompress(src.sample(s, uv + texel * float2(-1,  1)).rgb, fp);
    float3 j = softHighlightCompress(src.sample(s, uv + texel * float2( 1,  1)).rgb, fp);
    float3 k = softHighlightCompress(src.sample(s, uv + texel * float2(-2,  2)).rgb, fp);
    float3 l = softHighlightCompress(src.sample(s, uv + texel * float2( 0,  2)).rgb, fp);
    float3 m = softHighlightCompress(src.sample(s, uv + texel * float2( 2,  2)).rgb, fp);

    float3 sum = .125f * e + .03125f * (a + c + k + m) + .0625f * (b + g + h0 + l) + .125f * (d + f + i + j);
    dst.write(half4(half3(sum), 1), xy);
}

kernel void bloomUpsample(texture2d<float, access::sample> low [[texture(0)]],
                          texture2d<half, access::read_write> high [[texture(1)]],
                          constant float &blendWeight [[buffer(0)]],
                          uint2 xy [[thread_position_in_grid]]) {
    uint w = high.get_width(), h = high.get_height();
    if (xy.x >= w || xy.y >= h) return;
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 r = 1.35f / float2(low.get_width(), low.get_height());
    float2 uv = (float2(xy) + .5f) / float2(w, h);

    // 各向同性 9-tap 帐篷滤波核 [1, 2, 1; 2, 4, 2; 1, 2, 1] / 16。
    float3 tent = (
        low.sample(s, uv + float2(-r.x, -r.y)).rgb + 2.f * low.sample(s, uv + float2(0, -r.y)).rgb + low.sample(s, uv + float2(r.x, -r.y)).rgb +
        2.f * low.sample(s, uv + float2(-r.x, 0)).rgb + 4.f * low.sample(s, uv).rgb + 2.f * low.sample(s, uv + float2(r.x, 0)).rgb +
        low.sample(s, uv + float2(-r.x, r.y)).rgb + 2.f * low.sample(s, uv + float2(0, r.y)).rgb + low.sample(s, uv + float2(r.x, r.y)).rgb
    ) * (1.f / 16.f);

    float3 base = float3(high.read(xy).rgb);
    high.write(half4(half3(base + blendWeight * tent), 1), xy);
}

// 宽动态范围保色度胶片色调映射：中低亮度严格保持黑体光谱色度比，极高辐射度处平滑向白炽光脱饱和过渡，保留内吸积盘湍流纹理与光子环层次。
// 宽动态范围保色度胶片色调映射：暗部与中灰保持高反差光谱色度比，高光区采用对数压缩肩部延展 10+ 档动态范围，消除内盘死白截断。
float3 filmicToneMap(float3 hdrLinear) {
    float3 x = max(hdrLinear, 0.f);
    float lum = max(dot(x, float3(.2126f, .7152f, .0722f)), 1.e-7f);
    // 高于膝点 lum = 1.1 时对有效亮度作对数软压缩，使 lum ∈ [1.1, 40] 的吸积盘内缘与光子环纹理层次分明。
    float effLum = lum <= 1.1f ? lum : (1.1f + 1.35f * log(1.f + (lum - 1.1f) / 1.35f));
    float mappedLum = saturate((effLum * (2.51f * effLum + .03f)) / (effLum * (2.43f * effLum + .59f) + .14f));
    float3 scaled = x * (effLum / lum);
    float3 chroma = x * (mappedLum / lum);
    float3 acesScaled = saturate((scaled * (2.51f * scaled + .03f)) / (scaled * (2.43f * scaled + .59f) + .14f));
    float whiteRoll = smoothstep(1.8f, 16.f, lum);
    return saturate(mix(chroma, acesScaled, .72f * whiteRoll));
}

kernel void expose(constant Params &p [[buffer(0)]], device uchar4 *out [[buffer(1)]],
                   texture2d<float, access::read> hdr [[texture(0)]],
                   texture2d<float, access::sample> bloom [[texture(1)]],
                   uint2 xy [[thread_position_in_grid]]) {
    if (xy.x >= uint(p.width) || xy.y >= uint(p.height)) return;
    constexpr sampler filt(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(xy) + .5f) / float2(p.width, p.height);
    float3 glow = bloom.sample(filt, uv).rgb;
    if (p.wormhole) {
        float luminance = dot(glow, float3(.2126f, .7152f, .0722f));
        glow *= log(1.f + 1.6f * luminance) / max(1.6f * luminance, 1.e-6f);
    }
    float bloomStrength = p.wormhole ? .042f : .036f;
    float3 c = (hdr.read(xy).rgb + bloomStrength * glow) * p.gain;
    c = pow(filmicToneMap(c), 1.f / 2.2f);
    // 确定性空间交错梯度抖动（IGN），消除 8-bit 终端色彩量化条带且保证同帧渲染逐字节确定。
    float ign = fract(52.9829189f * fract(dot(float2(xy), float2(.06711056f, .00583715f))));
    float dither = (ign - .5f) * .85f;
    out[xy.y * p.width + xy.x] = uchar4(uchar3(clamp(255.f * c + .5f + dither, 0.f, 255.f)), 255);
}
