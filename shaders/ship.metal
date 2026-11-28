// 顶点按 ShipVertex 的内存布局紧密排列。环舱绕指令艇的对接轴旋转。
struct HullVertex { packed_float3 point; float rotating; packed_float3 normal; float metal; packed_float3 color; float emission; packed_float4 edge; };
struct HullFragment { float4 pos [[position]]; float3 normal, world, local, color, eye, shadowPoint; float metal, emission; float4 edge; };

float2 shipRotate(float2 v, float a) {
    float c = cos(a), s = sin(a); return float2(c * v.x - s * v.y, s * v.x + c * v.y);
}
// 把飞船静止标架中的向量变换到航行光线使用的径向、正东、正北基底。
float3 flightDirection(float3 v) {
    v.yz = shipRotate(v.yz, -.77f);
    v.xy = shipRotate(v.xy, -.27f);
    return v.zxy;
}
float3 hullDirection(float3 v) {
    v = v.yzx;
    v.xy = shipRotate(v.xy, .27f);
    v.yz = shipRotate(v.yz, .77f);
    return v;
}
// 空间站固定在航行坐标系中，指令艇绕自身中心转向。
float3 toFlight(float3 v, constant Params &p) {
    return p.wormhole ? float3(-v.z, v.x, -v.y) : flightDirection(v);
}
float3 fromFlight(float3 v, constant Params &p) {
    return p.wormhole ? float3(v.y, -v.z, -v.x) : hullDirection(v);
}
float3 orient(float3 v, float yaw, float pitch) {
    v.yz = shipRotate(v.yz, pitch);
    v.zx = shipRotate(v.zx, yaw);
    return v;
}
float3 unorient(float3 v, float yaw, float pitch) {
    v.zx = shipRotate(v.zx, -yaw);
    v.yz = shipRotate(v.yz, -pitch);
    return v;
}
// 经度和 z 坐标都均匀分格，使每个纹素覆盖相同的立体角。
float3 environmentDirection(float2 xy, uint width, uint height) {
    float2 uv = xy / float2(width, height);
    float z = 2 * uv.y - 1, phi = tau * (uv.x - .5f), r = sqrt(max(0.f, 1 - z * z));
    return float3(r * cos(phi), r * sin(phi), z);
}
kernel void mapShipEnvironment(constant Params &p [[buffer(0)]], texture2d_array<half, access::write> env [[texture(2)]],
                               device const Path *destination [[buffer(1)]], texture3d<half> field [[texture(3)]],
                               device const PassageOptics &optics [[buffer(2)]], uint2 ij [[thread_position_in_grid]]) {
    uint w = env.get_width(), h = env.get_height();
    float footprint = sqrt(4.f * 3.141593f / (w * h));
    if (p.wormhole) {
        float3 look = toFlight(environmentDirection(float2(ij) + .5f, w, h), p);
        float3 c = ellisDirection(p, look, footprint, destination, field, optics);
        env.write(half4(half3(min(c, float3(60000.f))), 0), ij, 0);
        return;
    }
    float3 layers[3] = {};
    for (uint y = 0; y < 2; y++) for (uint x = 0; x < 2; x++) {
        float2 pixel = float2(ij) + (float2(x, y) + .5f) * .5f;
        float3 look = flightDirection(environmentDirection(pixel, w, h));
        Path ray = infallDirection(p, look.x, look.y, look.z);
        float3 n = normalize(ray.sky.xyz);
        float3 ref = abs(n.z) < .9f ? float3(0, 0, 1) : float3(1, 0, 0);
        float3 u = normalize(cross(ref, n)) * (footprint * .5f), v = cross(n, u);
        RayLight parts = sceneRadianceJacobian(ray, p, 0, u, v);
        layers[0] += parts.sky;
        if (ray.firstOrder < 2) layers[1 + ray.firstOrder] += parts.first;
        if (ray.secondOrder < 2) layers[1 + ray.secondOrder] += parts.second;
    }
    for (uint layer = 0; layer < 3; layer++)
        env.write(half4(half3(min(layers[layer] * .25f, float3(60000.f))), 0), ij, layer);
}

// 在指向过去的临界光线分支上求解 r²(1−μ²)=27(1+√(2/r)μ)²。
float criticalCosine(float r) {
    float flow = sqrt(2.f / r);
    return (-27.f * flow - (r - 3.f) * sqrt(r * (r + 6.f))) / (r * r + 27.f * flow * flow);
}
// 利用 Schwarzschild 度规球对称性仅积分径向轨道 (u, v)，快速测定给定方向余弦 μ 能否绕行超过 2π + 12°（三阶及以上盘像的严格下界）。
float infallMaxPhase(float r0, float mu) {
    float flow = sqrt(2.f / r0), perp = sqrt(max(0.f, (1.f - mu) * (1.f + mu)));
    float h = r0 * perp, E = 1.f + flow * mu;
    if (perp < 1.e-6f) return 0.f;
    float u = 1.f / r0, v = -(flow + mu) / h, phi = 0.f;
    for (int i = 0; i < 576; i++) {
        float step = min(.045f, .12f * max(.05f, u) / max(.001f, abs(v)));
        float k1 = u * (3.f * u - 1.f), u2 = u + .5f * step * v, v2 = v + .5f * step * k1;
        float k2 = u2 * (3.f * u2 - 1.f), u3 = u + .5f * step * v2, v3 = v + .5f * step * k2;
        float k3 = u3 * (3.f * u3 - 1.f), u4 = u + step * v3, v4 = v + step * k3;
        float un = u + step * (v + 2.f * v2 + 2.f * v3 + v4) * (1.f / 6.f);
        float vn = v + step * (k1 + 2.f * k2 + 2.f * k3 + u4 * (3.f * u4 - 1.f)) * (1.f / 6.f);
        float next = phi + step;
        if (un <= 0.f) return E > 0.f ? phi + step * u / (u - un) : next;
        if ((v > 0.f && un >= .5f) || (E <= 0.f && un <= .5f)) return next;
        if (next >= 6.49f) return next;
        u = un; v = vn; phi = next;
    }
    return phi;
}
// 单次球对称径向测地线积分同步求取同一径向余弦 μ 下 4 个方位子采样的全部高阶盘面交点。
void infallHigherAzimuths(Params p, float mu, uint colX, uint envW, float weight, float relMu,
                          thread float4 *flux) {
    const float sl = .20791169f, cl = .97814760f;
    float r0 = p.radius, flow = sqrt(2.f / r0);
    float perp = sqrt(max(0.f, (1.f - mu) * (1.f + mu)));
    if (perp < 1.e-6f) return;
    float h = r0 * perp, E = 1.f + flow * mu;

    float nextCross[4], nx0[4], ny0[4], L[4];
    int crossings[4] = {0, 0, 0, 0}, hits[4] = {0, 0, 0, 0};
    bool alive[4] = {true, true, true, true};
    Path rays[4] = {};
    for (uint a = 0; a < 4; a++) {
        float phiAz = tau * ((float(colX) + (float(a) + .5f) * .25f) / float(envW) - .5f);
        float ca = cos(phiAz), sa = sin(phiAz);
        float tz = cl * sa, invAmp = rsqrt(sl * sl + tz * tz);
        float c0 = -tz * invAmp, s0 = sl * invAmp;
        nextCross[a] = atan2(sl, -tz);
        nx0[a] = c0 * cl - s0 * sl * sa;
        ny0[a] = s0 * ca;
        L[a] = -r0 * cl * perp * ca;
        rays[a].skyEnergy = E;
        rays[a].diskNormalMomentum = h / invAmp;
    }

    float u = 1.f / r0, v = -(flow + mu) / h, phi = 0.f, delay = 0.f;
    for (int i = 0; i < 576; i++) {
        float step = min(.045f, .12f * max(.05f, u) / max(.001f, abs(v)));
        float k1 = u * (3.f * u - 1.f), u2 = u + .5f * step * v, v2 = v + .5f * step * k1;
        float k2 = u2 * (3.f * u2 - 1.f), u3 = u + .5f * step * v2, v3 = v + .5f * step * k2;
        float k3 = u3 * (3.f * u3 - 1.f), u4 = u + step * v3, v4 = v + step * k3;
        float un = u + step * (v + 2.f * v2 + 2.f * v3 + v4) * (1.f / 6.f);
        float vn = v + step * (k1 + 2.f * k2 + 2.f * k3 + u4 * (3.f * u4 - 1.f)) * (1.f / 6.f);
        float next = phi + step;
        float um = max(.0001f, .5f * (u + un)), w = sqrt(2.f * um);
        float denominator = E - w * h * .5f * (vn + v);
        float dDelay = denominator > .0001f ? step * (E * E + w * w * h * h * um * um) / (denominator * h * um * um) : 0.f;

        bool anyAlive = false;
        for (uint a = 0; a < 4; a++) {
            if (!alive[a]) continue;
            if (next >= nextCross[a]) {
                float f = (nextCross[a] - phi) / step;
                nextCross[a] += 3.14159265f;
                crossings[a]++;
                float ur = u + f * (un - u);
                if (ur > 1.f / 58.f && ur < 1.f / 6.f) {
                    float r = 1.f / ur;
                    float signK = (crossings[a] & 1) ? 1.f : -1.f;
                    float g = sqrt(1.f - 3.f / r) / max(.0001f, E - L[a] / (r * sqrt(r)));
                    float4 hit = float4(r, atan2(signK * ny0[a], signK * nx0[a]), delay + f * dDelay, g);
                    if (hits[a] == 0) {
                        rays[a].first = hit;
                        rays[a].firstOrder = crossings[a] - 1;
                    } else if (hits[a] == 1 || (rays[a].second.x > 42.f && r < rays[a].second.x)) {
                        rays[a].second = hit;
                        rays[a].secondOrder = crossings[a] - 1;
                    }
                    hits[a]++;
                    if (r <= 34.f) { alive[a] = false; continue; }
                }
            }
            anyAlive = true;
        }
        if (!anyAlive || un <= 0.f || (v > 0.f && un >= .5f) || (E <= 0.f && un <= .5f)) break;
        delay += dDelay;
        u = un; v = vn; phi = next;
    }

    for (uint a = 0; a < 4; a++) {
        if (rays[a].firstOrder < 2 && rays[a].secondOrder < 2) continue;
        float trans;
        RayLight parts = diskRadiance(rays[a], p, 0.f, trans);
        for (uint hit = 0; hit < 2; hit++) {
            int order = hit == 0 ? rays[a].firstOrder : rays[a].secondOrder;
            if (order < 2 || order >= DISK_IMAGE_ORDERS) continue;
            float3 rgb = (hit == 0 ? parts.first : parts.second) * weight;
            float lum = dot(rgb, float3(.2126f, .7152f, .0722f));
            flux[order - 2] += float4(rgb, lum * relMu);
        }
    }
}
kernel void mapHigherImages(constant Params &p [[buffer(0)]], texture2d_array<half, access::write> env [[texture(2)]],
                            uint2 ij [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                            uint lanes [[threads_per_simdgroup]]) {
    uint w = env.get_width(), h = env.get_height();
    float cell = 2.f / h, low = ij.y * cell - 1.f, center = low + .5f * cell;
    float critical = criticalCosine(p.radius);
    // 捕获光线在光子球内无法回到发光盘。在外侧从无穷远落到 r=6 的相位至多 √54/6 < 2π。
    float near = max(0.f, low - critical), far = low + cell - critical;
    float maxPhase = lane == 0 && far > 0.f ? infallMaxPhase(p.radius, clamp(critical + near, -1.f, 1.f)) : 0.f;
    const float floorDistance = 2.e-6f, logStep = .0225f;
    const uint azimuthSamples = 4;
    float4 flux[DISK_IMAGE_ORDERS - 2] = {};
    // 观察者在盘面上方 12°，阶次 2 的最早交点在 2π+12°；6.48 留出积分步误差。
    if (simd_broadcast_first(maxPhase) >= 6.48f) {
        float fullLogWidth = log((far + floorDistance) / (near + floorDistance));
        float probeDist = (near + floorDistance) * exp(fullLogWidth * float(lane + 1) / float(lanes)) - floorDistance;
        bool laneReachable = infallMaxPhase(p.radius, clamp(critical + probeDist, -1.f, 1.f)) >= 6.48f;
        int lastReachable = simd_max(laneReachable ? int(lane) : -1);
        if (lastReachable + 2 < int(lanes)) {
            far = (near + floorDistance) * exp(fullLogWidth * float(lastReachable + 2) / float(lanes)) - floorDistance;
        }

        float logWidth = log((far + floorDistance) / (near + floorDistance));
        uint radial = max(2u, uint(ceil(logWidth / logStep)));
        for (uint j = lane; j < radial; j += lanes) {
            float left = (near + floorDistance) * exp(logWidth * float(j) / radial) - floorDistance;
            float right = (j + 1 == radial) ? far : (near + floorDistance) * exp(logWidth * float(j + 1) / radial) - floorDistance;
            float mu = clamp(critical + .5f * (left + right), -1.f, 1.f);
            float weight = (right - left) / (cell * azimuthSamples);
            infallHigherAzimuths(p, mu, ij.x, w, weight, (mu - center) / cell, flux);
        }
    }
    for (uint i = 0; i < DISK_IMAGE_ORDERS - 2; i++) {
        float4 sum = simd_sum(flux[i]);
        if (lane == 0) {
            float lum = dot(sum.rgb, float3(.2126f, .7152f, .0722f));
            env.write(half4(half3(min(sum.rgb, float3(60000.f))), half(lum > 0 ? sum.a / lum : 0)), ij, i + 3);
        }
    }
}
float3 environment(float3 dir, float lod, texture2d_array<float> env, uint layer) {
    constexpr sampler s(coord::normalized, s_address::repeat, t_address::clamp_to_edge, filter::linear, mip_filter::linear);
    if (layer >= 3) dir = flightDirection(dir).yzx;
    return env.sample(s, float2(atan2(dir.y, dir.x) / tau + .5f, .5f + .5f * dir.z), layer, level(lod)).rgb;
}
constant float3 probeAxes[6] = {float3(1, 0, 0), float3(-1, 0, 0), float3(0, 1, 0), float3(0, -1, 0), float3(0, 0, 1), float3(0, 0, -1)};
struct Hemisphere { float4 irradiance, direction, ellipse; };
float3 shadowRight(float3 source) {
    float3 ref = abs(source.y) < .95f ? float3(0, 1, 0) : float3(1, 0, 0);
    return normalize(cross(ref, source));
}
kernel void measureShipLight(constant Params &p [[buffer(0)]], device Hemisphere *result [[buffer(1)]],
                             texture2d_array<float> env [[texture(0)]], uint group [[threadgroup_position_in_grid]],
                             uint i [[thread_index_in_threadgroup]]) {
    const uint lanes = 128;
    threadgroup float4 energy[lanes], moment[lanes];
    threadgroup float3 diagonal[lanes], crossTerms[lanes];
    bool canopy = group == (p.wormhole ? 6u : uint(CANOPY_PROBE));
    uint layer = group / 6;
    float3 axis = !canopy ? probeAxes[group % 6] : (p.wormhole ? orient(float3(0, -1, 0), p.heading, p.pitch) : hullDirection(normalize(float3(-.48f, 0, 1))));
    float4 e = 0, m = 0;
    float3 d = 0, c = 0;
    uint width = env.get_width(), height = env.get_height();
    // 虫洞与黑洞坠落统一遍历全部等立体角纹素，确保 0.056° 太阳与吸积盘辐射通量精确守恒并提取二阶角分布椭圆。
    uint first = p.wormhole ? 0u : (canopy ? 0u : layer);
    uint last = p.wormhole ? 0u : (canopy ? uint(DISK_IMAGE_ORDERS) : layer);
    for (uint j = i; j < width * height; j += lanes) {
        uint2 xy = uint2(j % width, j / width);
        float3 baseLook = environmentDirection(float2(xy) + .5f, width, height);
        for (uint image = first; image <= last; image++) {
            float4 sample = env.read(xy, image);
            if (!any(sample.rgb > 0)) continue;
            float3 look = baseLook;
            if (image >= 3) {
                float3 radial = environmentDirection(float2(xy) + float2(.5f, .5f + sample.a), width, height);
                look = hullDirection(radial.zxy);
            }
            float cosTheta = max(dot(look, axis), 0.f);
            if (cosTheta <= 0.f) continue;
            float3 incident = sample.rgb * cosTheta;
            float w = dot(incident, float3(.2126f, .7152f, .0722f));
            e.rgb += incident;
            m += float4(look, 1) * w;
            d += look * look * w;
            c += look.xyz * look.yzx * w;
        }
    }
    energy[i] = e; moment[i] = m; diagonal[i] = d; crossTerms[i] = c;
    for (uint step = lanes / 2; step > 0; step /= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i < step) {
            energy[i] += energy[i + step]; moment[i] += moment[i + step];
            diagonal[i] += diagonal[i + step]; crossTerms[i] += crossTerms[i + step];
        }
    }
    if (i == 0) {
        uint slot = canopy ? CANOPY_PROBE : group;
        e = energy[0]; m = moment[0];
        float lengthM = length(m.xyz), power = max(1.e-12f, m.w);
        float3 source = lengthM > 1.e-12f ? m.xyz / lengthM : axis;
        float concentration = lengthM / power;
        result[slot].irradiance = float4(e.rgb * (4.f / (width * height)), float(m.w > 0));
        bool casts = p.shadowImage == 0 || (p.shadowImage <= 2 && layer == uint(p.shadowImage)) ||
                     (p.shadowImage == 3 && layer >= 3) || (p.shadowImage == 4 && layer <= 2);
        float shadowStrength = p.wormhole ? smoothstep(.20f, .68f, concentration) : float(layer > 0 && m.w > 0 && casts);
        result[slot].direction = float4(source, shadowStrength);
        d = diagonal[0] / power; c = crossTerms[0] / power;
        float3x3 second = float3x3(float3(d.x, c.x, c.z), float3(c.x, d.y, c.y), float3(c.z, c.y, d.z));
        float3 right = shadowRight(source), down = cross(right, source);
        float xx = max(0.f, dot(right, second * right)), yy = max(0.f, dot(down, second * down)), xy = dot(right, second * down);
        float detRoot = sqrt(max(0.f, xx * yy - xy * xy));
        float scale = 2.f / (max(.25f, concentration) * sqrt(max(1.e-12f, xx + yy + 2 * detRoot)));
        result[slot].ellipse = float4(float3(xx + detRoot, xy, yy + detRoot) * scale, 0);
    }
}
float3 shipShadowCoord(float3 v, float3 source) {
    float3 right = shadowRight(source), up = cross(source, right);
    return float3(dot(v, right) / 1.34f, dot(v, up) / 1.34f, .5f - dot(v, source) / 3.1f);
}
float3 properAcceleration(constant Params &p) {
    return float3(p.accelerationG[0], p.accelerationG[1], p.accelerationG[2]);
}
float thrusterPower(HullVertex v, constant Params &p) {
    if (!p.wormhole || v.rotating != 0 || v.emission <= 0 || v.point.z >= .28f) return v.emission;
    float forward = max(0.f, p.thrustG);
    if (v.point.z < 0.f) return v.emission * saturate(forward / .55f);
    // 主喷管承担沿艇首的正推力，翼根姿控推进器承担其余分量。
    float3 a = properAcceleration(p);
    return v.emission * saturate(sqrt(max(0.f, dot(a, a) - forward * forward)) / .45f);
}
constant float3 boatCenter = float3(0, 0, .295f);
float3 stationOffset(constant Params &p) {
    float3 gap = float3(1.48f * p.gap * p.gap, .56f * p.gap * p.gap, -1.65f * p.gap);
    if (!p.wormhole) return gap;
    float3 direction = float3(p.stationDirection[0], p.stationDirection[1], p.stationDirection[2]);
    return boatCenter + orient(gap - boatCenter, p.berthHeading, p.berthPitch)
           + max(0.f, p.stationRange) * direction;
}
float bodyAngle(float part, constant Params &p) {
    if (part > 0 || (p.wormhole && part < 0)) return p.ringAngle;
    return p.boatAngle;
}
float3 bodyVector(float3 v, float part, constant Params &p) {
    v.xy = shipRotate(v.xy, bodyAngle(part, p));
    if (!p.wormhole) return v;
    return part == 0 ? orient(v, p.heading, p.pitch) : orient(v, p.berthHeading, p.berthPitch);
}
float3 bodyPoint(HullVertex v, constant Params &p) {
    float3 pivot = (p.wormhole && v.rotating == 0) ? boatCenter : float3(0);
    float3 pos = bodyVector(float3(v.point) - pivot, v.rotating, p) + pivot;
    if (v.rotating != 0) pos += stationOffset(p);
    return pos;
}
float3 shadowPoint(float3 pos, constant Params &p) {
    float3 offset = stationOffset(p);
    return (pos - .5f * offset) / (1.f + .5f * length(offset) / 1.34f);
}
struct ShadowVertex { float4 position [[position]]; uint layer [[render_target_array_index]]; };
vertex ShadowVertex shipShadowVertex(uint id [[vertex_id]], constant Params &p [[buffer(0)]],
                                     device const HullVertex *mesh [[buffer(1)]], constant Hemisphere *light [[buffer(2)]],
                                     uint side [[instance_id]]) {
    if (light[side].direction.w == 0) return {float4(0, 0, -1, 1), side};
    HullVertex v = mesh[id];
    if (v.rotating != 0 && p.stationRange < 0) return {float4(0, 0, -1, 1), side};
    float3 pos = shadowPoint(bodyPoint(v, p), p);
    return {float4(shipShadowCoord(pos, light[side].direction.xyz), 1), side};
}
vertex HullFragment shipVertexMain(uint id [[vertex_id]], constant Params &p [[buffer(0)]],
                                   device const HullVertex *mesh [[buffer(1)]]) {
    HullVertex v = mesh[id]; float3 pos = bodyPoint(v, p), n = bodyVector(v.normal, v.rotating, p);
    float sy = sin(p.yaw), cy = cos(p.yaw);
    float3 back = float3(cy * p.ce, -sy * p.ce, -p.se);
    float3 right = float3(sy, cy, 0), up = float3(cy * p.se, -sy * p.se, p.ce);
    float3 eye = 4.f * fromFlight(back, p);
    float focal = p.closeView ? 2.88f : 1.296f;
    float2 offset = float2(0, p.closeView ? -.055f : -.435f);
    float nearPlane = 2.1f;
    if (p.wormhole) {
        focal = 2.f / (p.height * p.scale * .028f);
        float distance = p.closeView ? 1.45f : 2.55f;
        float lift = p.closeView ? .075f : .46f;
        float3 focus = boatCenter;
        if (!p.closeView && p.stationRange >= 0 && p.stationRange < 1.5f) {
            float dock = 1.f - smoothstep(0.f, 1.5f, p.stationRange);
            focus = mix(focus, .5f * (boatCenter + stationOffset(p)), dock);
            distance += 1.8f * dock;
            lift *= 1.f - dock;
        }
        eye = focus + fromFlight(distance * (back + lift * up / focal), p);
        nearPlane = .035f;
        offset = 0;
    }
    float3 skyPos = toFlight(pos - eye, p);
    float3 cam = float3(dot(skyPos, right), dot(skyPos, up), dot(skyPos, back));
    float depth = -cam.z;
    HullFragment o;
    o.pos = float4(focal * cam.xy * float2(float(p.height) / p.width, 1) + offset * depth, (depth - nearPlane) * .95f, depth);
    if (v.rotating != 0 && p.stationRange < 0) o.pos = float4(0, 0, -1, 1);
    o.shadowPoint = shadowPoint(pos, p);
    o.edge = v.edge; o.normal = n; o.world = pos; o.local = v.point; o.color = v.color; o.metal = v.metal; o.emission = thrusterPower(v, p);
    o.eye = eye;
    return o;
}
float hullDigit(float2 p, int value) {
    const ushort digits[10] = {119, 36, 93, 109, 46, 107, 123, 37, 127, 111};
    const float2 centers[7] = {float2(0, .42), float2(-.23, .21), float2(.23, .21), float2(0, 0),
                               float2(-.23, -.21), float2(.23, -.21), float2(0, -.42)};
    float dist = 1;
    for (int i = 0; i < 7; i++) if (digits[value] & (1 << i)) {
        float2 v = abs(p - centers[i]) - (i == 0 || i == 3 || i == 6 ? float2(.20, .036) : float2(.035, .169));
        dist = min(dist, max(v.x, v.y));
    }
    return 1 - smoothstep(-.012f, .017f, dist);
}

constant bool singleHullRequested [[function_constant(2)]];
constant bool singleHull = is_function_constant_defined(singleHullRequested) ? singleHullRequested : false;

struct RingGeometry {
    device const HullVertex *vertices;
    device const uint *indices;
    raytracing::instance_acceleration_structure shipTLAS;
    raytracing::primitive_acceleration_structure cockpitBLAS;
    device const uint *rtFaceMap;
    constant uint4 &rtBaseOffsets;
    raytracing::primitive_acceleration_structure hullBLAS;
    constant float4x3 &localFromWorld;
};
struct HullHit { uint face; float2 uv; float t; uint instanceId; };

raytracing::ray hullLocalRay(float3 origin, float3 dir, float tMin, float tMax, RingGeometry g) {
    float3 localOrigin = g.localFromWorld * float4(origin, 1);
    float3 localDir = float3x3(g.localFromWorld[0], g.localFromWorld[1], g.localFromWorld[2]) * dir;
    return raytracing::ray(localOrigin, localDir, tMin, tMax);
}

// 共动环境图按等立体角积分。探头位于百叶最高处之上，测整组外表面入射通量，
// 当前叶片与底板的合并吸收率在热模型中给出，远端舱体遮挡由同一船体加速结构求交。
kernel void measurePanelFlux(constant Params &p [[buffer(0)]], device float *partial [[buffer(1)]],
                             raytracing::instance_acceleration_structure station [[buffer(2)]],
                             raytracing::primitive_acceleration_structure hull [[buffer(3)]],
                             texture2d_array<float> env [[texture(0)]], uint2 group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]]) {
    float3 n0 = normalize(float3(0, -1.f, -.036f / .17f));
    float3 local = float3(group.y == 0 ? -.080f : .080f, -.1152f, .10046f) + .030f * n0;
    float3 normal = bodyVector(n0, 0, p);
    float3 pivot = p.wormhole ? boatCenter : float3(0);
    float3 world = bodyVector(local - pivot, 0, p) + pivot;
    uint width = env.get_width(), height = env.get_height();
    float sum = 0;
    for (uint j = group.x * lanes + lane; j < width * height; j += PANEL_FLUX_GROUPS * lanes) {
        uint2 xy = uint2(j % width, j / width);
        float3 base = environmentDirection(float2(xy) + .5f, width, height);
        for (uint layer = 0; layer < (p.wormhole ? 1u : uint(1 + DISK_IMAGE_ORDERS)); layer++) {
            float4 light = env.read(xy, layer);
            float luma = dot(light.rgb, float3(.2126f, .7152f, .0722f));
            if (luma <= 0) continue;
            float3 ray = base;
            if (layer >= 3) ray = hullDirection(environmentDirection(float2(xy) + float2(.5f, .5f + light.a), width, height).zxy);
            float cosine = dot(normal, ray);
            if (cosine <= 0) continue;
            bool occluded;
            if (p.wormhole && p.stationRange < 0) {
                float3 localRay = unorient(ray, p.heading, p.pitch);
                localRay.xy = shipRotate(localRay.xy, -p.boatAngle);
                raytracing::intersector<raytracing::triangle_data> inter;
                inter.accept_any_intersection(true);
                occluded = inter.intersect(raytracing::ray(local, localRay, .0002f, 40.f), hull).type != raytracing::intersection_type::none;
            } else {
                raytracing::intersector<raytracing::triangle_data, raytracing::instancing> inter;
                inter.accept_any_intersection(true);
                occluded = inter.intersect(raytracing::ray(world, ray, .0002f, 40.f), station, 0xffu).type != raytracing::intersection_type::none;
            }
            if (!occluded) sum += luma * cosine;
        }
    }
    // 将场景辐亮度按 9.5 AU 的直射日光标定成灰体宽波段等效值。
    float scale = (1361.f / (9.5f * 9.5f)) / dot(solarIrradianceAtSaturn, float3(.2126f, .7152f, .0722f));
    float watts = simd_sum(sum) * ((2.f * tau) / float(width * height)) * scale;
    if (lane == 0) partial[group.y * PANEL_FLUX_GROUPS + group.x] = watts;
}

// M5 硬件光线追踪：遍历整船三组刚体实例（旋转环舱、中央对接适配器、指令艇外壳）。
HullHit traceShipHardware(float3 worldOrigin, float3 worldDir, float tMin, float tMax, RingGeometry g) {
    if (singleHull) {
        raytracing::intersector<raytracing::triangle_data> inter;
        auto res = inter.intersect(hullLocalRay(worldOrigin, worldDir, tMin, tMax, g), g.hullBLAS);
        if (res.type == raytracing::intersection_type::none) return {0xffffffffu, float2(0), FLT_MAX, 0u};
        return {g.rtFaceMap[g.rtBaseOffsets.z + res.primitive_id], res.triangle_barycentric_coord, res.distance, 2u};
    }
    raytracing::intersector<raytracing::triangle_data, raytracing::instancing> inter;
    raytracing::ray r(worldOrigin, worldDir, tMin, tMax);
    auto res = inter.intersect(r, g.shipTLAS, 0xffu);
    if (res.type == raytracing::intersection_type::none) {
        return {0xffffffffu, float2(0), FLT_MAX, 0u};
    }
    uint base = res.instance_id == 0 ? g.rtBaseOffsets.x : (res.instance_id == 1 ? g.rtBaseOffsets.y : g.rtBaseOffsets.z);
    uint face = g.rtFaceMap[base + res.primitive_id];
    return {face, res.triangle_barycentric_coord, res.distance, res.instance_id};
}

bool traceShipOccludedHardware(float3 worldOrigin, float3 worldDir, float tMin, float tMax, RingGeometry g) {
    if (singleHull) {
        raytracing::intersector<raytracing::triangle_data> inter;
        inter.accept_any_intersection(true);
        auto res = inter.intersect(hullLocalRay(worldOrigin, worldDir, tMin, tMax, g), g.hullBLAS);
        return res.type != raytracing::intersection_type::none;
    }
    raytracing::intersector<raytracing::triangle_data, raytracing::instancing> inter;
    inter.accept_any_intersection(true);
    raytracing::ray r(worldOrigin, worldDir, tMin, tMax);
    auto res = inter.intersect(r, g.shipTLAS, 0xffu);
    return res.type != raytracing::intersection_type::none;
}

HullHit traceCockpitHardware(float3 localOrigin, float3 localDir, float tMin, float tMax, RingGeometry g) {
    raytracing::intersector<raytracing::triangle_data> inter;
    raytracing::ray r(localOrigin, localDir, tMin, tMax);
    auto res = inter.intersect(r, g.cockpitBLAS);
    if (res.type == raytracing::intersection_type::none) {
        return {0xffffffffu, float2(0), FLT_MAX, 3u};
    }
    uint face = g.rtFaceMap[g.rtBaseOffsets.w + res.primitive_id];
    return {face, res.triangle_barycentric_coord, res.distance, 3u};
}

// xy 是搜索偏移，z 是该探针接受遮挡所需的最小间距。
constant float3 kBlockerSpiral[28] = {
    float3(0.004f, 0.f, 0.0026f), float3(-0.0035775165f, 0.0032772982f, 0.0031536261f), float3(0.00051448527f, -0.0058622942f, 0.00382513754f), float3(0.0043429767f, 0.005664644f, 0.004639636f),
    float3(-0.0085254496f, -0.001508032f, 0.00562756815f), float3(0.0088605519f, -0.0056363578f, 0.00682586378f), float3(-0.0033066864f, 0.012300708f, 0.00827931623f), float3(-0.0071208411f, -0.013710746f, 0.0100422568f),
    float3(0.017602283f, 0.0064283254f, 0.0121805859f), float3(-0.021009999f, 0.0086726221f, 0.014774236f), float3(0.011685213f, -0.02497062f, 0.0179201601f), float3(0.010008032f, 0.031907183f, 0.0217359557f),
    float3(-0.035093313f, -0.020337293f, 0.0263642605f), float3(0.04804957f, -0.010563563f, 0.0319780846f), float3(-0.034319546f, 0.048816023f, 0.0387872778f), float3(-0.0093014796f, -0.071778879f, 0.0470463738f),
    float3(0.067129247f, 0.056576601f, 0.0570641048f), float3(-0.10639359f, 0.0043997087f, 0.0692149425f), float3(0.091551422f, -0.091105892f, 0.0839530959f), float3(-0.0072363876f, 0.15649354f, 0.10182949f),
    float3(-0.12174692f, -0.1458935f, 0.123512361f), float3(0.22842203f, 0.030733863f, 0.149812233f), float3(-0.22947691f, 0.15966405f, 0.181712219f), float3(0.074422679f, -0.33081626f, 0.220404768f),
    float3(0.20448379f, 0.35685149f, 0.267336242f), float3(-0.47526322f, -0.15162193f, 0.324260981f), float3(0.54929308f, -0.25378733f, 0.393306883f), float3(-0.28334208f, 0.6770314f, 0.477054943f)
};
constant float2 kPcfSpiral[48] = {
    float2(0.10206207f, 0.f), float2(-0.13034963f, 0.11941094f), float2(0.019952101f, -0.2273439f), float2(0.16429727f, 0.2142967f),
    float2(-0.3015057f, -0.053332113f), float2(0.28561252f, -0.1816833f), float2(-0.095531798f, 0.35537352f), float2(-0.1821895f, -0.35079479f),
    float2(0.39527834f, 0.14435502f), float2(-0.41122124f, 0.16974615f), float2(0.19823581f, -0.42361842f), float2(0.14649122f, 0.4670371f),
    float2(-0.44152625f, -0.25587349f), float2(0.51796055f, -0.11387217f), float2(-0.31610326f, 0.44962436f), float2(-0.07302717f, -0.56354565f),
    float2(0.44831521f, 0.37784054f), float2(-0.60329175f, 0.024948005f), float2(0.44005502f, -0.43791352f), float2(-0.029441389f, 0.63669711f),
    float2(-0.41871376f, -0.50175903f), float2(0.66328883f, 0.089244578f), float2(-0.56200329f, 0.39102724f), float2(0.15357163f, -0.68264126f),
    float2(0.35520317f, 0.6198769f), float2(-0.69438822f, -0.22152879f), float2(0.67450979f, -0.31164062f), float2(-0.2922145f, 0.69823159f),
    float2(-0.26079499f, -0.72507653f), float2(0.69394749f, 0.36471936f), float2(-0.77080106f, 0.20318068f), float2(0.43812865f, -0.6813907f),
    float2(0.1393713f, 0.81096176f), float2(-0.66049772f, -0.51152657f), float2(0.84489661f, -0.06999795f), float2(-0.58400166f, 0.63128867f),
    float2(0.0042539576f, -0.87200835f), float2(0.59386819f, 0.65465302f), float2(-0.8917693f, -0.082648987f), float2(0.72259695f, -0.54842531f),
    float2(-0.16440693f, 0.90372582f), float2(-0.49523251f, -0.78697401f), float2(0.9075024f, 0.24870879f), float2(-0.84695613f, 0.43464389f),
    float2(0.33470344f, -0.90280504f), float2(0.36709253f, 0.9017537f), float2(-0.88942416f, -0.42151472f), float2(0.95062258f, -0.29308709f)
};

// 每个线程组读完一个 16×16 深度块。深度和边界都保留 float 精度。
kernel void shipShadowBounds(depth2d_array<float, access::read> shadow [[texture(0)]],
                             device float2 *bounds [[buffer(0)]],
                             uint3 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]],
                             uint3 threads [[threads_per_threadgroup]]) {
    uint side = tile.z;
    float lo = 1.f, hi = 0.f;
    for (uint i = lane; i < 256u; i += threads.x) {
        float z = shadow.read(tile.xy * 16u + uint2(i & 15u, i >> 4), side);
        lo = min(lo, z); hi = max(hi, z);
    }
    lo = simd_min(lo); hi = simd_max(hi);
    uint tiles = shadow.get_width() / 16u;
    if (lane == 0) bounds[(side * tiles + tile.y) * tiles + tile.x] = float2(lo, hi);
}

// 半影偏移量以船体长度为单位，等于光线方向斜率乘以遮挡物到舱板的距离。
float hullVisibility(float3 point, float3 normal, float3 shadingNormal, Hemisphere light, uint side, depth2d_array<float> shadow, device const float2 *bounds = nullptr) {
    constexpr sampler compare(coord::normalized, address::clamp_to_edge, filter::linear, compare_func::less_equal);
    float3 source = light.direction.xyz, sc = shipShadowCoord(point, source);
    float2 uv = sc.xy * float2(.5f, -.5f) + .5f;
    float facing = dot(normal, source);
    float bias = .0012f + .0022f * (1 - abs(facing));
    float depth = sc.z - bias;
    float3 shape = light.ellipse.xyz;
    if (shape.x + shape.z < .001f)
        return shadow.sample_compare(compare, uv, side, sc.z - (.0012f + .0022f * (1 - saturate(dot(shadingNormal, source)))));
    float2x2 ellipse = float2x2(shape.xy, shape.yz) / 2.68f;
    float3 right = shadowRight(source), down = cross(right, source);
    float2 slope = float2(dot(normal, right), dot(normal, down)) * (2.68f / 3.1f) / (copysign(max(.12f, abs(facing)), facing));
    constexpr sampler nearest(coord::normalized, address::clamp_to_edge, filter::nearest);
    float separation = 0, weight = 0;
    float2 range = float2(0, 1), extent = abs(ellipse[0]) + abs(ellipse[1]);
    float safeRadius = 0;
    uint covered = 0, firstExcluded = 28;
    uint size = shadow.get_width();
    if (bounds && size == shadow.get_height() && size % 16 == 0) {
        uint tiles = size / 16;
        float2 center = saturate(uv) * float(size);
        int2 corner = int2(floor(center / 16.f - .5f));
        int2 a = clamp(corner, 0, int(tiles) - 1), b = clamp(corner + 1, 0, int(tiles) - 1);
        device const float2 *layer = bounds + side * tiles * tiles;
        float2 aa = layer[a.y * tiles + a.x], ab = layer[a.y * tiles + b.x];
        float2 ba = layer[b.y * tiles + a.x], bb = layer[b.y * tiles + b.x];
        range = float2(min(min(aa.x, ab.x), min(ba.x, bb.x)), max(max(aa.y, ab.y), max(ba.y, bb.y)));
        float2 margin = 16.f - abs(center - float2(corner + 1) * 16.f);
        // 留出一个完整纹素以上，保证线性比较所用的四个深度也在归约区域内。
        safeRadius = (min(margin.x, margin.y) - 1.25f) / (max(extent.x, extent.y) * float(size) + 1.e-9f);
        // 螺旋搜索半径单调递增。上界和最小间距取保守端点，只剔除整组。
        covered = safeRadius > .735f ? 28u : safeRadius > .191f ? 21u : safeRadius > .0336f ? 12u : safeRadius > .0106f ? 6u : 0u;
        float maxGap = (sc.z - range.x) * 3.1f + .0001f;
        firstExcluded = range.x >= depth + .00004f || maxGap < .00259f ? 0u :
                        maxGap < .00827f ? 6u : maxGap < .02635f ? 12u : maxGap < .14980f ? 21u : 28u;
        if (covered == 28 && firstExcluded == 0) return shadow.sample_compare(compare, uv, side, depth);
    }
    for (uint part = 0; part < 2; part++) {
        uint start = part == 0 ? 0u : covered;
        uint end = part == 0 ? min(covered, firstExcluded) : 28u;
        for (uint i = start; i < end; i++) {
            float3 tap = kBlockerSpiral[i];
            float2 offset = ellipse * tap.xy;
            float blocker = shadow.sample(nearest, uv + offset, side);
            float gap = (sc.z - blocker) * 3.1f;
            if (blocker < depth + min(0.f, dot(slope, offset)) && gap >= tap.z) {
                separation += gap; weight += 1;
            }
        }
    }
    if (weight == 0) return shadow.sample_compare(compare, uv, side, depth);
    float2x2 scaledEllipse = ellipse * (separation / weight);
    if (separation / weight < safeRadius) {
        if (range.x > depth + .00004f) return 1.f;
        float lower = depth - dot(abs(slope), extent) * (separation / weight);
        if (range.y < lower - .00004f) return 0.f;
    }
    float visible = 0;
    const uint taps = 48;
    for (uint i = 0; i < taps; i++) {
        float2 offset = scaledEllipse * kPcfSpiral[i];
        visible += shadow.sample_compare(compare, uv + offset, side, depth + min(0.f, dot(slope, offset)));
    }
    return visible * (1.f / taps);
}

struct SurfaceMaterial {
    float3 base;
    float3 shadingNormal;
    float metal;
    float rough;
    float emission;
};

SurfaceMaterial evaluateHullMaterial(HullFragment in, float3 n, float pixel) {
    float3 base = in.color;
    float radius = length(in.local.xy);
    float sector = round(atan2(in.local.y, in.local.x) / .78539816f);
    float2 local = shipRotate(in.local.xy, -sector * .78539816f) - float2(.82f, 0);
    float grain = sin(381 * in.local.x + 197 * in.local.y) * sin(509 * in.local.z + 42 * in.local.y);
    if (in.metal < .35f && in.emission == 0 && in.edge.x < 0) {
        float2 plate = radius > .57f ? float2(local.y * 15, (local.x + in.local.z * .67f) * 15) :
                                       float2(in.local.z * 18, (in.local.x + .44f * in.local.y) * 17);
        plate.x += .5f * fmod(abs(floor(plate.y + .5f)), 2.f);
        float2 edge = abs(fract(plate) - .5f);
        float seam = min(edge.x, edge.y);
        float aa = min(.08f, 18.f * pixel);
        base *= mix(.63f, 1.f, smoothstep(.003f, .016f + .35f * aa, seam));
        float2 fastener = abs(fract(plate) - .5f);
        float bolt = length(fastener - float2(.093f, .094f));
        float footprint = max(.008f, .45f * 18.f * pixel);
        float ring = 1 - smoothstep(.031f - footprint, .031f + footprint, bolt);
        float head = 1 - smoothstep(.019f - footprint, .019f + footprint, bolt);
        float resolved = 1 - smoothstep(.045f, .19f, footprint);
        base *= 1 + resolved * (.29f * head - .40f * ring);
        float panel = fract(sin(dot(floor(plate + .5f), float2(18.37f, 81.1f))) * 1317.25f);
        base *= .79f + .17f * panel;
        if (radius > .57f && in.local.z > .07f) {
            float2 label = (local - float2(.016f, -.095f)) / .078f;
            float number = max(hullDigit(label + float2(.29f, 0), 0), hullDigit(label - float2(.29f, 0), (int(sector) + 8) % 8 + 1));
            base = mix(base, float3(.037f, .046f, .051f), number);
        }
    }
    if (in.metal > .72f && base.r > 2 * base.b) {
        float crease = sin(130 * in.local.x + 17 * sin(25 * in.local.z)) * sin(72 * in.local.y + 30 * in.local.z);
        n = normalize(n + .105f * crease * float3(.67f, -.78f, .40f));
        base *= .76f + .23f * crease;
    }
    base *= 1 + .018f * grain;
    float metal = in.emission > 0 ? 0.f : in.metal;
    float rough = mix(.52f, .26f, metal);
    if (in.edge.x >= 0) {
        float edge = min(min(in.edge.x, in.edge.y), min(in.edge.z, in.edge.w));
        float2 pos = float2(in.local.z + .37f * in.local.x, in.local.x + .71f * in.local.y);
        float fleck = (.6f + .8f * densityNoise(pos * float2(91.f, 38.f), 64));
        float fine = (.6f + .8f * densityNoise(pos * float2(331.f, 152.f), 256));
        float broken = .73f * fleck + .27f * fine;
        float width = .005f * smoothstep(.81f, 1.28f, broken);
        float aa = max(.00018f, .5f * pixel);
        float wear = (1 - smoothstep(width - aa, width + aa, edge)) * smoothstep(.84f, 1.06f, broken);
        float rim = exp(-edge / .011f) * saturate(2.4f * (fleck - .71f));
        base *= 1.f - .24f * rim;
        base = mix(base, float3(.49f, .51f, .51f) * (.72f + .26f * fine), wear);
        metal = mix(metal, .86f, wear);
        rough = clamp(mix(rough + .065f * (fine - 1.f), .29f, wear), .19f, .67f);
        float2 toCorner = float2(min(in.edge.x, in.edge.z), min(in.edge.y, in.edge.w)) - .008f;
        float screw = length(toCorner), fw = clamp(pixel * .5f, .00015f, .003f);
        float socket = 1 - smoothstep(.0026f - fw, .0026f + fw, screw);
        float cap = 1 - smoothstep(.00185f - fw, .00185f + fw, screw);
        base *= 1 - .74f * socket + .53f * cap;
    }
    return {base, n, metal, rough, in.emission};
}

// 直接光线和反射光线命中表面时，都在同一组船体坐标和世界坐标中计算材质。
float3 hullRadianceMaterial(HullFragment in, SurfaceMaterial mat, float3 receiverNormal, float3 view, constant Hemisphere *light,
                            texture2d_array<float> env, depth2d_array<float> shadow, device const float2 *bounds, uint layerCount, float rtao = 1.f, int shadowMode = 0) {
    float3 n = mat.shadingNormal;
    float3 diffuse = 0, gloss = 0;
    uint3 sides = uint3(n.x < 0 ? 1 : 0, n.y < 0 ? 3 : 2, n.z < 0 ? 5 : 4);
    float3 bounced = reflect(-view, n);
    float3 tangent = normalize(cross(abs(n.z) < .88f ? float3(0, 0, 1) : float3(1, 0, 0), n));
    float spread = .32f * mat.rough * mat.metal;
    float lod = log2(max(1.f, mat.rough * mat.rough * .35f * env.get_width()));
    float3 left = normalize(bounced + tangent * spread), right = normalize(bounced - tangent * spread);
    float3 n2 = n * n;

    // 混合全部盘像时，占辐照度不足 0.2% 的高阶像近似沿用主像可见度。按 I 单看高阶时逐阶计算。
    float totalLum = 0.f;
    for (uint layer = 0; layer < layerCount; layer++) {
        uint3 slots = layer * 6 + sides;
        float3 irrad = n2.x * light[slots.x].irradiance.rgb +
                       n2.y * light[slots.y].irradiance.rgb +
                       n2.z * light[slots.z].irradiance.rgb;
        totalLum += dot(irrad, float3(.2126f, .7152f, .0722f));
    }
    float3 cachedVis = 1.f;
    for (uint layer = 0; layer < layerCount; layer++) {
        uint3 slots = layer * 6 + sides;
        if (layer && !any(float3(light[slots.x].irradiance.w, light[slots.y].irradiance.w, light[slots.z].irradiance.w) > 0)) continue;
        float layerLum = dot(n2.x * light[slots.x].irradiance.rgb +
                             n2.y * light[slots.y].irradiance.rgb +
                             n2.z * light[slots.z].irradiance.rgb, float3(.2126f, .7152f, .0722f));
        bool skipShadow = (layer >= 3 && shadowMode == 0 && layerLum < .002f * max(totalLum, 1.e-5f));
        float3 visibility = skipShadow ? cachedVis : float3(1.f);
        for (uint k = 0; k < 3; k++) {
            if (n2[k] == 0.f) continue;
            Hemisphere probe = light[slots[k]];
            if (!skipShadow && probe.direction.w > 0) {
                float visible = hullVisibility(in.shadowPoint, receiverNormal, n, probe, slots[k], shadow, bounds);
                visibility[k] = mix(1.f, visible, probe.direction.w);
            }
            float occ = layer == 0 ? rtao : mix(1.f, rtao, .35f);
            diffuse += n2[k] * visibility[k] * occ * probe.irradiance.rgb;
        }
        if (layer == 1) cachedVis = visibility;
        float3 incident = .5f * environment(bounced, lod, env, layer) +
                          .25f * (environment(left, lod, env, layer) + environment(right, lod, env, layer));
        gloss += incident * dot(n2, visibility) * mix(1.f, rtao, .5f);
    }
    float3 f0 = mix(float3(.042f), mat.base, mat.metal);
    float3 fresnelMax = max(float3(1.f - mat.rough), f0);
    float3 fresnel = f0 + (fresnelMax - f0) * pow(1.f - saturate(dot(n, view)), 5.f);
    return mat.base * (1 - mat.metal) * (1 - fresnel) * diffuse + gloss * fresnel + in.color * mat.emission;
}
float3 hullRadiance(HullFragment in, float3 n, float3 receiverNormal, float3 view, float pixel, constant Hemisphere *light,
                    texture2d_array<float> env, depth2d_array<float> shadow, device const float2 *bounds, uint layerCount, float rtao = 1.f, int shadowMode = 0) {
    return hullRadianceMaterial(in, evaluateHullMaterial(in, n, pixel), receiverNormal, view, light, env, shadow, bounds, layerCount, rtao, shadowMode);
}

HullFragment reconstructSurfaceHit(HullHit h, float3 worldOrigin, float3 worldRay, constant Params &p, RingGeometry g) {
    uint hit = h.face;
    float2 bary = h.uv;
    HullVertex a = g.vertices[g.indices[hit]], b = g.vertices[g.indices[hit + 1]], c = g.vertices[g.indices[hit + 2]];
    float w0 = 1.f - bary.x - bary.y;
    HullFragment surface = {};
    surface.local = w0 * float3(a.point) + bary.x * float3(b.point) + bary.y * float3(c.point);
    surface.world = worldOrigin + h.t * worldRay;
    surface.shadowPoint = shadowPoint(surface.world, p);
    float3 localN = normalize(w0 * float3(a.normal) + bary.x * float3(b.normal) + bary.y * float3(c.normal));
    surface.normal = bodyVector(localN, a.rotating, p);
    if (dot(surface.normal, worldRay) > 0) surface.normal = -surface.normal;
    surface.color = a.color;
    surface.metal = a.metal;
    surface.emission = thrusterPower(a, p);
    surface.edge = w0 * float4(a.edge) + bary.x * float4(b.edge) + bary.y * float4(c.edge);
    return surface;
}

float3 shipReflection(float3 origin, float3 ray, constant Params &p, float3 sky, RingGeometry g, depth2d_array<float> shadow, device const float2 *bounds,
                      constant Hemisphere *light, texture2d_array<float> env, float pixel, float divergence, uint layerCount) {
    HullHit h = traceShipHardware(origin, ray, .0018f, 12.f, g);
    if (h.face == 0xffffffffu) return sky;
    HullFragment surface = reconstructSurfaceHit(h, origin, ray, p, g);
    HullVertex a = g.vertices[g.indices[h.face]], b = g.vertices[g.indices[h.face + 1]], c = g.vertices[g.indices[h.face + 2]];
    float3 plane = bodyVector(normalize(cross(float3(b.point) - float3(a.point), float3(c.point) - float3(a.point))), a.rotating, p);
    return hullRadiance(surface, surface.normal, plane, -ray, pixel + h.t * divergence, light, env, shadow, bounds, layerCount, 1.f, p.shadowImage);
}

constant float paneIOR = 1.50f;
float paneReflectance(float cosI) {
    float cosT = sqrt(1.f - (1.f - cosI * cosI) / (paneIOR * paneIOR));
    float rs = (cosI - paneIOR * cosT) / (cosI + paneIOR * cosT);
    float rp = (paneIOR * cosI - cosT) / (paneIOR * cosI + cosT);
    rs *= rs; rp *= rp;
    return rs / (1.f + rs) + rp / (1.f + rp);
}

float3 cockpitDisplay(float2 uv, bool left, constant Params &flight, float illumination) {
    float2 p = 2 * uv - 1;
    float3 c = float3(.010f, .023f, .025f), phosphor = float3(.15f, .46f, .39f);
    float progress = flight.wormhole ? (.5f + flight.course * flight.radial / 12.f) : (10.f - flight.radius) / 9.2f;
    if (left) {
        float landmark = flight.wormhole ? .5f : 8.f / 9.2f;
        float eventX = mix(-.78f, .78f, landmark);
        float arc = abs(length(float2(1.5f * (p.x - eventX), p.y)) - .38f);
        c += float3(.09f, .20f, .21f) * (1 - smoothstep(.02f, .07f, arc));
        c += phosphor * (1 - smoothstep(.02f, .08f, abs(p.y))) * (1 - smoothstep(.78f, .86f, abs(p.x)));
        float marker = abs(p.x - mix(-.78f, .78f, progress)) * 1.35f + abs(p.y);
        c += float3(.62f, .34f, .09f) * (1 - smoothstep(.16f, .23f, marker));
    } else {
        int lane = clamp(int(uv.x * 4), 0, 3);
        float4 gauges = float4(progress, flight.rateLevel, length(properAcceleration(flight)), illumination / (1.f + illumination));
        float level = mix(-.71f, .71f, saturate(gauges[lane]));
        float center = abs(fract(uv.x * 4) - .5f);
        float width = 1 - smoothstep(.20f, .26f, center);
        float ticks = .55f + .45f * smoothstep(.06f, .18f, abs(fract(uv.y * 8) - .5f));
        c += width * (1 - smoothstep(.71f, .77f, abs(p.y))) * (.08f + smoothstep(-.03f, .03f, level - p.y) * ticks) *
             (lane == 3 ? float3(.38f, .22f, .052f) : phosphor);
    }
    return c;
}

float3 cabinLight(float3 origin, float3 ray, RingGeometry g, constant Params &flight, Hemisphere canopyProbe) {
    HullHit h = traceCockpitHardware(origin, ray, .0001f, 4.f, g);
    if (h.face == 0xffffffffu) return float3(.007f, .010f, .012f);
    HullVertex a = g.vertices[g.indices[h.face]], b = g.vertices[g.indices[h.face + 1]], c = g.vertices[g.indices[h.face + 2]];
    float3 bary = float3(1 - h.uv.x - h.uv.y, h.uv);
    float3 pos = origin + ray * h.t;
    float3 exterior = canopyProbe.irradiance.rgb;
    float illumination = dot(exterior, float3(.2126f, .7152f, .0722f));
    if (a.edge.x >= 0) {
        float4 e = bary.x * float4(a.edge) + bary.y * float4(b.edge) + bary.z * float4(c.edge);
        return cockpitDisplay(e.wx / (e.yx + e.wz), pos.x < 0, flight, illumination);
    }
    float3 n = normalize(bary.x * float3(a.normal) + bary.y * float3(b.normal) + bary.z * float3(c.normal));
    if (dot(n, ray) > 0) n = -n;
    float3 toLamp = float3(-.036f, -.182f, .413f) - pos;
    float3 light = normalize(toLamp);
    float ndl = saturate(dot(n, light)), visibility = 1;
    if (ndl > 0) {
        if (traceCockpitHardware(pos + n * .00018f, light, .0001f, length(toLamp), g).t < length(toLamp)) visibility = .22f;
    }
    // 舷窗外来主光在舱内座椅与仪表罩上投射真实光追阴影。
    float3 extDir = canopyProbe.direction.xyz;
    if (flight.wormhole) extDir = unorient(extDir, flight.heading, flight.pitch);
    extDir.xy = shipRotate(extDir.xy, -flight.boatAngle);
    float extNdl = saturate(dot(n, extDir));
    float extVis = 1.f;
    if (extNdl > 0.f && canopyProbe.direction.w > .1f) {
        if (traceCockpitHardware(pos + n * .0002f, extDir, .0001f, 2.f, g).face != 0xffffffffu) extVis = .32f;
    }
    float3 base = a.color;
    float key = ndl * visibility / (1.f + 19.f * dot(toLamp, toLamp));
    float rim = pow(1 - saturate(dot(n, -ray)), 3.f);
    float lamp = 1.f / (1.f + .6f * illumination);
    float window = .14f + .72f * extVis * saturate(dot(n, normalize(extDir + float3(0, -.35f, .15f))));
    return base * (float3(.085f, .105f, .125f) + exterior * window + lamp * key * float3(.68f, .60f, .50f)) +
           (.018f + .048f * a.metal) * rim + lamp * key * a.metal * .28f * pow(saturate(dot(reflect(ray, n), light)), 28.f);
}

// 虫洞天光只有一个图层。让着色器在编译管线时展开相应的船体光照循环。
constant bool specializePassageHull [[function_constant(1)]];
fragment half4 shipFragment(HullFragment in [[stage_in]], depth2d_array<float> shadow [[texture(0)]],
                            constant Params &p [[buffer(0)]], device const HullVertex *mesh [[buffer(1)]],
                            device const uint *indices [[buffer(2)]], constant Hemisphere *light [[buffer(5)]],
                            texture2d_array<float> env [[texture(3)]], device const Path *destination [[buffer(6)]],
                            texture3d<half> field [[texture(4)]],
                            raytracing::instance_acceleration_structure shipTLAS [[buffer(7)]],
                            raytracing::primitive_acceleration_structure cockpitBLAS [[buffer(8)]],
                            device const uint *rtFaceMap [[buffer(9)]],
                            raytracing::primitive_acceleration_structure hullBLAS [[buffer(14)]],
                            constant float4x3 &localFromWorld [[buffer(15)]],
                            constant uint4 &rtBaseOffsets [[buffer(10)]], device const PassageOptics &optics [[buffer(11)]],
                            device const float2 *shadowRanges [[buffer(12), function_constant(specializePassageHull)]],
                            constant uint &hasBounds [[buffer(13), function_constant(specializePassageHull)]]) {
    device const float2 *bounds = specializePassageHull && hasBounds ? shadowRanges : nullptr;
    bool passageHull = specializePassageHull || p.wormhole;
    uint layerCount = passageHull ? 1u : 1 + DISK_IMAGE_ORDERS;
    float3 view = normalize(in.eye - in.world), n = normalize(in.normal);
    if (dot(n, view) < 0) n = -n;
    RingGeometry geometry = {mesh, indices, shipTLAS, cockpitBLAS, rtFaceMap, rtBaseOffsets, hullBLAS, localFromWorld};

    if (in.metal > .87f && in.edge.x >= 0) {
        float3 reflected = reflect(-view, n);
        float fresnel = paneReflectance(saturate(dot(n, view)));
        float3 look = toFlight(reflected, p);
        float footprint = max(.0003f, length(fwidth(look)));
        float3 background = passageHull ? ellisDirection(p, look, footprint, destination, field, optics) :
                            shade(infallDirection(p, look.x, look.y, look.z), p, 0, footprint), sky = 0;
        float3 dx = dfdx(in.world), dy = dfdy(in.world), rx = dfdx(reflected), ry = dfdy(reflected);
        const float2 taps[4] = {float2(-.375f, -.125f), float2(.125f, -.375f), float2(.375f, .125f), float2(-.125f, .375f)};
        for (uint k = 0; k < 4; k++) {
            float2 offset = taps[k];
            sky += .25f * shipReflection(in.world + dx * offset.x + dy * offset.y,
                                         normalize(reflected + rx * offset.x + ry * offset.y),
                                         p, background, geometry, shadow, bounds, light, env,
                                         max(length(dx), length(dy)), max(length(rx), length(ry)), layerCount);
        }
        float3 insideGlass = refract(-view, n, 1.f / paneIOR);
        float paneDistance = .003f / max(.01f, -dot(insideGlass, n));
        if (passageHull) insideGlass = unorient(insideGlass, p.heading, p.pitch);
        insideGlass.xy = shipRotate(insideGlass.xy, -p.boatAngle);
        float3 localView = passageHull ? unorient(view, p.heading, p.pitch) : view;
        localView.xy = shipRotate(localView.xy, -p.boatAngle);
        float3 innerFace = in.local + insideGlass * paneDistance;
        float3 cabin = cabinLight(innerFace, -localView, geometry, p, light[CANOPY_PROBE]);
        float rim = min(min(in.edge.x, in.edge.y), min(in.edge.z, in.edge.w));
        float sealShade = .55f + .45f * smoothstep(0.f, .008f, rim);
        float3 c = mix(cabin * sealShade * float3(.68f, .87f, .90f), sky, fresnel);
        return half4(half3(min(c, float3(48000.f))), 1);
    }

    float3 plane = normalize(cross(dfdx(in.world), dfdy(in.world)));
    if (dot(plane, n) < 0.f) plane = -plane;
    float pixelSize = max(length(dfdx(in.world)), length(dfdy(in.world)));

    // 硬件光线追踪环境光遮蔽（RTAO）与船体金属/隔热箔间二次互反射。
    float2 seedXY = in.pos.xy;
    float ign1 = fract(52.9829189f * fract(dot(seedXY, float2(.06711056f, .00583715f))));
    float ign2 = fract(52.9829189f * fract(dot(seedXY + float2(17.f, 31.f), float2(.06711056f, .00583715f))));
    float3 tBasis = normalize(cross(abs(n.z) < .9f ? float3(0, 0, 1) : float3(1, 0, 0), n));
    float3 bBasis = cross(n, tBasis);
    float occHits = 0.f;
    for (uint s = 0; s < 2; s++) {
        float u1 = fract(ign1 + float(s) * .5f);
        float u2 = fract(ign2 + float(s) * .61803399f);
        float rDisk = sqrt(.08f + .88f * u1), phi = tau * u2;
        float3 aoDir = normalize(n * sqrt(max(0.f, 1.f - rDisk * rDisk)) + rDisk * (cos(phi) * tBasis + sin(phi) * bBasis));
        if (traceShipOccludedHardware(in.world + plane * .0016f, aoDir, .001f, .24f, geometry)) {
            occHits += 1.f;
        }
    }
    float rtao = 1.f - .32f * (occHits * .5f);

    SurfaceMaterial mat = evaluateHullMaterial(in, n, pixelSize);
    float3 direct = hullRadianceMaterial(in, mat, plane, view, light, env, shadow, bounds, layerCount, rtao, p.shadowImage);

    // 对金属、隔热金箔、太阳能电池翼与陶瓷亮面追踪近场船体互反射。
    float3 f0 = mix(float3(.042f), mat.base, mat.metal);
    float3 fresnelMax = max(float3(1.f - mat.rough), f0);
    float3 fresnel = f0 + (fresnelMax - f0) * pow(1.f - saturate(dot(mat.shadingNormal, view)), 5.f);
    float reflWeight = max(fresnel.r, max(fresnel.g, fresnel.b)) * (1.f - .65f * mat.rough);
    if (mat.emission == 0.f && reflWeight > .045f) {
        float3 reflDir = reflect(-view, mat.shadingNormal);
        float3 rT = normalize(cross(abs(reflDir.z) < .9f ? float3(0, 0, 1) : float3(1, 0, 0), reflDir));
        float3 rB = cross(reflDir, rT);
        float cone = .22f * mat.rough * mat.rough;
        float rJ = cone * sqrt(ign1), pJ = tau * ign2;
        float3 rayDir = normalize(reflDir + rJ * (cos(pJ) * rT + sin(pJ) * rB));
        if (dot(rayDir, plane) > .02f) {
            HullHit bounce = traceShipHardware(in.world + plane * .0018f, rayDir, .002f, 4.5f, geometry);
            if (bounce.face != 0xffffffffu) {
                HullFragment hitSurf = reconstructSurfaceHit(bounce, in.world + plane * .0018f, rayDir, p, geometry);
                HullVertex va = mesh[indices[bounce.face]], vb = mesh[indices[bounce.face + 1]], vc = mesh[indices[bounce.face + 2]];
                float3 hitPlane = bodyVector(normalize(cross(float3(vb.point) - float3(va.point), float3(vc.point) - float3(va.point))), va.rotating, p);
                float3 hitLit = hullRadiance(hitSurf, hitSurf.normal, hitPlane, -rayDir, pixelSize + bounce.t * cone,
                                             light, env, shadow, bounds, layerCount, 1.f, p.shadowImage);
                // 用真实船体互反射替代被遮挡立体角内的远景环境镜面项。
                float lod = log2(max(1.f, mat.rough * mat.rough * .35f * env.get_width()));
                float3 envApprox = environment(reflDir, lod, env, 0);
                if (!passageHull) {
                    envApprox += environment(reflDir, lod, env, 1) + environment(reflDir, lod, env, 2);
                }
                float atten = 1.f - smoothstep(2.2f, 4.5f, bounce.t);
                direct += fresnel * (hitLit - envApprox * rtao) * atten * (1.f - .55f * mat.rough);
                direct = max(direct, 0.f);
            }
        }
    }

    return half4(half3(min(direct, float3(48000.f))), 1);
}
