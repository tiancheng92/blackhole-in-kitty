// Metal 和 CPU 参考实现共用分离变量后的克尔时空零测地线方程。
// 单位取 G=M=c=1。积分参数沿观察者的过去光锥递增。
#ifdef __METAL_VERSION__
using namespace metal;
typedef float4 V4;
inline V4 rayVector(float x, float y, float z, float w) { return float4(x, y, z, w); }
#else
#include <cmath>
using std::atan2;
using std::cos;
using std::fabs;
using std::fmax;
using std::fmin;
using std::log;
using std::sin;
using std::sqrt;
typedef float V4 __attribute__((vector_size(16)));
inline V4 rayVector(float x, float y, float z, float w) { return (V4){x, y, z, w}; }
#endif

struct Path {
    V4 first, second; // 半径、发射经度、相对传播时间和频移
    V4 sky;           // 逃逸方向的单位向量，以及带符号的过赤道次数（计数加一）
    float skyEnergy;   // 无穷远处频率与观测频率之比。
    int firstOrder, secondOrder; // 每次命中发光盘面之前穿过赤道的次数。
    float diskNormalMomentum; // 赤道交点处的 |p_θ|，以相机测得的光子能量归一化。
};
static_assert(sizeof(Path)==PATH_BYTES,"ray-grid layout");

inline V4 accel(V4 x, float a2, float eta, float D, float K, float J) {
    float u = x[0], mu = x[3];
    V4 v = -(J + 2 * a2 * mu * mu) * x;
    v[0] = u * (-D + u * (3 * K - 2 * a2 * eta * u));
    v[3] += a2 * mu;
    return v;
}

inline float tortoise(float r, float gap) {
    return r + ((1 + gap) * log(fmax(.000001f, r - 1 - gap)) - (1 - gap) * log(fmax(.000001f, r - 1 + gap))) /
                   gap;
}
inline V4 hermite(V4 x, V4 v, V4 xn, V4 vn, float h, float t) {
    float t2 = t * t, s = 1 - t;
    return (s * s * (1 + 2 * t)) * x + (h * t * s * s) * v + (t2 * (3 - 2 * t)) * xn - (h * t2 * s) * vn;
}

inline Path kerrDirection(Params p, float right, float up, float inward, bool checkDisk = true) {
    float R=p.kerrObserver>0.f ? p.kerrObserver : 160.f;
    float a = p.spin, a2 = a * a, gap = sqrt(1 - a2), horizon = 1 + gap;
    // 相机位于有限半径处，使用局部零角动量观察者的正交标架。
    float sigma = R * R + a2 * p.se * p.se, delta = R * R - 2 * R + a2;
    float A = (R * R + a2) * (R * R + a2) - a2 * delta * p.ce * p.ce;
    float L = -sqrt(A / sigma) * p.ce * right;
    float energy = sqrt(sigma * delta / A) + (2 * a * R / A) * L;
    float lambda = L / energy, beta = sqrt(sigma) * up / energy;
    float eta = beta * beta + p.se * p.se * (lambda * lambda / (p.ce * p.ce) - a2);
    float J = eta + lambda * lambda, D = J - a2, K = eta + (lambda - a) * (lambda - a);
    // 在标架中消去方位拖曳项后，用 u=1/r 和单位方向向量 n 表示光线。
    // 方向的笛卡尔分量在两极仍然正则。
    V4 x = rayVector(1 / R, p.ce, 0, p.se);
    V4 v = rayVector(inward*sqrt(sigma*delta)/(R*R*energy), -p.se * beta,
                     -lambda / p.ce, p.ce * beta);
    float drag = 0, delay = 0, baseStep = .105f / sqrt(fmax(1.f, J + a2));
    Path ray = {};
    ray.skyEnergy=energy;
    ray.diskNormalMomentum = energy * sqrt(fmax(0.f, eta));
    int crossings = 0;
    int hits = 0;
    for (int i = 0; i < 576; i++) {
        float h = baseStep;
        if (x[0] > .22f)
            h = fmin(h, a2 > .64f ? .016f : .024f);
        V4 a1 = accel(x, a2, eta, D, K, J);
        V4 xm = x + .5f * h * v, vm = v + .5f * h * a1;
        V4 a2m = accel(xm, a2, eta, D, K, J);
        V4 x3 = x + .5f * h * vm, v3 = v + .5f * h * a2m;
        V4 a3 = accel(x3, a2, eta, D, K, J);
        V4 x4 = x + h * v3, v4 = v + h * a3;
        V4 xn = x + (h / 6) * (v + 2 * (vm + v3) + v4);
        V4 vn = v + (h / 6) * (a1 + 2 * (a2m + a3) + accel(x4, a2, eta, D, K, J));
        float u = .5f * (xm[0] + x3[0]), mu = .5f * (xm[3] + x3[3]);
        float deltaU = fmax(.00001f, 1 - 2 * u + a2 * u * u);
        float turn = -h * a * (2 * u - a * lambda * u * u) / deltaU;
        float dt = 0;
        if (checkDisk) {
            // 对 d(t+r*)/dγ 作有理化，避免在相机附近将两个大数相减。
            float P = 1 + (a2 - a * lambda) * u * u;
            dt = h * ((1 + a2 * u * u) * K / fmax(.00001f, P + .5f * (vm[0] + v3[0])) +
                      a * (lambda - a * (1 - mu * mu)));
        }
        bool crossed = (x[3] < 0) != (xn[3] < 0);
        crossings += crossed;
        if (checkDisk && crossed) {
            float q = x[3] / (x[3] - xn[3]);
            V4 point = hermite(x, v, xn, vn, h, q);
            q = fmin(1.f, fmax(0.f, q - point[3] / (h * (v[3] + q * (vn[3] - v[3])))));
            point = hermite(x, v, xn, vn, h, q);
            float r = 1 / point[0];
            if (r > p.isco && r < DISK_OUTER_RADIUS) {
                float r32 = r * sqrt(r), om = 1 / (r32 + a);
                float g =
                    sqrt(fmax(0.f, 1 - 3 / r + 2 * a / r32)) / ((1 + a / r32) * (1 - om * lambda) * energy);
                V4 hit = rayVector(r, atan2(point[2], point[1]) + drag + q * turn,
                                   delay + q * dt + tortoise(R, gap) - R - tortoise(r, gap), g);
                if (hits == 0) {
                    ray.first = hit;
                    ray.firstOrder = crossings - 1;
                } else if (hits == 1 || (ray.second[0] > 42.f && r < ray.second[0])) {
                    ray.second = hit;
                    ray.secondOrder = crossings - 1;
                }
                hits++;
                if (r <= 34)
                    break;
            }
        }
        if (xn[0] >= 1 / horizon)
            break;
        if (xn[0] <= 0) {
            float q = x[0] / (x[0] - xn[0]);
            V4 pos = hermite(x, v, xn, vn, h, q);
            float angle = drag + q * turn, c = cos(angle), s = sin(angle);
            ray.sky =
                rayVector(c * pos[1] - s * pos[2], s * pos[1] + c * pos[2], pos[3], float(crossings + 1));
            return ray;
        }
        drag += turn;
        if (checkDisk) delay += dt;
        x = xn;
        v = vn;
    }
    ray.sky[3] = -float(crossings + 1);
    return ray;
}

inline Path geodesic(Params p, float px, float py) {
    float R=p.kerrObserver>0.f ? p.kerrObserver : 160.f;
    float u=(px-.5f*p.width)*p.scale, v=(.5f*p.height-py)*p.scale;
    float invLen=1.f/sqrt(R*R+u*u+v*v);
    return kerrDirection(p,(u*p.cr+v*p.sr)*invLen,(v*p.cr-u*p.sr)*invLen,R*invLen);
}
