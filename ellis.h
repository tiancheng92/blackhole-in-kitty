// 用喉部半径作单位时，埃利斯度规为 ds² = −dt² + dl² + (1+l²) dΩ²。
// Metal 和 CPU 参考实现共用卡尔森倍增公式求 RF(x,y,1)。
inline float ellisRF(float x, float y) {
    float z = 1.f;
    for (int i = 0; i < 12; ++i) {
        float mean = (x + y + z) / 3.f;
        float dx = 1.f - x / mean, dy = 1.f - y / mean, dz = 1.f - z / mean;
        if (fmax(fabs(dx), fmax(fabs(dy), fabs(dz))) < .025f) {
            float e2 = dx * dy - dz * dz, e3 = dx * dy * dz;
            return (1.f + (e2/24.f - .1f - 3.f*e3/44.f)*e2 + e3/14.f) / sqrt(mean);
        }
        float a = sqrt(x), b = sqrt(y), c = sqrt(z);
        float lambda = a*b + b*c + c*a;
        x = .25f*(x+lambda); y = .25f*(y+lambda); z = .25f*(z+lambda);
    }
    return 1.f / sqrt((x+y+z)/3.f);
}

struct EllisRay { float angle; int side; };
struct DirectRF {
    float operator()(float x, float y) const { return ellisRF(x,y); }
};

template<class Integral>
inline EllisRay ellisRay(float l, float mu, float delta, Integral rf) {
    float r2 = 1.f + l*l;
    float transverse = sqrt(fmax(0.f, (1.f-mu)*(1.f+mu)));
    bool inward = l*mu < 0.f;
    if ((l == 0.f && mu == 0.f) || (inward && fabs(delta) < 1.e-7f))
        return {0.f, 0}; // 这条临界光线渐近趋于圆形光子轨道，无法分辨其出口。
    int side = l == 0.f ? (mu < 0.f ? -1 : 1) : (l < 0.f ? -1 : 1);
    float angle = transverse * rf(mu*mu, l*l/r2);
    if (inward) {
        float b = transverse*sqrt(r2);
        float complement = delta < 0.f ? -delta : delta/(1.f+delta);
        angle = 2.f*fmin(b,1.f)*rf(0.f,complement) - angle;
        if (delta < 0.f) side = -side;
    }
    return {angle, side};
}

inline float ellisDelta(float l, float mu) {
    return fma(l*l,(1.f-mu)*(1.f+mu),-mu*mu);
}

inline EllisRay ellisRay(float l, float mu) {
    return ellisRay(l,mu,ellisDelta(l,mu),DirectRF{});
}

// 较短的扩张洞口满足 |l|=(1−w)(R−1)+w√(R²−1)，长度以喉部半径计。
// 角度积分对 dl/dR 呈线性，平直部分与埃利斯部分的积分可直接相加。
template<class T> inline T mouthEllisPosition(T l) {
    const T w=T(.32), v=T(1)-w;
    T d=fabs(l);
    T excess=d*d/(v*d+w*w+w*sqrt(d*d+T(2)*v*d+w*w));
    return copysign(sqrt(excess*(excess+T(2))),l);
}
template<class Integral>
inline EllisRay mouthRay(float ellisL, float mu, float delta, Integral rf) {
    EllisRay ray=ellisRay(ellisL,mu,delta,rf);
    if (!ray.side) return ray;
    float flat=acos(fmin(1.f,fabs(mu)));
    if (ellisL*mu<0.f) {
        float b=sqrt(fmax(0.f,(1.f-mu)*(1.f+mu)*(1.f+ellisL*ellisL)));
        flat=2.f*atan2(b,sqrt(fmax(0.f,-delta)))-flat;
    }
    ray.angle=.68f*flat+.32f*ray.angle;
    return ray;
}

// 半径为一的圆柱形喉部连接两个洞口，接合处斜率连续。
// 喉内径向动量与角动量均守恒，可精确求出增加的转角。
template<class Integral>
inline EllisRay passageRay(float l, float exterior, float mu, float delta, Integral rf) {
    float sine=sqrt(fmax(0.f,(1.f-mu)*(1.f+mu)));
    if (fabs(l)<=NECK_HALF_LENGTH) {
        if (fabs(mu)<1.e-7f) return {0.f,0};
        EllisRay ray=mouthRay(0.f,mu,-mu*mu,rf);
        ray.angle+=(NECK_HALF_LENGTH-copysign(1.f,mu)*l)*sine/fabs(mu);
        return ray;
    }
    EllisRay ray=mouthRay(exterior,mu,delta,rf);
    if (l*ray.side<0.f) {
        float b2=(1.f+exterior*exterior)*sine*sine;
        ray.angle+=2.f*NECK_HALF_LENGTH*sqrt(b2/fmax(1.e-12f,-delta));
    }
    return ray;
}

inline EllisRay passageRay(float l, float exterior, float mu) {
    return passageRay(l,exterior,mu,ellisDelta(exterior,mu),DirectRF{});
}

// 方形像素在径向方向余弦上的投影是梯形分布；两轴投影长度 a >= b。
inline float projectedPixelQuantile(float q, float a, float b) {
    float halfWidth = .5f * (a + b);
    float tail = fmin(q, 1.f - q);
    float distance = tail < .5f * b / a ? sqrt(2.f * a * b * tail) : a * tail + .5f * b;
    return copysign(fmax(0.f, halfWidth - distance), q - .5f);
}
inline float projectedPixelArea(float x, float a, float b) {
    float d = fmax(0.f, .5f * (a + b) - fabs(x));
    float tail = d < b ? .5f * d * d / (a * b) : (d - .5f * b) / a;
    return x < 0.f ? tail : 1.f - tail;
}

// 折回一个周期后，一个角区间承接的完整圈数以及最后一段弧的份额。
inline float foldedBeamBin(float lo, float hi, float period, float turns, float start, float remainder) {
    float end = start + remainder;
    float overlap = fmax(0.f, fmin(hi, end) - fmax(lo, start)) + fmax(0.f, fmin(hi, end - period) - lo);
    return period * (turns * (hi - lo) + overlap) / (turns * period + remainder);
}
