// 连续自由程 Monte Carlo，和运行时的离散方向/倍增矩阵实现独立。
// clang++ -O3 -std=c++17 testdata/ring_mc.cc -o /tmp/ring-mc
// /tmp/ring-mc 1500000 1.2 .54 .44978497 .517
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

struct Vec { double x, y, z; };
static Vec cross(Vec a, Vec b) {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}
static double dot(Vec a, Vec b) { return a.x*b.x+a.y*b.y+a.z*b.z; }

int main(int argc, char **argv) {
    if (argc != 6) return 2;
    const int photons = std::atoi(argv[1]), bins = 65536;
    const double depth = std::atof(argv[2]), albedo = std::atof(argv[3]);
    const double sun = std::atof(argv[4]), view = std::atof(argv[5]), pi = std::acos(-1.);
    if (photons <= 0 || depth <= 0 || albedo < 0 || albedo > 1 || sun <= 0 || sun > 1 || view <= 0 || view > 1) return 2;

    // 在散射角余弦上建立归一化分布。方位角在光子当前传播方向的切平面上均匀抽样。
    std::vector<double> phase(bins+1), cdf(bins+1);
    for (int i = 0; i <= bins; ++i) {
        phase[i] = std::pow(std::acos(2.*i/bins-1.), 3.301);
        if (i) cdf[i] = cdf[i-1] + 0.5*(phase[i]+phase[i-1])/bins;
    }
    const double norm = cdf.back();
    for (double &v : cdf) v /= norm;
    auto phaseAt = [&](double cosine) {
        double x = std::clamp(0.5*(1+cosine)*bins, 0., double(bins));
        int i = std::min(int(x), bins-1);
        return (phase[i]+(x-i)*(phase[i+1]-phase[i]))/norm;
    };
    const std::array<double,4> azimuth{0, pi/2, pi, 1.640};
    std::array<Vec,8> observer;
    std::array<double,8> sum{}, squares{};
    for (size_t j=0; j<observer.size(); ++j) {
        double a = azimuth[j%4], h = std::sqrt(1-view*view);
        observer[j] = {h*std::cos(a), h*std::sin(a), j<4 ? -view : view};
    }

    std::mt19937_64 rng(40781);
    std::uniform_real_distribution<double> uniform(0,1);
    for (int n=0; n<photons; ++n) {
        Vec direction{-std::sqrt(1-sun*sun),0,sun};
        double z=0, weight=1;
        std::array<double,8> radiance{};
        for (unsigned collision=1;; ++collision) {
            z -= direction.z * std::log1p(-uniform(rng));
            if (z<=0 || z>=depth) break;
            weight *= albedo;
            if (weight<1e-12) break;
            if (collision >= 2) {
                double reflected = 0.25*sun/view*weight*std::exp(-z/view);
                double transmitted = 0.25*sun/view*weight*std::exp(-(depth-z)/view);
                for (size_t j=0; j<observer.size(); ++j)
                    radiance[j] += (j<4 ? reflected : transmitted)*phaseAt(dot(direction,observer[j]));
            }
            double u=uniform(rng);
            int i=std::clamp(int(std::upper_bound(cdf.begin(),cdf.end(),u)-cdf.begin())-1,0,bins-1);
            double c=-1.+2.*(i+(u-cdf[i])/(cdf[i+1]-cdf[i]))/bins;
            double phi=2*pi*uniform(rng), sine=std::sqrt(std::max(0.,1-c*c));
            Vec tangent = std::abs(direction.z)<0.8 ? cross(direction,{0,0,1}) : cross(direction,{0,1,0});
            double length=std::sqrt(dot(tangent,tangent));
            tangent={tangent.x/length,tangent.y/length,tangent.z/length};
            Vec bitangent=cross(direction,tangent);
            double x=sine*std::cos(phi), y=sine*std::sin(phi);
            direction={c*direction.x+x*tangent.x+y*bitangent.x,
                       c*direction.y+x*tangent.y+y*bitangent.y,
                       c*direction.z+x*tangent.z+y*bitangent.z};
        }
        for (size_t j=0; j<observer.size(); ++j) {
            sum[j] += radiance[j];
            squares[j] += radiance[j]*radiance[j];
        }
    }
    for (size_t j=0; j<observer.size(); ++j) {
        double mean=sum[j]/photons;
        double stderrMean=std::sqrt(std::max(0.,squares[j]/photons-mean*mean)/photons);
        std::printf("%.9f,%.9f,%.7f,%.6f,%.9f,%.9f,%.9f\n",depth,albedo,sun,j<4?view:-view,azimuth[j%4],mean,stderrMean);
    }
}
