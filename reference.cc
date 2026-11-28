#include "kerr_api.h"
#include "kerr_core.h"
template<int stride> static void scanRow(Params p, int row, float *out) {
    for (int i = 0; i < p.width; i++) {
        Path ray = geodesic(p, i + .5f, row + .5f);
        __builtin_memcpy(out + stride * i, &ray, 3 * sizeof(V4));
        out[stride * i + 12] = ray.skyEnergy;
        if (stride == 14) out[stride * i + 13] = ray.diskNormalMomentum;
    }
}
extern "C" void kerrScan(Params p, int row, float *out) { scanRow<13>(p, row, out); }
extern "C" void kerrScanDisk(Params p, int row, float *out) { scanRow<14>(p, row, out); }

#include "ellis.h"
extern "C" float ellisDeflection(float l, float mu, int *side) {
    EllisRay ray = ellisRay(l, mu);
    *side = ray.side;
    return ray.angle;
}
extern "C" float passageDeflection(float l, float mu, int *side) {
    float exterior = mouthEllisPosition(copysign(fmax(0.f, fabs(l)-NECK_HALF_LENGTH),l));
    EllisRay ray = passageRay(l,exterior,mu);
    *side = ray.side;
    return ray.angle;
}

extern "C" void setPassageCamera(PassageOptics *optics, float radial) {
    double offset = copysign(fmax(0., fabs(double(radial)) - NECK_HALF_UNITS), double(radial));
    double exterior = mouthEllisPosition(offset);
    double critical = fabs(exterior) / hypot(1., exterior);
    optics->exterior = float(exterior);
    optics->critical = float(critical);
    optics->criticalTail = float(critical - double(optics->critical));
}

// Expose the production footprint integrals to the independent dense-grid regression.
extern "C" float passageBeamQuantile(float q, float a, float b) { return projectedPixelQuantile(q, a, b); }
extern "C" float passageBeamArea(float x, float a, float b) { return projectedPixelArea(x, a, b); }
extern "C" float passageFoldedBin(float lo, float hi, float turns, float start, float tail) {
    return foldedBeamBin(lo, hi, 1.f, turns, start, tail);
}
