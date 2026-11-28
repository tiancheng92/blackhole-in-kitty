//! Bound the sky-only part of the destination ray grid once per camera.
const std = @import("std");
const kerrz = @import("kerrz");
const numeric = @import("zigularity");
const api = @cImport(@cInclude("kerr_api.h"));
const edge = @as(f64, api.DISK_OUTER_RADIUS);
const Real = kerrz.DualNumber(f64, 0);
const Metric = kerrz.KerrMetric(Real);

const Camera = struct {
    metric: Metric,
    sigma: f64,
    sin_sq: f64,
    cos_sq: f64,
    lapse: f64,
    omega: f64,
    transverse_l: f64,

    fn init(radius: f64, latitude_sin: f64) Camera {
        const metric = Metric.init(.one, .promote(api.DEST_SPIN));
        const r = Real.promote(radius);
        const theta = Real.promote(std.math.acos(latitude_sin));
        const area = metric.kerr_a(r, theta).x;
        const sigma = metric.sigma(r, theta).x;
        const cos_sq = latitude_sin * latitude_sin;
        return .{
            .metric = metric,
            .sigma = sigma,
            .cos_sq = cos_sq,
            .sin_sq = 1 - cos_sq,
            .lapse = @sqrt(sigma * metric.delta(r).x / area),
            .omega = 2 * metric.a.x * radius / area,
            .transverse_l = -@sqrt(area / sigma),
        };
    }

    // E² times Zigularity's compact radial potential evaluated at the outer disc edge.
    fn edgePotential(c: Camera, right: f64, up_sq: f64) f64 {
        const azimuth = c.transverse_l * right;
        const l = @sqrt(c.sin_sq) * azimuth;
        const e = c.lapse + c.omega * l;
        const a = c.metric.a.x;
        const q = c.sigma * up_sq + c.cos_sq * (azimuth * azimuth - a * a * e * e);
        const ray = numeric.Metric{ .a = a, .lambda = l / e, .carter = q / (e * e) };
        return e * e * ray.radialPotential(1 / edge);
    }
};

// For s = sin(launch angle), the potential is quadratic in right and linear
// in s². A negative upper bound excludes r=58 at every azimuth on that row.
pub export fn kerrDiskCone(radius: f32, latitude_sin: f32) f32 {
    if (!(radius > api.DISK_OUTER_RADIUS and @abs(latitude_sin) < 1)) return 2;
    const c = Camera.init(radius, latitude_sin);
    const middle = c.edgePotential(0, 1);
    const left = c.edgePotential(-1, 0);
    const right = c.edgePotential(1, 0);
    const linear = (right - left) * 0.5;
    const quadratic = (right + left) * 0.5 - middle;
    const upper = middle + @abs(linear) + @max(0, quadratic);
    const slope = c.metric.delta(.promote(edge)).x * c.sigma / (edge * edge * edge * edge);
    // Enlarge the retained disc cone for single-precision camera and RK event error.
    return @floatCast(1 + (upper + 0.001) / slope + 0.0001);
}

test "sky-only rows have forbidden radial potential at every sampled azimuth" {
    try std.testing.expectEqual(@as(f32, 2), kerrDiskCone(52, 0));
    for ([_]f32{ 59, 61, 160, 228, 257, 512 }) |r| {
        for ([_]f32{ -0.995, -0.4, 0, 0.1056, 0.998 }) |latitude| {
            const c = Camera.init(r, latitude);
            const bound = kerrDiskCone(r, latitude);
            if (r >= 160) try std.testing.expect(bound < 0.2);
            for (0..65) |i| {
                const s2 = @as(f64, @floatFromInt(i)) / 64.0;
                if (s2 <= bound) continue;
                for (0..65) |j| {
                    const x = (2 * @as(f64, @floatFromInt(j)) / 64.0 - 1) * @sqrt(s2);
                    try std.testing.expect(c.edgePotential(x, @max(0, s2 - x * x)) < -0.0001);
                }
            }
        }
    }
}
