const std = @import("std");
const kerrz = @import("kerrz");

pub const Ray = struct { captured: bool, crossings: [2]?f64 };
const Dual = kerrz.DualNumber(f64, 0);
const Metric = kerrz.KerrMetric(Dual);
const Geodesic = kerrz.NullGeodesic(Dual);
const half_pi = std.math.pi / 2.0;
const distant_radius = 1e10;

fn metricFor(spin: f64, inclination: f64) !Metric {
    if (!std.math.isFinite(spin) or @abs(spin) >= 1 or !(inclination > 0 and inclination < std.math.pi))
        return error.InvalidObserver;
    return .init(.one, .promote(spin));
}

/// M=1, Bardeen screen coordinates in M, observer colatitude in radians.
pub fn trace(spin: f64, inclination: f64, alpha: f64, beta: f64) !Ray {
    const metric = try metricFor(spin, inclination);
    if (!(std.math.hypot(alpha, beta) < distant_radius)) return error.InvalidDirection;
    const from_south = inclination > half_pi;
    const polar = if (from_south) std.math.pi - inclination else inclination;
    var geod = Geodesic.fromImpactParameters(metric, .{
        .t = .zero,
        .r = .promote(distant_radius),
        .th = .promote(polar),
        .ph = .zero,
    }, .promote(alpha), .promote(if (from_south) -beta else beta));
    if (polar == half_pi) {
        geod.Q = .promote(beta * beta);
        geod.eta = geod.Q;
    }
    return intersections(metric, geod);
}

/// A finite-radius ZAMO looking inward. right/up are components of a unit
/// direction in the renderer's camera tetrad before gravitational deflection.
pub fn traceFinite(spin: f64, radius: f64, inclination: f64, right: f64, up: f64) !Ray {
    const metric = try metricFor(spin, inclination);
    if (!std.math.isFinite(radius) or radius <= metric.horizon_radius.x) return error.InvalidObserver;
    if (!(right * right + up * up < 1)) return error.InvalidDirection;
    const from_south = inclination > half_pi;
    const polar = if (from_south) std.math.pi - inclination else inclination;
    const s = @sin(polar);
    const c: f64 = if (polar == half_pi) 0 else @cos(polar);
    const a2 = spin * spin;
    const r2 = radius * radius;
    const sigma = r2 + a2 * c * c;
    const delta = r2 - 2 * radius + a2;
    const area = (r2 + a2) * (r2 + a2) - a2 * delta * s * s;
    const azimuth = -@sqrt(area / sigma) * right;
    const l = azimuth * s;
    const energy = @sqrt(sigma * delta / area) + (2 * spin * radius / area) * l;
    if (!(energy > 0)) return error.InvalidDirection;
    var geod = Geodesic.fromConstantsOfMotion(.{
        .t = .zero,
        .r = .promote(radius),
        .th = .promote(polar),
        .ph = .zero,
    }, .promote(energy), .promote(l), .promote(sigma * up * up + c * c * (azimuth * azimuth - a2 * energy * energy)));
    geod.theta_sign = if ((up > 0) != from_south) -1 else 1;
    return intersections(metric, geod);
}

fn intersections(metric: Metric, geod: Geodesic) !Ray {
    const spin = metric.a.x;
    const angular = geod.eta.x + (geod.lambda.x - spin) * (geod.lambda.x - spin);
    if (angular == 0) return .{ .captured = true, .crossings = .{ null, null } };
    if (!std.math.isFinite(angular) or angular < 0 or angular * angular < std.math.floatMin(f64))
        return error.NumericalFailure;
    // The quartic solver squares a term of degree three in Q + lambda².
    const j = @abs(geod.eta.x) + geod.lambda.x * geod.lambda.x;
    if (angular <= std.math.floatEps(f64) * @max(1.0, j + spin * spin))
        return error.IllConditionedRoots;
    if (!std.math.isFinite(j * j * j * j * j * j)) return error.NumericalFailure;
    const roots = kerrz.potentials.rootsOfRadialPotential(Dual, metric, geod.eta, geod.lambda);
    var ray: Ray = .{ .captured = true, .crossings = .{ null, null } };
    for ([_]@TypeOf(roots.r1){ roots.r1, roots.r2, roots.r3, roots.r4 }) |root| {
        const r = root.real().x;
        if (!std.math.isFinite(r)) return error.NumericalFailure;
        if (root.isReal() and r > metric.horizon_radius.x and r < geod.x_init.r.x) ray.captured = false;
    }
    // At a double root outside the horizon the critical ray asymptotes to a photon orbit.
    const outer = roots.r4.real().x;
    if (outer > metric.horizon_radius.x and outer < geod.x_init.r.x and
        std.math.hypot(outer - roots.r3.real().x, roots.r4.imag().x - roots.r3.imag().x) <=
            16 * @sqrt(std.math.floatEps(f64)) * outer) return error.CriticalRay;
    if (geod.eta.x <= 0) return ray;
    if (roots.r1.isReal() != roots.r2.isReal() or roots.r3.isReal() != roots.r4.isReal() or
        (!roots.r2.isReal() and roots.r4.isReal())) return error.IllConditionedRoots;
    const radial_case = roots.determineCase(metric.horizon_radius, geod.x_init.r);
    const radial = kerrz.antiderivatives.radialCache(Dual, radial_case, roots, geod.x_init.r);
    const end_radius: Dual = if (ray.captured) metric.horizon_radius else .promote(1e14);
    const end = kerrz.antiderivatives.radialCache(Dual, radial_case, roots, end_radius);
    const lifetime = if (ray.captured) radial.I_0.x - end.I_0.x else radial.I_0.x + end.I_0.x;
    if (!std.math.isFinite(lifetime) or lifetime <= 0) return error.NumericalFailure;

    // The Kerr elliptic polar cache is singular at a=0. There mu=cos(theta)
    // follows a simple harmonic oscillator in Mino time.
    const schwarzschild = spin * spin <= std.math.floatEps(f64) * j;
    const b = @sqrt(geod.eta.x + geod.lambda.x * geod.lambda.x);
    const cos_theta: f64 = if (geod.x_init.th.x == half_pi) 0 else @cos(geod.x_init.th.x);
    const sin_theta = @sin(geod.x_init.th.x);
    const mu_dot = -@as(f64, @floatFromInt(geod.theta_sign)) *
        @sqrt(@max(0, geod.eta.x * sin_theta * sin_theta - geod.lambda.x * geod.lambda.x * cos_theta * cos_theta));
    const first = std.math.atan2(b * cos_theta, -mu_dot);
    const polar = if (schwarzschild) undefined else blk: {
        var v = kerrz.potentials.rootsOfAngularPotential(Dual, metric, geod.eta, geod.lambda);
        // Recover the smaller root from their product to avoid cancellation near the equator.
        if (@abs(v.u_plus.x) >= @abs(v.u_minus.x))
            v.u_minus = .promote(-geod.eta.x / (spin * spin * v.u_plus.x))
        else
            v.u_plus = .promote(-geod.eta.x / (spin * spin * v.u_minus.x));
        if (!(v.u_minus.x < 0 and v.u_plus.x > 0) or
            !std.math.isFinite(v.u_plus.x / v.u_minus.x)) return error.IllConditionedRoots;
        break :blk kerrz.antiderivatives.angularCache(Dual, metric, v, .normal, geod.x_init.th);
    };
    var n: usize = 0;
    for (0..3) |winding| {
        const time = if (schwarzschild)
            (first + @as(f64, @floatFromInt(winding)) * std.math.pi) / b
        else
            @as(f64, @floatFromInt(winding + @intFromBool(geod.theta_sign < 0))) * polar.G_theta_half_libration.x -
                @as(f64, @floatFromInt(geod.theta_sign)) * polar.G_theta_init.x;
        if (!std.math.isFinite(time)) return error.NumericalFailure;
        if (time <= 1e-14) continue; // An equatorial observer can start on the plane.
        if (time >= lifetime) break;
        const r = kerrz.antiderivatives.radialValuesFromCache(Dual, radial_case, radial, .promote(time), -1).r.x;
        if (!std.math.isFinite(r) or r <= metric.horizon_radius.x) return error.NumericalFailure;
        ray.crossings[n] = r;
        n += 1;
        if (n == ray.crossings.len) break;
    }
    return ray;
}

test "finite camera equatorial intersections agree with high precision integration" {
    const north = try traceFinite(0.94, 160, 1, 0.036, -0.025);
    try std.testing.expect(!north.captured);
    try std.testing.expectApproxEqAbs(@as(f64, 8.77796226), north.crossings[0].?, 3e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 8.48651333), north.crossings[1].?, 3e-6);
    const south = try traceFinite(0.94, 160, std.math.pi - 1, 0.036, 0.025);
    try std.testing.expectApproxEqAbs(north.crossings[0].?, south.crossings[0].?, 1e-10);
    try std.testing.expectApproxEqAbs(north.crossings[1].?, south.crossings[1].?, 1e-10);
    try std.testing.expectError(error.InvalidDirection, traceFinite(0.94, 160, 1, 1.1, 0));
}

test "Schwarzschild rays bracket the analytic critical impact" {
    const critical = @sqrt(@as(f64, 27));
    try std.testing.expect((try trace(0, 1.1, critical - 0.01, 0)).captured);
    try std.testing.expect(!(try trace(0, 1.1, critical + 0.01, 0)).captured);
    try std.testing.expectError(error.CriticalRay, trace(0, half_pi, critical, 0));
    const plane = try trace(0.94, half_pi, -5.5, 0);
    try std.testing.expect(plane.crossings[0] == null and plane.crossings[1] == null);
    try std.testing.expectError(error.InvalidDirection, trace(0.94, 1, 1e300, 0));
    try std.testing.expectError(error.IllConditionedRoots, trace(-0.94, half_pi, 0.94, 1e-18));
}
