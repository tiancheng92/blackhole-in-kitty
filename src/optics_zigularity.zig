//! Independent f64 Kerr ray from infinity for cross-checking the on-screen optics.
const std = @import("std");
const solver = @import("zigularity");

pub const Ray = struct {
    captured: bool,
    crossings: [2]?f64,
};

fn hermite(x: f64, v: f64, y: f64, w: f64, h: f64, t: f64) f64 {
    const s = 1 - t;
    return s * s * ((1 + 2 * t) * x + t * h * v) + t * t * ((3 - 2 * t) * y - s * h * w);
}

fn crossingRadius(before: [4]f64, after: [4]f64, h: f64) f64 {
    var lo: f64 = 0;
    var hi: f64 = 1;
    for (0..42) |_| {
        const mid = 0.5 * (lo + hi);
        const mu = hermite(before[1], before[3], after[1], after[3], h, mid);
        if ((mu > 0) == (before[1] > 0)) lo = mid else hi = mid;
    }
    return 1 / hermite(before[0], before[2], after[0], after[2], h, (lo + hi) * 0.5);
}

/// Bardeen image-plane coordinates in M, inclination from the north spin axis
/// in radians. Positive beta initially traces north. Intersections are geometric,
/// ordered from the observer, with neither a disc-radius nor an opacity cut.
pub fn trace(spin: f64, inclination: f64, alpha: f64, beta: f64) !Ray {
    for ([_]f64{ spin, inclination, alpha, beta }) |v| if (!std.math.isFinite(v)) return error.InvalidRay;
    if (@abs(spin) > 1 or inclination < 0 or inclination > std.math.pi) return error.InvalidRay;
    const sin_i = @sin(inclination);
    const cos_i: f64 = if (inclination == std.math.pi / 2.0) 0 else @cos(inclination);
    const metric = solver.Metric{
        .a = spin,
        .lambda = -alpha * sin_i,
        .carter = beta * beta + (alpha * alpha - spin * spin) * cos_i * cos_i,
    };
    return integrate(metric, .{ 0, cos_i, @sqrt(metric.radialPotential(0)), beta * sin_i });
}

/// Finite-radius inward ray from the renderer's locally nonrotating observer.
pub fn traceFinite(spin: f64, radius: f64, inclination: f64, right: f64, up: f64) !Ray {
    for ([_]f64{ spin, radius, inclination, right, up }) |v| if (!std.math.isFinite(v)) return error.InvalidRay;
    if (@abs(spin) > 1 or inclination < 0 or inclination > std.math.pi or
        radius <= 1 + @sqrt(1 - spin * spin) or right * right + up * up >= 1) return error.InvalidRay;
    const si = @sin(inclination);
    const mu: f64 = if (inclination == std.math.pi / 2.0) 0 else @cos(inclination);
    const r2 = radius * radius;
    const a2 = spin * spin;
    const sigma = r2 + a2 * mu * mu;
    const delta = r2 - 2 * radius + a2;
    const area = (r2 + a2) * (r2 + a2) - a2 * delta * si * si;
    const angular = -@sqrt(area / sigma) * right;
    const momentum = angular * si;
    const energy = @sqrt(sigma * delta / area) + (2 * spin * radius / area) * momentum;
    if (!(energy > 0)) return error.InvalidRay;
    const beta = @sqrt(sigma) * up / energy;
    const metric = solver.Metric{
        .a = spin,
        .lambda = momentum / energy,
        .carter = beta * beta + mu * mu * ((angular / energy) * (angular / energy) - a2),
    };
    const inward = @sqrt(1 - right * right - up * up);
    return integrate(metric, .{ 1 / radius, mu, inward * @sqrt(sigma * delta) / (r2 * energy), beta * si });
}

fn integrate(metric: solver.Metric, initial: [4]f64) !Ray {
    const horizon = 1 + @sqrt(1 - metric.a * metric.a);
    // A double radial root represents an asymptotic photon orbit. Below the
    // integrator's resolving power, a capture/escape decision is spurious.
    if (metric.criticalBetween(initial[0], 1 / horizon)) return error.CriticalOrbit;
    const max_step = 0.1 / @sqrt(@max(1, metric.carter + metric.lambda * metric.lambda + metric.a * metric.a));
    var h = max_step;
    var state = initial;
    var ray = Ray{ .captured = false, .crossings = .{ null, null } };
    var hits: usize = 0;
    for (0..20_000) |_| {
        const result = solver.tsit5.step(metric, state, h);
        for (result.next) |v| if (!std.math.isFinite(v)) return error.IntegrationFailed;
        const err = result.scaled_error;
        if (!std.math.isFinite(err) or h <= 0) return error.IntegrationFailed;
        if (err > 1) {
            h *= std.math.clamp(0.9 * std.math.pow(f64, err, -0.2), 0.1, 0.8);
            continue;
        }
        const next = result.next;
        if (hits < ray.crossings.len and state[1] != 0 and ((state[1] > 0) != (next[1] > 0) or next[1] == 0)) {
            const r = crossingRadius(state, next, h);
            if (r > horizon and std.math.isFinite(r)) {
                ray.crossings[hits] = r;
                hits += 1;
            }
        }
        if (next[0] >= 1 / horizon or next[0] <= 0) {
            ray.captured = next[0] >= 1 / horizon;
            return ray;
        }
        state = next;
        h = @min(max_step, h * std.math.clamp(0.9 * std.math.pow(f64, @max(err, 1e-10), -0.2), 0.5, 2.0));
    }
    return error.IntegrationFailed;
}

test "central capture and Schwarzschild shadow on both sides of sqrt(27)" {
    const b = @sqrt(@as(f64, 27));
    const inc = std.math.pi / 3.0;
    try std.testing.expect((try trace(0, inc, 0, 0)).captured);
    try std.testing.expectError(error.CriticalOrbit, trace(0, inc, b, 0));
    try std.testing.expect((try trace(0, inc, b - 0.00001, 0)).captured);
    try std.testing.expect(!(try trace(0, inc, b + 0.00001, 0)).captured);
    try std.testing.expectError(error.InvalidRay, trace(1.1, inc, 5, 0));
}

test "both equatorial crossings match independent Schwarzschild quadrature" {
    // Integrate dγ = du/sqrt(1-b²u²(1-2u)) to polar phases π/2 and 3π/2.
    const ray = try trace(0, std.math.pi / 3.0, 5.2, 0);
    try std.testing.expect(!ray.captured);
    try std.testing.expectApproxEqAbs(4.288707613392696, ray.crossings[0].?, 2e-8);
    try std.testing.expectApproxEqAbs(3.071056083634979, ray.crossings[1].?, 2e-8);
}

test "local Schwarzschild shadow scales with observer radius" {
    const radius: f64 = 15;
    const edge = @sqrt(@as(f64, 27) * (1 - 2 / radius)) / radius;
    try std.testing.expect((try traceFinite(0, radius, 1.2, edge - 1e-7, 0)).captured);
    try std.testing.expect(!(try traceFinite(0, radius, 1.2, edge + 1e-7, 0)).captured);
}

test "prograde and retrograde Kerr equatorial critical curves" {
    const spin: f64 = 0.94;
    for ([_]f64{ -spin, spin }) |s| {
        const r = 2 * (1 + @cos((2.0 / 3.0) * std.math.acos(s)));
        const alpha = -(r * r * (r - 3) + spin * spin * (r + 1)) / (spin * (1 - r));
        const eps = std.math.copysign(@as(f64, 1e-5), alpha);
        try std.testing.expect((try trace(spin, std.math.pi / 2.0, alpha - eps, 0)).captured);
        try std.testing.expect(!(try trace(spin, std.math.pi / 2.0, alpha + eps, 0)).captured);
    }
}
