//! Kerr null geodesic potentials ported from fjebaker/zigularity,
//! src/boyer-lindquist.zig at 0b3082232fd89ef28347df47569fcffa3f00a0b8 (MIT).
//! E=M=1. Compactifying with u=1/r keeps both infinities regular.
//! In Mino time the accelerations are half the derivatives of the separated
//! radial and polar potentials, so the solver can pass smoothly through turns.
const std = @import("std");
pub const tsit5 = @import("tsit5.zig");

fn blT(r: f64, a: f64, angular_momentum: f64) f64 {
    return r * r + a * a - angular_momentum * a;
}

fn blDelta(mass: f64, r: f64, a: f64) f64 {
    return r * r - 2 * mass * r + a * a;
}

pub const Metric = struct {
    a: f64,
    lambda: f64,
    carter: f64,

    fn carterK(self: Metric) f64 {
        const diff = self.lambda - self.a;
        return diff * diff + self.carter;
    }

    // u^4 times Zigularity's bl_Vr, with T and Delta evaluated in units of r.
    pub fn radialPotential(self: Metric, u: f64) f64 {
        const t = blT(1, self.a * u, self.lambda * u);
        const delta = blDelta(u, 1, self.a * u);
        return t * t - delta * u * u * self.carterK();
    }

    pub fn criticalBetween(self: Metric, start: f64, stop: f64) bool {
        const a2 = self.a * self.a;
        const d = self.carter + self.lambda * self.lambda - a2;
        const k = self.carterK();
        // First positive stationary point of u^4 Vr, where critical roots meet.
        const discriminant = 9 * k * k - 8 * a2 * self.carter * d;
        if (d <= 0 or k <= 0 or discriminant < 0) return false;
        const u = 2 * d / (3 * k + @sqrt(discriminant));
        return start < u and u < stop and @abs(self.radialPotential(u)) < 1e-10;
    }

    pub fn velocity(self: Metric, position: [4]f64) [4]f64 {
        const u, const mu, const ur, const polar = position;
        const a2 = self.a * self.a;
        const t = blT(1, self.a * u, self.lambda * u);
        const delta = blDelta(u, 1, self.a * u);
        const radial_accel = 2 * (a2 - self.a * self.lambda) * u * t -
            self.carterK() * u * (delta + u * (a2 * u - 1));
        // d[(1-mu²) Vtheta]/(2 dmu), mu=cos(theta).
        const polar_accel = mu * (a2 * (1 - 2 * mu * mu) - self.lambda * self.lambda - self.carter);
        return .{ ur, polar, radial_accel, polar_accel };
    }
};

test "normalized radial potential matches upstream bl_Vr regression" {
    const geodesic = Metric{ .a = 0.998, .lambda = -9.96194698091745, .carter = 0.7520465799607337 };
    const r: f64 = 14.0;
    try std.testing.expectApproxEqAbs(22396.380196731767, geodesic.radialPotential(1 / r) * r * r * r * r, 1e-8);
}
