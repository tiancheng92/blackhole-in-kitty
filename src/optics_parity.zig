//! Integration check for the ray evaluated by the real renderer's shared C++/Metal kernel.
const std = @import("std");
const Params = @import("params.zig").Params;
const isco = @import("flight_model.zig").isco;
const analytic = @import("optics_kerrz.zig");
const numeric = @import("optics_zigularity.zig");

extern "c" fn kerrScanDisk(p: Params, row: c_int, out: [*]f32) void;
const Pixel = @import("params.zig").KerrScanPixel;
const size = 61;

const Case = struct { spin: f32, r: f32, inclination: f64, roll: f64, x: i32, y: i32 };

fn scan(p: Params, c: Case) Pixel {
    var row: [size]Pixel = undefined;
    kerrScanDisk(p, size / 2 - c.y, @ptrCast(&row));
    return row[@intCast(size / 2 + c.x)];
}

test "finite-camera analytic and numerical rays match rendered shadow and disc radii" {
    // Includes capture, escape, both hemispheres, a transparent outer-disc hit
    // followed by a bright inner hit, and an equatorial crossing inside the ISCO.
    for ([_]Case{
        .{ .spin = 0, .r = 160, .inclination = 1.2, .roll = 0, .x = 0, .y = -3 },
        .{ .spin = 0, .r = 160, .inclination = 1.2, .roll = 0, .x = -6, .y = -1 },
        .{ .spin = 0.94, .r = 52, .inclination = 0.9, .roll = 0.32, .x = -4, .y = 0 },
        .{ .spin = -0.8, .r = 160, .inclination = 2, .roll = -0.22, .x = 4, .y = -2 },
        .{ .spin = 0.8, .r = 52, .inclination = 1.52, .roll = 0, .x = 0, .y = -6 },
        .{ .spin = 0.8, .r = 52, .inclination = 1.52, .roll = 0, .x = 2, .y = -6 },
    }) |c| {
        var p = Params{
            .width = size,
            .height = size,
            .scale = 0.85,
            .spin = c.spin,
            .kerr_observer = c.r,
            .ce = @floatCast(@sin(c.inclination)),
            .se = @floatCast(@cos(c.inclination)),
            .cr = @floatCast(@cos(c.roll)),
            .sr = @floatCast(@sin(c.roll)),
            .isco = 58,
        };
        const u = @as(f32, @floatFromInt(c.x)) * p.scale;
        const v = @as(f32, @floatFromInt(c.y)) * p.scale;
        const norm = @sqrt(c.r * c.r + u * u + v * v);
        const right = (u * p.cr + v * p.sr) / norm;
        const up = (v * p.cr - u * p.sr) / norm;
        const num = try numeric.traceFinite(c.spin, c.r, c.inclination, right, up);
        const semi = try analytic.traceFinite(c.spin, c.r, c.inclination, right, up);

        // With the disc disabled sky.w classifies the horizon independent of opaque hits.
        try std.testing.expectEqual(num.captured, semi.captured);
        try std.testing.expectEqual(num.captured, scan(p, c)[11] < 0);
        p.isco = @floatCast(isco(c.spin));
        const pixel = scan(p, c);
        // 在相机正交标架独立构造协变 k_θ、k_φ，再用 Carter 常数传至赤道。
        const radius: f64 = c.r;
        const spin: f64 = c.spin;
        const si = @sin(c.inclination);
        const co = @cos(c.inclination);
        const sigma = radius * radius + spin * spin * co * co;
        const delta = radius * radius - 2 * radius + spin * spin;
        const area = (radius * radius + spin * spin) * (radius * radius + spin * spin) - spin * spin * delta * si * si;
        const p_phi = -si * @sqrt(area / sigma) * right;
        const energy = @sqrt(sigma * delta / area) + 2 * spin * radius * p_phi / area;
        const q = sigma * up * up + co * co * (p_phi * p_phi / (si * si) - spin * spin * energy * energy);
        try std.testing.expectApproxEqAbs(@sqrt(@max(0, q)), @as(f64, pixel[13]), 3e-6);
        var hits: [2]f32 = .{ 0, 0 };
        var count: usize = 0;
        for (num.crossings, semi.crossings) |n, a| {
            try std.testing.expectEqual(n != null, a != null);
            if (a) |r| {
                try std.testing.expectApproxEqRel(r, n.?, 2e-6);
                if (r <= p.isco or r >= 58) continue;
                hits[count] = @floatCast(r);
                count += 1;
                if (r <= 34) break;
            }
        }
        // The runtime uses finite steps and single precision. 0.003 M resolves
        // each chosen crossing while leaving room for its event interpolation.
        try std.testing.expectApproxEqAbs(hits[0], pixel[0], 0.003);
        try std.testing.expectApproxEqAbs(hits[1], pixel[4], 0.003);
    }
}

test "finite camera Kerr capture edges match the equatorial circular photon orbits" {
    const w = 4097;
    const r: f64 = 160;
    var row: [w]Pixel = undefined;
    var p = Params{ .width = w, .height = 129, .kerr_observer = r, .scale = 0.005, .ce = 1, .cr = 1, .isco = 58 };
    for ([_]f64{ -0.998, -0.6, 0, 0.6, 0.998 }) |a| {
        p.spin = @floatCast(a);
        kerrScanDisk(p, 64, @ptrCast(&row));
        var edges: usize = 0;
        for (1..w) |i| {
            if ((row[i][11] > 0) == (row[i - 1][11] > 0)) continue;
            const x = (@as(f64, @floatFromInt(i)) - 0.5 * w) * p.scale;
            const delta = r * r - 2 * r + a * a;
            const area = (r * r + a * a) * (r * r + a * a) - a * a * delta;
            const l = -@sqrt(area) * x / (r * std.math.hypot(r, x));
            const lambda = l / (r * @sqrt(delta / area) + 2 * a * r * l / area);
            const sign = std.math.sign(lambda);
            const orbit = 2 * (1 + @cos((2.0 / 3.0) * std.math.acos(-sign * a)));
            try std.testing.expectApproxEqAbs(a + sign * orbit * @sqrt(orbit), lambda, 0.012);
            edges += 1;
        }
        try std.testing.expectEqual(@as(usize, 2), edges);
    }
}

test "disc radii reproduce independent SIM5 finite-distance reference rays" {
    // SIM5 66fbf629: finite ZAMO tetrad at R=32, first geodesic_find_midplane_crossing.
    const p = Params{ .width = 65, .height = 65, .spin = 0.5, .isco = @floatCast(isco(0.5)), .kerr_observer = 32, .scale = 0.5, .ce = 0.8, .se = 0.6, .cr = 1 };
    var row: [65]Pixel = undefined;
    for ([_]usize{ 22, 39, 50 }, [_]i32{ 47, 45, 40 }, [_]f64{ 10.233323853079, 8.925113331858, 9.175608760598 }) |x, y, radius| {
        kerrScanDisk(p, y, @ptrCast(&row));
        try std.testing.expectApproxEqAbs(radius, @as(f64, row[x][0]), 3e-5);
    }
}

test "opposite spins reverse frame dragging and the Schwarzschild sky has the static lapse" {
    const State = @import("state.zig").State;
    var state = State{ .roll = 0 };
    var row: [161]Pixel = undefined;
    var azimuth: [3]f64 = undefined;
    for ([_]f64{ -0.8, 0, 0.8 }, &azimuth) |a, *az| {
        state.spin = a;
        kerrScanDisk(state.params(161, 129, 0), 40, @ptrCast(&row));
        const ray = row[80]; // zero axial angular momentum, Lz = 0
        try std.testing.expect(ray[0] >= 9 and ray[0] < 58);
        az.* = ray[1];
    }
    const retrograde = @mod(azimuth[0] - azimuth[1] + std.math.pi, 2 * std.math.pi) - std.math.pi;
    const prograde = @mod(azimuth[2] - azimuth[1] + std.math.pi, 2 * std.math.pi) - std.math.pi;
    try std.testing.expect(@abs(retrograde) > 0.003);
    try std.testing.expectApproxEqAbs(-retrograde, prograde, 1e-4);

    state.spin = 0;
    kerrScanDisk(state.params(161, 129, 0), 0, @ptrCast(&row));
    for (row) |ray| if (ray[11] > 0) {
        try std.testing.expectApproxEqAbs(@sqrt(@as(f64, 1) - 2.0 / 160.0), @as(f64, ray[12]), 1e-6);
        return;
    };
    return error.MissingSkyRay;
}

extern "c" fn passageDeflection(l: f32, mu: f32, side: *i32) f32;
extern "c" fn passageBeamQuantile(q: f32, a: f32, b: f32) f32;
extern "c" fn passageBeamArea(x: f32, a: f32, b: f32) f32;
extern "c" fn passageFoldedBin(lo: f32, hi: f32, turns: f32, start: f32, tail: f32) f32;

fn mouthIntegral(b: f64, end: f64) f64 {
    const begin = std.math.acos(@min(1.0, b));
    var sum: f64 = 0;
    for (0..2048) |i| {
        const u = (@as(f64, @floatFromInt(i)) + 0.5) / 2048.0;
        const r = b / @cos(begin + (end - begin) * u * u);
        sum += (0.68 + 0.32 * r / @sqrt(r * r - 1)) * (end - begin) * 2 * u / 2048.0;
    }
    return sum;
}

test "wormhole image deflection and both exits match numerical quadrature across the throat" {
    const r: f64 = 4;
    const half: f64 = 1.05;
    const l = half + 0.68 * (r - 1) + 0.32 * @sqrt(r * r - 1);
    for ([_]f64{ 0.4, 0.96, 1.04, 2.7 }) |impact| {
        const mu: f32 = @floatCast(@sqrt(1 - impact * impact / (r * r)));
        const b = r * @sqrt(1 - @as(f64, mu) * mu);
        const full = mouthIntegral(b, std.math.pi / 2.0);
        const partial = mouthIntegral(b, std.math.acos(b / r));
        for ([_]i32{ -1, 1 }) |sign| for ([_]f32{ -mu, mu }) |radial| {
            const crossing = radial < 0 and b < 1;
            const expected = if (radial >= 0) full - partial else if (crossing) full + partial + 2 * half * b / @sqrt(1 - b * b) else full + partial;
            var side: i32 = 0;
            const direction: f32 = @floatFromInt(sign);
            const actual = passageDeflection(@floatCast(l * direction), radial * direction, &side);
            try std.testing.expectEqual(if (crossing) -sign else sign, side);
            try std.testing.expectApproxEqAbs(expected, @as(f64, actual), 3e-5);
        };
    }
}

test "pixel exit fractions and folded winding weights conserve the beam" {
    for ([_][2]f32{ .{ 0.006, 0 }, .{ 0.005, 0.0017 }, .{ 0.003, 0.003 } }) |widths| {
        const a, const b = widths;
        for ([_]f32{ 0.01, 0.16, 0.43, 0.5, 0.92, 0.997 }) |q| {
            const split = passageBeamQuantile(q, a, b);
            const area = passageBeamArea(split, a, b);
            var below: usize = 0;
            for (0..128) |y| for (0..128) |x| {
                const dx = (@as(f32, @floatFromInt(x)) + 0.5) / 128.0 - 0.5;
                const dy = (@as(f32, @floatFromInt(y)) + 0.5) / 128.0 - 0.5;
                below += @intFromBool(a * dx + b * dy < split);
            };
            try std.testing.expectApproxEqAbs(q, area, 2e-6);
            try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(below)) / (128 * 128), area, 0.005);
        }
    }
    for ([_][3]f32{ .{ 0.03, 1, 0 }, .{ 0.86, 1, 0.6 }, .{ 0.31, 17, 0.97 } }) |arc| {
        const start, const turns, const tail = arc;
        var counts = [_]u32{0} ** 32;
        for (0..65536) |i| {
            const phase = start + (turns + tail) * (@as(f32, @floatFromInt(i)) + 0.5) / 65536.0;
            counts[@intFromFloat((phase - @floor(phase)) * 32.0)] += 1;
        }
        var total: f32 = 0;
        for (counts, 0..) |count, i| {
            const lo = @as(f32, @floatFromInt(i)) / 32.0;
            const weight = passageFoldedBin(lo, lo + 1.0 / 32.0, turns, start, tail);
            try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(count)) / 65536.0, weight, 0.0003);
            total += weight;
        }
        try std.testing.expectApproxEqAbs(@as(f32, 1), total, 2e-6);
    }
}
