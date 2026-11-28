const std = @import("std");
const pi = std.math.pi;
const tau = std.math.tau;

fn hashBits(x: i32, y: i32) u32 {
    var a = @as(u32, @bitCast(x)) *% 0x9e3779b1 +% @as(u32, @bitCast(y)) *% 0x85ebca77;
    a = (a ^ (a >> 16)) *% 0x7feb352d;
    a = (a ^ (a >> 15)) *% 0x846ca68b;
    return a ^ (a >> 16);
}

fn hash(x: i32, y: i32) f64 {
    return @as(f64, @floatFromInt(hashBits(x, y))) / 4294967296.0;
}

// 气体六个噪声尺度共用的整数格点；半径含扭曲项时最高插值行是 ceil(360×1.066)。
const gas_hashes = blk: {
    @setEvalBranchQuota(400000);
    var grid: [385][128]u32 = undefined;
    for (&grid, 0..) |*row, y| {
        for (row, 0..) |*cell, x| cell.* = hashBits(@intCast(x), @intCast(y));
    }
    break :blk grid;
};
fn lattice(x: i32, y: i32) f64 {
    return @as(f64, @floatFromInt(gas_hashes[@intCast(y)][@intCast(x)])) / 4294967296.0;
}

fn mix(a: f64, b: f64, t: f64) f64 {
    return a + (b - a) * t;
}

fn noise(x: f64, y: f64, period: i32) f64 {
    const i: i32 = @intFromFloat(@floor(x));
    const j: i32 = @intFromFloat(@floor(y));
    const dx = x - @floor(x);
    const dy = y - @floor(y);
    const u = dx * dx * (3 - 2 * dx);
    const v = dy * dy * (3 - 2 * dy);
    const left = i & (period - 1);
    const right = (i + 1) & (period - 1);
    return mix(mix(lattice(left, j), lattice(right, j), u), mix(lattice(left, j + 1), lattice(right, j + 1), u), v);
}

pub fn gas(azimuth: f32, radius: f32) f32 {
    const x: f64 = azimuth - @floor(azimuth);
    const y: f64 = std.math.clamp(radius, 0, 1);
    const warp = noise(4 * x, 7 * y, 4) * 0.058 + noise(16 * x + 4 * y, 24 * y, 16) * 0.008;
    const r = y + warp;
    const cloud = noise(8 * x + 5 * y, 13 * y, 8);
    const filament = 0.50 * noise(16 * x + 18 * y, 67 * r, 16) +
        0.30 * noise(32 * x - 25 * y, 156 * r, 32) + 0.20 * noise(128 * x, 360 * r, 128);
    return @floatCast(@exp((cloud - 0.5) * 0.69 + (filament - 0.5) * 1.25));
}

pub fn skyAt(lon: f64, lat: f64, footprint: f64, energy: f64) [3]f32 {
    var sky: [3]f32 = @splat(0.00065);
    const x = (lon / tau + 0.5) * 4096;
    const y = (lat / pi + 0.5) * 2048;
    const col: i32 = @intFromFloat(x);
    const row: i32 = @intFromFloat(y);
    const seed = hash(col & 4095, row);
    if (seed < 0.17) {
        const dx = (x - @as(f64, @floatFromInt(col)) - (0.18 + 0.64 * hash(col & 4095, row + 5123))) * @cos(lat);
        const dy = y - @as(f64, @floatFromInt(row)) - (0.18 + 0.64 * hash(col & 4095, row - 3121));
        const radius = 0.021 + 0.019 * hash(col & 4095, row + 123);
        const blur = @min(0.15, footprint * 4096 / tau * 0.42);
        const variance = radius * radius + blur * blur;
        const peak = 0.12 + 3.5 * std.math.pow(f64, seed / 0.17, 6);
        const lum: f32 = @floatCast(peak * radius * radius / variance * @exp(-0.5 * (dx * dx + dy * dy) / variance));
        const tint: f32 = @floatCast(hash(col & 4095, row - 421));
        sky[0] += lum * (0.70 + 0.46 * tint);
        sky[1] += lum * 0.89;
        sky[2] += lum * (1.12 - 0.49 * tint);
    }
    // 依照 Iν/ν³ 不变量把 5800 K 连续谱换算到观察者的三个波段。
    for (&sky, [_]f64{ 660, 545, 445 }) |*band, nm| {
        const exponent = 1.438777e7 / (nm * 5800);
        band.* *= @floatCast(std.math.expm1(exponent) / std.math.expm1(exponent * energy));
    }
    return sky;
}

test "disk density is periodic across the azimuth seam" {
    try std.testing.expectApproxEqAbs(@as(f32, 0.87451607), gas(619.0 / 2048.0, 8.0 / 512.0), 1e-6);
    try std.testing.expectEqual(gas(-0.25, 0.54), gas(0.75, 0.54));
}

test "star catalogue resolves a star at its generated position" {
    try std.testing.expectEqual(@as([3]f32, @splat(0.00065)), skyAt(0.123, 0.02, 0.0002, 1));
    const lon = tau * ((0.18 + 0.64 * hash(0, 5123)) / 4096 - 0.5);
    const lat = pi * ((0.18 + 0.64 * hash(0, -3121)) / 2048 - 0.5);
    try std.testing.expect(skyAt(lon, lat, 0, 1)[0] > 0.05);
}
