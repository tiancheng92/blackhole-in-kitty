const std = @import("std");
const texture = @import("cpu_texture.zig");

pub const Color = [3]f32;
pub const Layer = struct {
    light: Color = .{ 0, 0, 0 },
    x: f32 = 0,
    y: f32 = 0,
    omega: f32 = 0,
    delay: f32 = 0,

    fn addLight(layer: Layer, time: f64, color: *Color) void {
        const turns = (time - layer.delay) / 180;
        const phase = turns - @floor(turns);
        const q: f32 = @floatCast(phase);
        const v1 = texture.gas(layer.x - q * 180 * layer.omega, layer.y);
        const later = q + 0.5;
        const v2 = texture.gas(layer.x - (later - @floor(later)) * 180 * layer.omega, layer.y);
        const f = 1 - @abs(2 * phase - 1);
        const value = v2 + (v1 - v2) * @as(f32, @floatCast(f * f * (3 - 2 * f)));
        for (color, layer.light) |*c, light| c.* += light * (value * value);
    }
};

pub const Sample = struct {
    disk: Layer = .{},
    sky: Color = .{ 0, 0, 0 },
    extra_start: usize = 0,
    extra_count: usize = 0,

    pub fn addLayer(s: *Sample, alloc: std.mem.Allocator, extra: *std.ArrayList(Layer), layer: Layer) !void {
        if (s.disk.omega == 0) {
            s.disk = layer;
        } else {
            if (s.extra_count == 0) s.extra_start = extra.items.len;
            try extra.append(alloc, layer);
            s.extra_count += 1;
        }
    }

    pub fn shade(s: Sample, time: f64, extra: []const Layer) Color {
        var color = s.sky;
        if (s.disk.omega != 0) {
            s.disk.addLight(time, &color);
            for (extra[s.extra_start..][0..s.extra_count]) |layer| layer.addLight(time, &color);
        }
        return color;
    }
};

pub fn band(temp: f64, comptime nm: f64) f32 {
    const ratio = 550.0 / nm;
    return @floatCast((ratio * ratio * ratio * ratio * ratio * 95) / std.math.expm1(1.438777e7 / (nm * temp)));
}

pub fn temperature(r: f64, inner: f64, shift: f64) f64 {
    if (r <= inner) return 0;
    // 由 (1−√(inner/r))(1+√(inner/r))=(r−inner)/r 得到盘沿的通量。
    const flux = (r - inner) / (r * (1 + @sqrt(inner / r)));
    return 11100 * std.math.pow(f64, 6 / r, 0.75) * @sqrt(@sqrt(flux)) * shift;
}

test "ISCO 盘沿通量为零，相邻外侧半径温度有限" {
    const inner = @as(f64, 6);
    try std.testing.expectEqual(@as(f64, 0), temperature(std.math.nextAfter(f64, inner, 0), inner, 1));
    try std.testing.expectEqual(@as(f64, 0), temperature(inner, inner, 1));
    const outside = std.math.nextAfter(f64, inner, 7);
    const expected = 11100 * @sqrt(@sqrt((outside - inner) / (2 * inner)));
    try std.testing.expectApproxEqRel(expected, temperature(outside, inner, 1), 1e-14);
}

pub fn opacity(r: f64) f32 {
    const t = std.math.clamp((58 - r) / 24, 0, 1);
    return @floatCast(t * t * (3 - 2 * t));
}

pub fn angularEmission(normal_momentum: f64, shift: f64, radius: f64) f32 {
    const mu = std.math.clamp(normal_momentum * shift / radius, 0, 1);
    return @floatCast(0.5 + 0.75 * mu);
}
