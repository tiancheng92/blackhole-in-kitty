const std = @import("std");
const Params = @import("params.zig").Params;
const kerrz = @import("optics_kerrz.zig");
const zigularity = @import("optics_zigularity.zig");

fn describe(result: anytype, buf: []u8) []const u8 {
    const ray = result catch |err| return switch (@as(anyerror, err)) {
        error.CriticalOrbit, error.CriticalRay => "临界轨道未定",
        error.IllConditionedRoots, error.IntegrationFailed, error.NumericalFailure => "数值未收敛",
        else => "光线参数无效",
    };
    const fate: []const u8 = if (ray.captured) "捕获" else "逃逸";
    const first = ray.crossings[0] orelse
        return std.fmt.bufPrint(buf, "{s} · 无赤道交点", .{fate}) catch "结果过长";
    if (ray.crossings[1]) |second|
        return std.fmt.bufPrint(buf, "{s} · 前两次过赤道 {d:.3} / {d:.3} M", .{ fate, first, second }) catch "结果过长";
    return std.fmt.bufPrint(buf, "{s} · 首次过赤道 {d:.3} M", .{ fate, first }) catch "结果过长";
}

fn agree(a: kerrz.Ray, b: zigularity.Ray) bool {
    if (a.captured != b.captured) return false;
    for (a.crossings, b.crossings) |left, right| {
        if ((left == null) != (right == null)) return false;
        if (left) |r| {
            if (@abs(r - right.?) > @max(0.001, 1e-5 * r)) return false;
        }
    }
    return true;
}

fn message(buf: []u8, text: []const u8) []const u8 {
    if (text.len > buf.len) return buf[0..0];
    @memcpy(buf[0..text.len], text);
    return buf[0..text.len];
}

/// px/py are pixel centers in the actual image, with (0.5, 0.5) at the top left.
pub fn inspect(p: Params, px: f32, py: f32, buf: []u8) []const u8 {
    if (p.wormhole != 0 or p.radius != 0) return message(buf, "光线取样仅适用于黑洞全景");
    const w: f32 = @floatFromInt(p.width);
    const h: f32 = @floatFromInt(p.height);
    if (!(px >= 0 and px < w and py >= 0 and py < h)) return message(buf, "取样点在画面外");

    // Match geodesic() in kerr_core.h, including image Y, camera roll, and the finite observer.
    const r: f32 = if (p.kerr_observer > 0) p.kerr_observer else 160;
    const u = (px - 0.5 * w) * p.scale;
    const v = (0.5 * h - py) * p.scale;
    const inv_len = 1 / @sqrt(r * r + u * u + v * v);
    const right = (u * p.cr + v * p.sr) * inv_len;
    const up = (v * p.cr - u * p.sr) * inv_len;
    const inclination = std.math.atan2(@as(f64, p.ce), @as(f64, p.se));
    const a = kerrz.traceFinite(p.spin, r, inclination, right, up);
    const b = zigularity.traceFinite(p.spin, r, inclination, right, up);
    var a_buf: [112]u8 = undefined;
    const first = describe(a, &a_buf);
    if (a) |analytic| {
        if (b) |numeric| {
            if (agree(analytic, numeric))
                return std.fmt.bufPrint(buf, "光线 · 双解一致 · {s}", .{first}) catch message(buf, "结果过长");
        } else |_| {}
    } else |_| {}
    var b_buf: [112]u8 = undefined;
    return std.fmt.bufPrint(buf, "光线 · kerrz {s} | Zigularity {s}", .{ first, describe(b, &b_buf) }) catch message(buf, "结果过长");
}

test "pixel centers project through roll, finite radius and inclination in both hemispheres" {
    var buf: [256]u8 = undefined;
    const h: f32 = 0.5;
    const p = Params{ .width = 61, .height = 61, .cr = 1, .scale = 1, .ce = @sin(1.0), .se = @cos(1.0), .spin = 0.94 };
    const a = inspect(p, 30 + h + 6, 30 + h + 4, &buf);
    try std.testing.expect(std.mem.indexOf(u8, a, "双解一致") != null);
    try std.testing.expect(std.mem.indexOf(u8, a, "过赤道") != null);
    var rotated = p;
    rotated.cr = 0;
    rotated.sr = 1;
    var other: [256]u8 = undefined;
    try std.testing.expectEqualStrings(a, inspect(rotated, 30 + h + 4, 30 + h - 6, &other));
    var south = p;
    south.se = -p.se;
    try std.testing.expectEqualStrings(a, inspect(south, 30 + h + 6, 30 + h - 4, &other));
    var near = p;
    near.kerr_observer = 52;
    const near_text = inspect(near, 36 + h, 34 + h, &other);
    try std.testing.expect(!std.mem.eql(u8, a, near_text));
    try std.testing.expect(std.mem.indexOf(u8, near_text, "双解一致") != null);
    const outside = inspect(p, -1, h, &buf);
    try std.testing.expectEqualStrings("取样点在画面外", outside);
    try std.testing.expectEqual(@intFromPtr(&buf), @intFromPtr(outside.ptr));
    try std.testing.expectEqual(@as(usize, 0), inspect(p, 1, 1, buf[0..1]).len);
}

test "capture and both equatorial crossings must match before reporting agreement" {
    const a = kerrz.Ray{ .captured = false, .crossings = .{ 8.0, 17.0 } };
    var b = zigularity.Ray{ .captured = false, .crossings = .{ 8.0, 17.0 } };
    try std.testing.expect(agree(a, b));
    b.crossings[1] = 17.05;
    try std.testing.expect(!agree(a, b));
    b.crossings[1] = null;
    try std.testing.expect(!agree(a, b));
    b.crossings[1] = 17.0;
    b.captured = true;
    try std.testing.expect(!agree(a, b));
    var buf: [96]u8 = undefined;
    const critical: anyerror!kerrz.Ray = error.CriticalRay;
    try std.testing.expectEqualStrings("临界轨道未定", describe(critical, &buf));
}
