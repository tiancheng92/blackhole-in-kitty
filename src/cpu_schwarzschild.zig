const std = @import("std");
const math = std.math;
const material = @import("cpu_sample.zig");
const texture = @import("cpu_texture.zig");
const Params = @import("params.zig").Params;
const Allocator = std.mem.Allocator;
const observer: f64 = 160;
pub const critical = 3 * 1.7320508075688772;
const step = 0.008;

fn mix(a: f64, b: f64, f: f64) f64 {
    return a + (b - a) * f;
}
fn acceleration(y: f64, b: f64) f64 {
    return y * (3 * y / b - 1);
}
fn rate(y: f64, b: f64) f64 {
    const r = b / @max(y, b / (2 * observer));
    return r * r / (b * @max(0.001, 1 - 2 / r));
}

const Orbit = struct {
    b: f64,
    end: f64 = 0,
    escapes: bool = false,
    path: std.ArrayList([2]f32) = .empty,

    // 在轨道平面同时积分 y=b/r 与传播时间，直到视界或无穷远。
    fn integrate(o: *Orbit, alloc: Allocator) !void {
        const b = o.b;
        var y = b / observer;
        var v = @sqrt(@max(0, 1 - y * y * (1 - 2 / observer)));
        var time: f64 = 0;
        try o.path.ensureTotalCapacity(alloc, 500);
        o.path.appendAssumeCapacity(.{ @floatCast(1 / observer), 0 });
        for (0..4000) |i| {
            const a1 = acceleration(y, b);
            const y2 = y + step * v / 2;
            const v2 = v + step * a1 / 2;
            const y3 = y + step * v2 / 2;
            const v3 = v + step * acceleration(y2, b) / 2;
            const y4 = y + step * v3;
            const v4 = v + step * acceleration(y3, b);
            const next = y + step * (v + 2 * v2 + 2 * v3 + v4) / 6;
            time += step * (rate(y, b) + 2 * rate(y2, b) + 2 * rate(y3, b) + rate(y4, b)) / 6;
            v += step * (a1 + 2 * acceleration(y2, b) + 2 * acceleration(y3, b) + acceleration(y4, b)) / 6;
            try o.path.append(alloc, .{ @floatCast(next / b), @floatCast(time) });
            if (next <= 0 or next >= b / 2) {
                o.escapes = next <= 0;
                const bound = if (o.escapes) 0 else b / 2;
                o.end = (@as(f64, @floatFromInt(i)) + (bound - y) / (next - y)) * step;
                return;
            }
            y = next;
        }
        o.end = @as(f64, @floatFromInt(o.path.items.len - 1)) * step;
    }

    fn sample(o: Orbit, phi: f64) [2]f64 {
        const k = phi / step;
        const i = @min(@as(usize, @intFromFloat(k)), o.path.items.len - 2);
        const f = math.clamp(k - @as(f64, @floatFromInt(i)), 0, 1);
        const a = o.path.items[i];
        const b = o.path.items[i + 1];
        return .{ mix(a[0], b[0], f), mix(a[1], b[1], f) };
    }
};

const Ray = struct {
    a: Orbit,
    b: Orbit,
    f: f64,
    end: f64,

    fn sample(ray: Ray, phi: f64) [2]f64 {
        const a = ray.a.sample(phi);
        const b = ray.b.sample(phi);
        return .{ 1 / mix(a[0], b[0], ray.f), mix(a[1], b[1], ray.f) };
    }
};

pub const Table = struct {
    orbits: std.ArrayList(Orbit) = .empty,

    fn buildRange(orbits: []Orbit, alloc: Allocator, failed: *std.atomic.Value(bool)) void {
        for (orbits) |*o| o.integrate(alloc) catch {
            failed.store(true, .monotonic);
            return;
        };
    }

    pub fn init(alloc: Allocator, pool: *std.Thread.Pool) !Table {
        var table: Table = .{};
        errdefer table.deinit(alloc);
        var b: f64 = 0.001;
        while (b < observer + 1.02) : (b += math.clamp(0.008 * @abs(b - critical), 0.000012, 0.055))
            try table.orbits.append(alloc, .{ .b = b });
        var wg: std.Thread.WaitGroup = .{};
        var failed = std.atomic.Value(bool).init(false);
        var start: usize = 0;
        while (start < table.orbits.items.len) : (start += 64) {
            const end = @min(start + 64, table.orbits.items.len);
            pool.spawnWg(&wg, buildRange, .{ table.orbits.items[start..end], alloc, &failed });
        }
        pool.waitAndWork(&wg);
        if (failed.load(.monotonic)) return error.OutOfMemory;
        return table;
    }

    pub fn deinit(table: *Table, alloc: Allocator) void {
        for (table.orbits.items) |*o| o.path.deinit(alloc);
        table.orbits.deinit(alloc);
    }

    fn lookup(table: Table, b: f64) Ray {
        const orbits = table.orbits.items;
        var lo: usize = 1;
        var hi: usize = orbits.len - 1;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (orbits[mid].b < b) lo = mid + 1 else hi = mid;
        }
        var a = orbits[lo - 1];
        var c = orbits[lo];
        const f = math.clamp((b - a.b) / (c.b - a.b), 0, 1);
        if (a.escapes != c.escapes) {
            if (b < critical) c = a else a = c;
        }
        return .{ .a = a, .b = c, .f = f, .end = mix(a.end, c.end, f) };
    }

    pub const Hit = struct { sample: material.Sample = .{}, b: f64 };
    pub fn trace(table: Table, p: Params, px: f64, py: f64, alloc: Allocator, extra: *std.ArrayList(material.Layer)) !Hit {
        const ce: f64 = p.ce;
        const se: f64 = p.se;
        const u = (px - @as(f64, @floatFromInt(p.width)) / 2) * p.scale;
        const v = (@as(f64, @floatFromInt(p.height)) / 2 - py) * p.scale;
        const dx = u * p.cr + v * p.sr;
        const dy = v * p.cr - u * p.sr;
        const d = math.hypot(dx, dy);
        const b = d / @sqrt((1 + d * d / (observer * observer)) * (1 - 2 / observer));
        var hit: Hit = .{ .b = b };
        if (b < 1e-6) return hit;
        const ex = dx / d;
        const ey = dy / d;
        const disk_normal_momentum = b * @sqrt(1 - 2 / observer) * math.hypot(ey, se * ex);
        const ray = table.lookup(b);
        var phi = math.atan2(-se, ey * ce);
        if (phi <= 0) phi += math.pi;
        var throughput: f32 = 1;
        while (phi < ray.end) : (phi += math.pi) {
            const r, const delay = ray.sample(phi);
            if (r <= 6 or r >= 58) continue;
            const sn = @sin(phi);
            const lon = p.yaw + math.atan2(ex * sn, ce * @cos(phi) - ey * se * sn);
            const omega = 1 / (r * @sqrt(r));
            const lambda = -b * ex * ce;
            const shift = @sqrt((1 - 3 / r) / (1 - 2 / observer)) / (1 - omega * lambda);
            const temp = material.temperature(r, 6, shift);
            const taper = material.opacity(r);
            const weight = throughput * taper * material.angularEmission(disk_normal_momentum, shift, r);
            try hit.sample.addLayer(alloc, extra, .{
                .light = .{ material.band(temp, 660) * 1.22 * weight, material.band(temp, 545) * 0.94 * weight, material.band(temp, 445) * 0.78 * weight },
                .x = @floatCast(lon / math.tau),
                .y = @floatCast(@log(r / 6) / @log(@as(f64, 58) / 6)),
                .omega = @floatCast(omega / math.tau),
                .delay = @floatCast(delay - observer),
            });
            throughput *= 1 - taper;
            if (throughput == 0) return hit;
        }
        if (ray.a.escapes) {
            const sn = @sin(ray.end);
            const cs = @cos(ray.end);
            const lon = p.yaw + math.atan2(ex * sn, ce * cs - ey * se * sn);
            const lat = math.asin(math.clamp(se * cs + ey * ce * sn, -1, 1));
            const slope = @abs(ray.b.end - ray.a.end) / @max(ray.b.b - ray.a.b, 1e-10);
            const footprint = p.scale * @sqrt(slope * @abs(sn) / b);
            hit.sample.sky = texture.skyAt(lon - math.tau * @as(f64, @round(lon / math.tau)), lat, footprint, @sqrt(1 - 2 / observer));
            for (&hit.sample.sky) |*c| c.* *= throughput;
        }
        return hit;
    }
};

test "临界轨道与近心点" {
    const alloc = std.testing.allocator;
    for ([_]f64{ -0.001, 0.001 }) |delta| {
        var o: Orbit = .{ .b = critical + delta };
        defer o.path.deinit(alloc);
        try o.integrate(alloc);
        try std.testing.expectEqual(delta > 0, o.escapes);
        try std.testing.expect(o.end > math.tau);
    }
    const peri: f64 = 9;
    var o: Orbit = .{ .b = peri / @sqrt(1 - 2 / peri) };
    defer o.path.deinit(alloc);
    try o.integrate(alloc);
    var inv: f32 = 0;
    for (o.path.items) |n| inv = @max(inv, n[0]);
    try std.testing.expect(@abs(1 / @as(f64, inv) - peri) < 0.001);
}

test "中心光线被捕获，盘面样本保留传播时延与多重成像" {
    const alloc = std.testing.allocator;
    var pool: std.Thread.Pool = undefined;
    try pool.init(.{ .allocator = alloc, .n_jobs = 4 });
    defer pool.deinit();
    var table = try Table.init(alloc, &pool);
    defer table.deinit(alloc);
    const state: @import("state.zig").State = .{};
    const p = state.params(401, 241, 0);
    var extra: std.ArrayList(material.Layer) = .empty;
    defer extra.deinit(alloc);
    const center = (try table.trace(p, 200.5, 120.5, alloc, &extra)).sample;
    try std.testing.expectEqual(material.Sample{}, center);
    var layered = false;
    var delayed = false;
    var y: usize = 0;
    while (y < 241) : (y += 2) {
        var x: usize = 0;
        while (x < 401) : (x += 2) {
            extra.clearRetainingCapacity();
            const s = (try table.trace(p, @as(f64, @floatFromInt(x)) + 0.5, @as(f64, @floatFromInt(y)) + 0.5, alloc, &extra)).sample;
            layered = layered or s.extra_count > 0;
            delayed = delayed or (s.disk.omega > 0 and s.disk.delay > 0);
        }
    }
    try std.testing.expect(layered and delayed);
}
