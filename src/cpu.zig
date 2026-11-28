const std = @import("std");
const math = std.math;
const State = @import("state.zig").State;
const Params = @import("params.zig").Params;
const schwarz = @import("cpu_schwarzschild.zig");
const material = @import("cpu_sample.zig");
const texture = @import("cpu_texture.zig");
const Allocator = std.mem.Allocator;
const Color = material.Color;
const Sample = material.Sample;
const Layer = material.Layer;
const KerrScanPixel = @import("params.zig").KerrScanPixel;

extern "c" fn kerrScanDisk(p: Params, row: c_int, out: [*]f32) void;

fn kerrSample(raw: KerrScanPixel, state: *const State, inner: f64, footprint: f64, alloc: Allocator, extra: *std.ArrayList(Layer)) !Sample {
    var sample: Sample = .{};
    var trans: f32 = 1;
    for ([_]usize{ 0, 4 }) |k| {
        const r: f64 = raw[k];
        if (r == 0) break;
        const opacity = material.opacity(r);
        const weight = trans * opacity * material.angularEmission(raw[13], raw[k + 3], r);
        const temp = material.temperature(r, inner, raw[k + 3]);
        try sample.addLayer(alloc, extra, .{
            .light = .{ 1.22 * (weight * material.band(temp, 660)), 0.94 * (weight * material.band(temp, 545)), 0.78 * (weight * material.band(temp, 445)) },
            .x = (raw[k + 1] + @as(f32, @floatCast(state.yaw))) / math.tau,
            .y = @floatCast(@log(r / inner) / @log(58 / inner)),
            .omega = @floatCast(1 / @as(f64, math.tau) / (r * @sqrt(r) + state.spin)),
            .delay = raw[k + 2],
        });
        trans *= 1 - opacity;
    }
    if (raw[11] > 0) {
        const lon = @mod(math.atan2(@as(f64, raw[9]), @as(f64, raw[8])) + state.yaw + math.pi, math.tau) - math.pi;
        sample.sky = texture.skyAt(lon, math.asin(math.clamp(@as(f64, raw[10]), -1, 1)), footprint, raw[12]);
        for (&sample.sky) |*channel| channel.* *= trans;
    }
    return sample;
}

const Edge = struct { x: usize, sub: [3]Sample };
const Row = struct {
    pixels: std.ArrayList(Sample) = .empty,
    edges: std.ArrayList(Edge) = .empty,
    extra: std.ArrayList(Layer) = .empty,

    fn deinit(row: *Row, alloc: Allocator) void {
        row.pixels.deinit(alloc);
        row.edges.deinit(alloc);
        row.extra.deinit(alloc);
    }
};

const Workers = struct {
    memory: std.heap.ThreadSafeAllocator,
    pool: std.Thread.Pool,
    count: usize,
    tone: [2][16385]u8,
};

const Camera = struct {
    view: [5]f64,
    width: usize,
    height: usize,
};

pub const Engine = struct {
    workers: *Workers,
    table: ?schwarz.Table = null,
    rows: std.ArrayList(Row) = .empty,
    last: ?Camera = null,
    hdr: std.ArrayList(Color) = .empty,
    glow: std.ArrayList(Color) = .empty,
    blur: std.ArrayList(Color) = .empty,
    pixels: std.ArrayList(u8) = .empty,

    pub fn init(allocator: Allocator) !Engine {
        // 池里的线程持有池地址，调用者可以移动 Engine。
        const workers = try allocator.create(Workers);
        errdefer allocator.destroy(workers);
        workers.memory = .{ .child_allocator = allocator };
        workers.count = std.Thread.getCpuCount() catch 1;
        try workers.pool.init(.{ .allocator = workers.memory.allocator(), .n_jobs = workers.count });
        for (&workers.tone, [_]f64{ 1024, 131072 }) |*lut, scale| {
            for (lut, 0..) |*value, i| {
                const v = @as(f64, @floatFromInt(i)) / scale;
                const mapped = (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14);
                value.* = @intFromFloat(255 * math.pow(f64, math.clamp(mapped, 0, 1), 1.0 / 2.2) + 0.5);
            }
        }
        return .{ .workers = workers };
    }

    pub fn deinit(self: *Engine) void {
        const alloc = self.workers.memory.allocator();
        self.workers.pool.deinit();
        if (self.table) |*t| t.deinit(alloc);
        for (self.rows.items) |*row| row.deinit(alloc);
        self.rows.deinit(alloc);
        self.hdr.deinit(alloc);
        self.glow.deinit(alloc);
        self.blur.deinit(alloc);
        self.pixels.deinit(alloc);
        self.workers.memory.child_allocator.destroy(self.workers);
        self.* = undefined;
    }

    pub fn render(self: *Engine, state: *const State, width: usize, height: usize, time: f64, destination: ?[]u8) ![]const u8 {
        if (width == 0 or height == 0 or width > 4096 or height > 4096) return error.InvalidFrameDimensions;
        const alloc = self.workers.memory.allocator();
        const n = width * height;
        var frame = Frame{
            .engine = self,
            .state = state,
            .width = width,
            .height = height,
            .time = time,
            .bw = (width + 7) / 8,
            .bh = (height + 7) / 8,
            .gain = @floatCast(@exp2(state.ev)),
            .out = if (destination) |dest| blk: {
                if (dest.len < 4 * n) return error.OutputBufferTooSmall;
                break :blk dest[0 .. 4 * n];
            } else blk: {
                try self.pixels.resize(alloc, 4 * n);
                break :blk self.pixels.items;
            },
        };
        const key: Camera = .{ .view = .{ state.yaw, state.elevation, state.span, state.roll, state.spin }, .width = width, .height = height };
        if (self.last == null or !std.meta.eql(key, self.last.?)) {
            self.last = null;
            if (state.spin == 0 and self.table == null) self.table = try schwarz.Table.init(alloc, &self.workers.pool);
            const old = self.rows.items.len;
            if (old > height) for (self.rows.items[height..]) |*row| row.deinit(alloc);
            try self.rows.resize(alloc, height);
            if (height > old) @memset(self.rows.items[old..], .{});
            frame.params = state.params(@intCast(width), @intCast(height), 0);
            frame.inner = @import("flight_model.zig").isco(state.spin);
            frame.footprint = state.span / (@as(f64, @floatFromInt(height)) * 160);
            frame.parallel(height, Frame.aim);
            if (frame.failed.load(.monotonic)) return error.OutOfMemory;
            self.last = key;
        }
        try self.hdr.resize(alloc, n);
        try self.glow.resize(alloc, frame.bw * frame.bh);
        try self.blur.resize(alloc, frame.bw * frame.bh);
        frame.parallel(height, Frame.shade);
        frame.parallel(frame.bh, Frame.downsample);
        frame.parallel(frame.bh, Frame.blurHorizontal);
        frame.parallel(frame.bh, Frame.blurVertical);
        frame.parallel(height, Frame.display);
        return frame.out;
    }
};

const Frame = struct {
    engine: *Engine,
    state: *const State,
    width: usize,
    height: usize,
    bw: usize,
    bh: usize,
    out: []u8,
    time: f64,
    gain: f32,
    params: Params = undefined,
    inner: f64 = 0,
    footprint: f64 = 0,
    failed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

    fn parallel(frame: *Frame, rows: usize, comptime run: anytype) void {
        const workers = frame.engine.workers;
        const chunk = (rows - 1) / (4 * workers.count) + 1;
        var wg: std.Thread.WaitGroup = .{};
        var start: usize = 0;
        while (start < rows) : (start += chunk)
            workers.pool.spawnWg(&wg, run, .{ frame, start, @min(start + chunk, rows) });
        workers.pool.waitAndWork(&wg);
    }

    fn aim(frame: *Frame, first: usize, end: usize) void {
        frame.aimRange(first, end) catch frame.failed.store(true, .monotonic);
    }

    fn aimRange(f: *Frame, first: usize, end: usize) !void {
        const alloc = f.engine.workers.memory.allocator();
        const rays: []KerrScanPixel = if (f.state.spin != 0) try alloc.alloc(KerrScanPixel, f.width) else &.{};
        defer alloc.free(rays);
        for (first..end) |j| {
            const row = &f.engine.rows.items[j];
            row.edges.clearRetainingCapacity();
            row.extra.clearRetainingCapacity();
            try row.pixels.resize(alloc, f.width);
            if (f.state.spin != 0) {
                kerrScanDisk(f.params, @intCast(j), @ptrCast(rays.ptr));
                for (row.pixels.items, rays) |*pixel, raw| pixel.* = try kerrSample(raw, f.state, f.inner, f.footprint, alloc, &row.extra);
            } else {
                const table = &f.engine.table.?;
                const y: f64 = @floatFromInt(j);
                for (row.pixels.items, 0..) |*pixel, i| {
                    const x: f64 = @floatFromInt(i);
                    const hit = try table.trace(f.params, x + 0.5, y + 0.5, alloc, &row.extra);
                    pixel.* = hit.sample;
                    if (@abs(hit.b - schwarz.critical) < 0.22 + 2 * @as(f64, f.params.scale)) {
                        pixel.* = (try table.trace(f.params, x + 0.25, y + 0.25, alloc, &row.extra)).sample;
                        var edge: Edge = .{ .x = i, .sub = undefined };
                        for (&edge.sub, [_][2]f64{ .{ 0.75, 0.25 }, .{ 0.25, 0.75 }, .{ 0.75, 0.75 } }) |*sample, offset|
                            sample.* = (try table.trace(f.params, x + offset[0], y + offset[1], alloc, &row.extra)).sample;
                        try row.edges.append(alloc, edge);
                    }
                }
            }
        }
    }

    fn shade(f: *Frame, first: usize, end: usize) void {
        for (first..end) |j| {
            const row = &f.engine.rows.items[j];
            const line = f.engine.hdr.items[j * f.width ..][0..f.width];
            for (line, row.pixels.items) |*c, sample| c.* = sample.shade(f.time, row.extra.items);
            for (row.edges.items) |edge| {
                var sum = line[edge.x];
                for (edge.sub) |sample| {
                    const c = sample.shade(f.time, row.extra.items);
                    for (&sum, c) |*v, channel| v.* += channel;
                }
                for (&sum) |*v| v.* *= 0.25;
                line[edge.x] = sum;
            }
        }
    }

    fn downsample(f: *Frame, first: usize, end: usize) void {
        for (first..end) |j| {
            for (0..f.bw) |i| {
                var sum = Color{ 0, 0, 0 };
                const first_x = 8 * i;
                const end_x = @min(first_x + 8, f.width);
                for (8 * j..@min(8 * j + 8, f.height)) |y| {
                    const line = f.engine.hdr.items[y * f.width ..][first_x..end_x];
                    for (line) |c| {
                        for (&sum, c) |*v, channel| v.* += channel;
                    }
                }
                for (&sum) |*v| v.* /= 64;
                f.engine.glow.items[j * f.bw + i] = sum;
            }
        }
    }

    fn blurHorizontal(f: *Frame, first: usize, end: usize) void {
        f.blur(first, end, false);
    }
    fn blurVertical(f: *Frame, first: usize, end: usize) void {
        f.blur(first, end, true);
    }

    fn blur(f: *Frame, first: usize, end: usize, comptime vertical: bool) void {
        const source = if (vertical) f.engine.blur.items else f.engine.glow.items;
        const dest = if (vertical) f.engine.glow.items else f.engine.blur.items;
        const radius: i32 = @intCast(@max(@min(f.bw, f.bh) / 19, 2));
        const den: f32 = @floatFromInt((radius + 1) * (radius + 1));
        for (first..end) |j| {
            for (0..f.bw) |i| {
                var sum = Color{ 0, 0, 0 };
                var k: i32 = -radius;
                while (k <= radius) : (k += 1) {
                    const pos: i32 = @intCast(if (vertical) j else i);
                    const limit: i32 = @intCast(if (vertical) f.bh - 1 else f.bw - 1);
                    const clamped: usize = @intCast(math.clamp(pos + k, 0, limit));
                    const at = if (vertical) clamped * f.bw + i else j * f.bw + clamped;
                    const weight: f32 = @floatFromInt(radius + 1 - @as(i32, @intCast(@abs(k))));
                    for (&sum, source[at]) |*v, c| v.* += c * weight;
                }
                for (&sum) |*v| v.* /= den;
                dest[j * f.bw + i] = sum;
            }
        }
    }

    fn display(f: *Frame, first: usize, end: usize) void {
        const glow = f.engine.glow.items;
        for (first..end) |j| {
            const fy = @max(0, @as(f32, @floatFromInt(j)) / 8 - 0.4375);
            const y: usize = @intFromFloat(fy);
            const v = fy - @as(f32, @floatFromInt(y));
            const y1 = @min(y + 1, f.bh - 1);
            for (0..f.width) |i| {
                const fx = @max(0, @as(f32, @floatFromInt(i)) / 8 - 0.4375);
                const x: usize = @intFromFloat(fx);
                const u = fx - @as(f32, @floatFromInt(x));
                const x1 = @min(x + 1, f.bw - 1);
                const a = glow[y * f.bw + x];
                const b = glow[y * f.bw + x1];
                const c = glow[y1 * f.bw + x];
                const d = glow[y1 * f.bw + x1];
                const at = j * f.width + i;
                for (0..3) |k| {
                    const bloom = 0.073 * ((a[k] + (b[k] - a[k]) * u) * (1 - v) + (c[k] + (d[k] - c[k]) * u) * v);
                    const light = (f.engine.hdr.items[at][k] + bloom) * f.gain;
                    const dark = light < 0.125;
                    const scale: f32 = if (dark) 131072 else 1024;
                    const index: usize = @intFromFloat(math.clamp(light * scale + 0.5, 0, 16384));
                    f.out[4 * at + k] = f.engine.workers.tone[@intFromBool(dark)][index];
                }
                f.out[4 * at + 3] = 255;
            }
        }
    }
};

test "CPU 复用视角并更新盘面动画与直接输出缓冲区" {
    const alloc = std.testing.allocator;
    var engine = try Engine.init(alloc);
    defer engine.deinit();
    var state: State = .{};
    const external = try alloc.alloc(u8, 144 * 81 * 4);
    defer alloc.free(external);
    for ([_]f64{ 0, 0.6 }) |spin| {
        state.spin = spin;
        const first = try alloc.dupe(u8, try engine.render(&state, 144, 81, 0, null));
        defer alloc.free(first);
        const next = try engine.render(&state, 144, 81, 35, null);
        try std.testing.expect(!std.mem.eql(u8, first, next));
        var i: usize = 3;
        while (i < next.len) : (i += 4) try std.testing.expectEqual(@as(u8, 255), next[i]);
        try std.testing.expectEqualSlices(u8, first, try engine.render(&state, 144, 81, 0, external));
    }
}
