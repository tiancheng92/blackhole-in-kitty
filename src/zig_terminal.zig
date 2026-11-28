const std = @import("std");
const macos = @import("builtin").os.tag == .macos;
const protocol = @import("zig_term/stream.zig");
const input = @import("zig_term/input.zig");
const Clock = @import("zig_term/clock.zig").Clock;
const Geometry = protocol.Geometry;
const Shared = protocol.Shared;
const second = std.time.ns_per_s;
const enter = "\x1b[?1049h\x1b[?25l\x1b[?1000h\x1b[?1006h\x1b[?1016h\x1b[?1016$p\x1b[2J";
const leave = "\x18\x1b\\\x1b[?2026l\x1b_Ga=d,d=I,i=75,q=2\x1b\\\x1b[?1016l\x1b[?1006l\x1b[?1002l\x1b[?1000l\x1b[?25h\x1b[0m\x1b[?1049l";

extern fn bh_sim_open(spin: f64) ?*anyopaque;
extern fn bh_sim_close(ctx: *anyopaque) void;
extern fn bh_sim_render(ctx: *anyopaque, w: i32, h: i32, output: ?[*]u8, capacity: usize) ?[*]const u8;
extern fn bh_sim_flags(ctx: *anyopaque) u32;
extern fn bh_sim_input(ctx: *anyopaque, key: u8, button: i32, x: i32, y: i32, mw: i32, mh: i32) u32;
extern fn bh_sim_probe(ctx: *anyopaque, w: i32, h: i32, px: f32, py: f32) bool;
extern fn bh_sim_advance(ctx: *anyopaque, dt: f64) bool;
extern fn bh_sim_labels(ctx: *anyopaque, cols: i32, rows: i32, w: i32, h: i32, top: i32, header: *?[*]const u8, header_len: *usize, footer: *?[*]const u8, footer_len: *usize) void;

extern fn bh_term_open() c_int;
extern fn bh_term_restore() void;
extern fn bh_term_flush() void;
extern fn bh_term_signals() c_int;
extern fn bh_term_now() u64;
extern fn bh_term_sleep(ns: u64) void;
extern fn bh_term_wait(ticks: c_int, want_write: c_int, ns: u64) c_int;
extern fn bh_term_read(fd: c_int, data: [*]u8, len: usize) isize;
extern fn bh_term_write(fd: c_int, data: [*]const u8, len: usize) isize;
extern fn getenv(name: [*:0]const u8) ?[*:0]const u8;
extern fn aster_remember_terminal_window() void;

fn env(key: [*:0]const u8) []const u8 {
    return if (getenv(key)) |value| std.mem.span(value) else "";
}

fn labels(ctx: *anyopaque, g: Geometry) protocol.Labels {
    var h: ?[*]const u8 = null;
    var f: ?[*]const u8 = null;
    var hn: usize = 0;
    var fnn: usize = 0;
    bh_sim_labels(ctx, g.cols, g.rows, g.w, g.h, g.top, &h, &hn, &f, &fnn);
    return .{ .header = if (h) |ptr| ptr[0..hn] else "", .footer = if (f) |ptr| ptr[0..fnn] else "" };
}

fn writeChunk(fd: c_int, bytes: []const u8, at: *usize) !bool {
    const n = bh_term_write(fd, bytes.ptr + at.*, @min(bytes.len - at.*, 256 * 1024));
    if (n < 0) return error.TerminalWrite;
    at.* += @intCast(n);
    if (at.* != bytes.len) return false;
    at.* = 0;
    return true;
}

fn cleanup(fd: c_int, partial: bool) void {
    if (partial) bh_term_flush();
    const end = bh_term_now() + 250 * std.time.ns_per_ms;
    var at: usize = 0;
    var flushed = partial;
    while (at < leave.len and bh_term_now() < end) {
        const n = bh_term_write(fd, leave.ptr + at, leave.len - at);
        if (n < 0) break;
        if (n == 0) {
            if (!flushed) bh_term_flush();
            flushed = true;
            bh_term_sleep(2 * std.time.ns_per_ms);
        } else at += @intCast(n);
    }
    bh_term_restore();
}

fn discard(frame: *?Shared) void {
    if (frame.*) |f| f.release();
    frame.* = null;
}

fn makeFrame(ctx: *anyopaque, s: *protocol.Stream, g: Geometry, flags: u32) !?Shared {
    if (macos and s.local) {
        if (Shared.create(g.bytes())) |mapping| {
            defer mapping.unmap();
            var frame = mapping.frame;
            if (bh_sim_render(ctx, g.w, g.h, mapping.data, mapping.capacity) != null) {
                errdefer frame.release();
                try s.prepare(g, flags & 2 != 0, labels(ctx, g), "", &frame);
                return frame;
            }
            frame.release();
        }
        s.local = false;
    }
    const rgba = bh_sim_render(ctx, g.w, g.h, null, 0) orelse return error.Render;
    try s.prepare(g, flags & 2 != 0, labels(ctx, g), rgba[0..g.bytes()], null);
    return null;
}

fn run(limit: i32, spin: f64) !void {
    const output = bh_term_open();
    if (output < 0) return error.TerminalRequired;
    var written: usize = 0;
    var control: []const u8 = enter;
    var control_written: usize = 0;
    var wake_labels = std.ArrayList(u8).empty;
    defer wake_labels.deinit(std.heap.c_allocator);
    var mouse_drag = false;
    defer cleanup(output, written != 0 or control_written != 0);
    if (try writeChunk(output, control, &control_written)) control = "";
    const local = macos and env("SSH_CONNECTION").len == 0 and env("SSH_CLIENT").len == 0 and env("SSH_TTY").len == 0;
    if (macos and local) aster_remember_terminal_window();
    const ctx = bh_sim_open(spin) orelse return error.Render;
    defer bh_sim_close(ctx);
    var stream: protocol.Stream = .{ .local = local and std.mem.eql(u8, env("TERM_PROGRAM"), "ghostty") };
    defer stream.deinit();
    var clock = Clock{ .local = local };
    defer clock.disable();
    var parser = input.Parser{};
    var flags = bh_sim_flags(ctx);
    var g = try Geometry.read(limit, flags & 1 != 0);
    var previous = bh_term_now();
    var sent = previous;
    var dirty = true;
    var ready = false;
    var frame_due = false;
    var pixels = false;
    var staged: ?Shared = null;
    var flight: ?Shared = null;
    var reply: ?bool = null;
    defer discard(&staged);
    defer discard(&flight);
    while (true) {
        switch (bh_term_signals()) {
            2 => return,
            1 => {
                dirty = true;
                if (written == 0) {
                    discard(&staged);
                    ready = false;
                }
            },
            else => {},
        }
        if (flight != null and bh_term_now() - sent > second) {
            discard(&flight);
            discard(&staged);
            stream.local = false;
            stream.placed = null;
            ready = false;
            dirty = true;
        }
        if (dirty and !ready) {
            g = try Geometry.read(limit, flags & 1 != 0);
            staged = try makeFrame(ctx, &stream, g, flags);
            ready = true;
            dirty = false;
        }
        const still = flags & 4 != 0;
        const idle = still and !ready and !dirty and flight == null;
        const before_wait = bh_term_now();
        if (idle and before_wait - sent >= 120 * std.time.ns_per_ms) {
            clock.disable();
            frame_due = false;
        } else if (!idle) clock.enable(before_wait);
        const can_write = control.len != 0 or (stream.local and mouse_drag != (flags & 2 != 0)) or
            (ready and flight == null and (frame_due or written != 0));
        const events = bh_term_wait(clock.fd(), @intFromBool(can_write), clock.wait(before_wait));
        if (events < 0) return error.TerminalWait;
        const now = bh_term_now();
        const tick = clock.tick(now, events & 2 != 0);
        if (events & 1 != 0) {
            var bytes: [4096]u8 = undefined;
            const n = bh_term_read(0, &bytes, bytes.len);
            if (n < 0) return error.TerminalRead;
            if (n == 0) return;
            for (bytes[0..@intCast(n)]) |byte| {
                const event = parser.feed(byte) orelse continue;
                switch (event.key) {
                    // 终端可在图像 APC 结束时回复，此时末尾的状态栏可能尚未写完。
                    input.ack => if (flight != null or (staged != null and written != 0)) {
                        if (reply == null) reply = event.x != 0;
                    },
                    input.pixel => pixels = event.x == 1,
                    else => {
                        const result = bh_sim_input(ctx, event.key, event.button, event.x, event.y, if (pixels) g.mouse_w else g.cols, if (pixels) g.mouse_h else g.rows);
                        if (result & 2 != 0) return;
                        const new_flags = bh_sim_flags(ctx);
                        if (event.key == input.press and event.button == 0 and new_flags & 3 == 0 and g.top > 0) {
                            if (g.sample(event.x, event.y, pixels)) |point| {
                                if (bh_sim_probe(ctx, g.w, g.h, point[0], point[1])) dirty = true;
                            }
                        }
                        if ((flags ^ new_flags) & 1 != 0 and written == 0) {
                            discard(&staged);
                            ready = false;
                        }
                        flags = new_flags;
                        dirty = dirty or result & 1 != 0;
                    },
                }
            }
        }
        const moving = flags & 4 == 0;
        if (idle and moving and !clock.active) {
            if (stream.local and g.top > 0 and control.len == 0) {
                const hud = labels(ctx, g);
                const header = !std.mem.eql(u8, hud.header, stream.header.items);
                const footer = !std.mem.eql(u8, hud.footer, stream.footer.items);
                if (header or footer) {
                    wake_labels.clearRetainingCapacity();
                    try protocol.Stream.writeLabels(&wake_labels, g, hud, header, footer);
                    control = wake_labels.items;
                    stream.header.clearRetainingCapacity();
                    stream.footer.clearRetainingCapacity();
                }
            }
            // 空闲时上一次图像已获确认、时钟已停止。先启动显示时钟，首个运动帧可在渲染后立即提交。
            clock.enable(now);
            frame_due = true;
        }
        frame_due = frame_due or tick;
        if (stream.local and control.len == 0 and mouse_drag != (flags & 2 != 0)) {
            mouse_drag = flags & 2 != 0;
            control = protocol.mouseMode(mouse_drag);
        }
        // 控制序列与图像都可分段写入；两者从不插入对方的未完成序列。
        if (control.len != 0 and written == 0 and try writeChunk(output, control, &control_written)) control = "";
        if (ready and flight == null and (written != 0 or (frame_due and control.len == 0))) {
            const starting = written == 0;
            const done = try writeChunk(output, stream.out.items, &written);
            if (starting and (done or written != 0)) frame_due = false;
            if (done) {
                flight = staged;
                staged = null;
                ready = false;
                stream.sent(g);
                sent = bh_term_now();
            }
        }
        if (flight) |f| {
            if (reply) |ok| {
                if (!ok) {
                    if (f.editing) stream.no_edit = true else stream.local = false;
                    stream.placed = null;
                    discard(&staged);
                    ready = false;
                    dirty = true;
                }
                discard(&flight);
                reply = null;
            }
        }
        dirty = dirty or (tick and moving);
        const after = bh_term_now();
        if (moving) {
            // 从静止转为运动时，首步只积分收到输入后实际经过的时间。
            const since = if (still) now else previous;
            const dt = @as(f64, @floatFromInt(after - since)) / @as(f64, second);
            const changed = bh_sim_advance(ctx, dt);
            dirty = dirty or changed;
            flags = bh_sim_flags(ctx);
        }
        previous = after;
    }
}

pub fn live(limit: i32, spin: f64) c_int {
    run(limit, spin) catch |err| {
        const message = switch (err) {
            error.TerminalRequired => "请在交互式终端内运行",
            error.Render => "无法渲染画面",
            error.WindowSize => "无法读取终端窗口尺寸",
            error.Compressor, error.Compression => "终端画面压缩失败",
            error.OutOfMemory => "终端帧缓冲区内存不足",
            else => "终端读写失败",
        };
        std.debug.print("{s}\n", .{message});
        return 1;
    };
    return 0;
}

pub export fn bh_zig_live(limit: i32, spin: f64) c_int {
    return live(limit, spin);
}

test {
    _ = @import("zig_term/clock.zig");
    _ = @import("zig_term/input.zig");
    _ = @import("zig_term/stream.zig");
}
