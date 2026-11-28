const std = @import("std");
const State = @import("state.zig").State;
const Hud = @import("flight_view.zig").Hud;
const ray_probe = @import("ray_probe.zig");
const flight_supported = @import("builtin").os.tag == .macos;
const Engine = if (flight_supported) @import("metal.zig").Engine else @import("cpu.zig").Engine;
extern "c" fn getpagesize() c_int;

const Game = struct {
    engine: Engine,
    state: State,
    time: f64 = 0,
    hud: Hud = .{},
    page_size: usize,
    probe: [256]u8 = undefined,
    probe_len: usize = 0,
    probe_size: [2]i32 = .{ 0, 0 },
};

pub export fn bh_sim_open(spin: f64) ?*Game {
    const allocator = std.heap.c_allocator;
    const game = allocator.create(Game) catch return null;
    game.* = .{
        .engine = Engine.init(allocator) catch {
            allocator.destroy(game);
            return null;
        },
        .state = .{ .spin = spin, .home_spin = spin },
        .page_size = @intCast(getpagesize()),
    };
    if (flight_supported) game.state.enter_mouth();
    return game;
}

pub export fn bh_sim_close(game: *Game) void {
    game.engine.deinit();
    game.hud.deinit();
    std.heap.c_allocator.destroy(game);
}

pub export fn bh_sim_render(game: *Game, w: i32, h: i32, dst: ?[*]u8, capacity: usize) ?[*]const u8 {
    if (w < 1 or h < 1 or w > 4096 or h > 4096) return null;
    const bytes: usize = @intCast(w * h * 4);
    if (dst) |ptr| {
        if (capacity < bytes or @intFromPtr(ptr) % game.page_size != 0 or capacity % game.page_size != 0) return null;
    } else if (capacity != 0) return null;

    const pixels = game.engine.render(&game.state, @intCast(w), @intCast(h), game.time, if (dst) |ptr| ptr[0..capacity] else null) catch return null;
    return pixels.ptr;
}

pub export fn bh_sim_flags(game: *Game) u32 {
    const s = &game.state;
    return @as(u32, @intFromBool(s.hide)) | (@as(u32, @intFromBool(s.drag_enabled)) << 1) | (@as(u32, @intFromBool(s.still())) << 2);
}

pub export fn bh_sim_input(game: *Game, key: u8, button: i32, x: i32, y: i32, mw: i32, mh: i32) u32 {
    if (!flight_supported) switch (std.ascii.toLower(key)) {
        'f', 'o', 't' => return 0,
        else => {},
    };
    const prior = game.state;
    const quit = game.state.apply(.{ .key = key, .button = button, .x = x, .y = y }, mw, mh);
    const changed = !std.meta.eql(game.state, prior);
    if (changed and (game.state.wormhole or game.state.radius != prior.radius or
        game.state.spin != prior.spin or game.state.yaw != prior.yaw or game.state.elevation != prior.elevation or
        game.state.drag_enabled != prior.drag_enabled or
        game.state.span != prior.span or game.state.roll != prior.roll or game.state.hide != prior.hide))
        game.probe_len = 0;
    return @as(u32, @intFromBool(changed)) | (@as(u32, @intFromBool(quit)) << 1);
}

pub export fn bh_sim_advance(game: *Game, dt: f64) bool {
    const s = &game.state;
    if (s.still()) return false;
    game.time += dt * @as(f64, if (s.radius > 0) 1 else 10);
    const before = .{ s.transit, s.radius };
    s.advance_transit(dt);
    return s.transit != before[0] or s.radius != before[1];
}

pub export fn bh_sim_probe(game: *Game, w: i32, h: i32, px: f32, py: f32) bool {
    const s = &game.state;
    if (s.wormhole or s.radius != 0 or s.hide or s.drag_enabled or w <= 0 or h <= 0) return false;
    game.probe_len = ray_probe.inspect(s.params(w, h, game.time), px, py, &game.probe).len;
    game.probe_size = .{ w, h };
    return game.probe_len > 0;
}

pub export fn bh_sim_labels(game: *Game, cols: i32, rows: i32, w: i32, h: i32, top: i32, header: *?[*]const u8, header_len: *usize, footer: *?[*]const u8, footer_len: *usize) void {
    _ = rows;
    game.hud.update(&game.state, cols, w, h, top) catch {
        header_len.* = 0;
        footer_len.* = 0;
        header.* = null;
        footer.* = null;
        return;
    };
    if (!std.mem.eql(i32, &game.probe_size, &.{ w, h })) game.probe_len = 0;
    if (top != 0 and game.probe_len > 0) {
        const result = @import("flight_view.zig").fitColumns(game.probe[0..game.probe_len], cols);
        footer.* = result.ptr;
        footer_len.* = result.len;
    } else {
        footer.* = game.hud.footer.items.ptr;
        footer_len.* = game.hud.footer.items.len;
    }
    header.* = game.hud.header.items.ptr;
    header_len.* = game.hud.header.items.len;
}
