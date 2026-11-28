//! Exercise the same native Metal renderer and command handling as the live terminal.
const std = @import("std");
const sim = @import("simulation.zig");
const State = @import("state.zig").State;
const expect = std.testing.expect;
const Rgba = [4]u8;

fn press(game: anytype, keys: []const u8) void {
    for (keys) |key| _ = sim.bh_sim_input(game, key, 0, 0, 0, 120, 60);
}

// Borrowed until this game renders its next frame.
fn frame(game: anytype, w: usize, h: usize) ![]const Rgba {
    const data = sim.bh_sim_render(game, @intCast(w), @intCast(h), null, 0) orelse return error.RenderFailed;
    const pixels: [*]const Rgba = @ptrCast(data);
    return pixels[0 .. w * h];
}

fn digest(image: []const Rgba) [32]u8 {
    var hash: [32]u8 = undefined;
    std.crypto.hash.Blake3.hash(std.mem.sliceAsBytes(image), &hash, .{});
    return hash;
}

test "Kerr spin changes the fixed-time panorama and restoring it reproduces the image" {
    const game = sim.bh_sim_open(0) orelse return error.MetalUnavailable;
    defer sim.bh_sim_close(game);
    game.state = .{};
    const initial = try std.testing.allocator.dupe(Rgba, try frame(game, 512, 288));
    defer std.testing.allocator.free(initial);
    for ([_]f64{ 0.998, -0.998 }) |spin| {
        game.state.spin = spin;
        var changed: usize = 0;
        for (initial, try frame(game, 512, 288)) |a, b|
            changed += @intFromBool(@abs(@as(i32, a[0]) - b[0]) > 12);
        try expect(changed >= 4000);
    }
    game.state.spin = 0;
    try std.testing.expectEqualSlices(Rgba, initial, try frame(game, 512, 288));
}

test "cached panorama matches every pixel of a fresh frame after animation and input" {
    const live = sim.bh_sim_open(0.6) orelse return error.MetalUnavailable;
    defer sim.bh_sim_close(live);
    const reference = sim.bh_sim_open(0.6) orelse return error.MetalUnavailable;
    defer sim.bh_sim_close(reference);
    press(live, "r");
    for ([_][]const u8{ "", "", "d", "", "+w", "", "k", " ]", " ", "t", "r", "" }, 0..) |keys, step| {
        press(live, keys);
        _ = sim.bh_sim_advance(live, 0.35);
        const w: usize = if (step < 6) 513 else 379;
        const h: usize = if (step < 6) 289 else 227;
        const actual = try frame(live, w, h);
        if (live.state.wormhole) continue;

        reference.state = live.state;
        reference.time = live.time;
        // 强制重建参考机位的光线网格、动画分组和 HDR 缓存。
        _ = try frame(reference, w + 1, h);
        try std.testing.expectEqualSlices(Rgba, try frame(reference, w, h), actual);
    }
}

test "wormhole images cover the odd-sized frame and respond to camera distance" {
    const game = sim.bh_sim_open(0) orelse return error.MetalUnavailable;
    defer sim.bh_sim_close(game);
    game.state = .{};
    const initial = try std.testing.allocator.dupe(Rgba, try frame(game, 513, 289));
    defer std.testing.allocator.free(initial);
    game.state.wormhole = true;
    game.state.transit = 0.5;
    const mid = try frame(game, 513, 289);
    var changed: usize = 0;
    for (mid, initial) |pixel, bg| {
        try std.testing.expectEqual(@as(u8, 255), pixel[3]);
        changed += @intFromBool(!std.mem.eql(u8, pixel[0..3], bg[0..3]));
    }
    try expect(changed >= mid.len / 2);
    const mid_hash = digest(mid);
    press(game, "v");
    try expect(game.state.close_view);
    try expect(!std.meta.eql(mid_hash, digest(try frame(game, 513, 289))));
    game.state.wormhole = false;
    game.state.transit = 0;
    try std.testing.expectEqualSlices(Rgba, initial, try frame(game, 513, 289));
}

test "the first moving frame matches the same pose with normal hull occlusion" {
    const game = sim.bh_sim_open(0.6) orelse return error.MetalUnavailable;
    defer sim.bh_sim_close(game);
    _ = try frame(game, 513, 289);
    press(game, "t");
    try expect(sim.bh_sim_advance(game, 0.0125));
    const launch = digest(try frame(game, 513, 289));
    press(game, "v");
    _ = try frame(game, 513, 289);
    press(game, "v");
    try std.testing.expectEqual(launch, digest(try frame(game, 513, 289)));
}

test "station instance tracing resumes after a lone-hull flight" {
    const game = sim.bh_sim_open(0.6) orelse return error.MetalUnavailable;
    defer sim.bh_sim_close(game);
    const mouth = game.state;
    const w = 513;
    const h = 289;
    try expect(mouth.params(w, h, 0).station_range < 0);
    const launch = digest(try frame(game, w, h));
    press(game, "t");
    try expect(sim.bh_sim_advance(game, 26));
    const dock = game.state;
    const time = game.time;
    try expect(dock.params(w, h, time).station_range >= 0);
    const arrival = digest(try frame(game, w, h));

    game.state = mouth;
    game.time = 0;
    try std.testing.expectEqual(launch, digest(try frame(game, w, h)));
    game.state = dock;
    game.time = time;
    try std.testing.expectEqual(arrival, digest(try frame(game, w, h)));
}

test "same hull panel changes from red to blue during infall" {
    const game = sim.bh_sim_open(0) orelse return error.MetalUnavailable;
    defer sim.bh_sim_close(game);
    game.state = .{};
    press(game, "fv");
    game.state.yaw = -0.18;
    game.state.elevation = 0.12;
    game.time = 35;
    for ([_]f64{ 10, 1.6 }) |radius| {
        game.state.radius = radius;
        const pixels = try frame(game, 960, 540);
        // 九个像素始终落在同一块环舱钛合金板上；盘面角度会改变亮度，用红蓝比检验颜色。
        var red: u32 = 0;
        var blue: u32 = 0;
        for (397..400) |y| for (594..597) |x| {
            const pixel = pixels[y * 960 + x];
            red += pixel[0];
            blue += pixel[2];
        };
        try expect(@min(red, blue) >= 16 * 9);
        try expect(if (radius == 10) 6 * red > 7 * blue else 2 * blue > 3 * red);
    }
}

test "destination disc evolves at fixed pose and restores when revisiting it" {
    const game = sim.bh_sim_open(0) orelse return error.MetalUnavailable;
    defer sim.bh_sim_close(game);
    game.state.transit = 1;
    const initial = try std.testing.allocator.dupe(Rgba, try frame(game, 960, 540));
    defer std.testing.allocator.free(initial);
    game.time = 35;
    const later = try frame(game, 960, 540);
    var changed: usize = 0;
    for (540 / 4..2 * 540 / 5) |y| for (960 / 3..960 / 2) |x| {
        const i = y * 960 + x;
        changed += @intFromBool(@abs(@as(i32, initial[i][0]) - later[i][0]) > 3);
    };
    try expect(changed >= 250);
    game.time = 0;
    press(game, "d");
    try expect(!std.mem.eql(Rgba, initial, try frame(game, 960, 540)));
    press(game, "a");
    game.state.transit = 0.85;
    try expect(!std.mem.eql(Rgba, initial, try frame(game, 960, 540)));
    game.state.transit = 1;
    try std.testing.expectEqualSlices(Rgba, initial, try frame(game, 960, 540));
}

test "4K exposure and paused camera changes reproduce fresh Metal frames" {
    const game = sim.bh_sim_open(0) orelse return error.MetalUnavailable;
    defer sim.bh_sim_close(game);
    const w = 3840;
    const h = 2160;
    var mouth = State{};
    mouth.enter_mouth();
    for ([_]State{ .{}, mouth }) |scene| {
        game.state = scene;
        const original = digest(try frame(game, w, h));
        press(game, "]");
        const exposed = digest(try frame(game, w, h));
        try expect(!std.meta.eql(exposed, original));
        press(game, "[");
        try std.testing.expectEqual(original, digest(try frame(game, w, h)));
        press(game, "]a");
        try expect(!std.meta.eql(exposed, digest(try frame(game, w, h))));
        game.state.yaw = scene.yaw;
        try std.testing.expectEqual(exposed, digest(try frame(game, w, h)));
    }

    game.state = .{};
    press(game, "f");
    _ = sim.bh_sim_advance(game, 2);
    press(game, "i");
    const falling = game.state;
    game.time = 0;
    for ([_]State{ mouth, falling }) |scene| {
        game.state = scene;
        press(game, " ");
        const before = digest(try frame(game, w, h));
        press(game, "dw+v");
        var modes: [5][32]u8 = undefined;
        const count: usize = if (scene.radius > 0) modes.len else 1;
        for (0..count) |i| {
            if (i > 0) press(game, "i");
            modes[i] = digest(try frame(game, w, h));
            try expect(!std.meta.eql(modes[i], before));
            for (modes[0..i]) |previous| try expect(!std.meta.eql(previous, modes[i]));
            const fresh = sim.bh_sim_open(0) orelse return error.MetalUnavailable;
            defer sim.bh_sim_close(fresh);
            fresh.state = game.state;
            try std.testing.expectEqual(modes[i], digest(try frame(fresh, w, h)));
        }
        if (count == modes.len) {
            press(game, "i");
            try expect(game.state.paused);
            try std.testing.expectEqual(modes[0], digest(try frame(game, w, h)));
        }
    }
}

test "艇面辐照度由共动光场给出，暂停时调整曝光和相机保持热状态" {
    const game = sim.bh_sim_open(0.6) orelse return error.MetalUnavailable;
    defer sim.bh_sim_close(game);
    _ = try frame(game, 128, 72);
    const flux = game.state.incident_flux;
    try expect(flux[0] > 0 and flux[1] > 0);
    press(game, "]dv");
    _ = try frame(game, 128, 72);
    try std.testing.expectEqual(flux, game.state.incident_flux);
    const panels = game.state.panels;
    _ = sim.bh_sim_advance(game, 10);
    try std.testing.expectEqual(panels, game.state.panels);
    press(game, "t");
    _ = sim.bh_sim_advance(game, 4);
    _ = try frame(game, 128, 72);
    try expect(!std.meta.eql(flux, game.state.incident_flux));
    try expect(game.state.panels[0].opening() > panels[0].opening());
}
