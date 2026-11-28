const std = @import("std");
const builtin = @import("builtin");
const simulation = @import("src/simulation.zig");
const terminal = @import("src/zig_terminal.zig");
const analytic = @import("src/optics_kerrz.zig");
const numeric = @import("src/optics_zigularity.zig");

const help =
    \\用法：blackhole [-width 3840] [-spin 0.6]
    \\  -width   渲染长边像素上限（64–4096）
    \\  -spin    无量纲自旋（−0.998 至 +0.998）
    \\  --trace 自旋 倾角度数 α β    从无穷远追踪 Kerr 光线（α、β 单位为 M）
    \\  --trace-local 自旋 倾角度数 半径 右分量 上分量    从有限半径向内追踪（半径单位为 M）
    \\
++ (if (builtin.os.tag == .macos)
    \\  --game-window   在单独的不透明 Ghostty 窗口中运行
    \\T 穿越或返航，O 环绕虫洞，B 飞向虫洞，G 飞向黑洞，E 对接，V 切换远近景，R 黑洞全景，空格暂停，Q 退出。
    \\虫洞航线使用假设的静态度规。黑洞和虫洞分别追踪光线，未求解两者的共同引力场。
    \\
else
    \\WASD 调整视角，J/K 调节自旋，0 切换至无自旋，R 重置全景，空格暂停，Q 退出。
    \\
);

fn printRay(name: []const u8, ray: anytype) !void {
    var buffer: [250]u8 = undefined;
    const out = std.fs.File.stdout();
    try out.writeAll(try std.fmt.bufPrint(&buffer, "{s}  {s}", .{ name, if (ray.captured) "落入视界" else "逃至无穷远" }));
    for (ray.crossings, 1..) |value, index| {
        if (value) |r| {
            try out.writeAll(try std.fmt.bufPrint(&buffer, "  第{d}次过赤道 {d:.7} M", .{ index, r }));
        } else try out.writeAll(try std.fmt.bufPrint(&buffer, "  第{d}次过赤道 无", .{index}));
    }
    try out.writeAll("\n");
}

fn reportRay(name: []const u8, result: anytype) !bool {
    const ray = result catch |err| {
        const reason: anyerror = err;
        const critical = reason == error.CriticalOrbit or reason == error.CriticalRay;
        const message = if (critical) "临界轨道，无法稳定区分捕获与逃逸" else "该方向的求解未收敛";
        std.debug.print("{s}  {s}\n", .{ name, message });
        return critical;
    };
    try printRay(name, ray);
    return true;
}

fn trace(args: []const [*:0]const u8, local: bool) !bool {
    if (args.len != @as(usize, if (local) 5 else 4)) return error.InvalidArguments;
    var v: [5]f64 = undefined;
    for (args, v[0..args.len]) |arg, *value| {
        value.* = try std.fmt.parseFloat(f64, std.mem.span(arg));
        if (!std.math.isFinite(value.*)) return error.InvalidArguments;
    }
    if (@abs(v[0]) > 0.998 or !(v[1] > 0 and v[1] < 180)) return error.InvalidArguments;
    if (local and (v[2] <= 1 + @sqrt(1 - v[0] * v[0]) or v[3] * v[3] + v[4] * v[4] >= 1)) return error.InvalidArguments;
    const theta = std.math.degreesToRadians(v[1]);
    const n = try reportRay("Zigularity", if (local) numeric.traceFinite(v[0], v[2], theta, v[3], v[4]) else numeric.trace(v[0], theta, v[2], v[3]));
    const k = try reportRay("kerrz", if (local) analytic.traceFinite(v[0], v[2], theta, v[3], v[4]) else analytic.trace(v[0], theta, v[2], v[3]));
    return n and k;
}

fn gameWindowArgs(alloc: std.mem.Allocator, executable: []const u8, cwd: []const u8, width: i32, spin: f64) ![16][]const u8 {
    return .{
        "/usr/bin/open",
        "-n",
        "-W",
        "-b",
        "com.mitchellh.ghostty",
        "--args",
        "--initial-window=true",
        "--maximize=true",
        "--background-opacity=1",
        "--background-blur=false",
        "--wait-after-command=false",
        try std.fmt.allocPrint(alloc, "--working-directory={s}", .{cwd}),
        "-e",
        executable,
        try std.fmt.allocPrint(alloc, "-width={d}", .{width}),
        try std.fmt.allocPrint(alloc, "-spin={d}", .{spin}),
    };
}

fn launchGameWindow(width: i32, spin: f64) !noreturn {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const alloc = arena.allocator();
    const exe = try std.fs.selfExePathAlloc(alloc);
    const cwd = try std.process.getCwdAlloc(alloc);
    const argv = try gameWindowArgs(alloc, exe, cwd, width, spin);
    return std.process.execv(alloc, &argv);
}

test "game window keeps executable and working directory in separate launch arguments" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const exe = "/Applications/星槎 $(x)/blackhole";
    const argv = try gameWindowArgs(arena.allocator(), exe, "/tmp/游戏 space", 3554, -0.9);
    const forwarded = [_][]const u8{ "--working-directory=/tmp/游戏 space", "-e", exe, "-width=3554", "-spin=-0.9" };
    try std.testing.expectEqualDeep(forwarded, argv[argv.len - forwarded.len ..].*);
}

fn run(args: []const [*:0]const u8) u8 {
    const first = if (args.len > 0) std.mem.span(args[0]) else "";
    const local = std.mem.eql(u8, first, "--trace-local");
    if (local or std.mem.eql(u8, first, "--trace")) {
        const ok = trace(args[1..], local) catch {
            std.debug.print("光线参数或输出无效，请用 --help 查看参数。\n", .{});
            return 2;
        };
        return if (ok) 0 else 1;
    }
    var game_window = false;
    var width: i32 = 3840;
    var spin: f64 = 0.6;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = std.mem.span(args[i]);
        for ([_][]const u8{ "-h", "--help", "-help" }) |option| if (std.mem.eql(u8, arg, option)) {
            std.fs.File.stdout().writeAll(help) catch return 1;
            return 0;
        };
        if (builtin.os.tag == .macos and std.mem.eql(u8, arg, "--game-window")) {
            game_window = true;
            continue;
        }
        const stripped = if (std.mem.startsWith(u8, arg, "--")) arg[2..] else if (std.mem.startsWith(u8, arg, "-")) arg[1..] else "";
        const eq = std.mem.indexOfScalar(u8, stripped, '=');
        const key = stripped[0 .. eq orelse stripped.len];
        const is_width = std.mem.eql(u8, key, "width");
        if (!is_width and !std.mem.eql(u8, key, "spin")) {
            std.debug.print("未知参数 {s}\n{s}", .{ arg, help });
            return 2;
        }
        const value = if (eq) |pos| stripped[pos + 1 ..] else blk: {
            i += 1;
            if (i == args.len) {
                std.debug.print("{s} 缺少参数值\n{s}", .{ arg, help });
                return 2;
            }
            break :blk std.mem.span(args[i]);
        };
        if (is_width) {
            width = std.fmt.parseInt(i32, value, 10) catch 0;
            if (width < 64 or width > 4096) {
                std.debug.print("渲染宽度（-width）范围为 64 至 4096 像素\n", .{});
                return 2;
            }
        } else {
            spin = std.fmt.parseFloat(f64, value) catch std.math.nan(f64);
            if (!(@abs(spin) <= 0.998)) {
                std.debug.print("自旋（-spin）范围为 −0.998 至 +0.998\n", .{});
                return 2;
            }
        }
    }
    if (builtin.os.tag == .macos and game_window) launchGameWindow(width, spin) catch |err| {
        std.debug.print("无法启动 Ghostty 游戏窗口：{s}\n", .{@errorName(err)});
        return 1;
    };
    return @intCast(terminal.live(width, spin));
}

comptime {
    if (builtin.os.tag == .macos) _ = @import("src/destination_optics.zig").kerrDiskCone;
    _ = simulation.bh_sim_open;
    _ = simulation.bh_sim_render;
    _ = simulation.bh_sim_close;
    _ = simulation.bh_sim_input;
    _ = simulation.bh_sim_advance;
    _ = simulation.bh_sim_flags;
    _ = simulation.bh_sim_probe;
    _ = simulation.bh_sim_labels;
}

comptime {
    if (!@import("builtin").is_test) @export(&gameMain, .{ .name = "main" });
}

fn gameMain(argc: c_int, argv: [*]const [*:0]const u8) callconv(.c) c_int {
    return run(argv[1..@intCast(argc)]);
}

test {
    _ = @import("src/optics_parity.zig");
    if (builtin.os.tag == .macos) _ = @import("src/render_regression.zig");
    if (builtin.os.tag == .linux) {
        _ = @import("src/cpu.zig");
        _ = @import("src/cpu_texture.zig");
    }
    _ = @import("src/ray_probe.zig");
    _ = numeric;
    _ = analytic;
    _ = terminal;
    _ = @import("src/ship.zig");
    _ = @import("src/flight_model.zig");
    _ = @import("src/state.zig");
}
