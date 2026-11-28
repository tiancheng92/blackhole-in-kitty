const std = @import("std");
const math = std.math;
const model = @import("flight_model.zig");
const Params = @import("params.zig").Params;

fn narrow(x: f64) f32 {
    return @floatCast(x);
}

fn sign(x: anytype) []const u8 {
    return if (math.signbit(x)) "" else "+";
}

// 状态栏只包含 ASCII 和双列汉字。始终在完整字符处截断。
pub fn fitColumns(bytes: []const u8, columns: i32) []const u8 {
    var left = columns;
    var at: usize = 0;
    while (at < bytes.len) {
        const ch = bytes[at];
        const width: i32 = if (ch < 128) 1 else 2;
        if (left < width) break;
        left -= width;
        at += std.unicode.utf8ByteSequenceLength(ch) catch unreachable;
    }
    return bytes[0..at];
}

fn trimColumns(text: *std.ArrayList(u8), columns: i32) void {
    text.shrinkRetainingCapacity(fitColumns(text.items, columns).len);
}

pub const Hud = struct {
    header: std.ArrayList(u8) = .empty,
    footer: std.ArrayList(u8) = .empty,

    pub fn deinit(self: *Hud) void {
        self.header.deinit(std.heap.c_allocator);
        self.footer.deinit(std.heap.c_allocator);
    }

    pub fn update(self: *Hud, s: anytype, cols: i32, w: i32, h: i32, top: i32) !void {
        const alloc = std.heap.c_allocator;
        self.header.clearRetainingCapacity();
        self.footer.clearRetainingCapacity();
        if (top == 0) return;
        const status = if (s.paused) " 已暂停" else "";
        if (s.radius > 0) {
            const region = if (s.radius == model.END_RADIUS) "航程结束" else if (s.radius <= 2) "视界内" else "视界外";
            const shadow = [_][]const u8{ "全部盘像", "主像", "次级像", "高阶像", "主像与次级像" };
            try self.header.print(alloc, " 星槎{s}  {s}  半径 {d:.3} M  阴影 {s}  曝光 {s}{d:.2} EV  {d}x{d}", .{ status, region, s.radius, shadow[@intCast(s.shadow_image)], sign(s.ev), s.ev, w, h });
        } else if (s.wormhole) {
            const p = s.params(w, h, 0);
            const stage = switch (s.phase) {
                .AtMouth => "土星侧入口  T 穿越  O 环绕虫洞",
                .AtStation => if (s.can_dock()) "黑洞侧停泊  E 对接  O 环绕虫洞  B 飞向虫洞  G 飞向黑洞  T 返航" else "黑洞侧悬停  O 环绕虫洞  B 飞向虫洞  G 飞向黑洞  T 返航",
                .Aligning => if (s.dock >= 0.60) "转速已同步  正在靠拢" else "正在同步转速",
                .Latched => "已对接  O 环绕虫洞  B 飞向虫洞  G 飞向黑洞  T 脱离返航",
                .Releasing => "正在脱离",
                .TurnForReturn => "正在转向返航",
                .FlyingToWormhole => if (s.returning) "正在返航，飞向虫洞入口" else "正在飞向虫洞入口",
                .AtWormhole => "虫洞喉口悬停  O 环绕虫洞  T 穿越返航  G 飞向黑洞",
                .FlyingToBlackHole => "正在巡航逼近黑洞",
                .AtBlackHole => "黑洞近轨悬停  O 环绕虫洞  B 飞向虫洞  F 坠入视界  T 返航",
                .BrakingToHover => "正在减速，准备执行下一指令",
                .OrbitHover => if (s.orbit_side > 0) "土星侧轨道悬停  T 切入穿越  O 继续环绕" else "黑洞侧轨道悬停  T 返航  G 飞向黑洞  B 飞向虫洞  O 继续环绕",
                .OrbitingWormhole => if (s.orbit_side > 0) "土星侧环绕虫洞巡航  T 切入穿越  O 悬停" else "黑洞侧环绕虫洞巡航  T 切入返航  G 飞向黑洞  O 悬停",
                .InTransit => if (s.returning) "返航" else "去程",
            };
            const g = p.acceleration_g;
            const speed = @sqrt(p.beta * p.beta + p.tangent_beta * p.tangent_beta + p.latitude_beta * p.latitude_beta);
            const proper = @sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
            const work = p.beta * g[0] + p.tangent_beta * g[1] + p.latitude_beta * g[2];
            const burn: []const u8 = switch (s.phase) {
                .InTransit, .FlyingToWormhole, .FlyingToBlackHole, .OrbitingWormhole => if (proper < 1e-4) "（滑行）" else if (speed > 0 and @abs(work) < 1e-3 * proper * speed) "（法向推进）" else if (work < 0) "（制动）" else "（推进）",
                else => "",
            };
            try self.header.print(alloc, " 星槎{s}  {s}{s}  l/a {s}{d:.2}  距黑洞 {d:.0} M  {d}x{d}  {d:.2} km/s  {d:.2} g", .{ status, stage, burn, sign(p.radial), p.radial, p.kerr_observer, w, h, speed * 299792.458, proper });
        } else {
            try self.header.print(alloc, " 黑洞全景{s}  自旋 {s}{d:.3}  最内稳定圆轨道 {d:.2} M  倾角 {d:.1} 度  曝光 {s}{d:.2} EV  {d}x{d}", .{ status, sign(s.spin), s.spin, model.isco(s.spin), 90.0 - math.radiansToDegrees(s.elevation), sign(s.ev), s.ev, w, h });
        }
        try self.footer.print(alloc, " Q 退出  空格{s}  M 拖拽{s}  ", .{ if (s.paused) "继续" else "暂停", if (s.drag_enabled) "开" else "关" });
        if (@import("builtin").os.tag == .macos) {
            try self.footer.appendSlice(alloc, "T 穿越  ");
            if (s.radius == 0) try self.footer.appendSlice(alloc, "O 环绕虫洞  ");
            const near_orbit = s.orbit_side >= 0 and (s.phase == .OrbitingWormhole or s.phase == .OrbitHover or s.phase == .BrakingToHover);
            if (s.wormhole and s.phase != .AtMouth and s.phase != .InTransit and !near_orbit)
                try self.footer.appendSlice(alloc, "B 飞向虫洞  G 飞向黑洞  ");
            if (!s.wormhole or s.phase == .Latched or s.phase == .AtBlackHole) try self.footer.appendSlice(alloc, "F 坠入  ");
            if (s.wormhole or s.radius > 0) try self.footer.appendSlice(alloc, "V 远近景  ");
            if (s.radius > 0) try self.footer.appendSlice(alloc, "I 盘像阴影  ");
        }
        try self.footer.appendSlice(alloc, "WASD 转动视角  +/- 缩放  [] 曝光  R 黑洞全景");
        if (!s.wormhole and s.radius == 0) try self.footer.appendSlice(alloc, "  J/K 自旋  0 归零");
        trimColumns(&self.header, cols);
        trimColumns(&self.footer, cols);
    }
};

fn blendDeparture(s: anytype, p: *Params, target: f32, fraction: f64) void {
    if (fraction < 1) p.course = narrow(model.mix(s.departure.course, p.course, fraction));
    p.gap = narrow(model.mix(s.departure.gap, p.gap, fraction));
    const old = s.departure.station_range;
    // 隐藏空间站前，先使它平滑离开可见范围。
    p.station_range = if (fraction == 0) old else if (fraction >= 1 or (old < 0 and target < 0)) target else narrow(model.mix(if (old >= 0) old else 10000, if (target >= 0) target else 10000, fraction));
}

fn orient(s: anytype, p: *Params, g: [3]f64, heading: f64, pitch: f64) void {
    p.heading = narrow(heading);
    p.pitch = narrow(pitch);
    p.yaw = narrow(s.yaw + heading + 0.07);
    p.se = narrow(@sin(s.elevation + pitch - 0.18));
    p.ce = narrow(@cos(s.elevation + pitch - 0.18));
    p.thrust_g = narrow(-g[0] * @cos(heading) * @cos(pitch) + g[1] * @sin(heading) * @cos(pitch) + g[2] * @sin(pitch));
}

pub fn params(s: anytype, w: i32, h: i32, t: f64) Params {
    const o = s.observer();
    const berth = model.berth();
    var p: Params = .{
        .width = w,
        .height = h,
        .scale = narrow(s.span / @min(@as(f64, @floatFromInt(h)), @as(f64, @floatFromInt(w)) * 0.65)),
        .se = narrow(@sin(s.elevation)),
        .ce = narrow(@cos(s.elevation)),
        .sr = narrow(@sin(s.roll)),
        .cr = narrow(@cos(s.roll)),
        .yaw = narrow(s.yaw),
        .spin = narrow(s.spin),
        .isco = narrow(model.isco(s.spin)),
        .time = narrow(t),
        .solar_days = narrow(s.coordinate_seconds / 86400),
        .louver_open = .{ narrow(s.panels[0].opening()), narrow(s.panels[1].opening()) },
        .gain = narrow(@exp2(s.ev)),
        .radial = narrow(o.l),
        .beta = narrow(o.beta_r()),
        .tangent_beta = narrow(-o.speed * o.tangent),
        .observer_angle = narrow(o.angle),
        .course = if (s.returning) 1 else -1,
        .thrust_g = narrow(o.thrust),
        .rate_level = narrow(@abs(o.beta_r()) / model.PEAK_BETA),
        .wormhole = @intFromBool(s.wormhole),
        .radius = narrow(s.radius),
        .close_view = @intFromBool(s.close_view),
        .shadow_image = s.shadow_image,
        .ring_angle = narrow(0.021 * t),
        .berth_heading = narrow(berth[0]),
        .berth_pitch = narrow(berth[1]),
    };
    if (s.radius > 0) {
        p.rate_level = narrow(@sqrt(model.END_RADIUS / s.radius));
        p.thrust_g = 0;
    }
    if (!s.wormhole) return p;

    const motion = s.motion();
    const position = motion.position();
    const v, const g = motion.local();
    const range, const direction = position.station();
    const station_range: f32 = if (s.on_station_bearing()) range else -1;
    p.station_direction = direction;
    p.radial = narrow(position.l);
    p.observer_angle = narrow(model.wrap(position.angle));
    p.observer_latitude = narrow(position.latitude);
    p.beta = narrow(v[0]);
    p.tangent_beta = narrow(v[1]);
    p.latitude_beta = narrow(v[2]);
    for (0..3) |i| p.acceleration_g[i] = narrow(g[i]);
    p.rate_level = narrow(@min(1, math.hypot(math.hypot(v[0], v[1]), v[2]) / model.PEAK_BETA));
    if (@abs(v[0]) > 1e-14 or @abs(v[1]) > 1e-14 or @abs(v[2]) > 1e-14)
        p.shutter_time = narrow(s.playback_rate() / (model.THROAT_LIGHT_SECONDS * 48));
    const target, const dist, const lat, const az = position.destination();
    p.dest_x = narrow(target[0]);
    p.dest_y = narrow(target[1]);
    p.dest_z = narrow(target[2]);
    p.kerr_observer = narrow(dist);
    p.disk_latitude = narrow(lat);
    p.disk_azimuth = narrow(az);
    const ring_angle = narrow(model.wrap(s.station_time * model.STATION_RATE));
    const departure = [2]f64{ s.departure.heading, s.departure.pitch };

    switch (s.phase) {
        .BrakingToHover, .OrbitHover => {
            p.course = s.departure.course;
            p.gap = s.departure.gap;
            p.boat_angle = s.departure.boat_angle;
            p.station_range = station_range;
            if (s.phase == .BrakingToHover) blendDeparture(s, &p, station_range, model.smooth(s.leg_progress));
            p.ring_angle = ring_angle;
            orient(s, &p, g, departure[0], departure[1]);
        },
        .OrbitingWormhole => {
            const blend = model.smooth(s.orbit_entry);
            p.course = if (s.orbit_side > 0) -1 else 1;
            p.ring_angle = ring_angle;
            p.boat_angle = narrow(model.mix(s.departure.boat_angle, -@as(f64, @floatFromInt(s.orbit_side)) * 0.48, blend));
            const slew = model.smooth(math.clamp(s.orbit_entry / 0.38, 0, 1));
            const goal: f64 = if (s.orbit_side > 0) math.pi * 0.5 - 0.42 else math.pi * 0.5 + 0.42;
            p.gap = 1;
            blendDeparture(s, &p, station_range, blend);
            orient(s, &p, g, departure[0] + model.wrap(goal - departure[0]) * slew, model.mix(departure[1], 0, slew));
        },
        .FlyingToWormhole, .AtWormhole, .FlyingToBlackHole, .AtBlackHole => {
            const toward = s.phase == .FlyingToWormhole or s.phase == .AtWormhole;
            p.course = if (toward) 1 else -1;
            p.ring_angle = ring_angle;
            const moving = s.phase == .FlyingToWormhole or s.phase == .FlyingToBlackHole;
            const slew = if (moving) model.smooth(math.clamp(s.leg_progress / 0.18, 0, 1)) else 1;
            const goal: [2]f64 = if (toward)
                .{ math.asin(model.IMPACT / model.voyage_radius(position.l)) + math.pi, 0 }
            else
                model.destination_bearing(position.l, position.angle, position.latitude, target);
            p.boat_angle = narrow((1 - slew) * @as(f64, s.departure.boat_angle));
            var anchor = goal[0];
            if (slew < 1 and !toward) {
                const start = s.curve.at(0).position();
                anchor = model.destination_bearing(start.l, start.angle, start.latitude, start.destination()[0])[0];
            }
            const aim = model.slew_attitude(departure, anchor, goal, slew);
            p.gap = 1;
            blendDeparture(s, &p, station_range, slew);
            orient(s, &p, g, aim[0], aim[1]);
        },
        else => {
            const gap, const distance, const ring, const boat = s.ship_pose(o.berth_fraction);
            p.gap = narrow(gap);
            p.station_range = if (s.on_station_bearing()) narrow(distance) else -1;
            p.ring_angle = narrow(ring);
            p.boat_angle = narrow(boat);
            var aim: [2]f64 = .{ math.asin(o.tangent), 0 };
            if (s.returning) {
                const depart = if (s.phase == .TurnForReturn)
                    model.smooth(math.clamp(s.turn_elapsed / model.RETURN_TURN_SECONDS, 0, 1))
                else
                    1;
                aim = model.slew_attitude(departure, aim[0] + math.pi, .{ aim[0] + math.pi, 0 }, depart);
                aim[0] -= math.pi * model.exit_slew(o.l);
            } else {
                const turn = model.exit_slew(-o.l);
                if (turn > 0) {
                    // 以实际航线终点为固定目标，避免视线掠过天顶时发生翻滚。
                    var final = berth;
                    if (s.orbit_azimuth_offset != 0) {
                        const end = model.FlightPosition.equatorial(-6, 2 * model.half_route.angle + s.orbit_azimuth_offset);
                        final = model.destination_bearing(end.l, end.angle, end.latitude, end.destination()[0]);
                    }
                    const entry = math.asin(model.IMPACT / model.voyage_radius(model.NECK_HALF + 0.30));
                    aim = .{ model.mix(aim[0], entry + model.wrap(final[0] - entry), turn), final[1] * turn };
                }
            }
            if (s.joining_route) {
                const slew = model.smooth(math.clamp(s.transit * model.TRANSIT_SECONDS / model.ORBIT_ENTRY_SECONDS, 0, 1));
                aim = model.slew_attitude(departure, aim[0], aim, slew);
                p.boat_angle = narrow(model.mix(s.departure.boat_angle, p.boat_angle, slew));
                blendDeparture(s, &p, p.station_range, slew);
            }
            orient(s, &p, g, aim[0], aim[1]);
        },
    }
    return p;
}

test "HUD clips whole Chinese characters at the terminal width" {
    var text: std.ArrayList(u8) = .empty;
    defer text.deinit(std.testing.allocator);
    const label = "T 穿越";
    const expected = [_][]const u8{ "", "T", "T ", "T ", "T 穿", "T 穿", label };
    for (expected, 0..) |value, columns| {
        text.clearRetainingCapacity();
        try text.appendSlice(std.testing.allocator, label);
        trimColumns(&text, @intCast(columns));
        try std.testing.expectEqualStrings(value, text.items);
    }
}
