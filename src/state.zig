const std = @import("std");
const model = @import("flight_model.zig");
const view = @import("flight_view.zig");
const input = @import("zig_term/input.zig");
const Params = @import("params.zig").Params;
const Position = model.FlightPosition;
const Curve = model.FlightCurve;
const Motion = model.Motion;
const pi = std.math.pi;

pub const Phase = enum {
    AtMouth,
    InTransit,
    AtStation,
    Aligning,
    Latched,
    Releasing,
    TurnForReturn,
    FlyingToWormhole,
    AtWormhole,
    FlyingToBlackHole,
    AtBlackHole,
    OrbitingWormhole,
    OrbitHover,
    BrakingToHover,
};

pub const State = struct {
    yaw: f64 = 0.27,
    elevation: f64 = 4.0 * pi / 180.0,
    span: f64 = 36,
    roll: f64 = -0.115,
    spin: f64 = 0,
    ev: f64 = 0,
    home_spin: f64 = 0,
    transit: f64 = 0,
    radius: f64 = 0,
    wormhole: bool = false,
    returning: bool = false,
    close_view: bool = false,
    paused: bool = false,
    hide: bool = false,
    drag: bool = false,
    drag_enabled: bool = false,
    x: i32 = 0,
    y: i32 = 0,
    shadow_image: i32 = 0,
    phase: Phase = .AtMouth,
    dock: f64 = 0,
    station_time: f64 = 0,
    coordinate_seconds: f64 = 0,
    proper_seconds: f64 = 0,
    panels: [2]@import("thermal.zig").Panel = .{ .{}, .{} },
    incident_flux: [2]f32 = .{ 0, 0 },
    orbit_side: i32 = 0,
    orbit_entry: f64 = 0,
    orbit_angle: f64 = 0,
    phase_offset: f64 = 0,
    spin_start: f64 = 0,
    turn_elapsed: f64 = 0,
    leg_progress: f64 = 0,
    curve: Curve = std.mem.zeroes(Curve),
    departure: Params = .{},
    route_start_arc: ?f64 = null,
    orbit_elapsed: f64 = 0,
    brake_source: Phase = .OrbitHover,
    brake_origin: f64 = 0,
    brake_seconds: f64 = 0,
    after_brake: Phase = .OrbitHover,
    orbit_camera_delta: [2]f64 = .{ 0, 0 },
    joining_route: bool = false,
    after_release: Phase = .TurnForReturn,
    orbit_azimuth_offset: f64 = 0,

    pub fn params(s: *const State, w: i32, h: i32, t: f64) Params {
        return view.params(s, w, h, t);
    }

    pub fn enter_mouth(s: *State) void {
        s.wormhole = true;
        s.returning = false;
        s.radius = 0;
        s.phase = .AtMouth;
        s.transit = 0;
        s.dock = 0;
        s.station_time = 0;
        s.coordinate_seconds = 0;
        s.proper_seconds = 0;
        s.panels = .{ .{}, .{} };
        s.incident_flux = .{ 0, 0 };
        s.joining_route = false;
        s.route_start_arc = null;
        s.orbit_side = 0;
        s.orbit_entry = 0;
        s.orbit_angle = 0;
        s.orbit_azimuth_offset = 0;
        s.leg_progress = 0;
        s.yaw = 0.055;
        s.elevation = 0.035;
    }

    pub fn observer(s: *const State) model.Observer {
        return model.observer(s.transit, s.returning, s.route_start_arc);
    }

    pub fn motion(s: *const State) Motion {
        return switch (s.phase) {
            .OrbitingWormhole => model.orbit_motion(s.curve, s.orbit_elapsed),
            .BrakingToHover => blk: {
                const u = s.leg_progress;
                const elapsed = s.brake_seconds * (u - u * u * u + 0.5 * u * u * u * u);
                const rate = 1 - model.smooth(u);
                const accel = -6 * u * (1 - u) / s.brake_seconds;
                const t = s.brake_origin + elapsed;
                var m = if (s.brake_source == .OrbitingWormhole) model.orbit_motion(s.curve, t) else s.curve.at(t / s.curve.seconds);
                for (0..3) |i| {
                    m.a[i] = m.a[i] * rate * rate + m.v[i] * accel;
                    m.v[i] *= rate;
                }
                break :blk m;
            },
            .FlyingToBlackHole, .FlyingToWormhole, .OrbitHover, .AtBlackHole, .AtWormhole => s.curve.at(s.leg_progress),
            else => model.route_motion(s.observer(), s.orbit_azimuth_offset),
        };
    }

    pub fn playback_rate(s: *const State) f64 {
        return switch (s.phase) {
            .InTransit => blk: {
                const x = 2 * s.transit - 1;
                break :blk model.FLIGHT_CLOCK_RATE * (model.CENTER_CLOCK_RATE + 3 * (1 - model.CENTER_CLOCK_RATE) * x * x);
            },
            .FlyingToBlackHole, .FlyingToWormhole => s.curve.seconds / model.CRUISE_SECONDS,
            .OrbitingWormhole => if (s.orbit_entry < 1) (s.curve.seconds + model.orbit_spin_seconds()) / model.ORBIT_ENTRY_SECONDS else model.FLIGHT_CLOCK_RATE,
            .BrakingToHover => s.brake_seconds / model.ORBIT_ENTRY_SECONDS,
            else => model.FLIGHT_CLOCK_RATE,
        };
    }

    fn beginOrbit(s: *State) void {
        s.departure = s.params(640, 360, 0);
        const start = s.motion();
        s.orbit_side = if (start.q[0] >= 0) 1 else -1;
        const l = @as(f64, @floatFromInt(s.orbit_side)) * model.WORMHOLE_ORBIT_L;
        s.curve = Curve.transfer(start.position(), Position.equatorial(l, start.q[1]), false);
        s.orbit_elapsed = 0;
        s.orbit_angle = start.q[1];
        s.orbit_entry = 0;
        const target: f64 = if (s.orbit_side > 0) -0.70 else 0.56;
        s.orbit_camera_delta = if (s.phase == .OrbitHover) .{ 0, 0 } else .{ model.wrap(target - s.yaw), 0.13 - s.elevation };
        s.paused = false;
        s.phase = .OrbitingWormhole;
    }

    fn isOrbit(s: *const State) bool {
        return s.phase == .OrbitingWormhole or s.phase == .OrbitHover or s.phase == .BrakingToHover;
    }

    fn beginLeg(s: *State, target: Phase) void {
        s.departure = s.params(640, 360, 0);
        const pos = s.motion().position();
        if (s.isOrbit()) s.orbit_azimuth_offset = model.wrap(pos.angle - 2 * model.ROUTE[model.ROUTE_INTERVALS].angle);
        const end = if (target == .FlyingToBlackHole) blk: {
            var point = pos.world();
            const delta = pos.blackhole_direction();
            const distance = std.math.hypot(std.math.hypot(delta[0], delta[1]), delta[2]);
            for (&point, delta) |*v, d| v.* += d * (1 - 52 / distance);
            break :blk Position.from_world(point);
        } else blk: {
            const t = model.transit_for_l(model.WORMHOLE_HOVER_L, true);
            const o = model.observer(t, true, null);
            break :blk Position.equatorial(model.WORMHOLE_HOVER_L, o.angle + s.orbit_azimuth_offset);
        };
        s.curve = Curve.transfer(pos, end, target == .FlyingToBlackHole);
        s.leg_progress = 0;
        s.paused = false;
        s.phase = target;
        s.returning = false;
    }

    fn depart(s: *State, next: Phase) void {
        switch (s.phase) {
            .FlyingToBlackHole, .FlyingToWormhole, .OrbitingWormhole, .BrakingToHover => s.brakeThen(next),
            .Aligning, .Latched => {
                if (s.phase == .Latched) {
                    s.spin_start = s.station_time;
                    s.phase_offset = model.wrap(s.station_time * model.STATION_RATE);
                }
                s.after_release = next;
                s.phase = .Releasing;
                s.paused = false;
            },
            else => switch (next) {
                .OrbitingWormhole => s.beginOrbit(),
                .TurnForReturn => s.startReturn(),
                else => s.beginLeg(next),
            },
        }
    }

    fn crossFromOrbit(s: *State) void {
        const pos = s.motion().position();
        if (pos.l < -6 or @abs(pos.latitude) > 1e-8) {
            s.beginLeg(.FlyingToWormhole);
            s.returning = true;
        } else s.joinRoute(s.orbit_side < 0);
    }

    fn joinRoute(s: *State, returning: bool) void {
        const pos = s.motion().position();
        s.departure = s.params(640, 360, 0);
        s.returning = returning;
        s.route_start_arc = null;
        s.transit = model.transit_for_l(pos.l, returning);
        const o = s.observer();
        s.route_start_arc = -o.berth_fraction * model.ROUTE[model.ROUTE_INTERVALS].arc;
        s.orbit_azimuth_offset = model.wrap(pos.angle - o.angle);
        s.transit = 0;
        s.joining_route = true;
        s.phase = .InTransit;
        s.paused = false;
    }

    fn brakeThen(s: *State, next: Phase) void {
        s.paused = false;
        s.after_brake = next;
        if (s.phase == .BrakingToHover) return;
        const start = s.motion();
        s.orbit_side = if (start.q[0] >= 0) 1 else -1;
        const v = start.local()[0];
        const speed = @sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        s.departure = s.params(640, 360, 0);
        s.brake_seconds = @max(1.5 * speed * model.LIGHT_SPEED / (0.34 * model.GRAVITY), 1);
        s.brake_source = s.phase;
        s.brake_origin = if (s.phase == .OrbitingWormhole) s.orbit_elapsed else s.leg_progress * s.curve.seconds;
        s.leg_progress = 0;
        s.phase = .BrakingToHover;
        if (speed == 0) s.finishBrake(start.position());
    }

    fn finishBrake(s: *State, pos: Position) void {
        s.curve = Curve.still(pos);
        s.leg_progress = 1;
        s.orbit_angle = pos.angle;
        s.orbit_side = if (pos.l >= 0) 1 else -1;
        s.phase = .OrbitHover;
        switch (s.after_brake) {
            .OrbitHover => {},
            .InTransit => s.crossFromOrbit(),
            else => s.depart(s.after_brake),
        }
    }

    pub fn ship_pose(s: *const State, arrival: f64) struct { f64, f64, f64, f64 } {
        if (arrival <= 0) return .{ 0, -1, 0, 0 };
        const station = model.wrap(s.station_time * model.STATION_RATE);
        const boat = model.smooth(std.math.clamp(s.dock / 0.60, 0, 1)) * (s.phase_offset + model.STATION_RATE * (s.station_time - s.spin_start));
        return .{ 1 - model.smooth(s.dock), @min(9 * (1 / arrival - 1), 10000), station, boat };
    }

    pub fn on_station_bearing(s: *const State) bool {
        return @abs(s.orbit_azimuth_offset) <= 0.05;
    }

    pub fn can_dock(s: *const State) bool {
        return s.wormhole and s.phase == .AtStation and s.on_station_bearing();
    }

    fn startReturn(s: *State) void {
        s.departure = s.params(640, 360, 0);
        s.phase = .TurnForReturn;
        s.returning = true;
        s.transit = 0;
        s.dock = 0;
        s.joining_route = false;
        s.route_start_arc = null;
        s.leg_progress = 0;
        s.turn_elapsed = 0;
    }

    fn durationLeft(s: *const State) f64 {
        return switch (s.phase) {
            .Releasing => s.dock * model.DOCKING_SECONDS,
            .Aligning => (1 - s.dock) * model.DOCKING_SECONDS,
            .TurnForReturn => model.RETURN_TURN_SECONDS - s.turn_elapsed,
            .FlyingToBlackHole, .FlyingToWormhole => (1 - s.leg_progress) * model.CRUISE_SECONDS,
            .BrakingToHover => (1 - s.leg_progress) * model.ORBIT_ENTRY_SECONDS,
            .InTransit => (1 - s.transit) * model.TRANSIT_SECONDS,
            .OrbitingWormhole => if (s.orbit_entry < 1) (1 - s.orbit_entry) * model.ORBIT_ENTRY_SECONDS else std.math.inf(f64),
            else => std.math.inf(f64),
        };
    }

    fn stepInPhase(s: *State, seconds: f64) void {
        switch (s.phase) {
            .Releasing => s.dock = @max(s.dock - seconds / model.DOCKING_SECONDS, 0),
            .Aligning => s.dock = @min(s.dock + seconds / model.DOCKING_SECONDS, 1),
            .TurnForReturn => s.turn_elapsed += seconds,
            .FlyingToBlackHole, .FlyingToWormhole => s.leg_progress = @min(s.leg_progress + seconds / model.CRUISE_SECONDS, 1),
            .BrakingToHover => s.leg_progress = @min(s.leg_progress + seconds / model.ORBIT_ENTRY_SECONDS, 1),
            .InTransit => s.transit = @min(s.transit + seconds / model.TRANSIT_SECONDS, 1),
            .OrbitingWormhole => {
                const prev = s.orbit_entry;
                s.orbit_elapsed += seconds * s.playback_rate();
                s.orbit_entry = @min(prev + seconds / model.ORBIT_ENTRY_SECONDS, 1);
                const ramp = model.smooth(s.orbit_entry) - model.smooth(prev);
                s.yaw = model.wrap(s.yaw + s.orbit_camera_delta[0] * ramp);
                s.elevation += s.orbit_camera_delta[1] * ramp;
                s.orbit_angle = model.orbit_motion(s.curve, s.orbit_elapsed).q[1];
            },
            else => {},
        }
    }

    fn advanceWormhole(s: *State, seconds: f64) void {
        var left = seconds;
        while (left > 0) {
            const remaining = s.durationLeft();
            const step = @min(left, remaining);
            const old = s.*;
            s.stepInPhase(step);
            const coord = if (s.phase == .InTransit) (model.voyage_time(s.transit) - model.voyage_time(old.transit)) * model.VOYAGE_SECONDS else step * old.playback_rate();
            // 对长帧分段积分固有时差，保留制动和改道时的速度变化。
            const n: u32 = if (std.math.isFinite(remaining)) @intFromFloat(@max(1, @ceil(step / 0.125))) else 1;
            const count: f64 = @floatFromInt(n);
            var loss: f64 = 0;
            for (0..n) |i| {
                var sample = old;
                sample.stepInPhase(step * (@as(f64, @floatFromInt(i)) + 0.5) / count);
                const v, const g = sample.motion().local();
                const thrust = std.math.hypot(std.math.hypot(g[0], g[1]), g[2]);
                const vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
                const local_rate = sample.playback_rate();
                const dilation = @sqrt(1 - vv);
                loss += local_rate * vv / (1 + dilation);
                // 三次航程时钟在该小段的精确增量；热模型按船上固有秒推进。
                const u = @as(f64, @floatFromInt(i)) / count;
                const elapsed = if (s.phase == .InTransit)
                    model.VOYAGE_SECONDS * (model.voyage_time(old.transit + (s.transit - old.transit) * (u + 1 / count)) - model.voyage_time(old.transit + (s.transit - old.transit) * u))
                else
                    step * local_rate / count;
                for (&s.panels, s.incident_flux) |*panel, flux| panel.advance(elapsed * dilation, flux, thrust);
            }
            s.coordinate_seconds += coord;
            s.proper_seconds += coord - loss * step / count;
            s.station_time = s.coordinate_seconds / model.FLIGHT_CLOCK_RATE;
            if (!std.math.isFinite(remaining) or remaining - step > 1e-12) break;
            left -= step;
            switch (s.phase) {
                .Releasing => {
                    s.dock = 0;
                    s.depart(s.after_release);
                },
                .Aligning => {
                    s.dock = 1;
                    s.phase = .Latched;
                },
                .TurnForReturn => s.phase = .InTransit,
                .FlyingToWormhole, .FlyingToBlackHole => {
                    s.leg_progress = 1;
                    if (s.phase == .FlyingToWormhole and s.returning) s.joinRoute(true) else s.phase = if (s.phase == .FlyingToWormhole) .AtWormhole else .AtBlackHole;
                },
                .BrakingToHover => {
                    s.leg_progress = 1;
                    s.finishBrake(s.motion().position());
                },
                .OrbitingWormhole => {
                    s.orbit_entry = 1;
                    s.orbit_elapsed = s.curve.seconds + model.orbit_spin_seconds();
                    s.orbit_angle = model.orbit_motion(s.curve, s.orbit_elapsed).q[1];
                },
                .InTransit => {
                    s.transit = 1;
                    s.joining_route = false;
                    s.phase = if (s.returning) .AtMouth else .AtStation;
                },
                else => break,
            }
        }
    }

    pub fn advance_transit(s: *State, seconds: f64) void {
        if (s.paused or seconds <= 0) return;
        if (s.wormhole) s.advanceWormhole(seconds);
        if (s.radius > model.END_RADIUS) {
            const initial_power = s.radius * @sqrt(s.radius);
            const power = initial_power - 1.5 * std.math.sqrt2 * seconds;
            const end_power = model.END_RADIUS * @sqrt(model.END_RADIUS);
            s.radius = if (power <= end_power) model.END_RADIUS else std.math.pow(f64, power, 2.0 / 3.0);
            // 自由落体方程自变量为 τ/M，远侧距离换算为每个喉半径 10 M。
            const proper = (initial_power - @max(power, end_power)) / (1.5 * std.math.sqrt2) * (model.THROAT_LIGHT_SECONDS / 10);
            for (&s.panels, s.incident_flux) |*panel, flux| panel.advance(proper, flux, 0);
        }
    }

    pub fn still(s: *const State) bool {
        return s.paused or (s.wormhole and s.phase == .AtMouth) or s.radius == model.END_RADIUS;
    }

    pub fn apply(s: *State, e: input.Event, cols: i32, rows: i32) bool {
        const obs = !s.wormhole and s.radius == 0;
        const at_station = s.phase == .AtStation or s.phase == .Latched or s.phase == .Aligning;
        const far_orbit = s.isOrbit() and s.orbit_side < 0;
        switch (std.ascii.toLower(e.key)) {
            'q', 3, 4 => return true,
            'w' => s.elevation += 0.05,
            's' => s.elevation -= 0.05,
            'a' => s.yaw -= 0.08,
            'd' => s.yaw += 0.08,
            '+', '=' => s.span /= 1.12,
            '-', '_' => s.span *= 1.12,
            'j' => if (obs) {
                s.spin = @max(@round(s.spin * 10 - 1) / 10, -0.998);
            },
            'k' => if (obs) {
                s.spin = @min(@round(s.spin * 10 + 1) / 10, 0.998);
            },
            '0' => if (obs) {
                s.spin = 0;
            },
            '[' => s.ev -= 0.25,
            ']' => s.ev += 0.25,
            'i' => if (s.radius > 0) {
                s.shadow_image = @mod(s.shadow_image + 1, 5);
            },
            'v' => if (s.wormhole or s.radius > 0) {
                s.close_view = !s.close_view;
            },
            'f' => if ((!s.wormhole or s.phase == .Latched or s.phase == .AtBlackHole) and (s.radius == 0 or s.radius == model.END_RADIUS)) {
                s.wormhole = false;
                s.returning = false;
                s.paused = false;
                s.radius = 10;
                s.transit = 0;
                s.yaw = 0.06;
                s.elevation = -0.10;
                s.spin = 0;
                s.shadow_image = 0;
            },
            'b' => if (s.wormhole and (at_station or far_orbit or s.phase == .AtBlackHole or s.phase == .FlyingToBlackHole)) {
                s.depart(.FlyingToWormhole);
            },
            'g' => if (s.wormhole and (at_station or far_orbit or s.phase == .AtWormhole or s.phase == .FlyingToWormhole)) {
                s.depart(.FlyingToBlackHole);
            },
            'o' => if (s.radius == 0) {
                if (!s.wormhole) {
                    s.enter_mouth();
                    s.beginOrbit();
                } else if (s.phase == .OrbitingWormhole) s.brakeThen(.OrbitHover) else if (s.phase != .InTransit and s.phase != .Releasing and s.phase != .TurnForReturn) s.depart(.OrbitingWormhole);
            },
            't' => {
                if (!s.wormhole) s.enter_mouth();
                switch (s.phase) {
                    .AtMouth => {
                        s.phase = .InTransit;
                        s.transit = 0;
                        s.route_start_arc = null;
                        s.returning = false;
                        s.paused = false;
                    },
                    .OrbitingWormhole, .BrakingToHover => s.brakeThen(.InTransit),
                    .OrbitHover => s.crossFromOrbit(),
                    .AtWormhole => s.joinRoute(true),
                    .AtBlackHole => {
                        s.beginLeg(.FlyingToWormhole);
                        s.returning = true;
                    },
                    .AtStation => {
                        s.paused = false;
                        s.startReturn();
                    },
                    .Latched, .Aligning => s.depart(.TurnForReturn),
                    else => {},
                }
            },
            'e' => if (s.can_dock()) {
                s.phase = .Aligning;
                s.paused = false;
                s.spin_start = s.station_time;
                s.phase_offset = model.wrap(s.station_time * model.STATION_RATE);
            },
            ' ' => s.paused = !s.paused,
            'h', '?' => s.hide = !s.hide,
            'r' => s.* = .{ .spin = s.home_spin, .home_spin = s.home_spin },
            'm' => {
                s.drag_enabled = !s.drag_enabled;
                s.drag = false;
            },
            input.release => s.drag = false,
            input.press => {
                switch (e.button & 0x63) {
                    0 => s.drag = s.drag_enabled,
                    32 => if (s.drag) {
                        s.yaw -= (@as(f64, @floatFromInt(e.x)) - @as(f64, @floatFromInt(s.x))) * 3.2 / @as(f64, @floatFromInt(@max(cols, 1)));
                        s.elevation += (@as(f64, @floatFromInt(e.y)) - @as(f64, @floatFromInt(s.y))) * 1.7 / @as(f64, @floatFromInt(@max(rows, 1)));
                    },
                    64 => s.span /= 1.09,
                    65 => s.span *= 1.09,
                    else => {},
                }
                s.x = e.x;
                s.y = e.y;
            },
            else => {},
        }
        s.yaw = model.wrap(s.yaw);
        s.span = std.math.clamp(s.span, 1.2, 80);
        s.elevation = std.math.clamp(s.elevation, -pi * 0.495, pi * 0.495);
        if (@abs(s.elevation) < 0.00001) s.elevation = 0.00001;
        s.ev = std.math.clamp(s.ev, -4, 4);
        return false;
    }
};

test "太阳系星历跟随航程的坐标时，在暂停时冻结" {
    var s: State = .{};
    s.enter_mouth();
    _ = s.apply(.{ .key = 't' }, 200, 80);
    s.advance_transit(6.5);
    // 播放四分之一处，非匀速航程时钟已经走过 3.08 小时。
    try std.testing.expectApproxEqAbs(@as(f32, 3.08 / 24.0), s.params(640, 360, 0).solar_days, 1e-7);
    s.advance_transit(6.5);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0 / 24.0), s.params(640, 360, 130).solar_days, 1e-7);
    s.advance_transit(13);
    const arrival = s.params(640, 360, 260).solar_days;
    try std.testing.expectApproxEqAbs(@as(f32, 8.0 / 24.0), arrival, 1e-7);
    _ = s.apply(.{ .key = ' ' }, 200, 80);
    s.advance_transit(8 * 3600);
    try std.testing.expectEqual(arrival, s.params(640, 360, 999).solar_days);
}

test "docking, departure, emergency braking and a round trip retain the flight clocks" {
    var s = State{ .home_spin = -0.6, .spin = -0.6 };
    s.enter_mouth();
    _ = s.apply(.{ .key = 't' }, 200, 80);
    s.advance_transit(26);
    try std.testing.expectEqual(Phase.AtStation, s.phase);
    try std.testing.expectApproxEqAbs(model.VOYAGE_SECONDS, s.coordinate_seconds, 1e-6);
    try std.testing.expect(s.proper_seconds < s.coordinate_seconds);
    _ = s.apply(.{ .key = 'e' }, 200, 80);
    s.advance_transit(model.DOCKING_SECONDS);
    try std.testing.expectEqual(Phase.Latched, s.phase);
    _ = s.apply(.{ .key = 'g' }, 200, 80);
    s.advance_transit(model.DOCKING_SECONDS + 2);
    try std.testing.expectEqual(Phase.FlyingToBlackHole, s.phase);
    _ = s.apply(.{ .key = 'o' }, 200, 80);
    try std.testing.expectEqual(Phase.BrakingToHover, s.phase);
    s.advance_transit(2 * model.ORBIT_ENTRY_SECONDS);
    try std.testing.expectEqual(Phase.OrbitingWormhole, s.phase);
    _ = s.apply(.{ .key = 'r' }, 200, 80);
    try std.testing.expectEqual(@as(f64, -0.6), s.spin);
    _ = s.apply(.{ .key = 't' }, 200, 80);
    s.advance_transit(26);
    _ = s.apply(.{ .key = 't' }, 200, 80);
    s.advance_transit(model.RETURN_TURN_SECONDS + 26);
    try std.testing.expectEqual(Phase.AtMouth, s.phase);
    try std.testing.expectApproxEqAbs(@as(f64, 6), s.motion().q[0], 1e-8);
}

test "百叶按固有时推进，60 与 120 Hz 的升温轨迹收敛，返回入口复位" {
    var coarse = State{};
    coarse.enter_mouth();
    _ = coarse.apply(.{ .key = 't' }, 120, 60);
    var fine = coarse;
    var peak_delta: f64 = 0;
    for (0..26 * 60) |i| {
        // 合成过渡照明；每帧仅上一个光场样本可用。
        const t = @as(f64, @floatFromInt(i)) / 60.0;
        coarse.incident_flux = .{ @floatCast(10 + 9 * @sin(t)), 2.0 };
        coarse.advance_transit(1.0 / 60.0);
        for (0..2) |j| {
            fine.incident_flux = .{ @floatCast(10 + 9 * @sin(t + @as(f64, @floatFromInt(j)) / 120.0)), 2.0 };
            fine.advance_transit(1.0 / 120.0);
        }
        peak_delta = @max(peak_delta, @abs(coarse.panels[0].opening() - fine.panels[0].opening()));
    }
    try std.testing.expect(peak_delta * 75 < 0.2);
    const before = fine.panels;
    fine.paused = true;
    fine.advance_transit(1e9);
    try std.testing.expectEqual(before, fine.panels);
    fine.enter_mouth();
    try std.testing.expectEqual(@as(f64, 281), fine.panels[0].temperature);
    try std.testing.expectEqual([2]f32{ 0, 0 }, fine.incident_flux);
}
