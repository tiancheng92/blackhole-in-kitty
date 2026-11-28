//! Ship motion in wormhole throat radii, physical seconds and the local static tetrad.
const std = @import("std");
const math = std.math;
const Vec = [3]f64;

pub const NECK_HALF: f64 = 1.05;
pub const END_RADIUS: f64 = 0.8;
pub const TRANSIT_SECONDS: f64 = 26;
pub const VOYAGE_SECONDS: f64 = 8 * 3600;
pub const CENTER_CLOCK_RATE: f64 = 0.28;
pub const THROAT_LIGHT_SECONDS: f64 = 0.22;
pub const PEAK_BETA: f64 = 12 * THROAT_LIGHT_SECONDS / (0.72 * VOYAGE_SECONDS);
pub const IMPACT: f64 = 0.26;
pub const ROUTE_INTERVALS = 4096;
pub const LIGHT_SPEED: f64 = 299792458;
pub const GRAVITY: f64 = 9.80665;
pub const DOCKING_SECONDS: f64 = 5;
pub const RETURN_TURN_SECONDS: f64 = 3;
pub const CRUISE_SECONDS: f64 = 9;
pub const WORMHOLE_HOVER_L: f64 = -1.85;
pub const WORMHOLE_ORBIT_L: f64 = 2.22;
pub const ORBIT_ENTRY_SECONDS: f64 = 3.6;
pub const FLIGHT_CLOCK_RATE: f64 = VOYAGE_SECONDS / TRANSIT_SECONDS;
pub const ORBIT_PROPER_G: f64 = 0.52;
pub const STATION_RATE: f64 = 0.72;

pub fn smooth(x: f64) f64 {
    return x * x * (3 - 2 * x);
}
pub fn mix(a: f64, b: f64, f: f64) f64 {
    return a + (b - a) * f;
}
pub fn wrap(angle: f64) f64 {
    const q = angle / math.tau;
    const lo = @floor(q);
    const rounded = if (q - lo == 0.5) lo + @mod(lo, 2) else @round(q);
    return angle - math.tau * rounded;
}

pub fn slew_attitude(start: [2]f64, anchor: f64, end: [2]f64, u: f64) [2]f64 {
    return .{ start[0] + u * (wrap(anchor - start[0]) + wrap(end[0] - anchor)), mix(start[1], end[1], u) };
}

pub fn exit_slew(distance: f64) f64 {
    const start = NECK_HALF + 0.30;
    return smooth(math.clamp((distance - start) / (3.6 - start), 0, 1));
}

pub fn isco(a: f64) f64 {
    const u = math.cbrt(1 + a);
    const v = math.cbrt(1 - a);
    const z = 1 + u * v * (u + v);
    const z2 = @sqrt(3 * a * a + z * z);
    // 3−Z₁=(u+v)(u−v)²；用 u³−v³=2a 避免近零自旋时两个立方根相减。
    return 3 + z2 - 2 * a * @sqrt((u + v) * (3 + z + 2 * z2)) / (u * u + u * v + v * v);
}

test "ISCO 在 Schwarzschild 极限附近仍保留自旋的一阶修正" {
    try std.testing.expectEqual(@as(f64, 6), isco(0));
    const cases = [_][2]f64{
        .{ -0.998, 8.994374454803569 }, .{ -1e-8, 6.000000032659863 },
        .{ 1e-8, 5.999999967340137 },   .{ 0.998, 1.2369706551751843 },
    };
    for (cases) |c| try std.testing.expectApproxEqAbs(c[1], isco(c[0]), 3e-15);
}

pub fn voyage_time(playback: f64) f64 {
    const x = 2 * playback - 1;
    return 0.5 + 0.5 * x * (CENTER_CLOCK_RATE + (1 - CENTER_CLOCK_RATE) * x * x);
}

pub fn voyage_radius(l: f64) f64 {
    const d = @max(0, @abs(l) - NECK_HALF);
    const w: f64 = 0.32;
    return 1 + d * d / ((1 - w) * d + w * w + w * @sqrt(d * d + 2 * (1 - w) * d + w * w));
}
pub fn voyage_radius_slope(l: f64) [2]f64 {
    if (@abs(l) <= NECK_HALF) return .{ 1, 0 };
    const r = voyage_radius(l);
    const e = @sqrt(@max(0, r * r - 1));
    return .{ r, math.copysign(e / (0.68 * e + 0.32 * r), l) };
}

pub fn wormhole_orbit_beta(l: f64, proper_g: f64) f64 {
    const r, const slope = voyage_radius_slope(l);
    const curvature = @max(@abs(slope) / r, 0.05);
    const squared_speed = proper_g * GRAVITY * THROAT_LIGHT_SECONDS / (LIGHT_SPEED * curvature);
    return @sqrt(squared_speed / (1 + squared_speed));
}

const RouteSample = struct { arc: f64, angle: f64 };
pub const ROUTE = blk: {
    @setEvalBranchQuota(200000);
    var table: [ROUTE_INTERVALS + 1]RouteSample = undefined;
    const dl: f64 = 6.0 / @as(f64, ROUTE_INTERVALS);
    table[0] = .{ .arc = 0, .angle = 0 };
    for (1..table.len) |i| {
        const r = voyage_radius((@as(f64, @floatFromInt(i)) - 0.5) * dl);
        const ds = dl / @sqrt(1 - IMPACT * IMPACT / (r * r));
        table[i] = .{ .arc = table[i - 1].arc + ds, .angle = table[i - 1].angle + ds * IMPACT / (r * r) };
    }
    break :blk table;
};
pub const half_route = ROUTE[ROUTE_INTERVALS];

pub const Observer = extern struct {
    l: f64,
    angle: f64,
    tangent: f64,
    speed: f64,
    thrust: f64,
    berth_fraction: f64,
    pub fn beta_r(s: Observer) f64 {
        return s.speed * @sqrt(1 - s.tangent * s.tangent);
    }
};

pub fn observer(transit: f64, returning: bool, route_start_arc: ?f64) Observer {
    const half = half_route;
    const burn = 1 - 2 * half.arc * THROAT_LIGHT_SECONDS / (PEAK_BETA * VOYAGE_SECONDS);
    const u = voyage_time(transit);
    var rate: f64 = 1 / (1 - burn);
    var progress = 0.5 + (u - 0.5) * rate;
    var curvature: f64 = 0;
    const phase = @min(u, 1 - u);
    if (phase < burn) {
        const ramp: f64 = 0.12;
        const x = phase / burn;
        const a = @max(x - ramp, 0);
        const b = @max(x - 1 + ramp, 0);
        const k = rate / (ramp * (1 - ramp));
        progress = burn * k * (x * x * x - a * a * a - b * b * b) / 6;
        rate = k * (x * x - a * a - b * b) / 2;
        curvature = k * (x - a - b) / burn;
        if (u > 0.5) {
            progress = 1 - progress;
            curvature = -curvature;
        }
    }
    const dir: f64 = if (returning) -1 else 1;
    const start = route_start_arc orelse dir * half.arc;
    const distance = -dir * half.arc - start;
    const arc = start + distance * progress;
    const speed = distance * THROAT_LIGHT_SECONDS * rate / VOYAGE_SECONDS;
    const accel = distance * THROAT_LIGHT_SECONDS * LIGHT_SPEED * curvature / (VOYAGE_SECONDS * VOYAGE_SECONDS);
    const x = @abs(arc);
    var lo: usize = 1;
    var hi: usize = ROUTE_INTERVALS;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (ROUTE[mid].arc < x) lo = mid + 1 else hi = mid;
    }
    const base = ROUTE[lo - 1];
    const ds = x - base.arc;
    const f = ds / (ROUTE[lo].arc - base.arc);
    const dl: f64 = 6.0 / @as(f64, ROUTE_INTERVALS);
    const i: f64 = @floatFromInt(lo - 1);
    const r = voyage_radius((i + 0.5 * f) * dl);
    const l = math.copysign(i * dl + ds * @sqrt(1 - IMPACT * IMPACT / (r * r)), arc);
    return .{
        .l = l,
        .angle = half.angle - math.copysign(base.angle + ds * IMPACT / (r * r), arc),
        .tangent = IMPACT / voyage_radius(l),
        .speed = speed,
        .thrust = accel / (GRAVITY * math.pow(f64, 1 - speed * speed, 1.5)),
        .berth_fraction = -arc / half.arc,
    };
}

pub fn transit_for_l(target_l: f64, returning: bool) f64 {
    var lo: f64 = 0;
    var hi: f64 = 0.5;
    for (0..50) |_| {
        const mid = 0.5 * (lo + hi);
        const l = observer(mid, returning, null).l;
        if (if (returning) l < target_l else l > target_l) lo = mid else hi = mid;
    }
    return 0.5 * (lo + hi);
}

fn dot(a: Vec, b: Vec) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

pub const FlightPosition = extern struct {
    l: f64 = 0,
    angle: f64 = 0,
    latitude: f64 = 0,
    pub fn equatorial(l: f64, angle: f64) FlightPosition {
        return .{ .l = l, .angle = angle };
    }
    pub fn world(p: FlightPosition) Vec {
        const r = 10 * @max(0, -p.l - NECK_HALF);
        return .{ r * @cos(p.latitude) * @cos(p.angle), r * @cos(p.latitude) * @sin(p.angle), r * @sin(p.latitude) };
    }
    pub fn from_world(xyz: Vec) FlightPosition {
        const x, const y, const z = xyz;
        const horizontal = math.hypot(x, y);
        return .{ .l = -NECK_HALF - math.hypot(horizontal, z) / 10, .angle = math.atan2(y, x), .latitude = math.atan2(z, horizontal) };
    }
    pub fn blackhole_direction(p: FlightPosition) Vec {
        const s = @sin(2 * half_route.angle);
        const c = @cos(2 * half_route.angle);
        const x, const y, const z = p.world();
        return .{ -115 * c - 190 * s - x, -115 * s + 190 * c - y, 52 - z };
    }
    pub fn station(p: FlightPosition) struct { f32, [3]f32 } {
        if (p.l > 0) return .{ -1, .{ 0, 0, 0 } };
        const dst = equatorial(-6, 2 * half_route.angle).world();
        const q = p.world();
        const x = dst[0] - q[0];
        const y = dst[1] - q[1];
        const z = dst[2] - q[2];
        const d = math.hypot(math.hypot(x, y), z);
        const sn = @sin(p.angle);
        const cs = @cos(p.angle);
        const sl = @sin(p.latitude);
        const cl = @cos(p.latitude);
        const h = cs * x + sn * y;
        const den = @max(d, 1e-12);
        const range = d * 1.4;
        return .{
            if (range <= 12) @floatCast(range) else -1,
            .{
                @floatCast((cs * y - sn * x) / den),
                @floatCast((sl * h - cl * z) / den),
                @floatCast((cl * h + sl * z) / den),
            },
        };
    }
    pub fn destination(p: FlightPosition) struct { Vec, f64, f64, f64 } {
        const base = p.blackhole_direction();
        const dist = @sqrt(dot(base, base));
        const center = Vec{ base[0] / dist, base[1] / dist, base[2] / dist };
        const x = -center[0];
        const y = -center[1];
        const z = -center[2];
        const axis_len = @sqrt(0.34 * 0.34 + 0.28 * 0.28 + 0.90 * 0.90);
        const ax: f64 = 0.34 / axis_len;
        const ay: f64 = -0.28 / axis_len;
        const az: f64 = 0.90 / axis_len;
        const east = math.hypot(ay, az);
        const ey = az / east;
        const ez = -ay / east;
        return .{ center, dist, x * ax + y * ay + z * az, math.atan2(y * ey + z * ez, x * (ey * az - ez * ay) + y * ez * ax - z * ey * ax) };
    }
};

extern "c" fn passageDeflection(l: f32, mu: f32, side: *i32) f32;
pub fn destination_bearing(l: f64, angle: f64, latitude: f64, center: Vec) [2]f64 {
    const s = @sin(angle);
    const c = @cos(angle);
    const sl = @sin(latitude);
    const cl = @cos(latitude);
    const x, const y, const z = center;
    const horizontal = c * x + s * y;
    const target = math.acos(math.clamp(cl * horizontal + sl * z, -1, 1));
    const dy = -s * x + c * y;
    const dz = -sl * horizontal + cl * z;
    var lo: f64 = 0;
    var hi: f64 = math.pi;
    for (0..22) |_| {
        const th = (lo + hi) / 2;
        var side: i32 = 0;
        const bend = passageDeflection(@floatCast(l), @floatCast(-@cos(th)), &side);
        if (side != -1 or bend > target) hi = th else lo = th;
    }
    const th = (lo + hi) / 2;
    const scale = @sin(th) / @max(math.hypot(dy, dz), 1e-15);
    return .{ math.atan2(scale * dy, @cos(th)), math.asin(math.clamp(scale * dz, -1, 1)) };
}

var berth_angles: [2]f64 = undefined;
var berth_once = std.once(initBerth);
fn initBerth() void {
    const p = FlightPosition.equatorial(-6, 2 * half_route.angle);
    berth_angles = destination_bearing(p.l, p.angle, p.latitude, p.destination()[0]);
}
pub fn berth() [2]f64 {
    berth_once.call();
    return berth_angles;
}

pub const Motion = extern struct {
    q: Vec = .{ 0, 0, 0 },
    v: Vec = .{ 0, 0, 0 },
    a: Vec = .{ 0, 0, 0 },
    pub fn at_rest(p: FlightPosition) Motion {
        return .{ .q = .{ p.l, p.angle, p.latitude } };
    }
    pub fn position(m: Motion) FlightPosition {
        return .{ .l = m.q[0], .angle = m.q[1], .latitude = m.q[2] };
    }
    fn spherical_derivatives(m: Motion, r: f64, slope: f64) struct { Vec, Vec } {
        const sn = @sin(m.q[2]);
        const cs = @cos(m.q[2]);
        const dl, const dp, const db = m.v;
        const ddl, const ddp, const ddb = m.a;
        const cp = cs * dp;
        return .{
            .{ dl, r * cs * dp, r * db },
            .{
                ddl - r * slope * (db * db + cp * cp),
                r * cs * ddp + 2 * dp * (slope * dl * cs - r * sn * db),
                r * ddb + 2 * slope * dl * db + r * sn * cs * dp * dp,
            },
        };
    }
    pub fn local(m: Motion) struct { Vec, Vec } {
        const r, const slope = voyage_radius_slope(m.q[0]);
        const v, const a = m.spherical_derivatives(r, slope);
        var beta: Vec = undefined;
        for (0..3) |i| beta[i] = v[i] * THROAT_LIGHT_SECONDS;
        const gamma2 = 1 / (1 - dot(beta, beta));
        const boost = gamma2 / (@sqrt(gamma2) + 1) * dot(beta, a);
        var g: Vec = undefined;
        for (0..3) |i| g[i] = gamma2 * (a[i] + boost * beta[i]) * THROAT_LIGHT_SECONDS * LIGHT_SPEED / GRAVITY;
        return .{ beta, g };
    }
    fn basis(m: Motion) [3]Vec {
        const sp = @sin(m.q[1]);
        const cp = @cos(m.q[1]);
        const sb = @sin(m.q[2]);
        const cb = @cos(m.q[2]);
        return .{ .{ cp * cb, sp * cb, sb }, .{ -sp, cp, 0 }, .{ -cp * sb, -sp * sb, cb } };
    }
    fn from_cartesian(m: Motion) Motion {
        const x, const y, const z = m.q;
        const r = math.hypot(math.hypot(x, y), z);
        var chart = Motion.at_rest(FlightPosition.from_world(.{ 10 * x, 10 * y, 10 * z }));
        const b = chart.basis();
        const vp = dot(m.v, b[1]);
        const vb = dot(m.v, b[2]);
        const horizontal = r * @cos(chart.q[2]);
        chart.v = .{ -dot(m.v, b[0]), vp / horizontal, vb / r };
        _, const connection = chart.spherical_derivatives(r, -1);
        chart.a = .{ -dot(m.a, b[0]) - connection[0], (dot(m.a, b[1]) - connection[1]) / horizontal, (dot(m.a, b[2]) - connection[2]) / r };
        return chart;
    }
};

pub const FlightCurve = extern struct {
    seconds: f64 = 0,
    start: FlightPosition = .{},
    end: FlightPosition = .{},
    origin: Vec = .{ 0, 0, 0 },
    displacement: Vec = .{ 0, 0, 0 },
    cartesian: bool = false,
    pub fn still(p: FlightPosition) FlightCurve {
        return .{ .seconds = 1, .start = p, .end = p };
    }
    pub fn transfer(start: FlightPosition, end: FlightPosition, toward_black_hole: bool) FlightCurve {
        var curve = FlightCurve{
            .seconds = VOYAGE_SECONDS,
            .start = start,
            .end = end,
            .origin = .{ start.l, start.angle, start.latitude },
            .displacement = .{ end.l - start.l, wrap(end.angle - start.angle), end.latitude - start.latitude },
        };
        if (toward_black_hole) {
            const aw = start.world();
            const bw = end.world();
            var first: Vec = undefined;
            var chord: Vec = undefined;
            for (0..3) |i| {
                first[i] = aw[i] / 10;
                chord[i] = bw[i] / 10 - first[i];
            }
            const t = math.clamp(-(first[0] * chord[0] + first[1] * chord[1]) / @max(chord[0] * chord[0] + chord[1] * chord[1], 1e-12), 0, 1);
            if (math.hypot(first[0] + t * chord[0], first[1] + t * chord[1]) > 0.35) {
                curve.cartesian = true;
                curve.origin = first;
                curve.displacement = chord;
            }
        }
        var stretch: f64 = 0.05;
        for (1..128) |i| {
            const beta, const g = curve.at(@as(f64, @floatFromInt(i)) / 128).local();
            stretch = @max(stretch, @sqrt(@sqrt(dot(g, g)) / 0.54), @sqrt(dot(beta, beta)) / PEAK_BETA);
        }
        curve.seconds *= stretch * 1.01;
        return curve;
    }

    pub fn at(c: FlightCurve, u: f64) Motion {
        if (u <= 0) return Motion.at_rest(c.start);
        if (u >= 1) return Motion.at_rest(c.end);
        const pos = u * u * u * (10 + u * (-15 + 6 * u));
        const s = u * (1 - u);
        const speed = 30 * s * s / c.seconds;
        const accel = 60 * u * (1 - u) * (1 - 2 * u) / (c.seconds * c.seconds);
        var m: Motion = undefined;
        for (0..3) |i| {
            m.q[i] = c.origin[i] + pos * c.displacement[i];
            m.v[i] = c.displacement[i] * speed;
            m.a[i] = c.displacement[i] * accel;
        }
        return if (c.cartesian) m.from_cartesian() else m;
    }
};

pub fn route_motion(o: Observer, offset: f64) Motion {
    const r, const slope = voyage_radius_slope(o.l);
    const radial = @sqrt(1 - o.tangent * o.tangent);
    const dl = o.speed * radial / THROAT_LIGHT_SECONDS;
    const da = -o.speed * o.tangent / (r * THROAT_LIGHT_SECONDS);
    const accel = o.thrust * GRAVITY * math.pow(f64, 1 - o.speed * o.speed, 1.5) / (LIGHT_SPEED * THROAT_LIGHT_SECONDS);
    return .{
        .q = .{ o.l, o.angle + offset, 0 },
        .v = .{ dl, da, 0 },
        .a = .{ accel * radial + r * slope * da * da, -accel * o.tangent / r - 2 * slope / r * dl * da, 0 },
    };
}
pub fn orbit_spin_seconds() f64 {
    return 1.5 * wormhole_orbit_beta(WORMHOLE_ORBIT_L, ORBIT_PROPER_G) * LIGHT_SPEED / (0.25 * GRAVITY);
}
pub fn orbit_motion(c: FlightCurve, elapsed: f64) Motion {
    if (elapsed < c.seconds) return c.at(elapsed / c.seconds);
    var m = c.at(1);
    const rate = wormhole_orbit_beta(m.q[0], ORBIT_PROPER_G) / (THROAT_LIGHT_SECONDS * voyage_radius(m.q[0]));
    const t = elapsed - c.seconds;
    const spin_time = orbit_spin_seconds();
    const u = @min(t / spin_time, 1);
    const arc = spin_time * u * u * u * (1 - 0.5 * u) + @max(0, t - spin_time);
    m.q[1] = wrap(m.q[1] + rate * arc);
    m.v[1] = rate * smooth(u);
    m.a[1] = rate * 6 * u * (1 - u) / spin_time;
    return m;
}

test "crossing and return have symmetric positions, speeds and proper acceleration" {
    for (0..101) |i| {
        const t = @as(f64, @floatFromInt(i)) / 100;
        const out = observer(t, false, null);
        const home = observer(t, true, null);
        try std.testing.expectApproxEqAbs(out.l, -home.l, 1e-12);
        try std.testing.expectApproxEqAbs(out.angle + home.angle, 2 * half_route.angle, 1e-12);
        try std.testing.expectApproxEqAbs(out.speed, -home.speed, 1e-14);
        const beta, const g = route_motion(out, 0.2).local();
        try std.testing.expectApproxEqAbs(@sqrt(dot(beta, beta)), @abs(out.speed), 1e-13);
        try std.testing.expectApproxEqAbs(@sqrt(dot(g, g)), @abs(out.thrust), 1e-9);
    }
    try std.testing.expectApproxEqAbs(observer(transit_for_l(-1.85, true), true, null).l, -1.85, 2e-12);
}
test "transfer endpoints and latitude derivatives survive the three-dimensional chart" {
    const a: FlightPosition = .{ .l = -6, .angle = 0.1, .latitude = 0.2 };
    const b: FlightPosition = .{ .l = -22, .angle = -0.4, .latitude = 0.33 };
    const c = FlightCurve.transfer(a, b, true);
    try std.testing.expect(c.cartesian);
    try std.testing.expectEqual(Motion.at_rest(a), c.at(0));
    try std.testing.expectEqual(Motion.at_rest(b), c.at(1));
    const h = 1e-5;
    const t = 0.61;
    const prev = c.at(t - h);
    const now = c.at(t);
    const next = c.at(t + h);
    inline for (0..3) |i| try std.testing.expectApproxEqAbs(now.v[i], (next.q[i] - prev.q[i]) / (2 * h * c.seconds), 1e-11);
    _, const gs = orbit_motion(FlightCurve.still(FlightPosition.equatorial(WORMHOLE_ORBIT_L, 0)), 1 + orbit_spin_seconds() * 2).local();
    try std.testing.expectApproxEqAbs(@sqrt(dot(gs, gs)), ORBIT_PROPER_G, 1e-11);
}
