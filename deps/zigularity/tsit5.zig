//! Embedded Tsitouras 5(4) stages and error weights ported from fjebaker/zigode,
//! src/tsit5.zig at 4f7425c7276d3349dd95a0536c0f46811ec18f8b (MIT).
//! Specialized for an autonomous four-component system with stack storage.
const a = [_][6]f64{
    .{ 0.161, 0, 0, 0, 0, 0 },
    .{ -0.008480655492356989, 0.335480655492357, 0, 0, 0, 0 },
    .{ 2.8971530571054935, -6.359448489975075, 4.3622954328695815, 0, 0, 0 },
    .{ 5.325864828439257, -11.748883564062828, 7.4955393428898365, -0.09249506636175525, 0, 0 },
    .{ 5.86145544294642, -12.92096931784711, 8.159367898576159, -0.071584973281401, -0.028269050394068383, 0 },
    .{ 0.09646076681806523, 0.01, 0.4798896504144996, 1.379008574103742, -3.290069515436081, 2.324710524099774 },
};
const error_weights = [_]f64{ -0.00178001105222577714, -0.0008164344596567469, 0.007880878010261995, -0.1447110071732629, 0.5823571654525552, -0.45808210592918697, 0.015151515151515152 };

pub const State = [4]f64;
pub const Step = struct { next: State, scaled_error: f64 };

pub fn step(metric: anytype, before: State, dt: f64) Step {
    var derivatives: [7]State = undefined;
    derivatives[0] = metric.velocity(before);
    var next: State = undefined;
    inline for (a, 1..) |weights, stage| {
        next = before;
        inline for (0..stage) |k| {
            for (&next, derivatives[k]) |*x, dx| x.* += dt * weights[k] * dx;
        }
        derivatives[stage] = metric.velocity(next);
    }

    var norm: f64 = 0;
    for (0..4) |j| {
        var residual: f64 = 0;
        for (error_weights, derivatives) |weight, deriv| residual += weight * deriv[j];
        norm = @max(norm, @abs(dt * residual) / (1e-13 + 1e-11 * @max(@abs(before[j]), @abs(next[j]))));
    }
    return .{ .next = next, .scaled_error = norm };
}
