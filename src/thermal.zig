const std = @import("std");

// 两个独立集总热节点；热功率、热容均按整块散热器的投影面积折算。
pub const Panel = struct {
    temperature: f64 = 281.0,

    pub fn opening(self: Panel) f64 {
        return std.math.clamp((self.temperature - 279.0) / 24.0, 0, 1);
    }

    fn emitted(self: Panel) f64 {
        const sigma = 5.670374419e-8;
        const t2 = self.temperature * self.temperature;
        // 开口越大，高发射率底板对深空的有效视角越大。
        const emissivity = 0.14 + 0.68 * self.opening();
        return emissivity * sigma * (t2 * t2 - 2.7255 * 2.7255 * 2.7255 * 2.7255);
    }

    pub fn advance(self: *Panel, proper_seconds: f64, incident: f64, thrust_g: f64) void {
        if (proper_seconds <= 0) return;
        const heat_capacity = 14000.0; // J/(m² K)，含与底板相连的热母线。
        const power = 70.0 + 255.0 * thrust_g + 0.26 * incident; // W/m²，设备、推进和灰体吸收。
        // 隐式热平衡的单调根位于初温与平衡温度之间；超长暂停恢复无需逐秒循环。
        const stiffness = heat_capacity / proper_seconds;
        var lo = @min(self.temperature, 2.7255);
        var hi = @max(self.temperature, @sqrt(@sqrt(power / (0.14 * 5.670374419e-8))) + 3.0);
        for (0..36) |_| {
            const mid = (lo + hi) * 0.5;
            const p = Panel{ .temperature = mid };
            if (stiffness * (mid - self.temperature) + p.emitted() > power) hi = mid else lo = mid;
        }
        self.temperature = (lo + hi) * 0.5;
    }
};

test "散热器遵守热惯性、深空辐射平衡和暂停" {
    var shaded = Panel{};
    var lit = shaded;
    lit.advance(0, 1200, 0);
    try std.testing.expectEqual(shaded.temperature, lit.temperature);
    lit.advance(1, 1200, 0);
    try std.testing.expect(lit.opening() > shaded.opening() and lit.temperature - shaded.temperature < 0.03);
    for (0..360) |_| {
        shaded.advance(10, 0, 0);
        lit.advance(10, 1200, 0);
    }
    try std.testing.expect(lit.opening() > shaded.opening() + 0.6);
    lit.advance(1e14, 0, 0);
    try std.testing.expectApproxEqAbs(@as(f64, 70), lit.emitted(), 1e-5);
}
