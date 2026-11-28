const std = @import("std");
const Params = @import("params.zig").Params;
const State = @import("state.zig").State;
const ship = @import("ship.zig");
const shader_source = "#include <metal_stdlib>\n#include <metal_raytracing>\n" ++
    @embedFile("../kerr_api.h") ++ "\n" ++ @embedFile("../kerr_core.h") ++ "\n" ++
    @embedFile("../infall.h") ++ "\n" ++ @embedFile("../ellis.h") ++ "\n" ++
    @embedFile("../shaders/ellis_rf.metal") ++ "\n" ++ @embedFile("../shaders/kerr.metal") ++ "\n" ++
    @embedFile("../shaders/ship.metal");
const coefficients = @embedFile("../shaders/ellis_rf.f32");

const Device = opaque {};
extern fn kerrOpen(source: [*:0]const u8, mouth: Params, rf: [*]const u8, rf_bytes: usize, msg: [*]u8) ?*Device;
extern fn kerrFrame(device: *Device, p: Params, remap: i32, dst: ?[*]u8, size: usize, msg: [*]u8) ?[*]const u8;
extern fn kerrClose(device: *Device) void;
extern fn kerrPanelFlux(device: *Device, flux: *[2]f32) void;

pub const Engine = struct {
    device: *Device,
    ship_loaded: bool = false,
    cached_camera: ?[4]f64 = null,

    pub fn init(_: std.mem.Allocator) !Engine {
        var message = [_:0]u8{0} ** 2048;
        var initial = State{};
        initial.enter_mouth();
        initial.transit = 0.5;
        var mouth = initial.params(1, 1, 0);
        mouth.beta = 0;
        mouth.tangent_beta = 0;
        mouth.latitude_beta = 0;
        mouth.observer_angle = 0;
        const device = kerrOpen(shader_source, mouth, coefficients, coefficients.len, &message) orelse {
            std.debug.print("Metal 渲染失败：{s}\n", .{std.mem.sliceTo(&message, 0)});
            return error.MetalUnavailable;
        };
        return .{ .device = device };
    }

    pub fn deinit(self: *Engine) void {
        kerrClose(self.device);
    }

    pub fn render(self: *Engine, s: *State, w: usize, h: usize, time: f64, destination: ?[]u8) ![]const u8 {
        const camera = [4]f64{ s.elevation, s.span, s.roll, s.spin };
        const p = s.params(@intCast(w), @intCast(h), time);
        const flying = p.wormhole != 0 or p.radius > 0;
        if (flying and !self.ship_loaded) {
            try ship.upload(self.device);
            self.ship_loaded = true;
        }
        // 轴对称全景可在相机仅改变方位角时复用 Kerr 轨道。
        const remap = p.radius > 0 or self.cached_camera == null or !std.mem.eql(f64, &self.cached_camera.?, &camera);
        var message = [_:0]u8{0} ** 2048;
        const pixels = kerrFrame(self.device, p, @intFromBool(remap), if (destination) |buf| buf.ptr else null, if (destination) |buf| buf.len else 0, &message) orelse {
            self.cached_camera = null;
            std.debug.print("Metal 渲染失败：{s}\n", .{std.mem.sliceTo(&message, 0)});
            return error.RenderFailed;
        };
        if (flying) kerrPanelFlux(self.device, &s.incident_flux);
        self.cached_camera = if (flying) null else camera;
        return pixels[0 .. 4 * w * h];
    }
};
