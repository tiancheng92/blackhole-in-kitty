const std = @import("std");

pub fn build(b: *std.Build) void {
    const game = b.addSystemCommand(&.{"python3"});
    game.addFileArg(b.path("tools/build_zig.py"));
    game.addArg("--output");
    const binary = game.addOutputFileArg("blackhole");
    game.has_side_effects = true;
    b.getInstallStep().dependOn(&b.addInstallBinFile(binary, "blackhole").step);

    const tests = b.addSystemCommand(&.{"python3"});
    tests.addFileArg(b.path("tools/build_zig.py"));
    tests.addArg("--test");
    b.step("test", "运行 Zig 光学、飞行与终端单元测试").dependOn(&tests.step);
}
