const std = @import("std");

const asset = @embedFile("ship_zig/ship.meshz");
const vertex_count: usize = std.mem.readInt(u32, asset[4..8], .little);
const index_count: usize = std.mem.readInt(u32, asset[8..12], .little);
const exterior_count: usize = std.mem.readInt(u32, asset[12..16], .little);
const vertex_bytes = vertex_count * 64;

comptime {
    if (!std.mem.eql(u8, asset[0..4], "SHM1") or vertex_count == 0 or exterior_count == 0 or
        exterior_count >= index_count or exterior_count % 3 != 0 or index_count % 3 != 0)
        @compileError("invalid embedded ship mesh header");
}

extern fn kerrShipMesh(ctx: *anyopaque, vertices: *const anyopaque, bytes: usize, indices: [*]const u32, count: usize, exterior: usize) ?[*:0]const u8;

fn decode(allocator: std.mem.Allocator) ![]u32 {
    const words = try allocator.alloc(u32, vertex_bytes / 4 + index_count);
    errdefer allocator.free(words);
    var input = std.Io.Reader.fixed(asset[16..]);
    var window: [std.compress.flate.max_window_len]u8 = undefined;
    var decoder = std.compress.flate.Decompress.init(&input, .zlib, &window);
    try decoder.reader.readSliceAll(std.mem.sliceAsBytes(words));
    if (decoder.reader.takeByte()) |_| return error.InvalidMeshLength else |err| switch (err) {
        error.EndOfStream => {},
        else => return err,
    }
    return words;
}

pub fn upload(ctx: *anyopaque) !void {
    const words = try decode(std.heap.page_allocator);
    defer std.heap.page_allocator.free(words);
    if (kerrShipMesh(ctx, words.ptr, vertex_bytes, words[vertex_bytes / 4 ..].ptr, index_count, exterior_count)) |detail| {
        std.log.err("飞船网格上传失败：{s}", .{std.mem.span(detail)});
        return error.ShipMeshUpload;
    }
}

test "decoded geometry matches the baked vertex and index buffers byte for byte" {
    const words = try decode(std.testing.allocator);
    defer std.testing.allocator.free(words);
    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(words), &hash, .{});
    const hex = std.fmt.bytesToHex(hash, .lower);
    try std.testing.expectEqualStrings("317fa4664e4deff4aa8d170329ceadd50fdd45c8c762176095ecdd49c991bc0e", &hex);
    try std.testing.expectEqual(@as(usize, 120_744), exterior_count);
}
