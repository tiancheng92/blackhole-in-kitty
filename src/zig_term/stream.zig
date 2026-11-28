const std = @import("std");
const alloc = std.heap.c_allocator;
const Bytes = std.ArrayList(u8);
const base64 = std.base64.standard.Encoder;

extern fn libdeflate_alloc_compressor(level: c_int) ?*anyopaque;
extern fn libdeflate_free_compressor(compressor: *anyopaque) void;
extern fn libdeflate_zlib_compress_bound(compressor: *anyopaque, size: usize) usize;
extern fn libdeflate_zlib_compress(compressor: *anyopaque, data: [*]const u8, size: usize, result: [*]u8, cap: usize) usize;
extern fn bh_term_size(values: *[4]u16) c_int;
extern fn bh_term_map(size: usize, name: *[32]u8, capacity: *usize) ?[*]u8;
extern fn shm_unlink(name: [*:0]const u8) c_int;
extern fn munmap(ptr: [*]u8, len: usize) c_int;

pub fn mouseMode(drag: bool) []const u8 {
    return if (drag) "\x1b[?1000l\x1b[?1002h" else "\x1b[?1002l\x1b[?1000h";
}

pub const Geometry = struct {
    cols: i32,
    rows: i32,
    w: i32,
    h: i32,
    top: i32,
    mouse_w: i32,
    mouse_h: i32,
    full_height: i32,

    pub fn read(limit: i32, hide: bool) !Geometry {
        var size: [4]u16 = undefined;
        if (bh_term_size(&size) != 0) return error.WindowSize;
        const cols: i32 = @max(1, size[0]);
        const total: i32 = @max(1, size[1]);
        const top: i32 = @intFromBool(!hide and total >= 6);
        const rows = total - 2 * top;
        const unknown = size[2] == 0 or size[3] == 0;
        const width = if (unknown) cols * 10 else @as(i32, size[2]);
        const height = if (unknown) total * 20 else @as(i32, size[3]);
        const mouse_h: i32 = @intCast(@max(1, @divTrunc(@as(i64, height) * rows, total)));
        const longest = @max(width, mouse_h);
        const cap: i64 = @min(limit, longest);
        return .{
            .cols = cols,
            .rows = rows,
            .top = top,
            .mouse_w = width,
            .mouse_h = mouse_h,
            .full_height = height,
            .w = @intCast(@max(1, @divTrunc(width * cap, longest))),
            .h = @intCast(@max(1, @divTrunc(mouse_h * cap, longest))),
        };
    }

    pub fn bytes(self: Geometry) usize {
        return @as(usize, @intCast(self.w)) * @as(usize, @intCast(self.h)) * 4;
    }

    pub fn sample(self: Geometry, x: i32, y: i32, pixels: bool) ?[2]f32 {
        const total = self.rows + 2 * self.top;
        const width = if (pixels) self.mouse_w else self.cols;
        const height = if (pixels) self.full_height else total;
        if (x < 1 or y < 1 or x > width or y > height) return null;
        // SGR 从 1 开始。像素与字符均取中心，再剔除上下状态栏。
        const cx = @as(f64, @floatFromInt(x)) - 0.5;
        const cy = @as(f64, @floatFromInt(y)) - 0.5;
        const row = cy * @as(f64, @floatFromInt(total)) / @as(f64, @floatFromInt(height)) - @as(f64, @floatFromInt(self.top));
        if (row < 0 or row >= @as(f64, @floatFromInt(self.rows))) return null;
        return .{
            @floatCast(cx * @as(f64, @floatFromInt(self.w)) / @as(f64, @floatFromInt(width))),
            @floatCast(row * @as(f64, @floatFromInt(self.h)) / @as(f64, @floatFromInt(self.rows))),
        };
    }
};

test "clicks map the centers of SGR cells and screen pixels onto the rendered image" {
    const g = Geometry{ .cols = 10, .rows = 6, .w = 50, .h = 30, .top = 1, .mouse_w = 100, .mouse_h = 60, .full_height = 80 };
    try std.testing.expectEqual([2]f32{ 2.5, 2.5 }, g.sample(1, 2, false).?);
    try std.testing.expectEqual([2]f32{ 47.5, 27.5 }, g.sample(10, 7, false).?);
    try std.testing.expectEqual([2]f32{ 0.25, 0.25 }, g.sample(1, 11, true).?);
    try std.testing.expectEqual([2]f32{ 49.75, 29.75 }, g.sample(100, 70, true).?);
    try std.testing.expect(g.sample(5, 1, false) == null and g.sample(5, 8, false) == null);
    try std.testing.expect(g.sample(30, 10, true) == null and g.sample(30, 71, true) == null);
    try std.testing.expect(g.sample(0, 12, true) == null and g.sample(101, 12, true) == null);
}

pub const Shared = struct {
    name: [32]u8,
    editing: bool = false,
    pub fn release(self: *const Shared) void {
        if (@import("builtin").os.tag == .macos) _ = shm_unlink(@ptrCast(&self.name));
    }

    pub fn create(size: usize) ?Mapping {
        var result: Mapping = undefined;
        result.frame.editing = false;
        result.data = bh_term_map(size, &result.frame.name, &result.capacity) orelse return null;
        return result;
    }
};

pub const Mapping = struct {
    frame: Shared,
    data: [*]u8,
    capacity: usize,
    pub fn unmap(self: Mapping) void {
        _ = munmap(self.data, self.capacity);
    }
};

pub const Labels = struct {
    header: []const u8,
    footer: []const u8,
};

pub const Stream = struct {
    out: Bytes = .empty,
    compressed: Bytes = .empty,
    compressor: ?*anyopaque = null,
    local: bool,
    no_edit: bool = false,
    placed: ?Geometry = null,
    header: Bytes = .empty,
    footer: Bytes = .empty,
    next_header: Bytes = .empty,
    next_footer: Bytes = .empty,

    pub fn deinit(self: *Stream) void {
        self.out.deinit(alloc);
        self.compressed.deinit(alloc);
        self.header.deinit(alloc);
        self.footer.deinit(alloc);
        self.next_header.deinit(alloc);
        self.next_footer.deinit(alloc);
        if (self.compressor) |c| libdeflate_free_compressor(c);
    }

    fn compressedFrame(self: *Stream, pixels: []const u8, g: Geometry) !void {
        const compressor = self.compressor orelse libdeflate_alloc_compressor(1) orelse return error.Compressor;
        self.compressor = compressor;
        try self.compressed.resize(alloc, libdeflate_zlib_compress_bound(compressor, pixels.len));
        const size = libdeflate_zlib_compress(compressor, pixels.ptr, pixels.len, self.compressed.items.ptr, self.compressed.items.len);
        if (size == 0) return error.Compression;
        const out = &self.out;
        var chunks = std.mem.window(u8, self.compressed.items[0..size], 3072, 3072);
        var first = true;
        while (chunks.next()) |chunk| {
            const more = @intFromBool(chunks.index != null);
            if (first) {
                try out.print(alloc, "\x1b_Ga=T,f=32,o=z,s={d},v={d},i=75,p=1,c={d},r={d},C=1,q=2,m={d};", .{ g.w, g.h, g.cols, g.rows, more });
                first = false;
            } else {
                try out.print(alloc, "\x1b_Gm={d};", .{more});
            }
            _ = base64.encode(try out.addManyAsSlice(alloc, base64.calcSize(chunk.len)), chunk);
            try out.appendSlice(alloc, "\x1b\\");
        }
    }

    pub fn writeLabels(out: *Bytes, g: Geometry, labels: Labels, header: bool, footer: bool) !void {
        if (g.top > 0) {
            if (header) try out.print(alloc, "\x1b[1;1H\x1b[48;2;6;8;12m\x1b[38;2;173;185;197m\x1b[2K{s}\x1b[0m", .{labels.header});
            if (footer) try out.print(alloc, "\x1b[{d};1H\x1b[48;2;6;8;12m\x1b[38;2;173;185;197m\x1b[2K{s}\x1b[0m", .{ g.rows + 2, labels.footer });
        }
    }

    pub fn prepare(self: *Stream, g: Geometry, drag: bool, labels: Labels, pixels: []const u8, frame: ?*Shared) !void {
        const same = if (self.placed) |last| std.meta.eql(g, last) else false;
        const place = !self.local or self.no_edit or !same;
        const new_header = !std.mem.eql(u8, labels.header, self.header.items);
        const new_footer = !std.mem.eql(u8, labels.footer, self.footer.items);
        const group = place or new_header or new_footer;
        const out = &self.out;
        out.clearRetainingCapacity();
        if (group) try out.appendSlice(alloc, "\x1b[?2026h");
        if (place) try out.print(alloc, "\x1b[{d};1H", .{g.top + 1});
        if (frame) |f| {
            var buf: [44]u8 = undefined;
            const name = base64.encode(&buf, std.mem.sliceTo(&f.name, 0));
            f.editing = !place;
            if (f.editing) {
                try out.print(alloc, "\x1b_Ga=f,t=s,f=32,s={d},v={d},S={d},i=75,r=1,X=1;{s}\x1b\\", .{ g.w, g.h, g.bytes(), name });
            } else {
                try out.print(alloc, "\x1b_Ga=T,t=s,f=32,s={d},v={d},S={d},i=75,p=1,c={d},r={d},C=1;{s}\x1b\\", .{ g.w, g.h, g.bytes(), g.cols, g.rows, name });
            }
        } else {
            try self.compressedFrame(pixels, g);
            try out.appendSlice(alloc, mouseMode(drag));
        }
        try writeLabels(out, g, labels, !same or new_header, !same or new_footer);
        if (group) try out.appendSlice(alloc, "\x1b[?2026l");
        self.next_header.clearRetainingCapacity();
        self.next_footer.clearRetainingCapacity();
        try self.next_header.appendSlice(alloc, labels.header);
        try self.next_footer.appendSlice(alloc, labels.footer);
    }

    pub fn sent(self: *Stream, g: Geometry) void {
        self.placed = g;
        std.mem.swap(Bytes, &self.header, &self.next_header);
        std.mem.swap(Bytes, &self.footer, &self.next_footer);
    }
};
