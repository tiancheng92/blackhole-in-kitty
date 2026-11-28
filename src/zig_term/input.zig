const std = @import("std");

pub const press = 0xfa;
pub const release = 0xfb;
pub const ack = 0xfc;
pub const pixel = 0xfd;
pub const Event = struct { key: u8, button: i32 = 0, x: i32 = 0, y: i32 = 0 };

// 分包到达的 ESC 序列保留在解析器内。未知控制应答完整吞掉，避免其内容触发飞行按键。
pub const Parser = struct {
    mode: enum { normal, escaped, control, sequence } = .normal,
    prefix: u8 = 0,
    previous: u8 = 0,
    buffer: [160]u8 = undefined,
    length: usize = 0,
    overflow: bool = false,

    pub fn feed(self: *Parser, b: u8) ?Event {
        switch (self.mode) {
            .normal => {
                if (b != 27) return .{ .key = b };
                self.mode = .escaped;
            },
            .escaped => {
                self.prefix = b;
                self.previous = 0;
                self.length = 0;
                self.overflow = false;
                self.mode = switch (b) {
                    '_', ']', 'P' => .control,
                    '[', 'O' => .sequence,
                    else => .normal,
                };
            },
            .control => {
                if ((self.prefix == ']' and b == 7) or (self.previous == 27 and b == '\\')) {
                    self.mode = .normal;
                    if (self.prefix == '_') return self.control();
                } else {
                    self.append(b, self.buffer.len);
                }
                self.previous = b;
            },
            .sequence => {
                self.append(b, 80);
                if (b >= 0x40 and b <= 0x7e) {
                    self.mode = .normal;
                    if (!self.overflow) return self.sequence();
                }
            },
        }
        return null;
    }

    fn append(self: *Parser, b: u8, limit: usize) void {
        if (self.length >= limit) {
            self.overflow = true;
            return;
        }
        self.buffer[self.length] = b;
        self.length += 1;
    }

    fn control(self: Parser) ?Event {
        const text = std.mem.trimEnd(u8, self.buffer[0..self.length], "\x1b");
        const sep = std.mem.indexOfScalar(u8, text, ';') orelse return null;
        const key = text[0..sep];
        if (!std.mem.eql(u8, key, "Gi=75") and !std.mem.eql(u8, key, "Gi=75,p=1") and
            !std.mem.eql(u8, key, "Gi=75,r=1")) return null;
        return .{ .key = ack, .x = @intFromBool(!self.overflow and std.mem.eql(u8, text[sep + 1 ..], "OK")) };
    }

    fn sequence(self: Parser) ?Event {
        const seq = self.buffer[0..self.length];
        if (seq.len == 1) return .{ .key = switch (seq[0]) {
            'A' => 'w',
            'B' => 's',
            'C' => 'd',
            'D' => 'a',
            else => return null,
        } };
        if (std.mem.eql(u8, seq, "?1016;1$y") or std.mem.eql(u8, seq, "?1016;3$y")) return .{ .key = pixel, .x = 1 };
        const end = seq[seq.len - 1];
        if (seq[0] != '<' or (end != 'm' and end != 'M')) return null;
        var coordinates = std.mem.splitScalar(u8, seq[1 .. seq.len - 1], ';');
        const result = Event{
            .key = if (end == 'M') press else release,
            .button = std.fmt.parseInt(i32, coordinates.next() orelse return null, 10) catch return null,
            .x = std.fmt.parseInt(i32, coordinates.next() orelse return null, 10) catch return null,
            .y = std.fmt.parseInt(i32, coordinates.next() orelse return null, 10) catch return null,
        };
        return if (coordinates.next() == null) result else null;
    }
};

test "control replies and split mouse packets never leak bytes as keys" {
    var parser = Parser{};
    const bytes = "t\x1b_Gi=10;OK\x1b\\\x1b_Gi=75,r=1;OK\x1b\\\x1b_Gi=75,p=1;EINVAL\x1b\\\x1b[?1016;1$y\x1b[<32;51;28M\x1b[<0;51;28m\x1bOA\x1b]0;quit\x07";
    const expected = [_]Event{
        .{ .key = 't' },                                   .{ .key = ack, .x = 1 },               .{ .key = ack }, .{ .key = pixel, .x = 1 },
        .{ .key = press, .button = 32, .x = 51, .y = 28 }, .{ .key = release, .x = 51, .y = 28 }, .{ .key = 'w' },
    };
    var count: usize = 0;
    for (bytes) |byte| {
        if (parser.feed(byte)) |event| {
            try std.testing.expect(count < expected.len);
            try std.testing.expectEqualDeep(expected[count], event);
            count += 1;
        }
    }
    try std.testing.expectEqual(expected.len, count);
}
