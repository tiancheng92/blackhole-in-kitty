const std = @import("std");
const macos = @import("builtin").os.tag == .macos;
extern fn aster_target_display() u32;
extern fn aster_start_display(fd: c_int, id: u32) ?*anyopaque;
extern fn aster_stop_display(link: *anyopaque) void;
extern fn bh_term_now() u64;
extern fn bh_term_sleep(ns: u64) void;
extern fn bh_term_pipe(pair: *[2]c_int) c_int;
extern fn bh_term_read(fd: c_int, data: [*]u8, len: usize) isize;
extern fn bh_term_write(fd: c_int, data: [*]const u8, len: usize) isize;
extern fn close(fd: c_int) c_int;

const period = (std.time.ns_per_s + 59) / 60;
const fastest = (std.time.ns_per_s + 119) / 120;
const timeout = 200 * std.time.ns_per_ms;
const Pending = std.atomic.Value(bool);

fn frameDeadline(pulse: u64, next: *u64) u64 {
    const due = @max(pulse, next.*);
    next.* = due + fastest;
    return due;
}

const Display = struct {
    raw: [2]c_int,
    ticks: [2]c_int,
    link: *anyopaque,
    worker: std.Thread,

    fn closePipe(pair: [2]c_int) void {
        _ = close(pair[0]);
        _ = close(pair[1]);
    }

    fn start(id: u32, queued: *Pending) ?Display {
        var raw: [2]c_int = undefined;
        var ticks: [2]c_int = undefined;
        if (bh_term_pipe(&raw) != 0) return null;
        if (bh_term_pipe(&ticks) != 0) {
            closePipe(raw);
            return null;
        }
        const link = aster_start_display(raw[1], id) orelse {
            closePipe(raw);
            closePipe(ticks);
            return null;
        };
        queued.store(false, .release);
        const worker = std.Thread.spawn(.{}, pulses, .{ raw[0], ticks[1], queued }) catch {
            aster_stop_display(link);
            closePipe(raw);
            closePipe(ticks);
            return null;
        };
        return .{ .raw = raw, .ticks = ticks, .link = link, .worker = worker };
    }

    fn pulses(input: c_int, output: c_int, queued: *Pending) void {
        var buf: [128]u8 = undefined;
        var next = bh_term_now();
        while (true) {
            const n = bh_term_read(input, &buf, buf.len);
            if (n <= 0) return;
            const now = bh_term_now();
            const phase = @as(u64, buf[@intCast(n - 1)]) * 10 * std.time.ns_per_us;
            const due = frameDeadline(now + phase, &next);
            bh_term_sleep(due -| bh_term_now());
            // 主循环忙时最多保留一次刷新机会，恢复后不补送已经过时的节拍。
            if (!queued.swap(true, .acq_rel) and bh_term_write(output, "x", 1) != 1)
                queued.store(false, .release);
        }
    }

    fn stop(self: Display) void {
        if (macos) aster_stop_display(self.link);
        _ = close(self.raw[1]);
        self.worker.join();
        _ = close(self.raw[0]);
        closePipe(self.ticks);
    }
};

pub const Clock = struct {
    active: bool = false,
    local: bool,
    id: u32 = 0,
    next_check: u64 = 0,
    next_timer: u64 = 0,
    native_until: u64 = 0,
    display: ?Display = null,
    queued: Pending = Pending.init(false),

    pub fn enable(self: *Clock, now: u64) void {
        if (self.active) return;
        self.active = true;
        self.next_timer = now + period;
        self.next_check = 0;
        self.native_until = if (self.local) now + timeout else 0;
        self.refresh(now);
    }

    pub fn disable(self: *Clock) void {
        if (self.display) |display| display.stop();
        self.display = null;
        self.active = false;
    }

    fn refresh(self: *Clock, now: u64) void {
        if (!macos or !self.local or now < self.next_check) return;
        self.next_check = now + std.time.ns_per_s;
        const id = aster_target_display();
        if (self.display != null and id == self.id and now < self.native_until) return;
        if (self.display) |display| display.stop();
        self.display = Display.start(id, &self.queued);
        if (self.display == null) self.native_until = now;
        self.id = id;
    }

    pub fn fd(self: *const Clock) c_int {
        return if (self.display) |display| display.ticks[0] else -1;
    }

    pub fn wait(self: *const Clock, now: u64) u64 {
        if (!self.active) return timeout;
        if (now < self.native_until) return self.native_until - now;
        return self.next_timer -| now;
    }

    pub fn tick(self: *Clock, now: u64, native: bool) bool {
        if (!self.active) return false;
        if (native) {
            var buf: [1]u8 = undefined;
            _ = bh_term_read(self.fd(), &buf, 1);
            self.queued.store(false, .release);
            self.native_until = now + timeout;
        }
        self.refresh(now);
        if (now < self.native_until) return native;
        if (now < self.next_timer) return false;
        self.next_timer += period;
        if (self.next_timer <= now) self.next_timer = now + period;
        return true;
    }
};

test "native pulses track 24 through 360 Hz with a 120 Hz ceiling and no catch-up burst" {
    for ([_]f64{ 24, 30, 59.94, 60, 90, 119.88, 120, 144, 165, 240, 360 }) |hz| {
        const input: u64 = @intFromFloat(@round(std.time.ns_per_s / hz));
        const phase = std.math.clamp(input / 6, 1_200_000, 2_500_000);
        var next: u64 = 0;
        var wake: u64 = 0;
        var pulse = input;
        for (0..500) |_| {
            const read = @max(wake, pulse);
            pulse += ((read - pulse) / input + 1) * input;
            const due = frameDeadline(read + phase, &next);
            if (wake != 0) try std.testing.expectEqual(@max(input, fastest), due - wake);
            wake = due;
        }
        const late = wake + 80 * std.time.ns_per_ms;
        try std.testing.expectEqual(late, frameDeadline(late, &next));
        try std.testing.expectEqual(late + fastest, frameDeadline(late, &next));
    }
}

test "native callback silence falls back to absolute 60 Hz deadlines and idle stops ticks" {
    var clock = Clock{ .local = false, .active = true, .next_timer = period, .native_until = timeout };
    try std.testing.expect(!clock.tick(timeout - 1, false));
    try std.testing.expect(clock.tick(timeout, false));
    try std.testing.expectEqual(period, clock.wait(timeout));
    try std.testing.expect(!clock.tick(timeout + period / 2, false));
    try std.testing.expect(clock.tick(timeout + period, false));
    clock.disable();
    try std.testing.expect(!clock.tick(2 * timeout, false));
    try std.testing.expectEqual(timeout, clock.wait(2 * timeout));
}
