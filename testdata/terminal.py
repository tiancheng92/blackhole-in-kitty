"""在 macOS 或 Linux 上运行 zig build，然后运行 python3 testdata/terminal.py。"""
import base64
import ctypes
import fcntl
import mmap
import os
from pathlib import Path
import pty
import re
import select
import signal
import struct
import subprocess
import sys
import termios
import time
import zlib

EXE = (Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "zig-out/bin/blackhole").resolve()
SHARED = rb"\x1b_Ga=([Tf]),t=s,[^;]+;([^\x1b]+)\x1b\\"
DIRECT = rb"\x1b_Ga=T,f=32,o=z,[^;]+;"
RESTORE = rb"\x1b\[\?1049l"


class Terminal:
    def __init__(self, local=True, width=256):
        self.master, self.slave = pty.openpty()
        self.saved = termios.tcgetattr(self.slave)
        fcntl.ioctl(self.slave, termios.TIOCSWINSZ, struct.pack("HHHH", 120, 240, 3840, 2197))
        env = dict(os.environ, TERM_PROGRAM="ghostty", SSH_CONNECTION="" if local else "test")
        self.child = subprocess.Popen([EXE, "--width", str(width)], stdin=self.slave,
                                      stdout=self.slave, stderr=self.slave, env=env)
        self.buf = b""

    def key(self, data):
        os.write(self.master, data)

    def read_until(self, pattern, timeout=8):
        end = time.monotonic() + timeout
        while True:
            match = re.search(pattern, self.buf)
            if match:
                self.buf = self.buf[match.end():]
                return match
            left = end - time.monotonic()
            assert left > 0 and select.select([self.master], [], [], left)[0], pattern
            self.buf += os.read(self.master, 65536)

    def compressed_frame(self, after_header=None):
        match = self.read_until(rb"a=T,f=32,o=z,s=(\d+),v=(\d+),[^;]+m=([01]);")
        width, height, chunk = int(match[1]), int(match[2]), match[3]
        if after_header is not None:
            after_header()
        data = bytearray()
        while True:
            data += base64.b64decode(self.read_until(rb"([A-Za-z0-9+/=]+)\x1b\\")[1], validate=True)
            if chunk == b"0":
                break
            chunk = self.read_until(rb"\x1b_Gm=([01]);")[1]
        pixels = zlib.decompress(data)
        assert len(pixels) == width * height * 4 and min(pixels[3::4]) == 255
        assert len(data) < len(pixels)
        return width, height, pixels

    def shared(self, action, size=None):
        match = self.read_until(SHARED)
        assert match[1] == action
        name = base64.b64decode(match[2])
        assert re.fullmatch(rb"/bh-[0-9a-f]{16}", name)
        libc = ctypes.CDLL(None)
        if size is not None:
            w, h = size
            length = w * h * 4
            assert f",s={w},v={h},S={length},".encode() in match[0]
            fd = libc.shm_open(name, os.O_RDONLY, 0)
            assert fd >= 0
            try:
                with mmap.mmap(fd, length, access=mmap.ACCESS_READ) as pixels:
                    assert pixels[-1] == 255  # Alpha of the last pixel in the enlarged frame.
            finally:
                os.close(fd)
        assert libc.shm_unlink(name) == 0

    def close(self):
        try:
            if self.child.poll() is None:
                self.key(b"q")
            self.child.wait(timeout=3)
        finally:
            if self.child.poll() is None:
                self.child.kill()
                self.child.wait()
            os.close(self.master)
            os.close(self.slave)


def failures():
    t = Terminal()
    try:
        t.shared(b"T")
        t.key(b"t")  # Prepare the next frame before the first placement replies.
        time.sleep(0.12)
        t.key(b"\x1b_Gi=75,p=1;ENOENT:placement failed\x1b\\")
        t.read_until(DIRECT)
    finally:
        t.close()

    t = Terminal()
    try:
        t.shared(b"T")
        t.key(b"\x1b_Gi=75,p=1;OK\x1b\\t")
        t.shared(b"f")
        time.sleep(0.12)
        t.key(b"\x1b_Gi=75,r=1;ENOENT:edit failed\x1b\\")
        t.shared(b"T")
        t.key(b"\x1b_Gi=75,p=1;OK\x1b\\")
        t.shared(b"T")
    finally:
        t.close()


def check_idle_departure():
    t = Terminal()
    try:
        t.shared(b"T")
        t.read_until(rb"\x1b\[\?2026l")
        t.key(b"\x1b_Gi=75,p=1;OK\x1b\\")
        time.sleep(0.5)  # Resize after the parked clock has stopped.
        fcntl.ioctl(t.slave, termios.TIOCSWINSZ, struct.pack("HHHH", 50, 80, 256, 250))
        t.child.send_signal(signal.SIGWINCH)
        t.shared(b"T", size=(256, 240))  # Two HUD rows occupy 10 of the 250 pixels.
        t.key(b"\x1b_Gi=75,p=1;OK\x1b\\")
        time.sleep(0.5)  # Let the parked display clock stop again before takeoff.
        t.key(b"t")
        departing = "去程（滑行）".encode()
        assert t.read_until(re.escape(departing) + rb"|\x1b_Ga=")[0] == departing
        t.shared(b"f")
        t.key(b"\x1b_Gi=75,r=1;OK\x1b\\")
        t.read_until("去程（推进）".encode())
    finally:
        t.close()


def check_compressed_frame():
    t = Terminal(local=False, width=256)
    try:
        # Coalesce commands while the first RGBA stream drains.
        t.compressed_frame(lambda: t.key(b"rkkk "))
        t.read_until(DIRECT)
        t.read_until("黑洞全景 已暂停  自旋 \\+0.900".encode())
    finally:
        t.close()


def check_remote_frame_limit():
    t = Terminal(local=False, width=64)
    try:
        t.read_until(rb"\x1b\[\?2026l")
        frames = bytearray()
        start = time.monotonic()
        while time.monotonic() - start < 1.0:
            t.key(b"d")
            until = time.monotonic() + 0.003
            while (left := until - time.monotonic()) > 0 and select.select([t.master], [], [], left)[0]:
                frames += os.read(t.master, 65536)
        elapsed = time.monotonic() - start
        count = len(re.findall(DIRECT, frames))
        assert 1 < count <= 60 * elapsed + 2, (count, elapsed)
        print(f"Remote PTY under rapid input: {count / elapsed:.1f} frames/s")
    finally:
        t.close()


def quit_while_blocked():
    t = Terminal(local=False, width=3840)
    try:
        t.read_until(DIRECT)
        time.sleep(0.12)  # Leave the output queue full, then deliver Q on the input side.
        start = time.monotonic()
        t.key(b"q")
        assert t.child.wait(timeout=1.5) == 0
        elapsed_ms = (time.monotonic() - start) * 1000
        assert termios.tcgetattr(t.slave) == t.saved
        t.read_until(rb"\x18\x1b\\\x1b\[\?2026l\x1b_Ga=d,d=I,i=75,q=2\x1b\\", timeout=1)
        t.read_until(RESTORE, timeout=1)
        print(f"Exited congested 4K frame in {elapsed_ms:.0f} ms, termios and alternate screen restored")
    finally:
        t.close()


def check_linux_input_and_signal():
    t = Terminal(local=True, width=128)
    try:
        # Linux uses compressed Kitty frames for both local and SSH terminals.
        w, h, original = t.compressed_frame()
        assert w == 128 and h > 0 and max(original[0::4]) - min(original[0::4]) > 64
        t.key(b" ")
        t.read_until("黑洞全景 已暂停".encode())
        # No 1016 acknowledgement yet: coordinates are character cells.
        t.key(b"\x1b[<0;143;61M\x1b[<0;143;61m")
        t.read_until("双解一致".encode())
        t.key(b"d")
        _, _, rotated = t.compressed_frame()
        assert rotated != original
        t.read_until("Q 退出".encode())
        # Advertise pixel mouse coordinates, then click the rendered frame.
        t.key(b"\x1b[?1016;1$y\x1b[<0;2100;1100M\x1b[<0;2100;1100m")
        t.read_until("双解一致".encode())
        t.child.send_signal(signal.SIGTERM)
        assert t.child.wait(timeout=3) == 0
        assert termios.tcgetattr(t.slave) == t.saved
        t.read_until(RESTORE)
        print(f"Linux PTY: {w}x{h} RGBA, keyboard, cell/pixel mouse and SIGTERM restoration passed")
    finally:
        t.close()


if __name__ == "__main__":
    if sys.platform == "darwin":
        failures()
        check_idle_departure()
        check_compressed_frame()
        check_remote_frame_limit()
        quit_while_blocked()
        print("Kitty delayed placement/edit replies, direct RGBA and congested 4K exit passed")
    elif sys.platform.startswith("linux"):
        check_compressed_frame()
        check_linux_input_and_signal()
    else:
        raise SystemExit("Requires a macOS or Linux PTY.")
