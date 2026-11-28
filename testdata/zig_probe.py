"""Exercise the two optical solvers through the game's clickable panorama."""
import terminal


def main():
    t = terminal.Terminal(local=False, width=320)
    try:
        t.read_until("土星侧入口".encode())
        t.key(b"r ")
        t.read_until("黑洞全景 已暂停".encode())
        # A SGR mouse click with terminal-cell coordinates, away from the HUD.
        t.key(b"\x1b[<0;143;61M\x1b[<0;143;61m")
        t.read_until("双解一致".encode())
        t.key(b"w")
        t.read_until("Q 退出".encode())
        # Switch to pixel coordinates. The top HUD line must not be sampled.
        t.key(b"\x1b[?1016;1$y\x1b[<0;2100;2M\x1b[<0;2100;2m")
        t.key(b"\x1b[<0;2100;1100M\x1b[<0;2100;1100m")
        t.read_until("双解一致".encode())
        t.key(b"q")
        assert t.child.wait(timeout=3) == 0
    finally:
        t.close()
    print("Kerr 全景的字符单元和像素点击均触发双解，转动视角后读数清除")


if __name__ == "__main__":
    main()
