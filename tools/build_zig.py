"""Build the Zig application for macOS/Metal or Linux/CPU."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".zig-cache" / "native"
ZIG = "0.15.2"
ARCH = {"arm64": "aarch64", "aarch64": "aarch64", "x86_64": "x86_64"}.get(platform.machine())
OS = {"Darwin": "macos", "Linux": "linux"}.get(platform.system())
TOOLCHAINS = {
    ("aarch64", "macos"): "3cc2bab367e185cdfb27501c4b30b1b0653c28d9f73df8dc91488e66ece5fa6b",
    ("x86_64", "macos"): "375b6909fc1495d16fc2c7db9538f707456bfc3373b14ee83fdd3e22b3d43f7f",
    ("aarch64", "linux"): "958ed7d1e00d0ea76590d27666efbf7a932281b3d7ba0c6b01b0ff26498f667f",
    ("x86_64", "linux"): "02aa270f183da276e5b5920b1dac44a63f1a49e55050ebde3aecc9eb82f93239",
}
LINUX_TARGETS = ("aarch64-linux-musl", "x86_64-linux-musl")
DEFLATE = "125856d4656e0feab660f94842f835923410c9281fedbcee64598c918da42b5a"


def run(*args):
    subprocess.run(args, check=True, cwd=ROOT)


def unpack(url, digest):
    dest = CACHE / digest
    if not dest.is_dir():
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
            path = Path(tmp)
            archive = path / "download"
            run("curl", "-fLsS", "--retry", "3", "-o", archive, url)
            if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
                sys.exit("依赖校验失败：" + url)
            tree = path / "source"
            tree.mkdir()
            run("tar", "-xf", archive, "-C", tree, "--strip-components=1")
            tree.rename(dest)
    return dest


def compiler():
    override = os.environ.get("ZIG")
    installed = override or shutil.which("zig")
    if installed and subprocess.check_output([installed, "version"], text=True).strip() == ZIG:
        return installed
    if override:
        sys.exit("ZIG 需要指向版本 " + ZIG)
    digest = TOOLCHAINS[ARCH, OS]
    return unpack(f"https://ziglang.org/download/{ZIG}/zig-{ARCH}-{OS}-{ZIG}.tar.xz", digest) / "zig"


def build(args):
    zig = compiler()
    fetch = ROOT / "deps/kerrz/fetch.py"
    optics = CACHE / ("optics-" + hashlib.sha256(fetch.read_bytes()).hexdigest())
    if not optics.is_dir():
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
            stage = Path(tmp) / "sources"
            run(sys.executable, fetch, stage)
            stage.rename(optics)
    deflate = unpack("https://github.com/ebiggers/libdeflate/releases/download/v1.26/libdeflate-1.26.tar.gz", DEFLATE)
    options = CACHE / "options.zig"
    options.write_text("pub const enable_tracy = false;\npub const test_numerical_tolerance: f64 = 1e-6;\n")
    deployment = "12.0"
    target = args.target or (f"{ARCH}-linux-musl" if OS == "linux" else f"{ARCH}-macos.{deployment}")
    linux = target in LINUX_TARGETS
    can_run = not linux or (OS == "linux" and target == f"{ARCH}-linux-musl")
    work = CACHE / target
    work.mkdir(exist_ok=True)
    obj = work / ("tests.o" if args.test else "game.o")
    command = "test-obj" if args.test else "build-obj"
    run(zig, command, *(["--test-no-exec"] if args.test else []), "-target", target, "-O", "ReleaseSafe", "-lc", "-I.",
        "--dep", "kerrz", "--dep", "zigularity", "-Mroot=blackhole.zig",
        "--dep", "zad", "--dep", "options", "-Mkerrz=" + str(optics / "kerrz/src/root.zig"),
        "-Mzad=" + str(optics / "zad/src/root.zig"), "-Moptions=" + str(options),
        "-Mzigularity=deps/zigularity/boyer_lindquist.zig", "-fcompiler-rt", "-femit-bin=" + str(obj))

    # Use the Apple SDK linker for its frameworks and Zig's musl toolchain for static Linux builds.
    sources = ["src/zig_terminal_os.c", "reference.cc"]
    if not linux:
        sources += ["metal_darwin.m", "src/display_link.c", "ring_transport.c"]
    sources += [str(deflate / "lib" / f) for f in (
        "arm/cpu_features.c", "x86/cpu_features.c", "adler32.c", "deflate_compress.c", "utils.c", "zlib_compress.c")]
    flags = ["-O3", "-target", target] if linux else ["-O3", "-mmacosx-version-min=" + deployment]
    objects = []
    for source in sources:
        cpp = source.endswith(".cc")
        driver = [zig, "c++" if cpp else "cc"] if linux else ["xcrun", "clang++" if cpp else "clang"]
        native = work / (Path(source).parent.name + "-" + Path(source).stem + ".o")
        extra = ["-fobjc-arc"] if source.endswith(".m") else []
        if linux and cpp:
            extra = ["-fno-exceptions", "-fno-rtti"]
        if target == "x86_64-linux-musl" and Path(source) == deflate / "lib/adler32.c":
            # Zig 0.15.2's Clang requires evex512 for the AVX-512 VNNI specialization.
            extra.append("-DLIBDEFLATE_ASSEMBLER_DOES_NOT_SUPPORT_AVX512VNNI")
        run(*driver, *flags, *extra, "-I", deflate, "-c", source, "-o", native)
        objects.append(native)

    default_dir = ROOT / "zig-out" / ("bin" if can_run else target)
    binary_name = "blackhole-compact" if args.release else "blackhole"
    output = (args.output or (work / "tests" if args.test else default_dir / binary_name)).resolve()
    output.parent.mkdir(exist_ok=True, parents=True)
    release_flags = ["-Wl,-S,-x"] if args.release else []
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        if linux:
            run(zig, "cc", "-target", target, "-static", *release_flags, "-o", staged, obj, *objects, "-lm", "-lpthread")
        else:
            run("xcrun", "clang++", *flags, "-Wl,-dead_strip", *release_flags, "-o", staged, obj, *objects,
                "-framework", "Foundation", "-framework", "Metal", "-framework", "CoreGraphics", "-framework", "CoreVideo")
            run("codesign", "--force", "--sign", "-", staged)
        os.replace(staged, output)
    if args.test and can_run:
        run(output)
    else:
        print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", action="store_true", help="生成精简符号的 ReleaseSafe 发行版 blackhole-compact")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--target", choices=LINUX_TARGETS, help="构建静态 Linux CPU 版，默认构建本机版本")
    args = parser.parse_args()
    if (ARCH, OS) not in TOOLCHAINS:
        sys.exit("构建主机需要 x86_64 或 ARM64 的 macOS 或 Linux。")
    CACHE.mkdir(exist_ok=True, parents=True)
    with (CACHE / "build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build(args)
