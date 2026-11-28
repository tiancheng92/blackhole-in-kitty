# 星槎 · 终端黑洞航行模拟

从土星环旁起飞，穿过虫洞，在旋转黑洞附近停泊。一趟航程把 8 小时的模拟时间压缩为 26 秒。星空、光环、吸积盘和船体光影全部实时渲染，无需贴图。

[播放 26 秒航线](docs/media/voyage.mp4) · [开始航行](#开始航行) · [从源码构建](#从源码构建)

![Kerr 黑洞的暗影、斜向吸积盘，以及盘面光线被引力弯成的上下两条亮弧](docs/media/kerr-panorama.png)

## 开始航行

在装有 Ghostty 的 Apple Silicon Mac 上，从项目目录运行单文件程序。需要 macOS 12 或更高版本，且 GPU 支持 Metal 渲染阶段的光线追踪。

```sh
./blackhole --game-window
```

**按 `T` 起飞**，再按 `V` 切换远近机位。空格暂停，`Q` 退出。抵达黑洞侧停泊站后，按 `G` 飞往黑洞近轨。等飞船悬停，按 `F` 自由落体，穿过视界。

### 26 秒穿越视频

<video controls playsinline preload="none" width="960" poster="docs/media/voyage-poster.jpg" src="docs/media/voyage.mp4">
  <a href="docs/media/voyage.mp4"><img src="docs/media/voyage-poster.jpg" alt="播放从土星侧穿越虫洞的完整航线" width="960"></a>
</video>

以飞船的第三人称机位，从土星侧入口一路跟到黑洞侧停泊站。[打开 MP4 视频 · 720p · 30 FPS](docs/media/voyage.mp4)

### Linux 黑洞全景

Linux 版使用多核 CPU 绘制黑洞全景，支持转动视角、调自旋和点击追踪光线。用支持 Kitty 图形协议的终端，从源码构建后启动。

```sh
python3 tools/build_zig.py
./zig-out/bin/blackhole -width 640
```

`J` / `K` 调整自旋，`0` 切换到无自旋黑洞。SSH 会话由本地终端显示画面。交互模式要求标准输入和输出均连接到终端。

## 航线与操作

| macOS 航段 | 可以做什么 |
| --- | --- |
| 虫洞入口 | `T` 直接穿越。`O` 环绕虫洞，再按一次减速悬停。环绕途中也可用 `T` 切入穿越。 |
| 黑洞侧停泊站 | 状态栏出现「E 对接」时，按 `E` 与旋转环舱同步并靠拢。按 `G` 前往黑洞近轨，或按 `T` 返航。 |
| 黑洞近轨 | 悬停后可按 `B` 飞回喉口，或按 `T` 经喉口返回土星侧。 |
| 自由落体 | 在全景、已对接或黑洞近轨悬停时按 `F`。飞船从 `10 M` 处径向下落，穿过 `2 M` 视界，到 `0.8 M` 结束。`I` 切换投射船体阴影的吸积盘像阶次。 |

| 两个平台的通用操作 | 按键 |
| --- | --- |
| 转动与变焦 | 方向键或 `W A S D` 转动。滚轮或 `+` / `-` 变焦。`M` 开关左键拖动。 |
| 暂停与曝光 | 空格暂停或继续，暂停时仍可调整视角。`[` / `]` 每次降低或提高 0.25 EV。 |
| 检查一束光 | 在黑洞全景中显示状态栏、关闭拖动，再单击画面。改变取景会清除读数。 |
| 重置与退出 | `R` 结束当前航段，重置到启动自旋和默认视角的全景。`H` 或 `?` 显隐状态栏，`Q` 或 `Ctrl+C` 退出。 |

共同的启动参数有 `-width`（渲染长边上限，默认 3840，范围 64–4096）和 `-spin`（初始自旋，默认 0.6，范围 −0.998 至 +0.998）。`--game-window` 会打开独立的最大化、不透明 Ghostty 窗口并关闭模糊，在已有的兼容终端也可直接运行 `./blackhole`。

## 可以观察什么

![土星及其光环，卡西尼缝和环面投影](docs/media/saturn-rings.png)

- **土星环**　从默认停泊位置按 `A` 九次、`W` 五次、`+` 十次，看环缝、土星在环上的阴影以及环在云顶的投影。致密 B 环会多次散射阳光，亮度随观测方向变化。
- **飞船后甲板**　从默认位置按 `V`、`D` 四次、`S` 二十二次，再按 `T`。起飞时推进废热使两组百叶打开，滑行时底板降温，叶片重新合拢。
- **黑洞全景**　按 `R` 进入全景。吸积盘背面的光绕过黑洞，在暗影上方和下方形成弧像。显示状态栏、关闭鼠标拖动后，点击画面可查看该束光的去向。

全景使用 Kerr 时空，跨视界自由落体使用 Schwarzschild 时空，虫洞采用假设的静态球对称模型。各场景的物理参数、近似条件和观测资料见模型说明。[光线与物理模型](docs/physics.md)

<details>
<summary>用命令行追踪一束光</summary>

两个平台都能比较 kerrz 的椭圆积分半解析解与基于 Zigularity 势函数、Tsit5 系数的独立数值解。倾角以度计，可在非交互环境中运行。

```sh
# 无穷远观察者，参数依次为自旋、倾角、像平面坐标 α 和 β（单位 M）
./zig-out/bin/blackhole --trace 0.94 60 6 -4

# 有限半径的局部零角动量观察者，参数依次为自旋、倾角、半径、向内光线的右分量和上分量
./zig-out/bin/blackhole --trace-local 0.94 57.295779513 160 0.036 -0.025
```

第一例中，两种解均给出「逃至无穷远」，前两次过赤道的半径约为 `9.7390 M` 和 `8.8241 M`。只有交点位于吸积盘内外缘之间才会遇到发光物质。接近临界轨道时，捕获或逃逸的数值分类可能不稳定。

</details>

## 实显与构建

M5 Max 的 120 Hz Ghostty 窗口中，3554 × 2024 的 26 秒航线实测接近刷新率上限。本次默认构建两趟平均 **118.79 FPS**。macOS 本机使用共享内存送帧，Linux 和 SSH 使用压缩传输，目标最高 60 FPS。[编译参数对照与实显记录](docs/performance.md)

### 从源码构建

在仓库根目录运行。需要 Python 3、curl 和支持 xz 的 tar，macOS 还需要 Xcode Command Line Tools。构建脚本优先使用已安装的 Zig 0.15.2，也可用环境变量 `ZIG` 指定对应版本。首次构建会按需下载编译器和固定版本的 kerrz、zad、libdeflate，校验后缓存到 `.zig-cache/native`。

```sh
python3 tools/build_zig.py
./zig-out/bin/blackhole --help
```

**构建单文件发行版**

```sh
python3 tools/build_zig.py --release
```

产物为 `zig-out/bin/blackhole-compact`。发行版使用 `ReleaseSafe` 并在链接时精简符号，macOS 构建会自动完成本机临时签名。需要按内部函数名分析性能时，可使用普通构建的 `zig-out/bin/blackhole`。

`zig build` 和 `zig build test` 也调用上述脚本。在 macOS SDK 27.2 上，若 Zig 0.15.2 在链接构建工具时失败，可直接使用 Python 入口。交叉编译静态 Linux 程序支持 `aarch64-linux-musl` 和 `x86_64-linux-musl`。以下命令生成 x86-64 可执行文件。

```sh
python3 tools/build_zig.py --target x86_64-linux-musl --output zig-out/bin/blackhole-linux-x86_64
```

```sh
# 当前平台的原生测试与终端交互回归
python3 tools/build_zig.py --test
python3 testdata/terminal.py ./zig-out/bin/blackhole

# macOS 的全景点击探针、Metal 光照和长弧积分回归
python3 testdata/zig_probe.py ./zig-out/bin/blackhole
swift testdata/penumbra.swift
swift testdata/rings.swift
swift testdata/arc_queue.swift
```

安装 NumPy 和 SciPy 后，可运行 `python3 testdata/ellis_rf.py` 将虫洞积分表与 SciPy 参考值对照。飞船网格已随程序提供，可用 `python3 tools/mesh_bake.py /tmp/rebuilt-ship.meshz` 从几何定义重新生成。

kerrz 和 zad 使用 GPLv3。Zigularity 与 zigode 的移植代码使用 MIT 许可。[依赖版本与校验值](deps/kerrz/fetch.py) · [kerrz 许可](deps/kerrz/LICENSE) · [Zigularity / zigode 许可](deps/zigularity/LICENSE)
