#!/usr/bin/env python3
"""按飞船和空间站的几何定义生成小端 SHM1 网格。

用法：python3 tools/mesh_bake.py 输出.meshz
"""

from dataclasses import dataclass
import argparse
import math
from pathlib import Path
import struct
import zlib


def sin_cos(angle):
    return math.sin(angle), math.cos(angle)


@dataclass(frozen=True)
class Point:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def __add__(self, other):
        return Point(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other):
        return Point(self.x - other.x, self.y - other.y, self.z - other.z)

    def __mul__(self, scale):
        return Point(self.x * scale, self.y * scale, self.z * scale)

    def cross(self, other):
        return Point(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def unit(self):
        return self * (1.0 / math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z))


@dataclass(frozen=True)
class Material:
    color: tuple[float, float, float]
    metal: float
    emission: float = 0.0


CERAMIC = Material((0.59, 0.6, 0.56), 0.25)
IVORY = Material((0.82, 0.79, 0.68), 0.18)
GRAPHITE = Material((0.055, 0.07, 0.077), 0.65)
ALLOY = Material((0.52, 0.56, 0.58), 0.81)
TITANIUM = Material((0.32, 0.38, 0.4), 0.85)
FOIL = Material((0.67, 0.36, 0.085), 0.78)
OXIDE = Material((0.59, 0.14, 0.044), 0.4)
GLASS = Material((0.018, 0.083, 0.126), 0.91, 0.025)
CELLS = Material((0.032, 0.067, 0.105), 0.71)
ICE_LAMP = Material((0.36, 0.79, 0.98), 0.2, 1.5)
AMBER_LAMP = Material((1.0, 0.23, 0.055), 0.2, 1.0)
NAV_GREEN = Material((0.09, 0.88, 0.34), 0.2, 0.95)


@dataclass(frozen=True)
class Section:
    z: float
    w: float
    low: float
    high: float


class ShipMesh:
    def __init__(self):
        self.vertices = []
        self.indices = []
        self.exterior_count = 0
        self.origin = Point()
        self.angle = 0.0
        self.pitch = 0.0
        self.rotating = 0.0

    def vector(self, p):
        if self.pitch != 0:
            s, c = sin_cos(self.pitch)
            p = Point(p.x, c * p.y - s * p.z, s * p.y + c * p.z)
        s, c = sin_cos(self.angle)
        return Point(c * p.x - s * p.y, s * p.x + c * p.y, p.z)

    def vertex(self, p, n, material):
        p = self.vector(p) + self.origin
        n = self.vector(n)
        index = len(self.vertices)
        self.vertices.append(
            [
                p.x,
                p.y,
                p.z,
                self.rotating,
                n.x,
                n.y,
                n.z,
                material.metal,
                *material.color,
                material.emission,
                -1.0,
                -1.0,
                -1.0,
                -1.0,
            ]
        )
        return index

    # 四次超椭球让软垫表面较平，接缝圆滑。
    # 使用曲面方程的梯度计算软垫肩部过渡区的连续法线。
    def cushion(self, center, half, mat):
        slices = 20
        stacks = 8
        start = len(self.vertices)

        def root(v):
            return math.copysign(math.sqrt(abs(v)), v)

        for j in range(stacks + 1):
            sz, rad = sin_cos(math.pi * (j / stacks - 0.5))
            for i in range(slices):
                sy, cx = sin_cos(math.tau * i / slices)
                x, y, z = (root(rad * cx), root(rad * sy), root(sz))
                n = Point(x * x * x / half.x, y * y * y / half.y, z * z * z / half.z).unit()
                self.vertex(center + Point(x * half.x, y * half.y, z * half.z), n, mat)
        for j in range(stacks):
            for i in range(slices):
                a = start + j * slices + i
                b = start + j * slices + (i + 1) % slices
                if j > 0:
                    self.indices.extend([a, b, a + slices])
                if j + 1 < stacks:
                    self.indices.extend([b, b + slices, a + slices])

    def cockpit(self):
        upholstery = Material(color=[0.26, 0.235, 0.19], metal=0.05, emission=0.0)
        webbing = Material(color=[0.42, 0.2, 0.07], metal=0.12, emission=0.0)
        liner = Material(color=[0.105, 0.135, 0.14], metal=0.14, emission=0.0)
        display = Material(color=[0.025, 0.055, 0.06], metal=0.12, emission=0.5)
        self.origin = Point()
        # 下沉的脚部空间、舱尾承压隔板和侧壁共同遮住侧窗内可直视舱外的缝隙。
        self.block(Point(0.0, 0.063, 0.355), Point(0.159, 0.007, 0.207), 0.01, liner)
        self.block(Point(0.0, -0.019, 0.175), Point(0.165, 0.096, 0.008), 0.017, liner)
        for x in [-0.154, 0.154]:
            self.block(Point(x, -0.006, 0.365), Point(0.008, 0.07, 0.19), 0.006, liner)
            self.bar(Point(x * 0.94, -0.018, 0.205), Point(x * 0.94, -0.018, 0.5), 0.004, TITANIUM)
        for side in [-1.0, 1.0]:
            x = side * 0.07
            # 坐垫、两侧支撑与头枕之间留有间隙。
            self.block(Point(x, 0.027, 0.337), Point(0.041, 0.012, 0.055), 0.01, GRAPHITE)
            self.cushion(Point(x, 0.008, 0.349), Point(0.037, 0.01, 0.045), upholstery)
            for sign in [-1.0, 1.0]:
                self.block(
                    Point(x + sign * 0.043, -0.011, 0.347), Point(0.005, 0.009, 0.034), 0.004, GRAPHITE
                )
                self.bar(
                    Point(x + sign * 0.028, 0.06, 0.312),
                    Point(x + sign * 0.028, 0.031, 0.328),
                    0.004,
                    TITANIUM,
                )
            self.origin = Point(x, -0.036, 0.299)
            self.pitch = 0.25
            self.block(Point(), Point(0.045, 0.051, 0.009), 0.012, GRAPHITE)
            for j in range(4):
                self.cushion(Point(0.0, -0.032 + 0.022 * j, 0.012), Point(0.035, 0.0108, 0.009), upholstery)
            for sign in [-1.0, 1.0]:
                self.bar(Point(sign * 0.016, -0.05, 0.0), Point(sign * 0.016, -0.069, 0.0), 0.003, TITANIUM)
                self.block(Point(sign * 0.039, -0.001, 0.014), Point(0.005, 0.041, 0.012), 0.004, liner)
                self.quad(
                    Point(sign * 0.023, -0.044, 0.0225),
                    Point(sign * 0.015, -0.044, 0.0225),
                    Point(sign * 0.004, 0.038, 0.0235),
                    Point(sign * 0.012, 0.038, 0.0235),
                    webbing,
                )
                self.block(Point(sign * 0.015, -0.016, 0.024), Point(0.0058, 0.002, 0.0017), 0.001, TITANIUM)
            self.block(Point(0.0, 0.034, 0.023), Point(0.01, 0.006, 0.003), 0.002, ALLOY)
            self.cushion(Point(0.0, -0.077, 0.002), Point(0.03, 0.016, 0.013), liner)
            self.cushion(Point(0.0, -0.077, 0.006), Point(0.028, 0.014, 0.013), upholstery)
            self.origin = Point()
            self.pitch = 0.0
            # 外侧扶手六自由度姿态操纵杆（RHC）与脚踏方向舵导轨组件
            stick_x = x + side * 0.043
            self.block(Point(stick_x, -0.022, 0.366), Point(0.0075, 0.004, 0.009), 0.002, ALLOY)
            self.bar(
                Point(stick_x, -0.024, 0.365), Point(stick_x - side * 0.003, -0.046, 0.372), 0.0036, GRAPHITE
            )
            self.block(
                Point(stick_x - side * 0.0035, -0.05, 0.374), Point(0.0055, 0.005, 0.0065), 0.002, TITANIUM
            )
            self.block(
                Point(stick_x - side * 0.0035, -0.055, 0.376), Point(0.0025, 0.002, 0.0025), 0.001, OXIDE
            )
            for pedal_s in [-1.0, 1.0]:
                px = x + pedal_s * 0.018
                self.bar(Point(px, 0.054, 0.445), Point(px, 0.054, 0.502), 0.0025, TITANIUM)
                self.block(Point(px, 0.042, 0.488), Point(0.009, 0.012, 0.0035), 0.0015, ALLOY)
        # 后舱壁承压储物柜与设备模块（置于顶灯后方，不遮挡舱内照明光线）
        for sx in [-0.095, 0.0, 0.095]:
            self.block(Point(sx, -0.028, 0.186), Point(0.036, 0.042, 0.006), 0.004, TITANIUM)
            self.block(Point(sx, -0.028, 0.193), Point(0.031, 0.036, 0.0025), 0.002, IVORY)
        # 仪表嵌入遮光罩下方的斜面板，上方增设双座光学平视显示器（HUD）衍射组合镜与告警灯条。
        self.origin = Point(0.0, -0.071, 0.452)
        self.pitch = -0.065
        self.block(Point(), Point(0.113, 0.011, 0.035), 0.009, GRAPHITE)
        self.block(Point(0.0, -0.018, 0.034), Point(0.112, 0.006, 0.005), 0.004, liner)
        for idx, lamp_x in enumerate([-0.022, 0.0, 0.022]):
            mat = (NAV_GREEN, ICE_LAMP, AMBER_LAMP)[idx]
            self.block(Point(lamp_x, -0.015, 0.03), Point(0.0045, 0.0018, 0.0022), 0.001, mat)
        for x in [-0.055, 0.055]:
            self.block(Point(x, -0.012, 0.0), Point(0.041, 0.004, 0.028), 0.004, TITANIUM)
            self.block(Point(x, -0.016, 0.0), Point(0.039, 0.002, 0.026), 0.002, GRAPHITE)
            self.panel(
                [
                    Point(x - 0.032, -0.0184, -0.021),
                    Point(x + 0.032, -0.0184, -0.021),
                    Point(x + 0.032, -0.0184, 0.021),
                    Point(x - 0.032, -0.0184, 0.021),
                ],
                display,
            )
            for j in range(-1, 2):
                self.block(Point(x + 0.014 * j, -0.014, -0.03), Point(0.004, 0.003, 0.002), 0.001, IVORY)
            # 平视显示器（HUD）双侧支架与倾斜半透组合镜
            for hs in [-1.0, 1.0]:
                self.bar(
                    Point(x + hs * 0.024, -0.022, 0.022),
                    Point(x + hs * 0.022, -0.043, 0.006),
                    0.0018,
                    TITANIUM,
                )
            self.quad(
                Point(x - 0.021, -0.024, 0.021),
                Point(x + 0.021, -0.024, 0.021),
                Point(x + 0.02, -0.042, 0.007),
                Point(x - 0.02, -0.042, 0.007),
                GLASS,
            )
        self.pitch = 0.0
        self.origin = Point()
        # 中央控制台：双发节流阀台、T 型平移手柄（THC）与带红护盖的应急分离电门
        self.block(Point(0.0, 0.002, 0.371), Point(0.015, 0.021, 0.052), 0.006, liner)
        self.block(Point(0.0, -0.02, 0.344), Point(0.011, 0.003, 0.016), 0.002, ALLOY)
        self.bar(Point(0.0, -0.022, 0.344), Point(0.0, -0.036, 0.347), 0.0026, TITANIUM)
        self.bar(Point(-0.011, -0.036, 0.347), Point(0.011, -0.036, 0.347), 0.0032, GRAPHITE)
        self.block(Point(0.0, -0.021, 0.408), Point(0.0055, 0.0035, 0.006), 0.0015, OXIDE)
        for x in [-0.0055, 0.0055]:
            self.bar(Point(x, -0.016, 0.379), Point(x, -0.032, 0.387), 0.0025, TITANIUM)
            self.block(Point(x, -0.034, 0.388), Point(0.0045, 0.0032, 0.0065), 0.002, ALLOY)

    def quad(self, a, b, c, d, mat):
        n = (b - a).cross(c - a).unit()
        i = self.vertex(a, n, mat)
        self.vertex(b, n, mat)
        self.vertex(c, n, mat)
        self.vertex(d, n, mat)
        self.indices.extend([i, i + 1, i + 2, i, i + 2, i + 3])

    # 记录顶点到面板真实边缘的距离，使相邻两个三角形的表面处理连续。
    def panel(self, q, mat):
        first = len(self.vertices)
        self.quad(q[0], q[1], q[2], q[3], mat)
        for i, a in enumerate(q):
            axis = (q[(i + 1) % 4] - a).unit()
            for j, b in enumerate(q):
                cross = (b - a).cross(axis)
                self.vertices[first + j][12 + i] = math.sqrt(
                    cross.x * cross.x + cross.y * cross.y + cross.z * cross.z
                )

    # 带倒角的压条高于舷窗玻璃，回折边遮住承压密封条。
    def canopy_pane(self, q):
        n = (q[1] - q[0]).cross(q[3] - q[0]).unit()
        if n.y > 0.0:
            n = n * -1.0

        def inset(i, width, height):
            a = q[i]
            u = (q[(i + 1) % 4] - a).unit()
            v = (q[(i + 3) % 4] - a).unit()
            cross = u.cross(v)
            along = width / math.sqrt(cross.x * cross.x + cross.y * cross.y + cross.z * cross.z)
            return a + (u + v) * along + n * height

        pane = [Point()] * 4
        profile = [
            [0.0, 0.0],
            [0.0015, 0.006],
            [0.0052, 0.006],
            [0.0068, 0.004],
            [0.0073, 0.0004],
            [0.009, 0.0],
        ]
        materials = [GRAPHITE, TITANIUM, ALLOY, GRAPHITE, GRAPHITE]
        for i in range(len(pane)):
            j = (i + 1) % 4
            for k, mat in enumerate(materials):
                a, b = (profile[k], profile[k + 1])
                self.quad(
                    inset(i, a[0], a[1]),
                    inset(j, a[0], a[1]),
                    inset(j, b[0], b[1]),
                    inset(i, b[0], b[1]),
                    mat,
                )
            pane[i] = inset(i, 0.009, 0.0)
        self.panel(pane, GLASS)

    # 平整的端面和倒角保留了各块装甲板的轮廓。
    def block(self, p, half, bevel, mat):
        x, y, z = (half.x, half.y, half.z)
        b = min(bevel, x * 0.65, y * 0.65)
        ring = [
            Point(x - b, y, 0.0),
            Point(-x + b, y, 0.0),
            Point(-x, y - b, 0.0),
            Point(-x, -y + b, 0.0),
            Point(-x + b, -y, 0.0),
            Point(x - b, -y, 0.0),
            Point(x, -y + b, 0.0),
            Point(x, y - b, 0.0),
        ]
        lip = min(b * 0.32, z * 0.48)

        def inset(v):
            return Point(v.x * (1.0 - lip / x), v.y * (1.0 - lip / y), 0.0)

        for k, a in enumerate(ring):
            v = ring[(k + 1) % 8]
            top = p + Point(0.0, 0.0, z - lip)
            bottom = p + Point(0.0, 0.0, -z + lip)
            self.quad(bottom + a, bottom + v, top + v, top + a, mat)
            for sign in [-1.0, 1.0]:
                n = Point(0.0, 0.0, sign)
                cap = p + n * z
                edge = p + n * (z - lip)
                ai, vi = (cap + inset(a), cap + inset(v))
                self.quad(edge + a, edge + v, vi, ai, mat)
                i = self.vertex(cap, n, mat)
                self.vertex(ai, n, mat)
                self.vertex(vi, n, mat)
                self.indices.extend([i, i + 1, i + 2])

    # 开口的圆台也用于构成钟形喷管、碟形天线反射面和法兰套环。
    def tube(self, a, b, r0, r1, sides, mat):
        axis = b - a
        n = axis.unit()
        reference = Point(0.0, 0.0, 1.0)
        if abs(n.z) > 0.85:
            reference = Point(1.0, 0.0, 0.0)
        u = n.cross(reference).unit()
        v = n.cross(u)
        first = len(self.vertices)
        for j in range(sides + 1):
            s, c = sin_cos(math.tau * j / sides)
            dir = u * c + v * s
            normal = (
                dir + n * ((r0 - r1) / math.sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z))
            ).unit()
            self.vertex(a + dir * r0, normal, mat)
            self.vertex(b + dir * r1, normal, mat)
            if j > 0:
                i = first + j * 2
                self.indices.extend([i - 2, i, i + 1, i - 2, i + 1, i - 1])

    def bar(self, a, b, r, mat):
        self.tube(a, b, r, r, 8, mat)

    # 环形机械法兰端盖，封闭管口并提供精确单位法线。
    def annulus(self, center, axis, r_in, r_out, sides, mat):
        n = axis.unit()
        reference = Point(0.0, 0.0, 1.0)
        if abs(n.z) > 0.85:
            reference = Point(1.0, 0.0, 0.0)
        u = n.cross(reference).unit()
        v = n.cross(u)
        first = len(self.vertices)
        for j in range(sides + 1):
            s, c = sin_cos(math.tau * j / sides)
            dir = u * c + v * s
            self.vertex(center + dir * r_in, n, mat)
            self.vertex(center + dir * r_out, n, mat)
            if j > 0:
                i = first + j * 2
                self.indices.extend([i - 2, i - 1, i + 1, i - 2, i + 1, i])

    def habitat(self):
        self.block(Point(), Point(0.108, 0.215, 0.09), 0.043, GRAPHITE)
        for y in [-0.11, 0.106]:
            self.block(Point(0.0, y, 0.006), Point(0.129, 0.093, 0.105), 0.036, CERAMIC)
            # 外侧惠普尔微流星体防护双层装甲板与支撑柱
            self.block(Point(0.136, y, -0.028), Point(0.0035, 0.078, 0.042), 0.002, ALLOY)
            for sy in [-0.058, 0.058]:
                self.bar(Point(0.126, y + sy, -0.028), Point(0.136, y + sy, -0.028), 0.003, TITANIUM)
            self.block(Point(0.012, y, 0.111), Point(0.098, 0.081, 0.004), 0.014, GRAPHITE)
            self.block(Point(0.012, y, 0.114), Point(0.09, 0.074, 0.008), 0.013, IVORY)
            self.block(Point(-0.055, y, 0.125), Point(0.011, 0.064, 0.002), 0.002, OXIDE)
            for j in range(-2, 3):
                self.block(Point(0.127, y + j * 0.027, 0.041), Point(0.004, 0.011, 0.026), 0.002, TITANIUM)
                self.block(Point(0.13, y + j * 0.027, 0.041), Point(0.004, 0.0085, 0.022), 0.002, GLASS)
        # 面向环心的多窗穹顶观测舱（Cupola）与窗框压条
        self.block(Point(-0.116, -0.002, 0.018), Point(0.016, 0.076, 0.052), 0.009, TITANIUM)
        for j in range(-2, 3):
            y = -0.002 + j * 0.026
            self.block(Point(-0.131, y, 0.018), Point(0.0035, 0.0095, 0.036), 0.002, GLASS)
        # 气闸舱口、12 组径向闭锁卡爪、状态信标与舱外作业扶手。
        self.tube(Point(0.018, 0.105, 0.122), Point(0.018, 0.105, 0.133), 0.056, 0.051, 24, TITANIUM)
        self.annulus(Point(0.018, 0.105, 0.133), Point(0.0, 0.0, 1.0), 0.036, 0.051, 24, ALLOY)
        self.tube(Point(0.018, 0.105, 0.133), Point(0.018, 0.105, 0.138), 0.038, 0.002, 24, GRAPHITE)
        for j in range(12):
            s, c = sin_cos(math.tau * j / 12.0)
            x, y = (0.018 + 0.05 * c, 0.105 + 0.05 * s)
            self.bar(Point(x, y, 0.126), Point(x, y, 0.136), 0.0032, IVORY)
            self.bar(Point(0.018 + 0.038 * c, 0.105 + 0.038 * s, 0.134), Point(x, y, 0.134), 0.0022, TITANIUM)
        self.block(Point(0.082, 0.105, 0.124), Point(0.005, 0.006, 0.004), 0.002, NAV_GREEN)
        for y in [-0.18, -0.03, 0.18]:
            self.bar(Point(-0.11, y, 0.09), Point(-0.147, y, 0.145), 0.0065, TITANIUM)
        self.bar(Point(-0.147, -0.18, 0.145), Point(-0.147, 0.18, 0.145), 0.0055, FOIL)
        self.bar(Point(0.118, -0.175, 0.098), Point(0.118, 0.175, 0.098), 0.0038, IVORY)

    def tank_bay(self):
        self.block(Point(0.0, 0.0, -0.07), Point(0.135, 0.201, 0.032), 0.02, GRAPHITE)
        for j in range(-1, 2):
            x = j * 0.091
            r = 0.049

            def at(y):
                return Point(x, y, 0.035)

            # 圆润分段半球封头与多层隔热金箔（MLI）低温贮箱
            dome = [
                (-0.184, 0.006, TITANIUM),
                (-0.176, 0.025, TITANIUM),
                (-0.163, 0.04, ALLOY),
                (-0.146, r, FOIL),
                (0.146, r, FOIL),
                (0.163, 0.04, ALLOY),
                (0.176, 0.025, TITANIUM),
                (0.184, 0.006, TITANIUM),
            ]
            for (y0, r0, _), (y1, r1, mat) in zip(dome, dome[1:]):
                self.tube(at(y0), at(y1), r0, r1, 20, mat)
            for y in [-0.115, -0.038, 0.038, 0.115]:
                self.tube(at(y), at(y + 0.01), r + 0.0032, r + 0.0032, 20, GRAPHITE)
            # 测地线交叉承力撑杆
            for y in [-0.11, 0.11]:
                for sx in [-1.0, 1.0]:
                    self.bar(
                        Point(x + sx * 0.042, y, 0.015),
                        Point(x + sx * 0.022, y * 0.65, -0.042),
                        0.0035,
                        TITANIUM,
                    )
            self.bar(at(0.184), Point(x, 0.195, 0.092), 0.0085, OXIDE)
            self.bar(at(-0.184), Point(x, -0.192, 0.078), 0.0065, TITANIUM)
            for y in [-0.113, 0.098]:
                self.block(Point(x, y, 0.089), Point(0.013, 0.009, 0.006), 0.002, ALLOY)
        self.bar(Point(-0.115, 0.195, 0.092), Point(0.115, 0.195, 0.092), 0.009, TITANIUM)
        self.bar(Point(-0.115, -0.192, 0.078), Point(0.115, -0.192, 0.078), 0.007, FOIL)
        # 低温泄压排气管汇与截止阀组
        for x in [-0.045, 0.045]:
            self.block(Point(x, 0.195, 0.098), Point(0.012, 0.01, 0.01), 0.003, OXIDE)
            self.tube(Point(x, 0.195, 0.108), Point(x, 0.205, 0.132), 0.0045, 0.0065, 10, TITANIUM)

    def service_bay(self):
        self.block(Point(), Point(0.092, 0.19, 0.091), 0.019, TITANIUM)
        self.block(Point(0.0, -0.074, 0.071), Point(0.108, 0.096, 0.052), 0.023, CERAMIC)
        self.block(Point(0.023, -0.076, 0.126), Point(0.063, 0.067, 0.005), 0.009, GRAPHITE)
        for j in range(9):
            y = -0.131 + 0.0136 * j
            self.block(Point(0.023, y, 0.134), Point(0.059, 0.0025, 0.006), 0.002, TITANIUM)
        for x in [-0.071, -0.051]:
            self.bar(Point(x, -0.158, 0.128), Point(x, -0.158, 0.158), 0.004, OXIDE)
            self.bar(Point(x, -0.158, 0.158), Point(x, 0.011, 0.158), 0.004, FOIL)
            self.bar(Point(x, 0.011, 0.158), Point(x, 0.011, 0.112), 0.004, TITANIUM)
        for i in range(4):
            y = 0.043 + 0.036 * i
            self.block(Point(0.0, y, 0.107), Point(0.081, 0.011, 0.02), 0.004, GRAPHITE)
        # 太阳翼 β 旋转驱动关节、展开桁架与双翼电池阵
        self.tube(Point(0.088, 0.0, 0.004), Point(0.128, 0.0, 0.008), 0.028, 0.024, 18, ALLOY)
        self.bar(Point(0.122, 0.0, 0.008), Point(0.375, 0.0, 0.033), 0.013, FOIL)
        for k in range(4):
            x0 = 0.13 + 0.058 * k
            x1 = x0 + 0.058
            z0 = 0.009 + 0.0055 * k
            y_alt = 0.028 if k % 2 == 0 else -0.028
            self.bar(Point(x0, y_alt, z0 - 0.014), Point(x1, -y_alt, z0 - 0.009), 0.003, TITANIUM)
        for j in range(2):
            x = 0.208 + 0.144 * j
            for side in [-1.0, 1.0]:
                yc = side * 0.106
                self.block(Point(x, yc, 0.028), Point(0.068, 0.086, 0.006), 0.003, TITANIUM)
                self.block(Point(x, yc, 0.036), Point(0.064, 0.082, 0.0025), 0.002, CELLS)
                for k in range(-2, 3):
                    y = yc + k * 0.03
                    self.quad(
                        Point(x - 0.063, y, 0.0395),
                        Point(x + 0.063, y, 0.0395),
                        Point(x + 0.063, y + 0.0018, 0.0395),
                        Point(x - 0.063, y + 0.0018, 0.0395),
                        FOIL,
                    )
            self.bar(Point(x, -0.194, 0.041), Point(x, 0.194, 0.041), 0.0025, ALLOY)
        # 背向氨回路高温辐射散热翼板（IVORY 高反射涂层）
        self.bar(Point(0.085, 0.0, -0.058), Point(0.295, 0.0, -0.082), 0.007, OXIDE)
        self.block(Point(0.215, 0.0, -0.085), Point(0.095, 0.132, 0.0035), 0.003, IVORY)
        for k in range(-2, 3):
            y = k * 0.048
            self.bar(Point(0.125, y, -0.08), Point(0.305, y, -0.089), 0.0022, TITANIUM)

    def comm_bay(self):
        self.block(Point(), Point(0.117, 0.193, 0.077), 0.037, CERAMIC)
        self.block(Point(0.019, 0.094, 0.081), Point(0.09, 0.065, 0.022), 0.01, FOIL)
        # 32 段旋转抛物面卡塞格伦高增益深空天线与四脚副反射面馈源
        center = Point(0.0, -0.065, 0.095)
        axis = Point(-0.22, 0.28, 0.94).unit()

        def tip(h):
            return center + axis * h

        self.tube(tip(0.0), tip(0.068), 0.026, 0.034, 16, GRAPHITE)
        dish = [
            (0.066, 0.006, TITANIUM),
            (0.072, 0.038, IVORY),
            (0.081, 0.064, IVORY),
            (0.094, 0.088, IVORY),
            (0.11, 0.109, IVORY),
            (0.121, 0.118, ALLOY),
        ]
        for (h0, r0, _), (h1, r1, mat) in zip(dish, dish[1:]):
            self.tube(tip(h0), tip(h1), r0, r1, 32, mat)
        self.annulus(tip(0.121), axis, 0.112, 0.121, 32, TITANIUM)
        self.tube(tip(0.068), tip(0.106), 0.014, 0.009, 16, FOIL)
        u = axis.cross(Point(1.0, 0.0, 0.0)).unit()
        v = axis.cross(u)
        for i in range(4):
            s, c = sin_cos(math.tau * i / 4.0)
            self.bar(tip(0.118) + u * (c * 0.11) + v * (s * 0.11), tip(0.188), 0.0032, TITANIUM)
        self.tube(tip(0.178), tip(0.194), 0.016, 0.006, 16, FOIL)
        self.annulus(tip(0.178), axis * -1.0, 0.001, 0.016, 16, ALLOY)
        # 副 Ka 波段相控阵平板天线与双筒星敏感器遮光罩
        self.bar(Point(0.042, 0.112, 0.102), Point(0.055, 0.125, 0.148), 0.007, TITANIUM)
        self.block(Point(0.058, 0.128, 0.154), Point(0.036, 0.038, 0.005), 0.003, ALLOY)
        self.block(Point(0.058, 0.128, 0.16), Point(0.032, 0.034, 0.002), 0.002, CELLS)
        for sy in [-0.022, 0.022]:
            st_base = Point(-0.062, 0.088 + sy, 0.098)
            st_dir = Point(-0.35, 0.18, 0.92).unit()
            self.tube(st_base, st_base + st_dir * 0.044, 0.011, 0.014, 14, GRAPHITE)
            self.annulus(st_base + st_dir * 0.038, st_dir, 0.001, 0.012, 14, GLASS)
        self.bar(Point(0.081, 0.15, 0.1), Point(0.105, 0.16, 0.32), 0.004, TITANIUM)
        for j in range(4):
            y = -0.145 + j * 0.073
            self.block(Point(0.113, y, -0.004), Point(0.013, 0.028, 0.043), 0.005, GRAPHITE)
            self.block(Point(0.128, y, 0.004), Point(0.004, 0.02, 0.028), 0.003, TITANIUM)

    # 承压套筒位于检修导轨下方，沿相邻舱段之间的弦线延伸，外覆管路托架与法兰环。
    def transfer_sleeve(self, next):
        def at(t):
            return next * t + Point(0.0, 0.0, -0.024)

        self.tube(at(0.23), at(0.77), 0.048, 0.048, 24, GRAPHITE)
        for t in [0.3, 0.34, 0.66, 0.7]:
            self.tube(at(t - 0.009), at(t), 0.048, 0.066, 24, TITANIUM)
            self.tube(at(t), at(t + 0.012), 0.066, 0.066, 24, ALLOY)
            self.tube(at(t + 0.012), at(t + 0.018), 0.066, 0.048, 24, GRAPHITE)
        for j in range(6):
            t = 0.37 + 0.047 * j
            self.tube(at(t), at(t + 0.016), 0.048, 0.056, 20, TITANIUM)
            self.tube(at(t + 0.016), at(t + 0.032), 0.056, 0.048, 20, GRAPHITE)
        # 套筒外侧高压电缆与热控流体管汇
        side = Point(-next.y, next.x, 0.0).unit()
        for s, mat in [(-1.0, FOIL), (1.0, OXIDE)]:
            off = side * (s * 0.058) + Point(0.0, 0.0, 0.028)
            self.bar(at(0.25) + off, at(0.75) + off, 0.0055, mat)

    # 固定对接适配器采用同心截面。后端对接口配备 6 组异体同构导向花瓣与光学瞄准十字靶标。
    def docking_adapter(self):
        def z(h):
            return Point(0.0, 0.0, h)

        profile = [
            (0.125, 0.166, ALLOY),
            (0.102, 0.216, TITANIUM),
            (0.092, 0.22, ALLOY),
            (0.085, 0.204, GRAPHITE),
            (0.063, 0.203, GRAPHITE),
            (0.056, 0.218, ALLOY),
            (0.043, 0.214, TITANIUM),
            (0.018, 0.174, TITANIUM),
            (-0.129, 0.174, GRAPHITE),
            (-0.16, 0.198, TITANIUM),
            (-0.177, 0.197, ALLOY),
            (-0.181, 0.157, ALLOY),
            (-0.166, 0.147, GRAPHITE),
            (-0.137, 0.141, GRAPHITE),
            (-0.131, 0.122, ALLOY),
            (-0.098, 0.121, TITANIUM),
            (-0.095, 0.001, GRAPHITE),
        ]
        for (h0, r0, _), (h1, r1, surface) in zip(profile, profile[1:]):
            self.tube(z(h0), z(h1), r0, r1, 64, surface)
        self.annulus(z(0.125), Point(0.0, 0.0, 1.0), 0.085, 0.166, 48, TITANIUM)
        self.tube(z(0.125), z(0.134), 0.085, 0.002, 32, GRAPHITE)
        # 6 片外张异体同构捕获导向花瓣（APAS Petals）
        for i in range(6):
            self.angle = math.tau * i / 6.0
            petal = [
                Point(0.156, -0.036, -0.179),
                Point(0.156, 0.036, -0.179),
                Point(0.184, 0.025, -0.208),
                Point(0.184, -0.025, -0.208),
            ]
            self.panel(petal, ALLOY)
            self.bar(Point(0.178, 0.0, -0.176), Point(0.172, 0.0, -0.198), 0.0045, TITANIUM)
        for i in range(8):
            self.angle = math.tau * i / 8.0
            self.block(Point(0.202, 0.0, 0.063), Point(0.026, 0.024, 0.046), 0.009, TITANIUM)
            self.bar(Point(0.22, -0.03, 0.064), Point(0.22, 0.03, 0.064), 0.011, GRAPHITE)
            self.block(Point(0.203, 0.0, 0.106), Point(0.026, 0.016, 0.009), 0.004, ALLOY)
            self.tube(Point(0.181, 0.0, -0.179), Point(0.181, 0.0, -0.187), 0.008, 0.006, 8, TITANIUM)
            if i % 2 == 0:
                self.block(Point(0.14, 0.0, -0.157), Point(0.013, 0.026, 0.018), 0.009, ALLOY)
                self.block(
                    Point(0.192, 0.0, -0.182),
                    Point(0.005, 0.005, 0.004),
                    0.002,
                    NAV_GREEN if i == 0 else AMBER_LAMP,
                )
        self.angle = 0.0
        # 中央对接口光学交会十字靶标
        for hx, hy in [(0.042, 0.004), (0.004, 0.042)]:
            self.block(Point(0.0, 0.0, -0.098), Point(hx, hy, 0.0025), 0.001, IVORY)

    def radiator_louvers(self, center_x):
        # 后甲板顺船壳坡度安装，烘焙闭合工况，叶片绕各自的横向铰轴开启。
        hull_origin = self.origin
        stern_z = -0.264
        slope = (0.128 - 0.092) / 0.17
        deck_pitch = math.atan(slope)
        deck = hull_origin + Point(center_x, -0.092 - (stern_z + 0.29) * slope - 0.003, stern_z)
        self.origin, self.pitch = deck, deck_pitch
        white_coating = Material((0.79, 0.80, 0.79), 0.04)
        self.block(Point(0, 0, 0.071), Point(0.048, 0.002, 0.071), 0.001, white_coating)
        for x in [-0.049, 0.049]:
            self.block(Point(x, -0.004, 0.071), Point(0.0025, 0.005, 0.071), 0.001, TITANIUM)
        for i in range(6):
            z = 0.005 + 0.022 * i
            self.tube(Point(-0.051, -0.007, z), Point(0.051, -0.007, z), 0.0018, 0.0018, 8, TITANIUM)
            hinge = deck + self.vector(Point(0, -0.007, z))
            self.origin = hinge
            first = len(self.vertices)
            self.block(Point(0, 0, 0.0105), Point(0.046, 0.0009, 0.0105), 0.0006, ALLOY)
            # 普通非面板的 edge.x 为 −1；−2/−3 标识左/右扇叶，yz 存铰轴的艇壳坐标。
            for vertex in self.vertices[first:]:
                vertex[12:15] = [-2.0 if center_x < 0 else -3.0, hinge.y, hinge.z]
            self.origin = deck
        self.origin, self.pitch = hull_origin, 0.0

    def command_boat(self):
        # 宽阔的双发动机船尾、后掠翼面与厚钝的装甲船首。
        sections = [
            Section(z=-0.29, w=0.18, low=-0.092, high=0.034),
            Section(z=-0.12, w=0.251, low=-0.128, high=0.084),
            Section(z=0.22, w=0.151, low=-0.105, high=0.1),
            Section(z=0.47, w=0.103, low=-0.056, high=0.052),
            Section(z=0.61, w=0.037, low=-0.016, high=0.019),
        ]

        def corners(s):
            return [
                Point(-s.w, s.low * 0.25, s.z),
                Point(-s.w * 0.69, s.low, s.z),
                Point(s.w * 0.69, s.low, s.z),
                Point(s.w, s.low * 0.25, s.z),
                Point(s.w * 0.63, s.high, s.z),
                Point(-s.w * 0.63, s.high, s.z),
            ]

        for j in range(1, len(sections)):
            a, b = (corners(sections[j - 1]), corners(sections[j]))
            for k in range(len(a)):
                n = (k + 1) % 6
                mat = CERAMIC
                if k == 3 or k == 4:
                    mat = GRAPHITE
                # 蒙皮之间的伸缩缝隙露出下方的衬板。
                self.quad(a[k], a[n], b[n], b[k], GRAPHITE)
                across, along = (a[n] - a[k], b[k] - a[k])
                normal = across.cross(along).unit()
                if normal.x * a[k].x + normal.y * a[k].y < 0.0:
                    normal = normal * -1.0

                def skin_point(x, y):
                    near = a[k] + across * x
                    far = b[k] + (b[n] - b[k]) * x
                    return near + (far - near) * y + normal * 0.0028

                for strip in range(2):
                    lo, hi = (0.009 + 0.5 * strip, 0.491 + 0.5 * strip)
                    skin = mat
                    if k == 0 or k == 2:
                        skin = ALLOY
                    q = [
                        skin_point(0.012, lo),
                        skin_point(0.988, lo),
                        skin_point(0.988, hi),
                        skin_point(0.012, hi),
                    ]
                    face = [Point()] * 4
                    for i, v in enumerate(q):
                        edge_across = (q[(i + 1) % 4] - v).unit()
                        edge_along = (q[(i + 3) % 4] - v).unit()
                        face[i] = v + (edge_across + edge_along) * 0.0018 + normal * 0.0012
                    self.panel(face, skin)
                    for i, v in enumerate(face):
                        next = (i + 1) % 4
                        self.quad(v, face[next], q[next], q[i], skin)
                    for i, v in enumerate(q):
                        w = q[(i + 1) % 4]
                        lip = normal * -0.003
                        self.quad(v, w, w + lip, v + lip, TITANIUM)
        for j in [0, len(sections) - 1]:
            s = sections[j]
            a = corners(s)
            n_cap = Point(0.0, 0.0, -1.0) if j == 0 else Point(0.0, 0.0, 1.0)
            for k in range(1, 5):
                i = self.vertex(a[0], n_cap, GRAPHITE)
                self.vertex(a[k], n_cap, GRAPHITE)
                self.vertex(a[k + 1], n_cap, GRAPHITE)
                self.indices.extend([i, i + 1, i + 2])

        # 碳-碳复合材料钝头前缘鼻锥帽（RCC Nose Dome）与前视交会激光雷达/星敏光学窗口
        def nose_axis(z):
            return Point(0.0, 0.0015, z)

        nose_dome = [
            (0.61, 0.024, GRAPHITE),
            (0.628, 0.02, GRAPHITE),
            (0.642, 0.013, GRAPHITE),
            (0.652, 0.004, GRAPHITE),
        ]
        for (z0, r0, _), (z1, r1, mat) in zip(nose_dome, nose_dome[1:]):
            self.tube(nose_axis(z0), nose_axis(z1), r0, r1, 20, mat)
        self.annulus(nose_axis(0.652), Point(0.0, 0.0, 1.0), 0.0005, 0.004, 20, GRAPHITE)

        # 尾部中央辅助轨道机动发动机（OMS）与涡轮泵排气口组件
        def oms(z):
            return Point(0.0, -0.014, z)

        self.tube(oms(-0.285), oms(-0.322), 0.036, 0.026, 20, TITANIUM)
        self.tube(oms(-0.32), oms(-0.376), 0.022, 0.039, 24, FOIL)
        self.tube(oms(-0.376), oms(-0.332), 0.035, 0.016, 24, GRAPHITE)
        self.annulus(oms(-0.332), Point(0.0, 0.0, -1.0), 0.001, 0.016, 20, ICE_LAMP)
        for sx in [-0.044, 0.044]:
            self.tube(Point(sx, 0.024, -0.288), Point(sx, 0.028, -0.322), 0.009, 0.011, 12, OXIDE)
        for sign in [-1.0, 1.0]:

            def p(x, y, z):
                return Point(sign * x, y, z)

            # 前机身交会光学激光雷达窗口与前向反作用控制系统（RCS）微推力喷口
            self.tube(p(0.036, -0.048, 0.505), p(0.036, -0.052, 0.522), 0.0095, 0.0085, 14, TITANIUM)
            self.annulus(p(0.036, -0.051, 0.519), Point(0.0, -0.22, 0.975), 0.0008, 0.0075, 14, GLASS)
            self.tube(p(0.068, -0.018, 0.542), p(0.075, -0.02, 0.542), 0.0055, 0.004, 10, GRAPHITE)
            wing = [
                p(0.12, -0.014, 0.28),
                p(0.321, -0.025, -0.125),
                p(0.356, -0.025, -0.26),
                p(0.153, -0.035, -0.227),
            ]
            self.panel(wing, CERAMIC)
            for j in range(len(wing)):
                n = (j + 1) % 4
                off = Point(0.0, 0.025, 0.0)
                self.quad(wing[j], wing[n], wing[n] + off, wing[j] + off, GRAPHITE)
            # 后掠机翼碳-碳前缘防热瓦护套与前缘航行识别灯（左舷琥珀红、右舷翠绿）
            self.bar(p(0.122, -0.002, 0.276), p(0.323, -0.012, -0.124), 0.011, GRAPHITE)
            self.block(p(0.214, -0.018, 0.088), Point(0.009, 0.006, 0.018), 0.003, TITANIUM)
            self.block(
                p(0.221, -0.018, 0.088),
                Point(0.004, 0.004, 0.012),
                0.002,
                AMBER_LAMP if sign < 0.0 else NAV_GREEN,
            )
            # 分段内外侧升降副翼（Elevons）与作动筒整流罩
            for seg in range(2):
                f0 = 0.04 + 0.5 * seg
                f1 = 0.46 + 0.5 * seg
                e_in = wing[3] + (wing[2] - wing[3]) * f0
                e_out = wing[3] + (wing[2] - wing[3]) * f1
                flap = [
                    e_in + Point(0.0, 0.002, -0.004),
                    e_out + Point(0.0, 0.002, -0.004),
                    e_out + Point(0.0, 0.008, -0.036),
                    e_in + Point(0.0, 0.008, -0.034),
                ]
                self.panel(flap, ALLOY)
                mid = (e_in + e_out) * 0.5
                self.block(mid + Point(0.0, -0.008, 0.012), Point(0.008, 0.006, 0.022), 0.003, TITANIUM)
            # 翼尖外倾双垂尾安定面（Ranger 标志性斜置翼梢小翼）
            fin_outer = [
                p(0.326, -0.022, -0.118),
                p(0.356, -0.022, -0.262),
                p(0.386, -0.126, -0.284),
                p(0.362, -0.118, -0.188),
            ]
            fin_inner = [
                p(0.319, -0.022, -0.118),
                p(0.349, -0.022, -0.262),
                p(0.38, -0.126, -0.284),
                p(0.356, -0.118, -0.188),
            ]
            self.panel(fin_outer, CERAMIC)
            self.panel([fin_inner[1], fin_inner[0], fin_inner[3], fin_inner[2]], CERAMIC)
            for j in range(4):
                n = (j + 1) % 4
                self.quad(fin_outer[j], fin_outer[n], fin_inner[n], fin_inner[j], GRAPHITE)
            self.bar(fin_outer[0], fin_outer[3], 0.0055, GRAPHITE)
            self.quad(
                p(0.139, -0.032, 0.16),
                p(0.268, -0.035, -0.097),
                p(0.25, -0.037, -0.127),
                p(0.155, -0.035, 0.092),
                OXIDE,
            )
            # 多面座舱盖带金属窗框和狭窄的侧面小窗。
            a, b, c, d = (
                p(0.007, -0.185, -0.037),
                p(0.144, -0.145, -0.04),
                p(0.082, -0.124, 0.241),
                p(0.007, -0.139, 0.289),
            )
            left = a + (d - a) * 0.44
            right = b + (c - b) * 0.44
            self.quad(a, d, p(0.0, d.y, d.z), p(0.0, a.y, a.z), GRAPHITE)
            self.canopy_pane([a, b, right, left])
            self.canopy_pane([left, right, c, d])
            side_front, side_aft = (p(0.136, -0.067, 0.214), p(0.194, -0.068, -0.053))
            self.canopy_pane([b, c, side_front, side_aft])
            rim = [p(0.0, a.y, a.z), a, b, side_aft, side_front, c, d, p(0.0, d.y, d.z)]
            for i in range(1, len(rim)):
                u, v = (rim[i - 1], rim[i])

                def base(w):
                    return Point(w.x * 0.96, w.y + 0.065, w.z)

                self.quad(u, v, base(v), base(u), GRAPHITE)
            self.radiator_louvers(sign * 0.080)
            # 后背部 S 波段刀形通信天线
            self.block(p(0.032, -0.136, -0.215), Point(0.0022, 0.016, 0.024), 0.0015, IVORY)

            # 高精度双主等离子/聚变钟形发动机短舱：拉瓦尔曲面喷管、10 根再生冷却流道肋管、双液压万向作动筒与 7 孔喷注盘
            def axis(z):
                return p(0.156, 0.008, z)

            self.tube(axis(-0.145), axis(-0.305), 0.08, 0.07, 28, TITANIUM)
            for j in range(4):
                z = -0.168 - j * 0.032
                self.tube(axis(z), axis(z - 0.009), 0.0845, 0.0825, 28, GRAPHITE)
            bell = [
                (-0.303, 0.046, TITANIUM),
                (-0.332, 0.059, FOIL),
                (-0.368, 0.071, FOIL),
                (-0.408, 0.079, ALLOY),
            ]
            for (z0, r0, _), (z1, r1, mat) in zip(bell, bell[1:]):
                self.tube(axis(z0), axis(z1), r0, r1, 28, mat)
            for z_hoop in [-0.348, -0.388]:
                r_hoop = 0.065 if z_hoop > -0.36 else 0.076
                self.tube(axis(z_hoop), axis(z_hoop - 0.006), r_hoop, r_hoop, 28, ALLOY)
            for k in range(10):
                sr, cr = sin_cos(math.tau * k / 10.0)
                self.bar(
                    axis(-0.305) + Point(0.048 * cr, 0.048 * sr, 0.0),
                    axis(-0.406) + Point(0.08 * cr, 0.08 * sr, 0.0),
                    0.0024,
                    TITANIUM,
                )
            for g in [-1.0, 1.0]:
                self.bar(
                    axis(-0.285) + Point(g * 0.052, -0.042, 0.0),
                    axis(-0.342) + Point(g * 0.058, -0.022, 0.0),
                    0.0042,
                    ALLOY,
                )
            self.tube(axis(-0.408), axis(-0.33), 0.075, 0.036, 28, GRAPHITE)
            self.tube(axis(-0.329), axis(-0.325), 0.035, 0.002, 24, ICE_LAMP)
            for k in range(6):
                sr, cr = sin_cos(math.tau * k / 6.0)
                self.tube(
                    axis(-0.332) + Point(0.019 * cr, 0.019 * sr, 0.0),
                    axis(-0.326) + Point(0.019 * cr, 0.019 * sr, 0.0),
                    0.0055,
                    0.001,
                    10,
                    ICE_LAMP,
                )
            # 翼根气动整流四向姿态控制推进器舱（Quad RCS Pod）
            self.block(p(0.242, -0.056, -0.116), Point(0.026, 0.013, 0.032), 0.007, TITANIUM)
            self.block(p(0.242, -0.062, -0.116), Point(0.02, 0.008, 0.023), 0.004, ICE_LAMP)
            for dz in [-0.013, 0.013]:
                self.tube(
                    p(0.258, -0.058, -0.116 + dz), p(0.268, -0.061, -0.116 + dz), 0.006, 0.0045, 10, GRAPHITE
                )


def build_ship():
    ship = ShipMesh()
    ship.rotating = 1.0
    for i in range(8):
        a = i * math.tau / 8.0
        ship.angle = a
        ship.origin = Point(0.82 * math.cos(a), 0.82 * math.sin(a), 0.0)
        (ship.habitat, ship.tank_bay, ship.service_bay, ship.comm_bay)[i % 4]()
        next = Point(0.82 * math.cos(math.tau / 8.0) - 0.82, 0.82 * math.sin(math.tau / 8.0), 0.0)
        ship.transfer_sleeve(next)
        for z in [-0.06, 0.015]:
            start = Point(0.051, 0.0, z)
            ship.bar(
                start,
                next + Point(0.051 * math.cos(math.tau / 8.0), 0.051 * math.sin(math.tau / 8.0), z),
                0.021,
                TITANIUM,
            )
        ship.bar(Point(-0.055, 0.18, -0.06), Point(-0.114, 0.38, 0.015), 0.01, OXIDE)
        for y in [-0.15, 0.15]:
            for x in [-0.077, 0.077]:
                ship.bar(Point(x, y, -0.095), Point(x, y, -0.118), 0.012, GRAPHITE)
        ship.block(Point(-0.085, -0.17, 0.082), Point(0.016, 0.012, 0.008), 0.003, AMBER_LAMP)
        if i % 2 == 0:
            # 承压人员升降辐条通道管、加强环与立体沃伦桁架梁
            ship.tube(Point(-0.625, 0.0, -0.024), Point(-0.118, 0.0, -0.024), 0.029, 0.029, 16, CERAMIC)
            for r_idx in range(4):
                rx = -0.58 + 0.135 * r_idx
                ship.tube(Point(rx, 0.0, -0.024), Point(rx + 0.016, 0.0, -0.024), 0.033, 0.033, 16, TITANIUM)
            for y in [-0.048, 0.048]:
                ship.bar(Point(-0.688, y, -0.062), Point(-0.105, y, -0.062), 0.012, TITANIUM)
                ship.bar(Point(-0.635, y * 0.78, 0.012), Point(-0.115, y * 0.78, 0.012), 0.0075, ALLOY)
            for j in range(6):
                x = -0.683 + 0.094 * j
                y = -0.048 if j % 2 == 0 else 0.048
                ship.bar(Point(x, y, -0.062), Point(x + 0.094, -y, -0.062), 0.0075, GRAPHITE)
                ship.bar(Point(x + 0.047, y, -0.062), Point(x + 0.047, y * 0.78, 0.012), 0.0055, TITANIUM)
            ship.bar(Point(-0.64, 0.032, -0.004), Point(-0.13, 0.032, -0.004), 0.0065, FOIL)
    ship.angle = 0.0
    ship.origin = Point()
    ship.rotating = -1.0
    ship.docking_adapter()
    ship.rotating = 0.0
    ship.origin = Point(0.0, 0.0, 0.295)
    ship.command_boat()
    ship.exterior_count = len(ship.indices)
    ship.cockpit()
    return ship


def write_mesh(path):
    ship = build_ship()
    vertex = struct.Struct("<16f")
    raw = bytearray()
    for values in ship.vertices:
        raw.extend(vertex.pack(*values))
    raw.extend(struct.pack(f"<{len(ship.indices)}I", *ship.indices))
    path.write_bytes(
        struct.pack("<4sIII", b"SHM1", len(ship.vertices), len(ship.indices), ship.exterior_count)
        + zlib.compress(raw, 9)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    write_mesh(parser.parse_args().output)
