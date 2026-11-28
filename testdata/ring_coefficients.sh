#!/bin/sh
# 测试与游戏使用同一份运行时散射求解器。系数经管道交给测试，不写入项目。
set -eu
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
xcrun clang -O3 -DRING_TABLE_EXPORT ring_transport.c -o "$work/table"
"$work/table" /dev/stdout
