#!/bin/sh
set -eu
cd "$(dirname "$0")/.."

# ---- 跨平台 TypeScript 契约：类型、全部 node:test（含会话状态层）、前端构建 ----
npm run typecheck
npm test
npm run build

# ---- 会话层验收负载：交错隔离 / 重复合并 / 失败重试 / 状态占用 / p95 界限 ----
npm run accept:session

# ---- 原生 Metal 路径仅在 macOS + clang++（Foundation/Metal 框架）下可构建 ----
if [ "$(uname -s)" = "Darwin" ] && command -v clang++ >/dev/null 2>&1; then
  npm run test:native
  python3 scripts/test-service.py
  clang++ -std=c++17 -O1 -g -fsanitize=address,undefined native/test-cpu.cpp -o native/test-cpu
  ./native/test-cpu
else
  echo "test-all: 跳过 macOS/Metal 原生服务与基准检查（当前平台 $(uname -s) 无 clang++/Metal）。"
  echo "test-all: 会话层 TypeScript 测试与验收负载已在上方执行。"
  # CPU 算法头文件是标准 C++17，Linux 上可用 g++ 跑同一套手算/参考/尾形状 + ASan/UBSan。
  if command -v g++ >/dev/null 2>&1; then
    g++ -std=c++17 -O1 -g -fsanitize=address,undefined native/test-cpu.cpp -o native/test-cpu-linux
    ./native/test-cpu-linux
    rm -f native/test-cpu-linux
  else
    echo "test-all: 未找到 g++/clang++，跳过 native/test-cpu。"
  fi
fi

# ---- 黑盒 HTTP 负载（需要 python3 与已安装依赖；会自行拉起会话网关）----
if command -v python3 >/dev/null 2>&1 && [ -d node_modules/tsx ]; then
  python3 scripts/session_load.py
else
  echo "test-all: 跳过 scripts/session_load.py（缺少 python3 或 node_modules/tsx）。"
fi

echo "test-all: all applicable checks passed."
