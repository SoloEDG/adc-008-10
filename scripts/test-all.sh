#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
npm run test:native
python3 scripts/test-service.py
clang++ -std=c++17 -O1 -g -fsanitize=address,undefined native/test-cpu.cpp -o native/test-cpu
./native/test-cpu
npm run typecheck
npm test
npm run build
