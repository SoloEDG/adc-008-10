#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
clang++ -std=c++17 -O3 -fno-fast-math -fobjc-arc -framework Foundation -framework Metal native/bench.mm -o native/bench
clang++ -std=c++17 -O3 -fno-fast-math -fobjc-arc -framework Foundation -framework Metal native/service.mm -o native/service
