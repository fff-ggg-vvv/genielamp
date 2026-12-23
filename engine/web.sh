#!/bin/bash
# The browser builds of both engines, into web/. Needs Emscripten (em++).
set -e; cd "$(dirname "$0")"; mkdir -p ../web
for pair in fast:128 max:512; do
  em++ -std=c++20 -O3 -msimd128 -fno-exceptions -DWIDE=${pair#*:} -o ../web/genielamp-${pair%:*}.mjs web.cpp -sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=worker,node -sALLOW_MEMORY_GROWTH -sMAXIMUM_MEMORY=2GB -sSTACK_SIZE=2MB -sEXPORTED_RUNTIME_METHODS=ccall,UTF8ToString,HEAPU8
done
