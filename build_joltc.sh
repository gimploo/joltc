#!/bin/bash

set -e

rm -rf ./build

JOLTC_DIR="./"

cmake -S "$JOLTC_DIR" -B "$JOLTC_DIR/build" -G Ninja -DCMAKE_BUILD_TYPE=Debug \
    -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
    -DCMAKE_C_FLAGS="-g -O0 -gdwarf-4" \
    -DCMAKE_CXX_FLAGS="-g -O0 -gdwarf-4" \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON\
    -DJPH_BUILD_SHARED=OFF -DJPH_SAMPLES=OFF -DJPH_TESTS=OFF -DJPH_INSTALL=OFF -DGENERATE_DEBUG_SYMBOLS=ON || {
        echo -e "[!] ${red}Failed to configure joltc${reset}"
        exit 1
    }

cmake --build "$JOLTC_DIR/build" --config Debug --parallel || {
    echo -e "[!] ${red}Failed to build joltc${reset}"
    exit 1
}
