#include "juno/iq2_s_sme2.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr size_t rows = 128;
constexpr size_t blocks = 3;
constexpr size_t groups = 8;
constexpr size_t halves = 2;
constexpr size_t half_size = 16;
constexpr size_t magnitude_bytes = 256;
constexpr size_t sign_bytes = 128;

uint8_t magnitude(size_t row, size_t block, size_t group, size_t half, size_t x) {
    return uint8_t((row * 3 + block * 5 + group * 7 + half * 11 + x) % 3);
}

bool negative(size_t row, size_t block, size_t group, size_t half, size_t x) {
    return ((row * 13 + block * 7 + group * 3 + half + x * 5) & 1) != 0;
}

uint8_t scale(size_t row, size_t block, size_t group, size_t half) {
    return uint8_t(1 + (row + block * 3 + group * 5 + half * 7) % 31);
}

int8_t lhs_value(size_t block, size_t x) {
    return int8_t((block * 19 + x * 13 + 17) % 255 - 127);
}

}

int main() {
    constexpr std::array<int8_t, 3> magnitude_values{8, 25, 43};
    const size_t tiles = rows / 64;
    std::vector<int8_t> lhs(blocks * 256);
    std::vector<float> lhs_scales(blocks);
    std::vector<uint8_t> magnitudes(tiles * blocks * groups * halves * magnitude_bytes);
    std::vector<uint8_t> scales(tiles * blocks * groups * halves * 64);
    std::vector<uint8_t> signs(tiles * blocks * groups * halves * sign_bytes);
    std::vector<uint16_t> d(rows * blocks);
    std::vector<float> actual(rows);
    std::array<int8_t, 64> lut{};

    for (size_t value = 0; value < magnitude_values.size(); ++value) {
        lut[value * 4] = magnitude_values[value];
    }
    for (size_t block = 0; block < blocks; ++block) {
        lhs_scales[block] = 0.000125f * float(block + 1);
        for (size_t x = 0; x < 256; ++x) {
            lhs[block * 256 + x] = lhs_value(block, x);
        }
    }

    for (size_t tile = 0; tile < tiles; ++tile) {
        for (size_t block = 0; block < blocks; ++block) {
            for (size_t row = 0; row < 64; ++row) {
                const size_t global_row = tile * 64 + row;
                const __fp16 row_d = 0.001f * float(1 + (global_row + block * 3) % 17);
                std::memcpy(&d[(tile * blocks + block) * 64 + row], &row_d, sizeof(row_d));
                for (size_t group = 0; group < groups; ++group) {
                    for (size_t half = 0; half < halves; ++half) {
                        const size_t unit = ((tile * blocks + block) * groups + group) * halves + half;
                        scales[unit * 64 + row] = scale(global_row, block, group, half);
                        for (size_t x = 0; x < half_size; ++x) {
                            const uint8_t symbol = magnitude(global_row, block, group, half, x);
                            const size_t slot = (x / 4) * 256 + row * 4 + x % 4;
                            magnitudes[unit * magnitude_bytes + slot / 4] |=
                                uint8_t(symbol << ((slot & 3) * 2));
                            if (negative(global_row, block, group, half, x)) {
                                const size_t reg = (x / 4) * 4 + row / 16;
                                const size_t lane = (row % 16) * 4 + x % 4;
                                signs[unit * sign_bytes + reg * 8 + lane / 8] |= uint8_t(1u << (lane & 7));
                            }
                        }
                    }
                }
            }
        }
    }

    juno_iq2_s_sme2_args args{
        actual.data(), lhs.data(), lhs_scales.data(), magnitudes.data(), scales.data(), signs.data(),
        lut.data(), d.data(), rows, blocks,
    };
    juno_iq2_s_sme2(&args);

    double max_relative_error = 0.0;
    for (size_t row = 0; row < rows; ++row) {
        float expected = 0.0f;
        for (size_t block = 0; block < blocks; ++block) {
            int32_t dot = 0;
            for (size_t group = 0; group < groups; ++group) {
                for (size_t half = 0; half < halves; ++half) {
                    int32_t half_dot = 0;
                    for (size_t x = 0; x < half_size; ++x) {
                        int value = magnitude_values[magnitude(row, block, group, half, x)];
                        if (negative(row, block, group, half, x)) {
                            value = -value;
                        }
                        half_dot += int32_t(lhs_value(block, group * 32 + half * 16 + x)) * value;
                    }
                    dot += half_dot * int32_t(scale(row, block, group, half));
                }
            }
            __fp16 row_d;
            std::memcpy(&row_d, &d[(row / 64 * blocks + block) * 64 + row % 64], sizeof(row_d));
            expected += lhs_scales[block] * float(row_d) * float(dot);
        }
        const double error = std::abs(double(actual[row] - expected));
        max_relative_error = std::max(max_relative_error, error / std::max(1.0, std::abs(double(expected))));
    }

    std::printf("max relative error: %.9g\n", max_relative_error);
    return max_relative_error < 1e-5 ? 0 : 1;
}
