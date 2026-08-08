#include "juno/iq2_s_sme2.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr size_t groups = 8;
constexpr size_t group_size = 32;
constexpr size_t tile_rows = 64;

struct iq2_s_block {
    uint16_t d;
    uint8_t qs[64];
    uint8_t qh[8];
    uint8_t scales[8];
};

static_assert(sizeof(iq2_s_block) == 82);

int8_t lhs_value(size_t block, size_t x, size_t variant) {
    return int8_t((block * 19 + x * 13 + variant * 17 + 5) % 255 - 127);
}

size_t codebook_index(size_t row, size_t block, size_t group, size_t part, size_t variant) {
    return (row * 13 + block * 17 + group * 19 + part * 23 + variant * 29) % 1024;
}

uint8_t magnitude(size_t index, size_t x) {
    constexpr std::array<uint8_t, 3> values{8, 25, 43};
    return values[(index * 3 + x * 5 + 7) % values.size()];
}

bool negative(size_t row, size_t block, size_t group, size_t part, size_t x, size_t variant) {
    return ((row * 11 + block * 7 + group * 5 + part * 3 + x + variant) & 1) != 0;
}

uint8_t scale(size_t row, size_t block, size_t group, size_t half, size_t variant) {
    return uint8_t((row * 3 + block * 5 + group * 7 + half * 11 + variant) % 16);
}

double run_case(size_t rows, size_t blocks, size_t variant) {
    const size_t tiles = rows / tile_rows;
    std::array<uint64_t, 1024> codebook{};
    std::vector<int8_t> lhs(blocks * 256);
    std::vector<float> lhs_scales(blocks);
    std::vector<iq2_s_block> source(rows * blocks);
    std::vector<uint8_t> magnitudes(tiles * blocks * groups * 2 * 256);
    std::vector<uint8_t> scales(tiles * blocks * groups * 2 * tile_rows);
    std::vector<uint8_t> signs(tiles * blocks * groups * 2 * 128);
    std::vector<uint16_t> d(rows * blocks);
    std::vector<float> actual(rows);
    std::array<int8_t, 64> lut{};

    for (size_t index = 0; index < codebook.size(); ++index) {
        std::array<uint8_t, 8> values{};
        for (size_t x = 0; x < values.size(); ++x) {
            values[x] = magnitude(index, x);
        }
        std::memcpy(&codebook[index], values.data(), values.size());
    }
    lut[0] = 8;
    lut[4] = 25;
    lut[8] = 43;

    for (size_t block = 0; block < blocks; ++block) {
        lhs_scales[block] = 0.000125f * float(block + variant + 1);
        for (size_t x = 0; x < 256; ++x) {
            lhs[block * 256 + x] = lhs_value(block, x, variant);
        }
    }

    for (size_t row = 0; row < rows; ++row) {
        for (size_t block = 0; block < blocks; ++block) {
            iq2_s_block & dst = source[row * blocks + block];
            const __fp16 row_d = 0.001f * float(1 + (row + block * 3 + variant * 5) % 17);
            std::memcpy(&dst.d, &row_d, sizeof(row_d));

            for (size_t group = 0; group < groups; ++group) {
                dst.scales[group] = uint8_t(
                    scale(row, block, group, 0, variant) |
                    (scale(row, block, group, 1, variant) << 4));
                for (size_t part = 0; part < 4; ++part) {
                    const size_t index = codebook_index(row, block, group, part, variant);
                    dst.qs[group * 4 + part] = uint8_t(index);
                    dst.qh[group] |= uint8_t((index >> 8) << (2 * part));
                    for (size_t x = 0; x < 8; ++x) {
                        if (negative(row, block, group, part, x, variant)) {
                            dst.qs[32 + group * 4 + part] |= uint8_t(1u << x);
                        }
                    }
                }
            }
        }
    }

    if (juno_iq2_s_sme2_pack(
            magnitudes.data(), scales.data(), signs.data(), d.data(),
            reinterpret_cast<const uint8_t *>(source.data()), codebook.data(), rows, blocks) != 0) {
        return 1;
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
                for (size_t part = 0; part < 4; ++part) {
                    const size_t index = codebook_index(row, block, group, part, variant);
                    const size_t half = part / 2;
                    int32_t part_dot = 0;
                    for (size_t x = 0; x < 8; ++x) {
                        int value = magnitude(index, x);
                        if (negative(row, block, group, part, x, variant)) {
                            value = -value;
                        }
                        const size_t k = group * group_size + part * 8 + x;
                        part_dot += int32_t(lhs_value(block, k, variant)) * value;
                    }
                    dot += part_dot * int32_t(1 + 2 * scale(row, block, group, half, variant));
                }
            }
            __fp16 row_d;
            std::memcpy(&row_d, &source[row * blocks + block].d, sizeof(row_d));
            expected += lhs_scales[block] * float(row_d) * float(dot);
        }
        const double error = std::abs(double(actual[row] - expected));
        max_relative_error = std::max(max_relative_error, error / std::max(1.0, std::abs(double(expected))));
    }

    return max_relative_error;
}

}

int main() {
    double max_relative_error = 0.0;
    for (size_t variant = 0; variant < 4; ++variant) {
        max_relative_error = std::max(max_relative_error, run_case(64 * (variant + 1), variant + 1, variant));
    }

    std::array<uint8_t, 82> source{};
    std::array<uint8_t, 64> magnitudes{};
    std::array<uint8_t, 16> scales{};
    std::array<uint8_t, 32> signs{};
    std::array<uint16_t, 1> d{};
    std::array<uint64_t, 1024> codebook{};
    if (juno_iq2_s_sme2_pack(
            magnitudes.data(), scales.data(), signs.data(), d.data(), source.data(), codebook.data(), 1, 1) == 0) {
        return 1;
    }

    std::printf("max relative error: %.9g\n", max_relative_error);
    return max_relative_error < 1e-5 ? 0 : 1;
}
