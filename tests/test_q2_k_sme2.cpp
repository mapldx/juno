#include "juno/q2_k_sme2.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr size_t rows = 128;
constexpr size_t blocks = 2;
constexpr size_t groups = 16;
constexpr size_t group_size = 16;
constexpr size_t tile_rows = 64;
constexpr size_t q2_group_bytes = tile_rows * group_size / 4;

struct q2_k_block {
    uint8_t scales[16];
    uint8_t qs[64];
    uint16_t d;
    uint16_t dmin;
};

static_assert(sizeof(q2_k_block) == 84);

int8_t lhs_value(size_t block, size_t x) {
    return int8_t((block * 17 + x * 11 + 5) % 255 - 127);
}

uint8_t q2_value(size_t row, size_t block, size_t x) {
    return uint8_t((row * 29 + block * 3 + x * 7) & 3);
}

uint8_t scale(size_t row, size_t block, size_t group) {
    return uint8_t(1 + (row * 3 + block * 5 + group * 7) % 15);
}

uint8_t minimum(size_t row, size_t block, size_t group) {
    return uint8_t((row * 11 + block * 7 + group * 13) % 16);
}

}

int main() {
    std::vector<int8_t> lhs(blocks * 256);
    std::array<int32_t, blocks * groups> lhs_sums{};
    std::array<float, blocks> lhs_scales{};
    std::vector<q2_k_block> source(rows * blocks);
    std::vector<uint8_t> q2((rows / tile_rows) * blocks * groups * q2_group_bytes);
    std::vector<uint8_t> metadata(rows * blocks * groups);
    std::vector<uint16_t> d(rows * blocks), dmin(rows * blocks);
    std::vector<float> actual(rows);
    std::array<int8_t, 64> lut{};

    for (int value = 0; value < 16; ++value) {
        lut[value * 4] = int8_t(value);
    }
    for (size_t block = 0; block < blocks; ++block) {
        lhs_scales[block] = 0.001f * float(block + 1);
        for (size_t group = 0; group < groups; ++group) {
            for (size_t x = 0; x < group_size; ++x) {
                const size_t k = group * group_size + x;
                lhs[block * 256 + k] = lhs_value(block, k);
                lhs_sums[block * groups + group] += lhs[block * 256 + k];
            }
            for (size_t row = 0; row < rows; ++row) {
                q2_k_block & source_block = source[row * blocks + block];
                source_block.scales[group] = uint8_t(
                    scale(row, block, group) | (minimum(row, block, group) << 4));
                for (size_t x = 0; x < group_size; ++x) {
                    const size_t native_base = (group / 8) * 32 + (group % 2) * 16;
                    const int shift = int((group % 8) / 2) * 2;
                    source_block.qs[native_base + x] |=
                        uint8_t(q2_value(row, block, group * group_size + x) << shift);
                }
            }
        }
    }
    for (size_t row = 0; row < rows; ++row) {
        for (size_t block = 0; block < blocks; ++block) {
            const __fp16 row_d = 0.0005f * float(1 + (row + block * 7) % 23);
            const __fp16 row_dmin = 0.0003f * float(1 + (row * 3 + block * 5) % 19);
            std::memcpy(&source[row * blocks + block].d, &row_d, sizeof(row_d));
            std::memcpy(&source[row * blocks + block].dmin, &row_dmin, sizeof(row_dmin));
        }
    }

    if (juno_q2_k_sme2_pack(
            q2.data(), metadata.data(), d.data(), dmin.data(),
            reinterpret_cast<const uint8_t *>(source.data()), rows, blocks) != 0) {
        return 1;
    }

    juno_q2_k_sme2_args args{
        actual.data(), lhs.data(), lhs_sums.data(), lhs_scales.data(), q2.data(), metadata.data(), lut.data(),
        d.data(), dmin.data(), rows, blocks,
    };
    juno_q2_k_sme2(&args);

    double max_relative_error = 0.0;
    for (size_t row = 0; row < rows; ++row) {
        float expected = 0.0f;
        for (size_t block = 0; block < blocks; ++block) {
            int32_t dot_sum = 0;
            int32_t min_sum = 0;
            for (size_t group = 0; group < groups; ++group) {
                int32_t dot = 0;
                for (size_t x = 0; x < group_size; ++x) {
                    const size_t k = group * group_size + x;
                    dot += int32_t(lhs_value(block, k)) * int32_t(q2_value(row, block, k));
                }
                dot_sum += dot * int32_t(scale(row, block, group));
                min_sum += lhs_sums[block * groups + group] * int32_t(minimum(row, block, group));
            }
            __fp16 row_d;
            __fp16 row_dmin;
            std::memcpy(&row_d, &source[row * blocks + block].d, sizeof(row_d));
            std::memcpy(&row_dmin, &source[row * blocks + block].dmin, sizeof(row_dmin));
            expected += lhs_scales[block] *
                (float(dot_sum) * float(row_d) - float(min_sum) * float(row_dmin));
        }
        const double error = std::abs(double(actual[row] - expected));
        max_relative_error = std::max(max_relative_error, error / std::max(1.0, std::abs(double(expected))));
    }

    std::printf("max relative error: %.9g\n", max_relative_error);
    return max_relative_error < 1e-5 ? 0 : 1;
}
