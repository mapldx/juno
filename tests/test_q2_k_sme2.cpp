#include "juno/q2_k_sme2.h"
#include "juno/sme2.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr size_t groups = 16;
constexpr size_t group_size = 16;
constexpr size_t tile_rows = 64;

struct q2_k_block {
    uint8_t scales[16];
    uint8_t qs[64];
    uint16_t d;
    uint16_t dmin;
};

static_assert(sizeof(q2_k_block) == 84);

int8_t lhs_value(size_t block, size_t x, size_t variant) {
    return int8_t((block * 17 + x * 11 + variant * 23 + 5) % 255 - 127);
}

uint8_t q2_value(size_t row, size_t block, size_t x, size_t variant) {
    return uint8_t((row * 29 + block * 3 + x * 7 + variant) & 3);
}

uint8_t scale(size_t row, size_t block, size_t group, size_t variant) {
    return uint8_t((row * 3 + block * 5 + group * 7 + variant * 11) % 16);
}

uint8_t minimum(size_t row, size_t block, size_t group, size_t variant) {
    return uint8_t((row * 11 + block * 7 + group * 13 + variant * 5) % 16);
}

double run_case(size_t rows, size_t blocks, size_t variant) {
    std::vector<int8_t> lhs(blocks * 256);
    std::vector<int32_t> lhs_sums(blocks * groups);
    std::vector<float> lhs_scales(blocks);
    std::vector<q2_k_block> source(rows * blocks);
    juno_q2_k_sme2_layout layout{};
    if (juno_q2_k_sme2_layout_init(&layout, rows, blocks) != 0) {
        return 1;
    }
    constexpr size_t guard_size = 64;
    constexpr uint8_t guard_value = 0xa5;
    std::vector<uint8_t> storage(layout.size + 2 * guard_size, guard_value);
    uint8_t * packed = storage.data() + guard_size;
    std::vector<float> actual(rows);
    std::vector<float> split_actual(rows);
    std::array<int8_t, 64> lut{};

    for (int value = 0; value < 16; ++value) {
        lut[value * 4] = int8_t(value);
    }
    for (size_t block = 0; block < blocks; ++block) {
        lhs_scales[block] = 0.001f * float(block + variant + 1);
        for (size_t group = 0; group < groups; ++group) {
            for (size_t x = 0; x < group_size; ++x) {
                const size_t k = group * group_size + x;
                lhs[block * 256 + k] = lhs_value(block, k, variant);
                lhs_sums[block * groups + group] += lhs[block * 256 + k];
            }
            for (size_t row = 0; row < rows; ++row) {
                q2_k_block & source_block = source[row * blocks + block];
                source_block.scales[group] = uint8_t(
                    scale(row, block, group, variant) |
                    (minimum(row, block, group, variant) << 4));
                for (size_t x = 0; x < group_size; ++x) {
                    const size_t native_base = (group / 8) * 32 + (group % 2) * 16;
                    const int shift = int((group % 8) / 2) * 2;
                    source_block.qs[native_base + x] |=
                        uint8_t(q2_value(row, block, group * group_size + x, variant) << shift);
                }
            }
        }
    }
    for (size_t row = 0; row < rows; ++row) {
        for (size_t block = 0; block < blocks; ++block) {
            const __fp16 row_d = 0.0005f * float(1 + (row + block * 7 + variant * 3) % 23);
            const __fp16 row_dmin = 0.0003f * float(1 + (row * 3 + block * 5 + variant * 7) % 19);
            std::memcpy(&source[row * blocks + block].d, &row_d, sizeof(row_d));
            std::memcpy(&source[row * blocks + block].dmin, &row_dmin, sizeof(row_dmin));
        }
    }

    if (juno_q2_k_sme2_pack(
            packed, layout.size, reinterpret_cast<const uint8_t *>(source.data()), rows, blocks) != 0) {
        return 1;
    }
    if (!std::all_of(storage.begin(), storage.begin() + guard_size,
            [](uint8_t value) { return value == guard_value; }) ||
        !std::all_of(storage.end() - guard_size, storage.end(),
            [](uint8_t value) { return value == guard_value; })) {
        return 1;
    }

    juno_q2_k_sme2_args args{
        actual.data(), lhs.data(), lhs_sums.data(), lhs_scales.data(), packed, lut.data(), rows, 0, rows, blocks,
    };
    juno_q2_k_sme2(&args);
    for (size_t row_offset = 0; row_offset < rows; row_offset += tile_rows) {
        juno_q2_k_sme2_args split_args{
            split_actual.data() + row_offset, lhs.data(), lhs_sums.data(), lhs_scales.data(), packed, lut.data(),
            rows, row_offset, tile_rows, blocks,
        };
        juno_q2_k_sme2(&split_args);
    }
    if (actual != split_actual) {
        return 1;
    }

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
                    dot += int32_t(lhs_value(block, k, variant)) * int32_t(q2_value(row, block, k, variant));
                }
                dot_sum += dot * int32_t(scale(row, block, group, variant));
                min_sum += lhs_sums[block * groups + group] *
                    int32_t(minimum(row, block, group, variant));
            }
            __fp16 row_d;
            __fp16 row_dmin;
            std::memcpy(&row_d, &source[row * blocks + block].d, sizeof(row_d));
            std::memcpy(&row_dmin, &source[row * blocks + block].dmin, sizeof(row_dmin));
            const float d = lhs_scales[block] * float(row_d);
            const float dmin = lhs_scales[block] * float(row_dmin);
            expected = std::fma(-float(min_sum), dmin, expected);
            expected = std::fma(float(dot_sum), d, expected);
        }
        const double error = std::abs(double(actual[row] - expected));
        if (error != 0) {
            return std::numeric_limits<double>::infinity();
        }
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

    std::array<uint8_t, 84 * 64> source{};
    juno_q2_k_sme2_layout layout{};
    if (juno_q2_k_sme2_layout_init(&layout, 1, 1) == 0 ||
        juno_q2_k_sme2_layout_init(&layout, 64, 1) != 0) {
        return 1;
    }
    std::vector<uint8_t> packed(layout.size);
    if (juno_q2_k_sme2_pack(packed.data(), packed.size() - 1, source.data(), 64, 1) == 0) {
        return 1;
    }

    std::printf("max relative error: %.9g\n", max_relative_error);
    return max_relative_error == 0 ? 0 : 1;
}
