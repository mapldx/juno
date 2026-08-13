#include "juno/iq4_xs_sme2.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr size_t tile_rows = 64;
constexpr std::array<int8_t, 16> codebook{
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

struct iq4_xs_block {
    uint16_t d;
    uint16_t scales_high;
    uint8_t scales_low[4];
    uint8_t indices[128];
};

static_assert(sizeof(iq4_xs_block) == 136);

int8_t lhs_value(size_t block, size_t x, size_t variant) {
    return int8_t((block * 19 + x * 13 + variant * 17 + 5) % 255 - 127);
}

uint8_t symbol(size_t row, size_t block, size_t group, size_t x, size_t variant) {
    return uint8_t((row * 7 + block * 11 + group * 13 + x * 5 + variant * 3) % 16);
}

int8_t scale(size_t row, size_t block, size_t group, size_t variant) {
    return int8_t((row * 3 + block * 5 + group * 7 + variant * 11) % 64 - 32);
}

double run_case(size_t rows, size_t blocks, size_t variant) {
    std::vector<int8_t> lhs(blocks * 256);
    std::vector<float> lhs_scales(blocks);
    std::vector<iq4_xs_block> source(rows * blocks);
    juno_iq4_xs_sme2_layout layout{};
    if (juno_iq4_xs_sme2_layout_init(&layout, rows, blocks) != 0) {
        return 1;
    }

    constexpr size_t guard_size = 64;
    constexpr uint8_t guard_value = 0xa5;
    std::vector<uint8_t> storage(layout.size + 2 * guard_size, guard_value);
    uint8_t * packed = storage.data() + guard_size;
    std::vector<float> actual(rows);
    std::vector<float> split_actual(rows);
    std::array<int8_t, 64> lut{};

    for (size_t index = 0; index < codebook.size(); ++index) {
        lut[index * 4] = codebook[index];
    }
    for (size_t block = 0; block < blocks; ++block) {
        lhs_scales[block] = 0.000125f * float(block + variant + 1);
        for (size_t x = 0; x < 256; ++x) {
            lhs[block * 256 + x] = lhs_value(block, x, variant);
        }
    }

    for (size_t row = 0; row < rows; ++row) {
        for (size_t block = 0; block < blocks; ++block) {
            iq4_xs_block & dst = source[row * blocks + block];
            const __fp16 row_d = 0.001f * float(1 + (row + block * 3 + variant * 5) % 17);
            std::memcpy(&dst.d, &row_d, sizeof(row_d));

            for (size_t group = 0; group < 8; ++group) {
                const uint8_t encoded_scale = uint8_t(scale(row, block, group, variant) + 32);
                dst.scales_low[group / 2] |= uint8_t(
                    (encoded_scale & 15) << ((group & 1) * 4));
                dst.scales_high |= uint16_t((encoded_scale >> 4) << (group * 2));
                for (size_t x = 0; x < 16; ++x) {
                    dst.indices[group * 16 + x] = uint8_t(
                        symbol(row, block, group, x, variant) |
                        (symbol(row, block, group, x + 16, variant) << 4));
                }
            }
        }
    }

    if (juno_iq4_xs_sme2_pack(
            packed, layout.size, reinterpret_cast<const uint8_t *>(source.data()),
            rows, blocks) != 0) {
        return 1;
    }
    if (!std::all_of(storage.begin(), storage.begin() + guard_size,
            [](uint8_t value) { return value == guard_value; }) ||
        !std::all_of(storage.end() - guard_size, storage.end(),
            [](uint8_t value) { return value == guard_value; })) {
        return 1;
    }

    juno_iq4_xs_sme2_args args{
        actual.data(), lhs.data(), lhs_scales.data(), packed, lut.data(), rows, 0, rows, blocks,
    };
    juno_iq4_xs_sme2(&args);
    for (size_t row_offset = 0; row_offset < rows; row_offset += tile_rows) {
        juno_iq4_xs_sme2_args split_args{
            split_actual.data() + row_offset, lhs.data(), lhs_scales.data(), packed, lut.data(),
            rows, row_offset, tile_rows, blocks,
        };
        juno_iq4_xs_sme2(&split_args);
    }
    if (actual != split_actual) {
        return 1;
    }

    double max_relative_error = 0.0;
    for (size_t row = 0; row < rows; ++row) {
        float expected = 0.0f;
        for (size_t block = 0; block < blocks; ++block) {
            int32_t dot = 0;
            for (size_t group = 0; group < 8; ++group) {
                int32_t group_dot = 0;
                for (size_t x = 0; x < 32; ++x) {
                    group_dot += int32_t(lhs_value(block, group * 32 + x, variant)) *
                        int32_t(codebook[symbol(row, block, group, x, variant)]);
                }
                dot += group_dot * int32_t(scale(row, block, group, variant));
            }
            __fp16 row_d;
            std::memcpy(&row_d, &source[row * blocks + block].d, sizeof(row_d));
            expected += lhs_scales[block] * float(row_d) * float(dot);
        }
        const double error = std::abs(double(actual[row] - expected));
        max_relative_error = std::max(
            max_relative_error, error / std::max(1.0, std::abs(double(expected))));
    }
    return max_relative_error;
}

}

int main() {
    double max_relative_error = 0.0;
    for (size_t variant = 0; variant < 4; ++variant) {
        max_relative_error = std::max(
            max_relative_error, run_case(64 * (variant + 1), variant + 1, variant));
    }

    std::array<uint8_t, 136 * 64> source{};
    juno_iq4_xs_sme2_layout layout{};
    if (juno_iq4_xs_sme2_layout_init(&layout, 1, 1) == 0 ||
        juno_iq4_xs_sme2_layout_init(&layout, 64, 1) != 0) {
        return 1;
    }
    std::vector<uint8_t> packed(layout.size);
    if (juno_iq4_xs_sme2_pack(
            packed.data(), packed.size() - 1, source.data(), 64, 1) == 0) {
        return 1;
    }

    std::printf("max relative error: %.9g\n", max_relative_error);
    return max_relative_error < 1e-5 ? 0 : 1;
}
