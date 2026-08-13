#include "juno/iq3_s_sme2.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr size_t tile_rows = 64;
constexpr std::array<uint8_t, 8> magnitudes{1, 3, 5, 7, 9, 11, 13, 15};

struct iq3_s_block {
    uint16_t d;
    uint8_t qs[64];
    uint8_t qh[8];
    uint8_t signs[32];
    uint8_t scales[4];
};

static_assert(sizeof(iq3_s_block) == 110);

int8_t lhs_value(size_t block, size_t x, size_t variant) {
    return int8_t((block * 19 + x * 13 + variant * 17 + 5) % 255 - 127);
}

size_t grid_index(size_t row, size_t block, size_t group, size_t part, size_t grid, size_t variant) {
    return (row * 7 + block * 11 + group * 13 + part * 17 + grid * 19 + variant * 23) % 512;
}

uint8_t signs(size_t row, size_t block, size_t group, size_t part, size_t variant) {
    return uint8_t(row * 11 + block * 7 + group * 5 + part * 3 + variant);
}

uint8_t scale(size_t row, size_t block, size_t group, size_t variant) {
    return uint8_t((row * 3 + block * 5 + group * 7 + variant) % 16);
}

double run_case(size_t rows, size_t blocks, size_t variant) {
    std::array<uint32_t, 512> codebook{};
    std::vector<int8_t> lhs(blocks * 256);
    std::vector<float> lhs_scales(blocks);
    std::vector<iq3_s_block> source(rows * blocks);
    juno_iq3_s_sme2_layout layout{};
    if (juno_iq3_s_sme2_layout_init(&layout, rows, blocks) != 0) {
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
        std::array<uint8_t, 4> values{};
        for (size_t element = 0; element < values.size(); ++element) {
            values[element] = magnitudes[(index * 3 + element * 5 + variant) % magnitudes.size()];
        }
        std::memcpy(&codebook[index], values.data(), values.size());
    }
    for (size_t index = 0; index < magnitudes.size(); ++index) {
        lut[index * 4] = int8_t(magnitudes[index]);
    }
    for (size_t block = 0; block < blocks; ++block) {
        lhs_scales[block] = 0.000125f * float(block + variant + 1);
        for (size_t x = 0; x < 256; ++x) {
            lhs[block * 256 + x] = lhs_value(block, x, variant);
        }
    }

    for (size_t row = 0; row < rows; ++row) {
        for (size_t block = 0; block < blocks; ++block) {
            iq3_s_block & dst = source[row * blocks + block];
            const __fp16 row_d = 0.001f * float(1 + (row + block * 3 + variant * 5) % 17);
            std::memcpy(&dst.d, &row_d, sizeof(row_d));

            for (size_t group = 0; group < 8; ++group) {
                const uint8_t group_scale = scale(row, block, group, variant);
                dst.scales[group / 2] |= uint8_t(group_scale << ((group & 1) * 4));
                for (size_t part = 0; part < 4; ++part) {
                    dst.signs[group * 4 + part] = signs(row, block, group, part, variant);
                    for (size_t grid = 0; grid < 2; ++grid) {
                        const size_t position = part * 2 + grid;
                        const size_t index = grid_index(row, block, group, part, grid, variant);
                        dst.qs[group * 8 + position] = uint8_t(index);
                        dst.qh[group] |= uint8_t((index >> 8) << position);
                    }
                }
            }
        }
    }

    if (juno_iq3_s_sme2_pack(
            packed, layout.size, reinterpret_cast<const uint8_t *>(source.data()),
            codebook.data(), rows, blocks) != 0) {
        return 1;
    }
    if (!std::all_of(storage.begin(), storage.begin() + guard_size,
            [](uint8_t value) { return value == guard_value; }) ||
        !std::all_of(storage.end() - guard_size, storage.end(),
            [](uint8_t value) { return value == guard_value; })) {
        return 1;
    }

    juno_iq3_s_sme2_args args{
        actual.data(), lhs.data(), lhs_scales.data(), packed, lut.data(), rows, 0, rows, blocks,
    };
    juno_iq3_s_sme2(&args);
    for (size_t row_offset = 0; row_offset < rows; row_offset += tile_rows) {
        juno_iq3_s_sme2_args split_args{
            split_actual.data() + row_offset, lhs.data(), lhs_scales.data(), packed, lut.data(),
            rows, row_offset, tile_rows, blocks,
        };
        juno_iq3_s_sme2(&split_args);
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
                for (size_t part = 0; part < 4; ++part) {
                    const uint8_t sign_bits = signs(row, block, group, part, variant);
                    for (size_t x = 0; x < 8; ++x) {
                        const size_t grid = x / 4;
                        const size_t element = x % 4;
                        const size_t index = grid_index(row, block, group, part, grid, variant);
                        const uint8_t * values = reinterpret_cast<const uint8_t *>(&codebook[index]);
                        int value = values[element];
                        if (sign_bits & (1u << x)) {
                            value = -value;
                        }
                        group_dot += int32_t(lhs_value(block, group * 32 + part * 8 + x, variant)) * value;
                    }
                }
                dot += group_dot * int32_t(1 + 2 * scale(row, block, group, variant));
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

    std::array<uint8_t, 110 * 64> source{};
    std::array<uint32_t, 512> codebook{};
    juno_iq3_s_sme2_layout layout{};
    if (juno_iq3_s_sme2_layout_init(&layout, 1, 1) == 0 ||
        juno_iq3_s_sme2_layout_init(&layout, 64, 1) != 0) {
        return 1;
    }
    std::vector<uint8_t> packed(layout.size);
    if (juno_iq3_s_sme2_pack(
            packed.data(), packed.size() - 1, source.data(), codebook.data(), 64, 1) == 0) {
        return 1;
    }

    std::printf("max relative error: %.9g\n", max_relative_error);
    return max_relative_error < 1e-5 ? 0 : 1;
}
