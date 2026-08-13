#include "juno/iq2_xs_sme2.h"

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

struct iq2_xs_block {
    uint16_t d;
    uint16_t qs[32];
    uint8_t scales[8];
};

static_assert(sizeof(iq2_xs_block) == 74);

int8_t lhs_value(size_t block, size_t x, size_t variant) {
    return int8_t((block * 19 + x * 13 + variant * 17 + 5) % 255 - 127);
}

size_t codebook_index(size_t row, size_t block, size_t group, size_t part, size_t variant) {
    return (row * 13 + block * 17 + group * 19 + part * 23 + variant * 29) % 512;
}

uint8_t sign_index(size_t row, size_t block, size_t group, size_t part, size_t variant) {
    return uint8_t((row * 11 + block * 7 + group * 5 + part * 3 + variant) % 128);
}

uint8_t magnitude(size_t index, size_t x) {
    constexpr std::array<uint8_t, 3> values{8, 25, 43};
    return values[(index * 3 + x * 5 + 7) % values.size()];
}

uint8_t scale(size_t row, size_t block, size_t group, size_t half, size_t variant) {
    return uint8_t((row * 3 + block * 5 + group * 7 + half * 11 + variant) % 16);
}

double run_case(size_t rows, size_t blocks, size_t variant) {
    std::array<uint64_t, 512> codebook{};
    std::array<uint8_t, 128> sign_codebook{};
    std::vector<int8_t> lhs(blocks * 256);
    std::vector<float> lhs_scales(blocks);
    std::vector<iq2_xs_block> source(rows * blocks);
    juno_iq2_xs_sme2_layout layout{};
    if (juno_iq2_xs_sme2_layout_init(&layout, rows, blocks) != 0) {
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
        std::array<uint8_t, 8> values{};
        for (size_t x = 0; x < values.size(); ++x) {
            values[x] = magnitude(index, x);
        }
        std::memcpy(&codebook[index], values.data(), values.size());
    }
    for (size_t index = 0; index < sign_codebook.size(); ++index) {
        sign_codebook[index] = uint8_t(index | (__builtin_parity(unsigned(index)) << 7));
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
            iq2_xs_block & dst = source[row * blocks + block];
            const __fp16 row_d = 0.001f * float(1 + (row + block * 3 + variant * 5) % 17);
            std::memcpy(&dst.d, &row_d, sizeof(row_d));

            for (size_t group = 0; group < groups; ++group) {
                dst.scales[group] = uint8_t(
                    scale(row, block, group, 0, variant) |
                    (scale(row, block, group, 1, variant) << 4));
                for (size_t part = 0; part < 4; ++part) {
                    const size_t index = codebook_index(row, block, group, part, variant);
                    const uint8_t signs = sign_index(row, block, group, part, variant);
                    dst.qs[group * 4 + part] = uint16_t(index | (size_t(signs) << 9));
                }
            }
        }
    }

    if (juno_iq2_xs_sme2_pack(
            packed, layout.size, reinterpret_cast<const uint8_t *>(source.data()),
            codebook.data(), sign_codebook.data(), rows, blocks) != 0) {
        return 1;
    }
    if (!std::all_of(storage.begin(), storage.begin() + guard_size,
            [](uint8_t value) { return value == guard_value; }) ||
        !std::all_of(storage.end() - guard_size, storage.end(),
            [](uint8_t value) { return value == guard_value; })) {
        return 1;
    }

    juno_iq2_xs_sme2_args args{
        actual.data(), lhs.data(), lhs_scales.data(), packed, lut.data(), rows, 0, rows, blocks,
    };
    juno_iq2_xs_sme2(&args);
    for (size_t row_offset = 0; row_offset < rows; row_offset += tile_rows) {
        juno_iq2_xs_sme2_args split_args{
            split_actual.data() + row_offset, lhs.data(), lhs_scales.data(), packed, lut.data(),
            rows, row_offset, tile_rows, blocks,
        };
        juno_iq2_xs_sme2(&split_args);
    }
    if (actual != split_actual) {
        return 1;
    }

    double max_relative_error = 0.0;
    for (size_t row = 0; row < rows; ++row) {
        float expected = 0.0f;
        for (size_t block = 0; block < blocks; ++block) {
            int32_t dot = 0;
            for (size_t group = 0; group < groups; ++group) {
                for (size_t part = 0; part < 4; ++part) {
                    const size_t index = codebook_index(row, block, group, part, variant);
                    const uint8_t signs = sign_codebook[
                        sign_index(row, block, group, part, variant)];
                    const size_t half = part / 2;
                    int32_t part_dot = 0;
                    for (size_t x = 0; x < 8; ++x) {
                        int value = magnitude(index, x);
                        if (signs & (1u << x)) {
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

    std::array<uint8_t, 74 * 64> source{};
    std::array<uint64_t, 512> codebook{};
    std::array<uint8_t, 128> sign_codebook{};
    juno_iq2_xs_sme2_layout layout{};
    if (juno_iq2_xs_sme2_layout_init(&layout, 1, 1) == 0 ||
        juno_iq2_xs_sme2_layout_init(&layout, 64, 1) != 0) {
        return 1;
    }
    std::vector<uint8_t> packed(layout.size);
    if (juno_iq2_xs_sme2_pack(
            packed.data(), packed.size() - 1, source.data(), codebook.data(),
            sign_codebook.data(), 64, 1) == 0) {
        return 1;
    }

    std::printf("max relative error: %.9g\n", max_relative_error);
    return max_relative_error < 1e-5 ? 0 : 1;
}
