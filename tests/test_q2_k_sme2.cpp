#include "juno/q2_k_sme2.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

constexpr size_t rows = 64;
constexpr size_t groups = 16;
constexpr size_t group_size = 16;
constexpr size_t q2_group_bytes = rows * group_size / 4;

int8_t lhs_value(size_t x) {
    return int8_t((x * 11 + 5) % 255 - 127);
}

uint8_t q2_value(size_t row, size_t x) {
    return uint8_t((row * 29 + x * 7) & 3);
}

uint8_t scale(size_t row, size_t group) {
    return uint8_t(1 + (row * 3 + group * 7) % 15);
}

uint8_t minimum(size_t row, size_t group) {
    return uint8_t((row * 11 + group * 13) % 16);
}

}

int main() {
    std::vector<int8_t> lhs(256);
    std::array<int32_t, groups> lhs_sums{};
    std::vector<uint8_t> q2(groups * q2_group_bytes);
    std::vector<uint8_t> metadata(groups * rows);
    std::vector<__fp16> d(rows), dmin(rows);
    std::vector<float> actual(rows);
    std::array<int8_t, 64> lut{};

    for (int value = 0; value < 16; ++value) {
        lut[value * 4] = int8_t(value);
    }
    for (size_t group = 0; group < groups; ++group) {
        for (size_t x = 0; x < group_size; ++x) {
            const size_t k = group * group_size + x;
            lhs[k] = lhs_value(k);
            lhs_sums[group] += lhs[k];
        }
        for (size_t row = 0; row < rows; ++row) {
            metadata[group * rows + row] = uint8_t(scale(row, group) | (minimum(row, group) << 4));
            for (size_t x = 0; x < group_size; ++x) {
                const size_t slot = (x / 4) * 256 + row * 4 + x % 4;
                q2[group * q2_group_bytes + slot / 4] |=
                    uint8_t(q2_value(row, group * group_size + x) << ((slot & 3) * 2));
            }
        }
    }
    for (size_t row = 0; row < rows; ++row) {
        d[row] = 0.0005f * float(1 + row % 23);
        dmin[row] = 0.0003f * float(1 + row * 3 % 19);
    }

    const float lhs_scale = 0.001f;
    juno_q2_k_sme2_args args{
        actual.data(), lhs.data(), lhs_sums.data(), &lhs_scale, q2.data(), metadata.data(), lut.data(),
        reinterpret_cast<const uint16_t *>(d.data()), reinterpret_cast<const uint16_t *>(dmin.data()), rows, 1,
    };
    juno_q2_k_sme2(&args);

    double max_relative_error = 0.0;
    for (size_t row = 0; row < rows; ++row) {
        int32_t dot_sum = 0;
        int32_t min_sum = 0;
        for (size_t group = 0; group < groups; ++group) {
            int32_t dot = 0;
            for (size_t x = 0; x < group_size; ++x) {
                const size_t k = group * group_size + x;
                dot += int32_t(lhs_value(k)) * int32_t(q2_value(row, k));
            }
            dot_sum += dot * int32_t(scale(row, group));
            min_sum += lhs_sums[group] * int32_t(minimum(row, group));
        }
        const float expected = lhs_scale *
            (float(dot_sum) * float(d[row]) - float(min_sum) * float(dmin[row]));
        const double error = std::abs(double(actual[row] - expected));
        max_relative_error = std::max(max_relative_error, error / std::max(1.0, std::abs(double(expected))));
    }

    std::printf("max relative error: %.9g\n", max_relative_error);
    return max_relative_error < 1e-5 ? 0 : 1;
}
