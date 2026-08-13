#include "juno/iq3_s_sme2.h"

#include <stdint.h>
#include <string.h>

__attribute__((target("nosve")))
int juno_iq3_s_sme2_layout_init(
    struct juno_iq3_s_sme2_layout * layout,
    size_t rows,
    size_t blocks) {
    if (layout == NULL || rows == 0 || rows % 64 != 0 || blocks == 0 ||
        rows > SIZE_MAX / blocks) {
        return -1;
    }

    const size_t block_count = rows * blocks;
    if (block_count > SIZE_MAX / 178) {
        return -1;
    }

    layout->indices_offset = 0;
    layout->signs_offset = block_count * 128;
    layout->scales_offset = layout->signs_offset + block_count * 32;
    layout->d_offset = layout->scales_offset + block_count * 16;
    layout->size = layout->d_offset + block_count * sizeof(uint16_t);
    return 0;
}

static int magnitude_symbol(uint8_t magnitude) {
    return magnitude >= 1 && magnitude <= 15 && (magnitude & 1) != 0
        ? (magnitude - 1) / 2
        : -1;
}

int juno_iq3_s_sme2_pack(
    uint8_t * packed,
    size_t packed_size,
    const uint8_t * source,
    const uint32_t * codebook,
    size_t rows,
    size_t blocks) {
    struct juno_iq3_s_sme2_layout layout;
    if (juno_iq3_s_sme2_layout_init(&layout, rows, blocks) != 0 || packed == NULL ||
        packed_size < layout.size || source == NULL || codebook == NULL) {
        return -1;
    }

    uint8_t * indices = packed + layout.indices_offset;
    uint8_t * signs = packed + layout.signs_offset;
    uint8_t * scales = packed + layout.scales_offset;
    uint16_t * d = (uint16_t *) (packed + layout.d_offset);
    memset(indices, 0, layout.signs_offset - layout.indices_offset);
    memset(signs, 0, layout.scales_offset - layout.signs_offset);

    for (size_t tile = 0; tile < rows / 64; ++tile) {
        for (size_t block = 0; block < blocks; ++block) {
            const size_t tile_block = tile * blocks + block;
            for (size_t row = 0; row < 64; ++row) {
                const uint8_t * src = source + ((tile * 64 + row) * blocks + block) * 110;
                memcpy(&d[tile_block * 64 + row], src, sizeof(uint16_t));
                const uint8_t * source_indices = src + 2;
                const uint8_t * high_bits = source_indices + 64;
                const uint8_t * source_signs = high_bits + 8;
                const uint8_t * source_scales = source_signs + 32;

                for (size_t group = 0; group < 8; ++group) {
                    const uint8_t scale = (group & 1) == 0
                        ? source_scales[group / 2] & 15
                        : source_scales[group / 2] >> 4;
                    for (size_t half = 0; half < 2; ++half) {
                        const size_t unit = tile_block * 16 + group * 2 + half;
                        scales[unit * 64 + row] = (uint8_t) (1 + 2 * scale);

                        for (size_t lane = 0; lane < 16; ++lane) {
                            const size_t part = half * 2 + lane / 8;
                            const size_t grid = lane % 8 / 4;
                            const size_t element = lane % 4;
                            const size_t index_position = part * 2 + grid;
                            const size_t grid_index = source_indices[group * 8 + index_position] |
                                ((size_t) ((high_bits[group] >> index_position) & 1) << 8);
                            const uint8_t * values = (const uint8_t *) &codebook[grid_index];
                            const int symbol = magnitude_symbol(values[element]);
                            if (symbol < 0) {
                                return -1;
                            }

                            const size_t slot = (lane / 4) * 256 + row * 4 + lane % 4;
                            indices[unit * 512 + slot / 2] |= (uint8_t) (
                                symbol << ((slot & 1) * 4));

                            if (source_signs[group * 4 + part] & (1u << (lane % 8))) {
                                const size_t reg = (lane / 4) * 4 + row / 16;
                                const size_t bit = (row % 16) * 4 + lane % 4;
                                signs[unit * 128 + reg * 8 + bit / 8] |= (uint8_t) (
                                    1u << (bit & 7));
                            }
                        }
                    }
                }
            }
        }
    }
    return 0;
}
