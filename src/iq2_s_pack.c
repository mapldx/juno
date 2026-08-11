#include "juno/iq2_s_sme2.h"

#include <stdint.h>
#include <string.h>

__attribute__((target("nosve")))
int juno_iq2_s_sme2_layout_init(
    struct juno_iq2_s_sme2_layout * layout,
    size_t rows,
    size_t blocks) {
    if (layout == NULL || rows == 0 || rows % 64 != 0 || blocks == 0 || rows > SIZE_MAX / blocks) {
        return -1;
    }

    const size_t block_count = rows * blocks;
    if (block_count > SIZE_MAX / 114) {
        return -1;
    }

    layout->magnitudes_offset = 0;
    layout->scales_offset = block_count * 64;
    layout->signs_offset = layout->scales_offset + block_count * 16;
    layout->d_offset = layout->signs_offset + block_count * 32;
    layout->size = layout->d_offset + block_count * sizeof(uint16_t);
    return 0;
}

int juno_iq2_s_sme2_pack(
    uint8_t * packed,
    size_t packed_size,
    const uint8_t * source,
    const uint64_t * codebook,
    size_t rows,
    size_t blocks) {
    struct juno_iq2_s_sme2_layout layout;
    if (juno_iq2_s_sme2_layout_init(&layout, rows, blocks) != 0 || packed == NULL ||
        packed_size < layout.size || source == NULL || codebook == NULL) {
        return -1;
    }

    uint8_t * magnitudes = packed + layout.magnitudes_offset;
    uint8_t * scales = packed + layout.scales_offset;
    uint8_t * signs = packed + layout.signs_offset;
    uint16_t * d = (uint16_t *) (packed + layout.d_offset);
    memset(magnitudes, 0, layout.scales_offset - layout.magnitudes_offset);
    memset(signs, 0, layout.d_offset - layout.signs_offset);

    for (size_t tile = 0; tile < rows / 64; ++tile) {
        for (size_t block = 0; block < blocks; ++block) {
            for (size_t row = 0; row < 64; ++row) {
                const uint8_t * src = source + ((tile * 64 + row) * blocks + block) * 82;
                memcpy(&d[(tile * blocks + block) * 64 + row], src, sizeof(uint16_t));
                const uint8_t * indices = src + 2;
                const uint8_t * source_signs = indices + 32;
                const uint8_t * high_bits = indices + 64;
                const uint8_t * source_scales = high_bits + 8;

                for (size_t group = 0; group < 8; ++group) {
                    const size_t unit = (tile * blocks + block) * 8 + group;
                    scales[(unit * 2) * 64 + row] = (uint8_t) (1 + 2 * (source_scales[group] & 15));
                    scales[(unit * 2 + 1) * 64 + row] = (uint8_t) (1 + 2 * (source_scales[group] >> 4));

                    for (size_t part = 0; part < 4; ++part) {
                        const size_t index = indices[group * 4 + part] |
                            ((size_t) high_bits[group] << (8 - 2 * part) & 0x300);
                        const uint8_t * values = (const uint8_t *) &codebook[index];

                        for (size_t x = 0; x < 8; ++x) {
                            const int symbol = values[x] == 8 ? 0 : values[x] == 25 ? 1 : values[x] == 43 ? 2 : -1;
                            if (symbol < 0) {
                                return -1;
                            }

                            const size_t position = part * 8 + x;
                            const size_t half = position / 16;
                            const size_t lane = position % 16;
                            uint8_t * magnitude_dst = magnitudes + (unit * 2 + half) * 256;
                            const size_t slot = (lane / 4) * 256 + row * 4 + lane % 4;
                            magnitude_dst[slot / 4] |= (uint8_t) (symbol << ((slot & 3) * 2));

                            if (source_signs[group * 4 + part] & (1u << x)) {
                                uint8_t * sign_dst = signs + (unit * 2 + half) * 128;
                                const size_t reg = (lane / 4) * 4 + row / 16;
                                const size_t bit = (row % 16) * 4 + lane % 4;
                                sign_dst[reg * 8 + bit / 8] |= (uint8_t) (1u << (bit & 7));
                            }
                        }
                    }
                }
            }
        }
    }

    return 0;
}
