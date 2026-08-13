#include "juno/iq4_xs_sme2.h"

#include <stdint.h>
#include <string.h>

__attribute__((target("nosve")))
int juno_iq4_xs_sme2_layout_init(
    struct juno_iq4_xs_sme2_layout * layout,
    size_t rows,
    size_t blocks) {
    if (layout == NULL || rows == 0 || rows % 64 != 0 || blocks == 0 ||
        rows > SIZE_MAX / blocks) {
        return -1;
    }

    const size_t block_count = rows * blocks;
    if (block_count > SIZE_MAX / 138) {
        return -1;
    }

    layout->indices_offset = 0;
    layout->scales_offset = block_count * 128;
    layout->d_offset = layout->scales_offset + block_count * 8;
    layout->size = layout->d_offset + block_count * sizeof(uint16_t);
    return 0;
}

int juno_iq4_xs_sme2_pack(
    uint8_t * packed,
    size_t packed_size,
    const uint8_t * source,
    size_t rows,
    size_t blocks) {
    struct juno_iq4_xs_sme2_layout layout;
    if (juno_iq4_xs_sme2_layout_init(&layout, rows, blocks) != 0 || packed == NULL ||
        packed_size < layout.size || source == NULL) {
        return -1;
    }

    uint8_t * indices = packed + layout.indices_offset;
    int8_t * scales = (int8_t *) (packed + layout.scales_offset);
    uint16_t * d = (uint16_t *) (packed + layout.d_offset);
    memset(indices, 0, layout.scales_offset - layout.indices_offset);

    for (size_t tile = 0; tile < rows / 64; ++tile) {
        for (size_t block = 0; block < blocks; ++block) {
            const size_t tile_block = tile * blocks + block;
            for (size_t row = 0; row < 64; ++row) {
                const uint8_t * src = source + ((tile * 64 + row) * blocks + block) * 136;
                memcpy(&d[tile_block * 64 + row], src, sizeof(uint16_t));
                uint16_t scales_high;
                memcpy(&scales_high, src + 2, sizeof(scales_high));
                const uint8_t * scales_low = src + 4;
                const uint8_t * source_indices = src + 8;

                for (size_t group = 0; group < 8; ++group) {
                    const uint8_t packed_scale = scales_low[group / 2];
                    const uint8_t low = (group & 1) == 0
                        ? packed_scale & 15
                        : packed_scale >> 4;
                    const uint8_t high = (uint8_t) (((scales_high >> (2 * group)) & 3) << 4);
                    const size_t unit = tile_block * 8 + group;
                    scales[unit * 64 + row] = (int8_t) ((low | high) - 32);

                    for (size_t half = 0; half < 2; ++half) {
                        for (size_t lane = 0; lane < 16; ++lane) {
                            const size_t x = half * 16 + lane;
                            const uint8_t byte = source_indices[group * 16 + lane];
                            const uint8_t symbol = x < 16 ? byte & 15 : byte >> 4;
                            const size_t slot = (lane / 4) * 256 + row * 4 + lane % 4;
                            indices[(unit * 2 + half) * 512 + slot / 2] |= (uint8_t) (
                                symbol << ((slot & 1) * 4));
                        }
                    }
                }
            }
        }
    }
    return 0;
}
