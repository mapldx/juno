#include "juno/q2_k_sme2.h"

#include <stdint.h>
#include <string.h>

__attribute__((target("nosve")))
int juno_q2_k_sme2_layout_init(
    struct juno_q2_k_sme2_layout * layout,
    size_t rows,
    size_t blocks) {
    if (layout == NULL || rows == 0 || rows % 64 != 0 || blocks == 0 || rows > SIZE_MAX / blocks) {
        return -1;
    }

    const size_t block_count = rows * blocks;
    if (block_count > SIZE_MAX / 84) {
        return -1;
    }

    layout->q2_offset = 0;
    layout->metadata_offset = block_count * 64;
    layout->d_offset = layout->metadata_offset + block_count * 16;
    layout->dmin_offset = layout->d_offset + block_count * sizeof(uint16_t);
    layout->size = layout->dmin_offset + block_count * sizeof(uint16_t);
    return 0;
}

int juno_q2_k_sme2_pack(
    uint8_t * packed,
    size_t packed_size,
    const uint8_t * source,
    size_t rows,
    size_t blocks) {
    struct juno_q2_k_sme2_layout layout;
    if (juno_q2_k_sme2_layout_init(&layout, rows, blocks) != 0 || packed == NULL ||
        packed_size < layout.size || source == NULL) {
        return -1;
    }

    uint8_t * q2 = packed + layout.q2_offset;
    uint8_t * metadata = packed + layout.metadata_offset;
    uint16_t * d = (uint16_t *) (packed + layout.d_offset);
    uint16_t * dmin = (uint16_t *) (packed + layout.dmin_offset);
    memset(q2, 0, layout.metadata_offset - layout.q2_offset);

    for (size_t tile = 0; tile < rows / 64; ++tile) {
        for (size_t block = 0; block < blocks; ++block) {
            for (size_t row = 0; row < 64; ++row) {
                const uint8_t * src = source + ((tile * 64 + row) * blocks + block) * 84;
                const size_t scale_index = (tile * blocks + block) * 64 + row;
                memcpy(&d[scale_index], src + 80, sizeof(d[scale_index]));
                memcpy(&dmin[scale_index], src + 82, sizeof(dmin[scale_index]));

                for (size_t group = 0; group < 16; ++group) {
                    const size_t unit = (tile * blocks + block) * 16 + group;
                    metadata[unit * 64 + row] = src[group];
                    const size_t native_base = (group / 8) * 32 + (group % 2) * 16;
                    const int shift = (int) ((group % 8) / 2) * 2;

                    for (size_t x = 0; x < 16; ++x) {
                        const uint8_t value = (src[16 + native_base + x] >> shift) & 3;
                        const size_t slot = (x / 4) * 256 + row * 4 + x % 4;
                        q2[unit * 256 + slot / 4] |= (uint8_t) (value << ((slot & 3) * 2));
                    }
                }
            }
        }
    }

    return 0;
}
