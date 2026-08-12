#ifndef JUNO_IQ3_XXS_SME2_H
#define JUNO_IQ3_XXS_SME2_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct juno_iq3_xxs_sme2_args {
    float * dst;
    const int8_t * lhs_values;
    const float * lhs_scales;
    const uint8_t * rhs_packed;
    const int8_t * lut;
    size_t packed_rows;
    size_t row_offset;
    size_t rows;
    size_t blocks;
};

struct juno_iq3_xxs_sme2_layout {
    size_t indices_offset;
    size_t signs_offset;
    size_t scales_offset;
    size_t d_offset;
    size_t size;
};

int juno_iq3_xxs_sme2_layout_init(
    struct juno_iq3_xxs_sme2_layout * layout,
    size_t rows,
    size_t blocks);

int juno_iq3_xxs_sme2_pack(
    uint8_t * packed,
    size_t packed_size,
    const uint8_t * source,
    const uint32_t * codebook,
    const uint8_t * sign_codebook,
    size_t rows,
    size_t blocks);

void juno_iq3_xxs_sme2(const struct juno_iq3_xxs_sme2_args * args);

#ifdef __cplusplus
}
#endif

#endif
