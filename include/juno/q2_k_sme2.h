#ifndef JUNO_Q2_K_SME2_H
#define JUNO_Q2_K_SME2_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct juno_q2_k_sme2_args {
    float * dst;
    const int8_t * lhs_values;
    const int32_t * lhs_sums;
    const float * lhs_scales;
    const uint8_t * rhs_packed;
    const int8_t * lut;
    size_t packed_rows;
    size_t row_offset;
    size_t rows;
    size_t blocks;
};

struct juno_q2_k_sme2_layout {
    size_t q2_offset;
    size_t metadata_offset;
    size_t d_offset;
    size_t dmin_offset;
    size_t size;
};

int juno_q2_k_sme2_layout_init(
    struct juno_q2_k_sme2_layout * layout,
    size_t rows,
    size_t blocks);

int juno_q2_k_sme2_pack(
    uint8_t * packed,
    size_t packed_size,
    const uint8_t * source,
    size_t rows,
    size_t blocks);

void juno_q2_k_sme2(const struct juno_q2_k_sme2_args * args);

#ifdef __cplusplus
}
#endif

#endif
