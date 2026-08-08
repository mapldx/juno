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
    const uint8_t * rhs_q2;
    const uint8_t * rhs_metadata;
    const int8_t * lut;
    const uint16_t * rhs_d;
    const uint16_t * rhs_dmin;
    size_t rows;
    size_t blocks;
};

struct juno_q2_k_block {
    uint8_t scales[16];
    uint8_t qs[64];
    uint16_t d;
    uint16_t dmin;
};

int juno_q2_k_sme2_pack(
    uint8_t * q2,
    uint8_t * metadata,
    uint16_t * d,
    uint16_t * dmin,
    const struct juno_q2_k_block * source,
    size_t rows,
    size_t blocks);

void juno_q2_k_sme2(const struct juno_q2_k_sme2_args * args);

#ifdef __cplusplus
}
#endif

#endif
