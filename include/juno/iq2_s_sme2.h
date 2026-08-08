#ifndef JUNO_IQ2_S_SME2_H
#define JUNO_IQ2_S_SME2_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct juno_iq2_s_sme2_args {
    float * dst;
    const int8_t * lhs_values;
    const float * lhs_scales;
    const uint8_t * rhs_magnitudes;
    const uint8_t * rhs_scales;
    const uint8_t * rhs_signs;
    const int8_t * lut;
    const uint16_t * rhs_d;
    size_t rows;
    size_t blocks;
};

int juno_iq2_s_sme2_pack(
    uint8_t * magnitudes,
    uint8_t * scales,
    uint8_t * signs,
    uint16_t * d,
    const uint8_t * source,
    const uint64_t * codebook,
    size_t rows,
    size_t blocks);

void juno_iq2_s_sme2(const struct juno_iq2_s_sme2_args * args);

#ifdef __cplusplus
}
#endif

#endif
