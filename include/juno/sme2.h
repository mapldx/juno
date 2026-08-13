#ifndef JUNO_SME2_H
#define JUNO_SME2_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

size_t juno_sme_vector_length(void);
int juno_sme2_available(void);

enum juno_sme2_kernel {
    JUNO_SME2_KERNEL_Q2_K = 0,
    JUNO_SME2_KERNEL_IQ2_S = 1,
    JUNO_SME2_KERNEL_IQ3_XXS = 2,
    JUNO_SME2_KERNEL_IQ3_S = 3,
    JUNO_SME2_KERNEL_COUNT = 4,
};

struct juno_sme2_dispatch_receipt {
    uint64_t q2_k;
    uint64_t iq2_s;
    uint64_t iq3_xxs;
    uint64_t iq3_s;
};

void juno_sme2_reset_dispatch_receipt(void);
void juno_sme2_record_dispatch(enum juno_sme2_kernel kernel);
struct juno_sme2_dispatch_receipt juno_sme2_get_dispatch_receipt(void);

#ifdef __cplusplus
}
#endif

#endif
