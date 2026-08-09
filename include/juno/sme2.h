#ifndef JUNO_SME2_H
#define JUNO_SME2_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

size_t juno_sme_vector_length(void);
int juno_sme2_available(void);
void juno_sme2_reset_dispatch_count(void);
void juno_sme2_record_dispatch(void);
uint64_t juno_sme2_dispatch_count(void);

#ifdef __cplusplus
}
#endif

#endif
