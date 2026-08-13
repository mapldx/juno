#include "juno/sme2.h"

#include <arm_sme.h>
#include <stdatomic.h>

#if defined(__APPLE__) && defined(__aarch64__)
#include <sys/sysctl.h>
#elif defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#ifndef HWCAP2_SME2
#define HWCAP2_SME2 (1UL << 37)
#endif
#endif

static _Atomic uint64_t dispatch_counts[JUNO_SME2_KERNEL_COUNT];

void juno_sme2_reset_dispatch_receipt(void) {
    for (size_t index = 0; index < JUNO_SME2_KERNEL_COUNT; ++index) {
        atomic_store_explicit(&dispatch_counts[index], 0, memory_order_relaxed);
    }
}

void juno_sme2_record_dispatch(enum juno_sme2_kernel kernel) {
    if (kernel < 0 || kernel >= JUNO_SME2_KERNEL_COUNT) {
        return;
    }
    atomic_fetch_add_explicit(&dispatch_counts[kernel], 1, memory_order_relaxed);
}

struct juno_sme2_dispatch_receipt juno_sme2_get_dispatch_receipt(void) {
    return (struct juno_sme2_dispatch_receipt) {
        atomic_load_explicit(&dispatch_counts[JUNO_SME2_KERNEL_Q2_K], memory_order_relaxed),
        atomic_load_explicit(&dispatch_counts[JUNO_SME2_KERNEL_IQ2_S], memory_order_relaxed),
        atomic_load_explicit(&dispatch_counts[JUNO_SME2_KERNEL_IQ3_XXS], memory_order_relaxed),
        atomic_load_explicit(&dispatch_counts[JUNO_SME2_KERNEL_IQ3_S], memory_order_relaxed),
        atomic_load_explicit(&dispatch_counts[JUNO_SME2_KERNEL_IQ4_XS], memory_order_relaxed),
        atomic_load_explicit(&dispatch_counts[JUNO_SME2_KERNEL_IQ2_XS], memory_order_relaxed),
    };
}

int juno_sme2_available(void) {
#if defined(__APPLE__) && defined(__aarch64__)
    int available = 0;
    size_t size = sizeof(available);
    return sysctlbyname("hw.optional.arm.FEAT_SME2", &available, &size, NULL, 0) == 0 && available;
#elif defined(__linux__) && defined(__aarch64__)
    return (getauxval(AT_HWCAP2) & HWCAP2_SME2) != 0;
#else
    return 0;
#endif
}

__attribute__((arm_locally_streaming))
size_t juno_sme_vector_length(void) {
    return svcntb();
}
