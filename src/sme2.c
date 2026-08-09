#include "juno/sme2.h"

#include <arm_sme.h>

#if defined(__APPLE__) && defined(__aarch64__)
#include <sys/sysctl.h>
#elif defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#ifndef HWCAP2_SME2
#define HWCAP2_SME2 (1UL << 37)
#endif
#endif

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
