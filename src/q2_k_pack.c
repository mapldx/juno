#include "juno/q2_k_sme2.h"

#include <string.h>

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

int juno_q2_k_sme2_pack(
    uint8_t * q2,
    uint8_t * metadata,
    uint16_t * d,
    uint16_t * dmin,
    const uint8_t * source,
    size_t rows,
    size_t blocks) {
    if (rows % 64 != 0) {
        return -1;
    }

    memset(q2, 0, rows * blocks * 64);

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
