#include "juno/sme2.h"

#include <cstdint>

int main() {
    juno_sme2_reset_dispatch_receipt();
    juno_sme2_record_dispatch(JUNO_SME2_KERNEL_Q2_K);
    juno_sme2_record_dispatch(JUNO_SME2_KERNEL_IQ2_S);
    juno_sme2_record_dispatch(JUNO_SME2_KERNEL_IQ2_S);
    juno_sme2_record_dispatch(JUNO_SME2_KERNEL_IQ3_XXS);
    juno_sme2_record_dispatch(JUNO_SME2_KERNEL_IQ3_S);
    juno_sme2_record_dispatch(JUNO_SME2_KERNEL_IQ4_XS);
    juno_sme2_record_dispatch(JUNO_SME2_KERNEL_IQ2_XS);

    juno_sme2_dispatch_receipt receipt = juno_sme2_get_dispatch_receipt();
    if (receipt.q2_k != 1 || receipt.iq2_s != 2 || receipt.iq3_xxs != 1 ||
        receipt.iq3_s != 1 || receipt.iq4_xs != 1 || receipt.iq2_xs != 1) {
        return 1;
    }

    juno_sme2_record_dispatch(static_cast<juno_sme2_kernel>(JUNO_SME2_KERNEL_COUNT));
    receipt = juno_sme2_get_dispatch_receipt();
    if (receipt.q2_k != 1 || receipt.iq2_s != 2 || receipt.iq3_xxs != 1 ||
        receipt.iq3_s != 1 || receipt.iq4_xs != 1 || receipt.iq2_xs != 1) {
        return 1;
    }

    juno_sme2_reset_dispatch_receipt();
    receipt = juno_sme2_get_dispatch_receipt();
    return receipt.q2_k == 0 && receipt.iq2_s == 0 && receipt.iq3_xxs == 0 &&
        receipt.iq3_s == 0 && receipt.iq4_xs == 0 && receipt.iq2_xs == 0 ? 0 : 1;
}
