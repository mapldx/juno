#include "juno/iq2_xs_sme2.h"

#include "juno/iq2_s_sme2.h"

void juno_iq2_xs_sme2(const struct juno_iq2_xs_sme2_args * args) {
    if (args == NULL) {
        return;
    }

    const struct juno_iq2_s_sme2_args shared = {
        args->dst,
        args->lhs_values,
        args->lhs_scales,
        args->rhs_packed,
        args->lut,
        args->packed_rows,
        args->row_offset,
        args->rows,
        args->blocks,
    };
    juno_iq2_s_sme2(&shared);
}
