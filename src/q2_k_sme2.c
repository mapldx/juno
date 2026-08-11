#include "juno/q2_k_sme2.h"

#include <arm_sme.h>

#define WIDEN_U8_TO_S32(value, out0, out1, out2, out3) \
    do {                                                 \
        svuint16_t lo16 = svunpklo_u16(value);           \
        svuint16_t hi16 = svunpkhi_u16(value);           \
        out0 = svreinterpret_s32_u32(svunpklo_u32(lo16)); \
        out1 = svreinterpret_s32_u32(svunpkhi_u32(lo16)); \
        out2 = svreinterpret_s32_u32(svunpklo_u32(hi16)); \
        out3 = svreinterpret_s32_u32(svunpkhi_u32(hi16)); \
    } while (0)

#define LOAD_F16_AS_F32(out, src, pg16, pg32)          \
    do {                                                \
        svfloat16_t packed = svld1_f16(pg16, src);      \
        packed = svzip1_f16(packed, svdup_n_f16(0));    \
        out = svcvt_f32_f16_x(pg32, packed);            \
    } while (0)

__attribute__((arm_locally_streaming)) __arm_new("za", "zt0")
void juno_q2_k_sme2(const struct juno_q2_k_sme2_args * args) {
    struct juno_q2_k_sme2_layout layout;
    if (args == NULL || args->rhs_packed == NULL || args->row_offset % 64 != 0 ||
        args->rows % 64 != 0 || args->row_offset > args->packed_rows ||
        args->rows > args->packed_rows - args->row_offset ||
        juno_q2_k_sme2_layout_init(&layout, args->packed_rows, args->blocks) != 0) {
        return;
    }

    svbool_t pg8 = svptrue_b8();
    svbool_t pg16 = svwhilelt_b16_u64(0, 16);
    svbool_t pg32 = svptrue_b32();

    svldr_zt(0, args->lut);

    float * dst = args->dst;
    const size_t block_offset = args->row_offset * args->blocks;
    const uint8_t * rhs_q2 = args->rhs_packed + layout.q2_offset + block_offset * 64;
    const uint8_t * rhs_metadata = args->rhs_packed + layout.metadata_offset + block_offset * 16;
    const float16_t * rhs_d = (const float16_t *) (args->rhs_packed + layout.d_offset) + block_offset;
    const float16_t * rhs_dmin = (const float16_t *) (args->rhs_packed + layout.dmin_offset) + block_offset;

    for (size_t tile = 0; tile < args->rows; tile += 64) {
        const int8_t * lhs_values = args->lhs_values;
        const int32_t * lhs_sums = args->lhs_sums;
        const float * lhs_scales = args->lhs_scales;

        for (size_t block = 0; block < args->blocks; ++block) {
            svint32_t dot0 = svdup_n_s32(0);
            svint32_t dot1 = svdup_n_s32(0);
            svint32_t dot2 = svdup_n_s32(0);
            svint32_t dot3 = svdup_n_s32(0);
            svzero_za();

            const uint8_t * block_metadata = rhs_metadata;
            for (uint32_t group = 0; group < 16; ++group) {
                svint8_t lhs = svld1rq_s8(pg8, lhs_values);
                lhs_values += 16;

                svuint8_t index0 = svld1_u8(pg8, rhs_q2 + 0);
                svuint8_t index1 = svld1_u8(pg8, rhs_q2 + 64);
                svuint8_t index2 = svld1_u8(pg8, rhs_q2 + 128);
                svuint8_t index3 = svld1_u8(pg8, rhs_q2 + 192);
                svint8x4_t values0 = svluti2_lane_zt_s8_x4(0, index0, 0);
                svint8x4_t values1 = svluti2_lane_zt_s8_x4(0, index1, 0);
                svint8x4_t values2 = svluti2_lane_zt_s8_x4(0, index2, 0);
                svint8x4_t values3 = svluti2_lane_zt_s8_x4(0, index3, 0);
                svdot_lane_za32_s8_vg1x4(group, values0, lhs, 0);
                svdot_lane_za32_s8_vg1x4(group, values1, lhs, 1);
                svdot_lane_za32_s8_vg1x4(group, values2, lhs, 2);
                svdot_lane_za32_s8_vg1x4(group, values3, lhs, 3);
                rhs_q2 += 256;

                svint64x4_t products = svread_za64_s64_vg1x4(group);
                svuint8_t metadata = svld1_u8(pg8, rhs_metadata);
                metadata = svand_n_u8_x(pg8, metadata, 0x0f);
                rhs_metadata += 64;

                svint32_t scale0, scale1, scale2, scale3;
                WIDEN_U8_TO_S32(metadata, scale0, scale1, scale2, scale3);
                dot0 = svmla_s32_x(pg32, dot0, svreinterpret_s32_s64(svget4_s64(products, 0)), scale0);
                dot1 = svmla_s32_x(pg32, dot1, svreinterpret_s32_s64(svget4_s64(products, 1)), scale1);
                dot2 = svmla_s32_x(pg32, dot2, svreinterpret_s32_s64(svget4_s64(products, 2)), scale2);
                dot3 = svmla_s32_x(pg32, dot3, svreinterpret_s32_s64(svget4_s64(products, 3)), scale3);
            }

            svint32_t min0 = svdup_n_s32(0);
            svint32_t min1 = svdup_n_s32(0);
            svint32_t min2 = svdup_n_s32(0);
            svint32_t min3 = svdup_n_s32(0);
            rhs_metadata = block_metadata;
            for (size_t group = 0; group < 16; ++group) {
                svint32_t lhs_sum = svdup_n_s32(*lhs_sums++);
                svuint8_t metadata = svld1_u8(pg8, rhs_metadata);
                metadata = svlsr_n_u8_x(pg8, metadata, 4);
                rhs_metadata += 64;

                svint32_t value0, value1, value2, value3;
                WIDEN_U8_TO_S32(metadata, value0, value1, value2, value3);
                min0 = svmla_s32_x(pg32, min0, value0, lhs_sum);
                min1 = svmla_s32_x(pg32, min1, value1, lhs_sum);
                min2 = svmla_s32_x(pg32, min2, value2, lhs_sum);
                min3 = svmla_s32_x(pg32, min3, value3, lhs_sum);
            }

            svfloat32_t block_scale = svdup_n_f32(*lhs_scales++);
            svfloat32_t d0, d1, d2, d3, dm0, dm1, dm2, dm3;
            LOAD_F16_AS_F32(d0, rhs_d + 0, pg16, pg32);
            LOAD_F16_AS_F32(d1, rhs_d + 16, pg16, pg32);
            LOAD_F16_AS_F32(d2, rhs_d + 32, pg16, pg32);
            LOAD_F16_AS_F32(d3, rhs_d + 48, pg16, pg32);
            LOAD_F16_AS_F32(dm0, rhs_dmin + 0, pg16, pg32);
            LOAD_F16_AS_F32(dm1, rhs_dmin + 16, pg16, pg32);
            LOAD_F16_AS_F32(dm2, rhs_dmin + 32, pg16, pg32);
            LOAD_F16_AS_F32(dm3, rhs_dmin + 48, pg16, pg32);
            d0 = svmul_f32_x(pg32, d0, block_scale);
            d1 = svmul_f32_x(pg32, d1, block_scale);
            d2 = svmul_f32_x(pg32, d2, block_scale);
            d3 = svmul_f32_x(pg32, d3, block_scale);
            dm0 = svmul_f32_x(pg32, dm0, block_scale);
            dm1 = svmul_f32_x(pg32, dm1, block_scale);
            dm2 = svmul_f32_x(pg32, dm2, block_scale);
            dm3 = svmul_f32_x(pg32, dm3, block_scale);
            rhs_d += 64;
            rhs_dmin += 64;

            svfloat32_t out0 = svld1_f32(pg32, dst + 0);
            svfloat32_t out1 = svld1_f32(pg32, dst + 16);
            svfloat32_t out2 = svld1_f32(pg32, dst + 32);
            svfloat32_t out3 = svld1_f32(pg32, dst + 48);
            out0 = svmls_f32_x(pg32, out0, svcvt_f32_s32_x(pg32, min0), dm0);
            out1 = svmls_f32_x(pg32, out1, svcvt_f32_s32_x(pg32, min1), dm1);
            out2 = svmls_f32_x(pg32, out2, svcvt_f32_s32_x(pg32, min2), dm2);
            out3 = svmls_f32_x(pg32, out3, svcvt_f32_s32_x(pg32, min3), dm3);
            out0 = svmla_f32_x(pg32, out0, svcvt_f32_s32_x(pg32, dot0), d0);
            out1 = svmla_f32_x(pg32, out1, svcvt_f32_s32_x(pg32, dot1), d1);
            out2 = svmla_f32_x(pg32, out2, svcvt_f32_s32_x(pg32, dot2), d2);
            out3 = svmla_f32_x(pg32, out3, svcvt_f32_s32_x(pg32, dot3), d3);
            svst1_f32(pg32, dst + 0, out0);
            svst1_f32(pg32, dst + 16, out1);
            svst1_f32(pg32, dst + 32, out2);
            svst1_f32(pg32, dst + 48, out3);
        }
        dst += 64;
    }
}
