#include "juno/iq4_xs_sme2.h"

#include <arm_sme.h>

#define WIDEN_S8_TO_S32(value, out0, out1, out2, out3) \
    do {                                                   \
        svint16_t lo16 = svunpklo_s16(value);              \
        svint16_t hi16 = svunpkhi_s16(value);              \
        out0 = svunpklo_s32(lo16);                         \
        out1 = svunpkhi_s32(lo16);                         \
        out2 = svunpklo_s32(hi16);                         \
        out3 = svunpkhi_s32(hi16);                         \
    } while (0)

#define LOAD_VALUES(out, source, lane)                                      \
    do {                                                                     \
        svuint8_t index0 = svld1_u8(pg8, source);                            \
        svuint8_t index1 = svld1_u8(pg8, source + 64);                       \
        svint8x2_t pair0 = svluti4_lane_zt_s8_x2(0, index0, lane);           \
        svint8x2_t pair1 = svluti4_lane_zt_s8_x2(0, index1, lane);           \
        out = svcreate4_s8(                                                   \
            svget2_s8(pair0, 0), svget2_s8(pair0, 1),                       \
            svget2_s8(pair1, 0), svget2_s8(pair1, 1));                      \
    } while (0)

__attribute__((arm_locally_streaming)) __arm_new("za", "zt0")
void juno_iq4_xs_sme2(const struct juno_iq4_xs_sme2_args * args) {
    struct juno_iq4_xs_sme2_layout layout;
    if (args == NULL || args->dst == NULL || args->lhs_values == NULL ||
        args->lhs_scales == NULL || args->rhs_packed == NULL || args->lut == NULL ||
        args->row_offset % 64 != 0 || args->rows % 64 != 0 ||
        args->row_offset > args->packed_rows ||
        args->rows > args->packed_rows - args->row_offset ||
        juno_iq4_xs_sme2_layout_init(&layout, args->packed_rows, args->blocks) != 0) {
        return;
    }

    svbool_t pg8 = svptrue_b8();
    svbool_t pg16 = svwhilelt_b16_u64(0, 16);
    svbool_t pg32 = svptrue_b32();
    svldr_zt(0, args->lut);

    const size_t first_tile = args->row_offset / 64;
    const uint8_t * rhs_indices = args->rhs_packed + layout.indices_offset +
        first_tile * args->blocks * 8192;
    const int8_t * rhs_scales = (const int8_t *) (args->rhs_packed + layout.scales_offset) +
        first_tile * args->blocks * 512;
    const float16_t * rhs_d = (const float16_t *) (args->rhs_packed + layout.d_offset) +
        first_tile * args->blocks * 64;
    float * dst = args->dst;

    for (size_t tile = 0; tile < args->rows; tile += 64) {
        const int8_t * lhs_values = args->lhs_values;
        const float * lhs_scales = args->lhs_scales;

        for (size_t block = 0; block < args->blocks; ++block) {
            svint32_t dot0 = svdup_n_s32(0);
            svint32_t dot1 = svdup_n_s32(0);
            svint32_t dot2 = svdup_n_s32(0);
            svint32_t dot3 = svdup_n_s32(0);

            for (uint32_t group = 0; group < 8; ++group) {
                svint32_t group0 = svdup_n_s32(0);
                svint32_t group1 = svdup_n_s32(0);
                svint32_t group2 = svdup_n_s32(0);
                svint32_t group3 = svdup_n_s32(0);

                for (uint32_t half = 0; half < 2; ++half) {
                    svzero_za();
                    svint8_t lhs = svld1rq_s8(pg8, lhs_values);
                    lhs_values += 16;

                    svint8x4_t values0, values1, values2, values3;
                    LOAD_VALUES(values0, rhs_indices + 0, 0);
                    LOAD_VALUES(values1, rhs_indices + 128, 0);
                    LOAD_VALUES(values2, rhs_indices + 256, 0);
                    LOAD_VALUES(values3, rhs_indices + 384, 0);
                    svdot_lane_za32_s8_vg1x4(group * 2 + half, values0, lhs, 0);
                    svdot_lane_za32_s8_vg1x4(group * 2 + half, values1, lhs, 1);
                    svdot_lane_za32_s8_vg1x4(group * 2 + half, values2, lhs, 2);
                    svdot_lane_za32_s8_vg1x4(group * 2 + half, values3, lhs, 3);
                    rhs_indices += 512;

                    svint64x4_t products = svread_za64_s64_vg1x4(group * 2 + half);
                    group0 = svadd_s32_x(pg32, group0,
                        svreinterpret_s32_s64(svget4_s64(products, 0)));
                    group1 = svadd_s32_x(pg32, group1,
                        svreinterpret_s32_s64(svget4_s64(products, 1)));
                    group2 = svadd_s32_x(pg32, group2,
                        svreinterpret_s32_s64(svget4_s64(products, 2)));
                    group3 = svadd_s32_x(pg32, group3,
                        svreinterpret_s32_s64(svget4_s64(products, 3)));
                }

                svint8_t scale = svld1_s8(pg8, rhs_scales);
                rhs_scales += 64;
                svint32_t scale0, scale1, scale2, scale3;
                WIDEN_S8_TO_S32(scale, scale0, scale1, scale2, scale3);
                dot0 = svmla_s32_x(pg32, dot0, group0, scale0);
                dot1 = svmla_s32_x(pg32, dot1, group1, scale1);
                dot2 = svmla_s32_x(pg32, dot2, group2, scale2);
                dot3 = svmla_s32_x(pg32, dot3, group3, scale3);
            }

            svfloat16_t packed_d = svld1_f16(pg16, rhs_d);
            packed_d = svzip1_f16(packed_d, svdup_n_f16(0));
            svfloat32_t d0 = svcvt_f32_f16_x(pg32, packed_d);
            packed_d = svld1_f16(pg16, rhs_d + 16);
            packed_d = svzip1_f16(packed_d, svdup_n_f16(0));
            svfloat32_t d1 = svcvt_f32_f16_x(pg32, packed_d);
            packed_d = svld1_f16(pg16, rhs_d + 32);
            packed_d = svzip1_f16(packed_d, svdup_n_f16(0));
            svfloat32_t d2 = svcvt_f32_f16_x(pg32, packed_d);
            packed_d = svld1_f16(pg16, rhs_d + 48);
            packed_d = svzip1_f16(packed_d, svdup_n_f16(0));
            svfloat32_t d3 = svcvt_f32_f16_x(pg32, packed_d);
            rhs_d += 64;

            svfloat32_t block_scale = svdup_n_f32(*lhs_scales++);
            d0 = svmul_f32_x(pg32, d0, block_scale);
            d1 = svmul_f32_x(pg32, d1, block_scale);
            d2 = svmul_f32_x(pg32, d2, block_scale);
            d3 = svmul_f32_x(pg32, d3, block_scale);
            svfloat32_t out0 = svld1_f32(pg32, dst + 0);
            svfloat32_t out1 = svld1_f32(pg32, dst + 16);
            svfloat32_t out2 = svld1_f32(pg32, dst + 32);
            svfloat32_t out3 = svld1_f32(pg32, dst + 48);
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
