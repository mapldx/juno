#include "juno/iq2_s_sme2.h"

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

#define APPLY_SIGNS(value, signs, pg, first_eight, bytes, bits) \
    do {                                                               \
        svuint8_t packed = svld1_u8(first_eight, signs);                \
        svuint8_t selected = svtbl_u8(packed, bytes);                   \
        selected = svlsr_u8_x(pg, selected, bits);                      \
        svbool_t negative = svcmpne_n_u8(pg, svand_n_u8_x(pg, selected, 1), 0); \
        value = svneg_s8_m(value, negative, value);                     \
    } while (0)

#define APPLY_SIGN_TUPLE(values, signs, pg, first_eight, bytes, bits) \
    do {                                                                    \
        svint8_t value0 = svget4_s8(values, 0);                              \
        svint8_t value1 = svget4_s8(values, 1);                              \
        svint8_t value2 = svget4_s8(values, 2);                              \
        svint8_t value3 = svget4_s8(values, 3);                              \
        APPLY_SIGNS(value0, signs + 0, pg, first_eight, bytes, bits); \
        APPLY_SIGNS(value1, signs + 8, pg, first_eight, bytes, bits); \
        APPLY_SIGNS(value2, signs + 16, pg, first_eight, bytes, bits); \
        APPLY_SIGNS(value3, signs + 24, pg, first_eight, bytes, bits); \
        values = svcreate4_s8(value0, value1, value2, value3);               \
    } while (0)

__attribute__((arm_locally_streaming)) __arm_new("za", "zt0")
void juno_iq2_s_sme2(const struct juno_iq2_s_sme2_args * args) {
    struct juno_iq2_s_sme2_layout layout;
    if (args == NULL || args->rhs_packed == NULL || args->row_offset % 64 != 0 ||
        args->rows % 64 != 0 || args->row_offset > args->packed_rows ||
        args->rows > args->packed_rows - args->row_offset ||
        juno_iq2_s_sme2_layout_init(&layout, args->packed_rows, args->blocks) != 0) {
        return;
    }

    svbool_t pg8 = svptrue_b8();
    svbool_t pg16 = svwhilelt_b16_u64(0, 16);
    svbool_t pg32 = svptrue_b32();
    svbool_t first_eight = svwhilelt_b8_u64(0, 8);
    svuint8_t lanes = svindex_u8(0, 1);
    svuint8_t bytes = svlsr_n_u8_x(pg8, lanes, 3);
    svuint8_t bits = svand_n_u8_x(pg8, lanes, 7);

    svldr_zt(0, args->lut);

    float * dst = args->dst;
    const size_t first_tile = args->row_offset / 64;
    const uint8_t * rhs_magnitudes = args->rhs_packed + layout.magnitudes_offset +
        first_tile * args->blocks * 8 * 2 * 256;
    const uint8_t * rhs_scales = args->rhs_packed + layout.scales_offset +
        first_tile * args->blocks * 8 * 2 * 64;
    const uint8_t * rhs_signs = args->rhs_packed + layout.signs_offset +
        first_tile * args->blocks * 8 * 2 * 128;
    const float16_t * rhs_d = (const float16_t *) (args->rhs_packed + layout.d_offset) +
        first_tile * args->blocks * 64;

    for (size_t tile = 0; tile < args->rows; tile += 64) {
        const int8_t * lhs_values = args->lhs_values;
        const float * lhs_scales = args->lhs_scales;

        for (size_t block = 0; block < args->blocks; ++block) {
            svint32_t dot0 = svdup_n_s32(0);
            svint32_t dot1 = svdup_n_s32(0);
            svint32_t dot2 = svdup_n_s32(0);
            svint32_t dot3 = svdup_n_s32(0);

            for (uint32_t group = 0; group < 8; ++group) {
                for (uint32_t half = 0; half < 2; ++half) {
                    svzero_za();
                    svint8_t lhs = svld1rq_s8(pg8, lhs_values);
                    lhs_values += 16;

                    svuint8_t index0 = svld1_u8(pg8, rhs_magnitudes + 0);
                    svuint8_t index1 = svld1_u8(pg8, rhs_magnitudes + 64);
                    svuint8_t index2 = svld1_u8(pg8, rhs_magnitudes + 128);
                    svuint8_t index3 = svld1_u8(pg8, rhs_magnitudes + 192);
                    svint8x4_t values0 = svluti2_lane_zt_s8_x4(0, index0, 0);
                    svint8x4_t values1 = svluti2_lane_zt_s8_x4(0, index1, 0);
                    svint8x4_t values2 = svluti2_lane_zt_s8_x4(0, index2, 0);
                    svint8x4_t values3 = svluti2_lane_zt_s8_x4(0, index3, 0);
                    APPLY_SIGN_TUPLE(values0, rhs_signs + 0, pg8, first_eight, bytes, bits);
                    APPLY_SIGN_TUPLE(values1, rhs_signs + 32, pg8, first_eight, bytes, bits);
                    APPLY_SIGN_TUPLE(values2, rhs_signs + 64, pg8, first_eight, bytes, bits);
                    APPLY_SIGN_TUPLE(values3, rhs_signs + 96, pg8, first_eight, bytes, bits);
                    svdot_lane_za32_s8_vg1x4(group * 2 + half, values0, lhs, 0);
                    svdot_lane_za32_s8_vg1x4(group * 2 + half, values1, lhs, 1);
                    svdot_lane_za32_s8_vg1x4(group * 2 + half, values2, lhs, 2);
                    svdot_lane_za32_s8_vg1x4(group * 2 + half, values3, lhs, 3);
                    rhs_magnitudes += 256;
                    rhs_signs += 128;

                    svint64x4_t products = svread_za64_s64_vg1x4(group * 2 + half);
                    svuint8_t scale = svld1_u8(pg8, rhs_scales);
                    rhs_scales += 64;
                    svint32_t scale0, scale1, scale2, scale3;
                    WIDEN_U8_TO_S32(scale, scale0, scale1, scale2, scale3);
                    dot0 = svmla_s32_x(pg32, dot0, svreinterpret_s32_s64(svget4_s64(products, 0)), scale0);
                    dot1 = svmla_s32_x(pg32, dot1, svreinterpret_s32_s64(svget4_s64(products, 1)), scale1);
                    dot2 = svmla_s32_x(pg32, dot2, svreinterpret_s32_s64(svget4_s64(products, 2)), scale2);
                    dot3 = svmla_s32_x(pg32, dot3, svreinterpret_s32_s64(svget4_s64(products, 3)), scale3);
                }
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

            svfloat32_t lhs_scale = svdup_n_f32(*lhs_scales++);
            d0 = svmul_f32_x(pg32, d0, lhs_scale);
            d1 = svmul_f32_x(pg32, d1, lhs_scale);
            d2 = svmul_f32_x(pg32, d2, lhs_scale);
            d3 = svmul_f32_x(pg32, d3, lhs_scale);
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
