#include "juno/runtime.h"

#include "ggml.h"
#include "gguf.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unistd.h>

namespace {

ggml_tensor * add_tensor(
    ggml_context * context,
    gguf_context * metadata,
    const char * name,
    ggml_type type,
    int64_t columns,
    int64_t rows) {
    const int64_t dimensions[] = {columns, rows};
    ggml_tensor * tensor = ggml_new_tensor(context, type, 2, dimensions);
    ggml_set_name(tensor, name);
    gguf_add_tensor(metadata, tensor);
    return tensor;
}

}

int main() {
    char path[] = "/tmp/juno-inspection-XXXXXX";
    const int descriptor = mkstemp(path);
    if (descriptor < 0) {
        return 1;
    }
    close(descriptor);

    ggml_init_params parameters{
        12 * ggml_tensor_overhead(),
        nullptr,
        true,
    };
    ggml_context * tensors = ggml_init(parameters);
    gguf_context * metadata = gguf_init_empty();
    if (!tensors || !metadata) {
        return 1;
    }

    ggml_tensor * q2 = add_tensor(tensors, metadata, "q2", GGML_TYPE_Q2_K, 256, 64);
    ggml_tensor * iq2 = add_tensor(tensors, metadata, "iq2", GGML_TYPE_IQ2_S, 512, 128);
    ggml_tensor * iq3 = add_tensor(tensors, metadata, "iq3", GGML_TYPE_IQ3_XXS, 256, 64);
    ggml_tensor * iq3s = add_tensor(tensors, metadata, "iq3s", GGML_TYPE_IQ3_S, 256, 64);
    ggml_tensor * iq4xs = add_tensor(tensors, metadata, "iq4xs", GGML_TYPE_IQ4_XS, 256, 64);
    ggml_tensor * iq2xs = add_tensor(tensors, metadata, "iq2xs", GGML_TYPE_IQ2_XS, 256, 64);
    ggml_tensor * fallback = add_tensor(tensors, metadata, "fallback", GGML_TYPE_Q2_K, 256, 63);
    ggml_tensor * unsupported = add_tensor(tensors, metadata, "unsupported", GGML_TYPE_F32, 256, 64);
    if (!gguf_write_to_file(metadata, path, true)) {
        return 1;
    }

    juno_model_inspection summary{};
    if (juno_model_inspect(path, nullptr, 0, &summary) != 0 || summary.tensor_count != 8 ||
        summary.eligible_tensor_count != 6 || summary.fallback_tensor_count != 1 ||
        summary.unsupported_tensor_count != 1) {
        return 1;
    }

    const uint64_t eligible_bytes = ggml_nbytes(q2) + ggml_nbytes(iq2) + ggml_nbytes(iq3) +
        ggml_nbytes(iq3s) + ggml_nbytes(iq4xs) + ggml_nbytes(iq2xs);
    const uint64_t fallback_bytes = ggml_nbytes(fallback);
    const uint64_t unsupported_bytes = ggml_nbytes(unsupported);
    if (summary.eligible_weight_bytes != eligible_bytes || summary.fallback_weight_bytes != fallback_bytes ||
        summary.unsupported_weight_bytes != unsupported_bytes ||
        summary.total_weight_bytes != eligible_bytes + fallback_bytes + unsupported_bytes) {
        return 1;
    }

    std::array<juno_tensor_info, 8> report{};
    if (juno_model_inspect(path, report.data(), report.size() - 1, &summary) == 0 ||
        juno_model_inspect(path, report.data(), report.size(), &summary) != 0) {
        return 1;
    }
    if (std::strcmp(report[0].name, "q2") != 0 || std::strcmp(report[0].type, "q2_K") != 0 ||
        report[0].dimensions[0] != 256 || report[0].dimensions[1] != 64 ||
        report[0].status != JUNO_TENSOR_ELIGIBLE || report[2].status != JUNO_TENSOR_ELIGIBLE ||
        report[3].status != JUNO_TENSOR_ELIGIBLE || report[4].status != JUNO_TENSOR_ELIGIBLE ||
        report[5].status != JUNO_TENSOR_ELIGIBLE || report[6].status != JUNO_TENSOR_FALLBACK ||
        report[7].status != JUNO_TENSOR_UNSUPPORTED) {
        return 1;
    }

    gguf_free(metadata);
    ggml_free(tensors);
    std::remove(path);
    return 0;
}
