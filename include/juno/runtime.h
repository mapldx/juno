#ifndef JUNO_RUNTIME_H
#define JUNO_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct juno_model;

enum juno_thinking_mode {
    JUNO_THINKING_AUTOMATIC = -1,
    JUNO_THINKING_DISABLED = 0,
    JUNO_THINKING_ENABLED = 1,
};

enum juno_tensor_status {
    JUNO_TENSOR_ELIGIBLE = 0,
    JUNO_TENSOR_FALLBACK = 1,
    JUNO_TENSOR_UNSUPPORTED = 2,
};

enum {
    JUNO_TENSOR_NAME_CAPACITY = 128,
    JUNO_TENSOR_TYPE_CAPACITY = 16,
    JUNO_TENSOR_MAX_DIMENSIONS = 4,
};

struct juno_tensor_info {
    char name[JUNO_TENSOR_NAME_CAPACITY];
    char type[JUNO_TENSOR_TYPE_CAPACITY];
    int64_t dimensions[JUNO_TENSOR_MAX_DIMENSIONS];
    uint64_t bytes;
    enum juno_tensor_status status;
};

struct juno_model_inspection {
    size_t tensor_count;
    size_t eligible_tensor_count;
    size_t fallback_tensor_count;
    size_t unsupported_tensor_count;
    uint64_t total_weight_bytes;
    uint64_t eligible_weight_bytes;
    uint64_t fallback_weight_bytes;
    uint64_t unsupported_weight_bytes;
};

typedef int32_t (*juno_token_callback)(
    const char * bytes,
    size_t size,
    void * context);

typedef int32_t (*juno_chat_callback)(
    const char * reasoning,
    size_t reasoning_size,
    const char * answer,
    size_t answer_size,
    void * context);

struct juno_benchmark_result {
    int32_t prompt_tokens;
    int32_t generated_tokens;
    double elapsed_seconds;
    double tokens_per_second;
    uint64_t dispatch_count;
    uint64_t q2_k_dispatch_count;
    uint64_t iq2_s_dispatch_count;
    uint64_t iq3_xxs_dispatch_count;
    uint64_t iq3_s_dispatch_count;
    uint64_t iq4_xs_dispatch_count;
    uint64_t iq2_xs_dispatch_count;
    size_t output_bytes;
};

struct juno_model * juno_model_load(const char * path, int accelerated);
void juno_model_free(struct juno_model * model);
uint64_t juno_model_size(const struct juno_model * model);
int juno_model_description(const struct juno_model * model, char * buffer, size_t size);
int juno_model_quantization(
    const char * path,
    char * buffer,
    size_t size,
    int * accelerated);
int juno_model_inspect(
    const char * path,
    struct juno_tensor_info * tensors,
    size_t tensor_capacity,
    struct juno_model_inspection * inspection);
int juno_model_supports_thinking(const char * path);
int juno_model_generate(
    struct juno_model * model,
    const char * prompt,
    int32_t maximum_tokens,
    int32_t threads,
    char * output,
    size_t output_capacity,
    struct juno_benchmark_result * result);
int juno_model_generate_stream(
    struct juno_model * model,
    const char * prompt,
    int32_t maximum_tokens,
    int32_t threads,
    juno_token_callback callback,
    void * callback_context,
    struct juno_benchmark_result * result);
int juno_model_chat_stream(
    struct juno_model * model,
    const char * prompt,
    int32_t maximum_tokens,
    int32_t threads,
    int32_t thinking,
    juno_chat_callback callback,
    void * callback_context,
    struct juno_benchmark_result * result);
int juno_model_benchmark(
    struct juno_model * model,
    const char * prompt,
    int32_t generated_tokens,
    int32_t threads,
    char * output,
    size_t output_capacity,
    struct juno_benchmark_result * result);

#ifdef __cplusplus
}
#endif

#endif
