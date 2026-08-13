#include "juno/runtime.h"
#include "juno/sme2.h"

#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "chat.h"

#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <new>
#include <string>
#include <vector>

struct juno_model {
    llama_model * value;
};

static constexpr float benchmark_min_p = 0.05f;
static constexpr float benchmark_temperature = 0.8f;
static constexpr uint32_t benchmark_seed = 42;

static void discard_log(ggml_log_level, const char *, void *) {
}

static juno_tensor_status tensor_status(ggml_type type, const int64_t * dimensions) {
    if (type != GGML_TYPE_Q2_K && type != GGML_TYPE_IQ2_S &&
        type != GGML_TYPE_IQ3_XXS && type != GGML_TYPE_IQ3_S && type != GGML_TYPE_IQ4_XS &&
        type != GGML_TYPE_IQ2_XS) {
        return JUNO_TENSOR_UNSUPPORTED;
    }
    if (dimensions[0] % 256 != 0 || dimensions[1] % 64 != 0 || dimensions[2] != 1) {
        return JUNO_TENSOR_FALLBACK;
    }
    return JUNO_TENSOR_ELIGIBLE;
}

static void copy_inspection_text(char * destination, size_t capacity, const char * source) {
    const size_t length = std::min(capacity - 1, std::strlen(source));
    std::memcpy(destination, source, length);
    destination[length] = '\0';
}

struct juno_model * juno_model_load(const char * path, int accelerated) {
    if (!path) {
        return nullptr;
    }

    static std::once_flag backends;
    std::call_once(backends, [] {
        llama_log_set(discard_log, nullptr);
        ggml_backend_load_all();
    });

    setenv("GGML_JUNO_Q2_K", accelerated ? "1" : "0", 1);
    setenv("GGML_JUNO_IQ2_S", accelerated ? "1" : "0", 1);
    setenv("GGML_JUNO_IQ3_XXS", accelerated ? "1" : "0", 1);
    setenv("GGML_JUNO_IQ3_S", accelerated ? "1" : "0", 1);
    setenv("GGML_JUNO_IQ4_XS", accelerated ? "1" : "0", 1);
    setenv("GGML_JUNO_IQ2_XS", accelerated ? "1" : "0", 1);
    setenv("GGML_JUNO_RELEASE_SOURCE_PAGES", accelerated ? "1" : "0", 1);

    llama_model_params params = llama_model_default_params();
    params.n_gpu_layers = 0;
    llama_model * value = llama_model_load_from_file(path, params);
    if (!value) {
        return nullptr;
    }

    juno_model * model = new (std::nothrow) juno_model{value};
    if (!model) {
        llama_model_free(value);
    }
    return model;
}

void juno_model_free(struct juno_model * model) {
    if (!model) {
        return;
    }
    llama_model_free(model->value);
    delete model;
}

uint64_t juno_model_size(const struct juno_model * model) {
    return model ? llama_model_size(model->value) : 0;
}

int juno_model_description(const struct juno_model * model, char * buffer, size_t size) {
    if (!model || !buffer || size == 0) {
        return -1;
    }
    return llama_model_desc(model->value, buffer, size);
}

int juno_model_quantization(const char * path, char * buffer, size_t size, int * accelerated) {
    if (!path || !buffer || size == 0) {
        return -1;
    }

    gguf_context * context = gguf_init_from_file(path, {true, nullptr});
    if (!context) {
        return -1;
    }

    const int64_t key = gguf_find_key(context, "general.file_type");
    if (key < 0 || gguf_get_kv_type(context, key) != GGUF_TYPE_UINT32) {
        gguf_free(context);
        return -1;
    }

    const llama_ftype file_type = static_cast<llama_ftype>(gguf_get_val_u32(context, key));
    const char * name = llama_ftype_name(file_type);
    const size_t length = std::strlen(name);
    if (length >= size) {
        gguf_free(context);
        return -1;
    }

    std::memcpy(buffer, name, length + 1);
    if (accelerated) {
        *accelerated = file_type == LLAMA_FTYPE_MOSTLY_Q2_K ||
            file_type == LLAMA_FTYPE_MOSTLY_IQ2_S || file_type == LLAMA_FTYPE_MOSTLY_IQ3_XXS ||
            file_type == LLAMA_FTYPE_MOSTLY_IQ3_S ||
            file_type == LLAMA_FTYPE_MOSTLY_IQ4_XS ||
            file_type == LLAMA_FTYPE_MOSTLY_IQ2_XS;
    }
    gguf_free(context);
    return 0;
}

int juno_model_inspect(
    const char * path,
    struct juno_tensor_info * tensors,
    size_t tensor_capacity,
    struct juno_model_inspection * inspection) {
    if (!path || !inspection || (!tensors && tensor_capacity != 0)) {
        return -1;
    }

    gguf_context * context = gguf_init_from_file(path, {true, nullptr});
    if (!context) {
        return -1;
    }

    *inspection = {};
    const int64_t tensor_count = gguf_get_n_tensors(context);
    inspection->tensor_count = static_cast<size_t>(tensor_count);
    bool overflow = false;

    for (int64_t index = 0; index < tensor_count; ++index) {
        const ggml_type type = gguf_get_tensor_type(context, index);
        const int64_t * dimensions = gguf_get_tensor_ne(context, index);
        const uint64_t bytes = gguf_get_tensor_size(context, index);
        const juno_tensor_status status = tensor_status(type, dimensions);

        if (UINT64_MAX - inspection->total_weight_bytes < bytes) {
            overflow = true;
            break;
        }
        inspection->total_weight_bytes += bytes;
        uint64_t * status_bytes = nullptr;
        size_t * status_count = nullptr;
        if (status == JUNO_TENSOR_ELIGIBLE) {
            status_bytes = &inspection->eligible_weight_bytes;
            status_count = &inspection->eligible_tensor_count;
        } else if (status == JUNO_TENSOR_FALLBACK) {
            status_bytes = &inspection->fallback_weight_bytes;
            status_count = &inspection->fallback_tensor_count;
        } else {
            status_bytes = &inspection->unsupported_weight_bytes;
            status_count = &inspection->unsupported_tensor_count;
        }
        if (UINT64_MAX - *status_bytes < bytes) {
            overflow = true;
            break;
        }
        *status_bytes += bytes;
        ++*status_count;

        if (tensors && static_cast<size_t>(index) < tensor_capacity) {
            juno_tensor_info & info = tensors[index];
            info = {};
            copy_inspection_text(info.name, sizeof(info.name), gguf_get_tensor_name(context, index));
            copy_inspection_text(info.type, sizeof(info.type), ggml_type_name(type));
            std::copy_n(dimensions, JUNO_TENSOR_MAX_DIMENSIONS, info.dimensions);
            info.bytes = bytes;
            info.status = status;
        }
    }

    gguf_free(context);
    return !overflow && (!tensors || tensor_capacity >= inspection->tensor_count) ? 0 : -1;
}

int juno_model_supports_thinking(const char * path) {
    if (!path) {
        return -1;
    }

    gguf_context * context = gguf_init_from_file(path, {true, nullptr});
    if (!context) {
        return -1;
    }

    const int64_t key = gguf_find_key(context, "tokenizer.chat_template");
    if (key < 0 || gguf_get_kv_type(context, key) != GGUF_TYPE_STRING) {
        gguf_free(context);
        return 0;
    }

    const std::string chat_template = gguf_get_val_str(context, key);
    gguf_free(context);

    try {
        const auto templates = common_chat_templates_init(nullptr, chat_template);
        return common_chat_templates_support_enable_thinking(templates.get()) ? 1 : 0;
    } catch (...) {
        return -1;
    }
}

static int append_token_piece(const llama_vocab * vocab, llama_token token, std::string & output) {
    char buffer[128];
    int32_t size = llama_token_to_piece(vocab, token, buffer, sizeof(buffer), 0, true);
    if (size >= 0) {
        output.append(buffer, size);
        return 0;
    }

    std::vector<char> expanded(-size);
    size = llama_token_to_piece(vocab, token, expanded.data(), expanded.size(), 0, true);
    if (size < 0) {
        return -1;
    }
    output.append(expanded.data(), size);
    return 0;
}

static int format_prompt(
    const llama_model * model,
    const char * prompt,
    enum juno_thinking_mode thinking,
    std::string & formatted,
    common_chat_params * chat_params) {
    const char * chat_template = llama_model_chat_template(model, nullptr);
    if (!chat_template) {
        formatted = prompt;
        return 0;
    }

    try {
        const auto templates = common_chat_templates_init(model, "");
        common_chat_templates_inputs inputs;
        common_chat_msg message;
        message.role = "user";
        message.content = prompt;
        inputs.messages = {message};
        inputs.enable_thinking = thinking != JUNO_THINKING_DISABLED;
        inputs.reasoning_format = chat_params
            ? COMMON_REASONING_FORMAT_DEEPSEEK
            : COMMON_REASONING_FORMAT_NONE;
        const auto params = common_chat_templates_apply(templates.get(), inputs);
        formatted = params.prompt;
        if (chat_params) {
            *chat_params = params;
        }
    } catch (...) {
        return -1;
    }
    return 0;
}

static int run_model(
    struct juno_model * model,
    const char * prompt,
    int32_t maximum_tokens,
    int32_t threads,
    char * output,
    size_t output_capacity,
    struct juno_benchmark_result * result,
    bool fixed_length,
    enum juno_thinking_mode thinking,
    juno_token_callback callback,
    void * callback_context,
    juno_chat_callback chat_callback = nullptr) {
    const bool stores_output = output && output_capacity > 0;
    if (!model || !prompt || maximum_tokens <= 0 || threads <= 0 ||
        (!stores_output && !callback && !chat_callback) || !result) {
        return -1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model->value);
    std::string formatted_prompt;
    common_chat_params chat_params;
    if (format_prompt(
            model->value,
            prompt,
            thinking,
            formatted_prompt,
            chat_callback ? &chat_params : nullptr) != 0) {
        return -2;
    }

    common_chat_parser_params parser_params(chat_params);
    if (chat_callback) {
        parser_params.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
        parser_params.parser.load(chat_params.parser);
    }

    const size_t prompt_bytes = formatted_prompt.size();
    if (prompt_bytes > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return -2;
    }

    const int32_t token_count = llama_tokenize(
        vocab, formatted_prompt.data(), static_cast<int32_t>(prompt_bytes), nullptr, 0, true, true);
    if (token_count >= 0 || token_count == std::numeric_limits<int32_t>::min()) {
        return -2;
    }

    std::vector<llama_token> prompt_tokens(-token_count);
    const int32_t prompt_count = llama_tokenize(
        vocab,
        formatted_prompt.data(),
        static_cast<int32_t>(prompt_bytes),
        prompt_tokens.data(),
        static_cast<int32_t>(prompt_tokens.size()),
        true,
        true);
    if (prompt_count <= 0) {
        return -2;
    }
    prompt_tokens.resize(prompt_count);

    const int64_t requested_context =
        static_cast<int64_t>(prompt_count) + static_cast<int64_t>(maximum_tokens) + 1;
    int64_t context_size = std::max<int64_t>(512, requested_context);
    const int32_t trained_context = llama_model_n_ctx_train(model->value);
    if (trained_context > 0) {
        context_size = std::min<int64_t>(context_size, trained_context);
    }
    if (context_size <= prompt_count + 1 ||
        context_size > std::numeric_limits<uint32_t>::max()) {
        return -2;
    }
    const int32_t generation_limit = static_cast<int32_t>(std::min<int64_t>(
        maximum_tokens, context_size - prompt_count - 1));

    llama_context_params context_params = llama_context_default_params();
    context_params.n_ctx = static_cast<uint32_t>(context_size);
    context_params.n_batch = prompt_count;
    context_params.n_ubatch = prompt_count;
    context_params.n_threads = threads;
    context_params.n_threads_batch = threads;
    context_params.no_perf = false;

    llama_context * context = llama_init_from_model(model->value, context_params);
    if (!context) {
        return -3;
    }

    llama_sampler_chain_params sampler_params = llama_sampler_chain_default_params();
    sampler_params.no_perf = false;
    llama_sampler * sampler = llama_sampler_chain_init(sampler_params);
    if (!sampler) {
        llama_free(context);
        return -4;
    }

    if (fixed_length) {
        std::vector<llama_logit_bias> eog_biases;
        const int32_t vocabulary_size = llama_vocab_n_tokens(vocab);
        for (llama_token token = 0; token < vocabulary_size; ++token) {
            if (llama_vocab_is_eog(vocab, token)) {
                eog_biases.push_back({token, -std::numeric_limits<float>::infinity()});
            }
        }
        if (!eog_biases.empty()) {
            llama_sampler_chain_add(sampler, llama_sampler_init_logit_bias(
                vocabulary_size, static_cast<int32_t>(eog_biases.size()), eog_biases.data()));
        }
    }
    llama_sampler_chain_add(sampler, llama_sampler_init_min_p(benchmark_min_p, 1));
    llama_sampler_chain_add(sampler, llama_sampler_init_temp(benchmark_temperature));
    llama_sampler_chain_add(sampler, llama_sampler_init_dist(benchmark_seed));

    llama_batch batch = llama_batch_get_one(prompt_tokens.data(), prompt_count);
    if (llama_decode(context, batch) != 0) {
        llama_sampler_free(sampler);
        llama_free(context);
        return -5;
    }

    std::string response;
    response.reserve(static_cast<size_t>(generation_limit) * 4);
    juno_sme2_reset_dispatch_receipt();
    const int64_t start = llama_time_us();
    int32_t generated_tokens = 0;

    for (int32_t index = 0; index < generation_limit; ++index) {
        llama_token token = llama_sampler_sample(sampler, context, -1);
        if (!fixed_length && llama_vocab_is_eog(vocab, token)) {
            break;
        }
        const size_t previous_size = response.size();
        if (append_token_piece(vocab, token, response) != 0) {
            llama_sampler_free(sampler);
            llama_free(context);
            return -6;
        }
        ++generated_tokens;
        if (callback && callback(
                response.data() + previous_size,
                response.size() - previous_size,
                callback_context) != 0) {
            break;
        }
        if (chat_callback) {
            try {
                const auto message = common_chat_parse(response, true, parser_params);
                const std::string answer = message.render_content();
                if (chat_callback(
                        message.reasoning_content.data(),
                        message.reasoning_content.size(),
                        answer.data(),
                        answer.size(),
                        callback_context) != 0) {
                    break;
                }
            } catch (...) {
                llama_sampler_free(sampler);
                llama_free(context);
                return -6;
            }
        }
        batch = llama_batch_get_one(&token, 1);
        if (llama_decode(context, batch) != 0) {
            llama_sampler_free(sampler);
            llama_free(context);
            return -5;
        }
    }

    const int64_t end = llama_time_us();
    const juno_sme2_dispatch_receipt dispatch_receipt = juno_sme2_get_dispatch_receipt();
    const uint64_t dispatch_count = dispatch_receipt.q2_k + dispatch_receipt.iq2_s +
        dispatch_receipt.iq3_xxs + dispatch_receipt.iq3_s + dispatch_receipt.iq4_xs +
        dispatch_receipt.iq2_xs;
    llama_sampler_free(sampler);
    llama_free(context);

    if (stores_output) {
        if (response.size() + 1 > output_capacity) {
            return -7;
        }
        std::memcpy(output, response.data(), response.size());
        output[response.size()] = '\0';
    }

    const double elapsed_seconds = static_cast<double>(end - start) / 1000000.0;
    const double tokens_per_second = elapsed_seconds > 0 ? generated_tokens / elapsed_seconds : 0;
    *result = {
        prompt_count,
        generated_tokens,
        elapsed_seconds,
        tokens_per_second,
        dispatch_count,
        dispatch_receipt.q2_k,
        dispatch_receipt.iq2_s,
        dispatch_receipt.iq3_xxs,
        dispatch_receipt.iq3_s,
        dispatch_receipt.iq4_xs,
        dispatch_receipt.iq2_xs,
        response.size(),
    };
    return 0;
}

int juno_model_generate(
    struct juno_model * model,
    const char * prompt,
    int32_t maximum_tokens,
    int32_t threads,
    char * output,
    size_t output_capacity,
    struct juno_benchmark_result * result) {
    return run_model(
        model, prompt, maximum_tokens, threads, output, output_capacity, result, false,
        JUNO_THINKING_AUTOMATIC, nullptr, nullptr, nullptr);
}

int juno_model_generate_stream(
    struct juno_model * model,
    const char * prompt,
    int32_t maximum_tokens,
    int32_t threads,
    juno_token_callback callback,
    void * callback_context,
    struct juno_benchmark_result * result) {
    return run_model(
        model, prompt, maximum_tokens, threads, nullptr, 0, result, false,
        JUNO_THINKING_AUTOMATIC, callback, callback_context, nullptr);
}

int juno_model_chat_stream(
    struct juno_model * model,
    const char * prompt,
    int32_t maximum_tokens,
    int32_t threads,
    int32_t thinking,
    juno_chat_callback callback,
    void * callback_context,
    struct juno_benchmark_result * result) {
    if (thinking < JUNO_THINKING_AUTOMATIC || thinking > JUNO_THINKING_ENABLED) {
        return -1;
    }
    return run_model(
        model, prompt, maximum_tokens, threads, nullptr, 0, result, false,
        static_cast<juno_thinking_mode>(thinking), nullptr, callback_context, callback);
}

int juno_model_benchmark(
    struct juno_model * model,
    const char * prompt,
    int32_t generated_tokens,
    int32_t threads,
    char * output,
    size_t output_capacity,
    struct juno_benchmark_result * result) {
    return run_model(
        model, prompt, generated_tokens, threads, output, output_capacity, result, true,
        JUNO_THINKING_AUTOMATIC, nullptr, nullptr, nullptr);
}
