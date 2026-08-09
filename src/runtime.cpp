#include "juno/runtime.h"

#include "ggml-backend.h"
#include "llama.h"

#include <cstdlib>
#include <mutex>
#include <new>

struct juno_model {
    llama_model * value;
};

struct juno_model * juno_model_load(const char * path, int accelerated) {
    if (!path) {
        return nullptr;
    }

    static std::once_flag backends;
    std::call_once(backends, ggml_backend_load_all);

    setenv("GGML_JUNO_Q2_K", accelerated ? "1" : "0", 1);
    setenv("GGML_JUNO_IQ2_S", accelerated ? "1" : "0", 1);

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
