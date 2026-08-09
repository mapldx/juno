#ifndef JUNO_RUNTIME_H
#define JUNO_RUNTIME_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct juno_model;

struct juno_model * juno_model_load(const char * path, int accelerated);
void juno_model_free(struct juno_model * model);
uint64_t juno_model_size(const struct juno_model * model);
int juno_model_description(const struct juno_model * model, char * buffer, size_t size);

#ifdef __cplusplus
}
#endif

#endif
