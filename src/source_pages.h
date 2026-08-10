#pragma once

#include <cstddef>
#include <vector>

namespace juno {

struct source_range {
    size_t first;
    size_t last;
};

std::vector<source_range> source_pages_to_release(
    const std::vector<source_range> & copied,
    const std::vector<source_range> & retained,
    size_t page_size);

}
