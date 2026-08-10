#include "source_pages.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace {

std::vector<juno::source_range> merge_ranges(std::vector<juno::source_range> ranges) {
    for (const auto & range : ranges) {
        if (range.last < range.first) {
            throw std::invalid_argument("source range ends before it starts");
        }
    }

    ranges.erase(
        std::remove_if(ranges.begin(), ranges.end(), [](const auto & range) {
            return range.first == range.last;
        }),
        ranges.end());
    std::sort(ranges.begin(), ranges.end(), [](const auto & left, const auto & right) {
        return left.first < right.first ||
            (left.first == right.first && left.last < right.last);
    });

    std::vector<juno::source_range> merged;
    for (const auto & range : ranges) {
        if (merged.empty() || merged.back().last < range.first) {
            merged.push_back(range);
        } else {
            merged.back().last = std::max(merged.back().last, range.last);
        }
    }
    return merged;
}

}

std::vector<juno::source_range> juno::source_pages_to_release(
        const std::vector<source_range> & copied,
        const std::vector<source_range> & retained,
        size_t page_size) {
    if (page_size == 0) {
        throw std::invalid_argument("page size must be greater than zero");
    }

    auto remaining = merge_ranges(copied);
    for (const auto & protected_range : merge_ranges(retained)) {
        std::vector<source_range> next;
        for (const auto & range : remaining) {
            if (range.last <= protected_range.first || protected_range.last <= range.first) {
                next.push_back(range);
                continue;
            }
            if (range.first < protected_range.first) {
                next.push_back({range.first, protected_range.first});
            }
            if (protected_range.last < range.last) {
                next.push_back({protected_range.last, range.last});
            }
        }
        remaining = std::move(next);
    }

    std::vector<source_range> pages;
    for (const auto & range : remaining) {
        const size_t first_remainder = range.first % page_size;
        const size_t first = first_remainder == 0
            ? range.first
            : range.first + page_size - first_remainder;
        const size_t last = range.last - range.last % page_size;
        if (first < last) {
            pages.push_back({first, last});
        }
    }
    return merge_ranges(std::move(pages));
}
