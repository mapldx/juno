#include "source_pages.h"

#include <cstdio>
#include <vector>

namespace {

bool expect(
        const std::vector<juno::source_range> & actual,
        const std::vector<juno::source_range> & expected) {
    if (actual.size() != expected.size()) {
        return false;
    }
    for (size_t index = 0; index < actual.size(); ++index) {
        if (actual[index].first != expected[index].first ||
                actual[index].last != expected[index].last) {
            return false;
        }
    }
    return true;
}

}

int main() {
    constexpr size_t page_size = 4096;
    bool passed = true;

    passed &= expect(
        juno::source_pages_to_release({{100, 20000}}, {}, page_size),
        {{4096, 16384}});
    passed &= expect(
        juno::source_pages_to_release(
            {{0, 8192}, {4096, 12288}, {12288, 16384}}, {}, page_size),
        {{0, 16384}});
    passed &= expect(
        juno::source_pages_to_release({{0, 16384}}, {{5000, 6000}}, page_size),
        {{0, 4096}, {8192, 16384}});
    passed &= expect(
        juno::source_pages_to_release({{0, 12288}}, {{4090, 4100}}, page_size),
        {{8192, 12288}});
    passed &= expect(
        juno::source_pages_to_release({{0, 8192}}, {{0, 8192}}, page_size),
        {});
    passed &= expect(
        juno::source_pages_to_release(
            {{100, 9000}, {12000, 21000}}, {{4096, 8192}, {16384, 17000}}, page_size),
        {{12288, 16384}});

    std::printf("source page ownership: %s\n", passed ? "ok" : "failed");
    return passed ? 0 : 1;
}
