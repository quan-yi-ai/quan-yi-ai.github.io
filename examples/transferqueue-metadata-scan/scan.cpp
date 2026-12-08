#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

constexpr std::size_t rows = 4096, batch = 32;

std::uint64_t scan(const std::vector<std::uint8_t>& state,
                   unsigned shift, std::size_t queries) {
    const auto mask = state.size() - 1;
    std::uint64_t total = 0;
    for (std::size_t q = 0; q < queries; ++q) {
        auto i = ((q * 2243 + 17) & (rows - 1)) << shift;
        std::size_t found = 0;
        while (found < batch) {
            if (state[i] == 1) {
                total += i >> shift;
                ++found;
            }
            i = (i + 1) & mask;
        }
    }
    return total;
}

int main(int argc, char** argv) {
    if (argc != 3) return 1;
    const unsigned shift = std::strtoul(argv[1], nullptr, 10);
    const std::size_t queries = std::strtoull(argv[2], nullptr, 10);
    if (shift != 0 && shift != 6) return 1;
    std::vector<std::uint8_t> state(rows << shift);
    for (std::size_t row = 0; row < rows; ++row)
        state[row << shift] = row % 5 ? 1 : 2;
    auto warm = scan(state, shift, 256);
    asm volatile("" : : "g"(warm) : "memory"); // Keep warm-up outside timing.
    const auto start = std::chrono::steady_clock::now();
    const auto checksum = scan(state, shift, queries);
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - start).count();
    std::cout << "{\"ns\":" << ns << ",\"checksum\":" << checksum << "}\n";
}
