// Optional acceleration of the pinned dev uniform top-k routing sampler.
// OpenSSL supplies the same SHA-256 stream as Python's hashlib. The numbered
// trial, unbiased rejection and index removal follow _iter_seeded_expert_routes.
#define OPENSSL_SUPPRESS_DEPRECATED
#include <openssl/sha.h>
#include <array>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <numeric>

extern "C" int expert_draws(const char *prefix, int tokens, int *histogram) {
    if (!prefix || tokens < 1 || tokens > 8192 || !histogram) return 1;
    SHA256_CTX invocation;
    if (!SHA256_Init(&invocation) ||
        !SHA256_Update(&invocation, prefix, std::strlen(prefix))) return 2;
    // The domain is exactly 256 experts on one logical expert rank.
    std::array<unsigned char, 256> experts;
    std::iota(experts.begin(), experts.end(), 0);
    for (int token = 0; token != tokens; ++token) {
        auto remaining = experts;
        auto row = invocation;
        char buf[32];
        char *end = std::to_chars(buf, buf + sizeof(buf) - 1, token).ptr;
        *end++ = ':';
        if (!SHA256_Update(&row, buf, end - buf)) return 3;
        unsigned attempt = 0;
        for (std::uint64_t k = 256; k > 248; --k) {
            unsigned __int128 n = static_cast<unsigned __int128>(1) << 64;
            const auto limit = n - n % k;
            std::uint64_t value;
            do {
                auto draw = row;
                end = std::to_chars(buf, buf + sizeof(buf), attempt++).ptr;
                unsigned char out[SHA256_DIGEST_LENGTH];
                if (!SHA256_Update(&draw, buf, end - buf) ||
                    !SHA256_Final(out, &draw)) return 4;
                value = 0;
                for (int i = 0; i < 8; ++i) value = (value << 8) | out[i];
            } while (value >= limit);
            auto pos = value % k;
            ++histogram[remaining[pos]];
            std::memmove(remaining.data() + pos, remaining.data() + pos + 1, k - pos - 1);
        }
    }
    return 0;
}
