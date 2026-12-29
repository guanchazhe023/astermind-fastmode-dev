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

// Batch the existing seeded draws for all TP groups. Return the full
// histograms as well as the three sufficient statistics used by block-FP8.
extern "C" int expert_stats(const char **heads, const char **tails, int groups,
                            const char *seq, const char *prefix, const char *suffix,
                            int tokens, int tile, int *records) {
    if (!heads || !tails || !prefix || !suffix || !seq || !records ||
        groups < 1 || groups > 21 || tile <= 0 || tokens < 1 || tokens > 8192) return 1;
    constexpr char hex[] = "0123456789abcdef";
    char key[1024];
    const auto n = std::strlen(prefix), m = std::strlen(suffix);
    if (n + m + 65 > sizeof(key)) return 2;
    std::memcpy(key, prefix, n);
    std::memcpy(key + n + 64, suffix, m + 1);
    for (int j = 0; j < groups; ++j) {
        SHA256_CTX ctx;
        unsigned char out[32];
        if (!SHA256_Init(&ctx) || !heads[j] || !tails[j] ||
            !SHA256_Update(&ctx, heads[j], std::strlen(heads[j])) ||
            !SHA256_Update(&ctx, seq, std::strlen(seq)) ||
            !SHA256_Update(&ctx, tails[j], std::strlen(tails[j])) ||
            !SHA256_Final(out, &ctx)) return 3;
        for (int i = 0; i < 32; ++i) {
            key[n+2*i] = hex[out[i] >> 4];
            key[n+2*i+1] = hex[out[i] & 15];
        }
        int *r = records + j * 259;
        std::memset(r, 0, 259 * sizeof(int));
        if (expert_draws(key, tokens, r+3)) return 4;
        for (int i = 3; i < 259; ++i) {
            const int count = r[i];
            r[0] += count != 0;
            r[1] += (count + tile - 1) / tile;
            if (count > r[2]) r[2] = count;
        }
    }
    return 0;
}
