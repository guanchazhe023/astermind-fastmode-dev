// Exact uniform top-k draws for the pinned GLM replay. Each draw removes
// one slot from the ordered population, using the dev decimal counter.
#include <inttypes.h>
#include <openssl/evp.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int glm53_counts(const char *prefix, size_t length, uint32_t tokens, uint64_t counts[256]) {
    EVP_MD_CTX *base = EVP_MD_CTX_new(), *row = EVP_MD_CTX_new(), *draw = EVP_MD_CTX_new();
    int ok = 0;
    if (!base || !row || !draw || !EVP_DigestInit_ex(base, EVP_sha256(), NULL) ||
        !EVP_DigestUpdate(base, prefix, length)) goto done;

    unsigned char population[256];
    for (unsigned i = 0; i < 256; ++i) population[i] = (unsigned char)i;
    for (uint32_t t = 0; t < tokens; ++t) {
        char text[24];
        int n = snprintf(text, sizeof(text), "%" PRIu32 ":", t);
        if (n <= 0 || !EVP_MD_CTX_copy_ex(row, base) || !EVP_DigestUpdate(row, text, n)) goto done;
        unsigned char pool[256];
        memcpy(pool, population, sizeof(pool));
        uint64_t counter = 0;
        for (unsigned left = 256; left > 248; --left) {
            // Reject the high tail of 2^64 before reducing modulo left.
            uint64_t last = UINT64_MAX - ((UINT64_MAX % left + 1) % left);
            uint64_t value;
            do {
                unsigned char digest[EVP_MAX_MD_SIZE];
                n = snprintf(text, sizeof(text), "%" PRIu64, counter++);
                if (n <= 0 || !EVP_MD_CTX_copy_ex(draw, row) ||
                    !EVP_DigestUpdate(draw, text, n) || !EVP_DigestFinal_ex(draw, digest, NULL)) goto done;
                value = 0;
                for (unsigned i = 0; i < 8; ++i) value = (value << 8) | digest[i];
            } while (value > last);
            unsigned slot = value % left;
            counts[pool[slot]]++;
            memmove(pool + slot, pool + slot + 1, left - slot - 1);
        }
    }
    ok = 1;
done:
    EVP_MD_CTX_free(draw);
    EVP_MD_CTX_free(row);
    EVP_MD_CTX_free(base);
    return ok;
}
