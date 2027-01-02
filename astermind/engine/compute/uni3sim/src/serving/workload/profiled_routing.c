#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

int midlayer_profiled_weighted_counts(const double *weights,
        size_t expert_count, size_t tokens, size_t topk,
        const double *ratios, uint64_t *counts) {
    size_t *available = malloc(expert_count * sizeof(*available));
    if (available == NULL) return -1;
    for (size_t token = 0; token < tokens; ++token) {
        for (size_t expert = 0; expert < expert_count; ++expert) available[expert] = expert;
        size_t remaining = expert_count;
        for (size_t route = 0; route < topk; ++route) {
            double total = 0.0;
            for (size_t index = 0; index < remaining; ++index) total += weights[available[index]];
            if (!isfinite(total) || total <= 0.0) { free(available); return -2; }
            double target = ratios[token * topk + route] * total;
            double cumulative = 0.0;
            size_t selected = remaining - 1;
            for (size_t index = 0; index < remaining; ++index) {
                cumulative += weights[available[index]];
                if (target < cumulative) { selected = index; break; }
            }
            ++counts[available[selected]];
            memmove(available + selected, available + selected + 1,
                (remaining - selected - 1) * sizeof(*available));
            --remaining;
        }
    }
    free(available);
    return 0;
}

#ifdef MIDLAYER_UNIFORM_ROUTES
#include <inttypes.h>
#include <openssl/evp.h>
#include <stdio.h>

/* One histogram for one invocation. The original UTF-8 prefix includes
 * the final separator. Every token draws without replacement in ID order. */
static int midlayer_uniform_rows(const unsigned char *prefix, size_t length,
        uint64_t offset, const uint64_t *row_tokens, size_t row_count,
        size_t experts, size_t topk, uint64_t *counts) {
    if (!prefix || !length || !row_tokens || !row_count || !counts ||
            !topk || topk > experts || experts > UINT32_MAX ||
            experts > SIZE_MAX / sizeof(uint64_t) ||
            row_count > SIZE_MAX / experts) return -1;
    uint64_t total_tokens = 0;
    for (size_t row = 0; row < row_count; ++row) {
        if (row_tokens[row] > UINT64_MAX - total_tokens) return -1;
        total_tokens += row_tokens[row];
    }
    if (!total_tokens || total_tokens - 1 > UINT64_MAX - offset) return -1;
    uint32_t *available = malloc(experts * sizeof(*available));
    uint64_t *limits = malloc(topk * sizeof(*limits));
    EVP_MD_CTX *base = EVP_MD_CTX_new();
    EVP_MD_CTX *draw = EVP_MD_CTX_new();
    int status = -1;
    if (!available || !limits || !base || !draw) goto done;
    if (!EVP_DigestInit_ex(base, EVP_sha256(), NULL) || !EVP_DigestUpdate(base, prefix, length)) goto done;
    for (size_t pick = 0; pick < topk; ++pick) {
        uint64_t n = experts - pick;
        /* Largest accepted value, including UINT64_MAX when n divides 2^64. */
        limits[pick] = UINT64_MAX - (UINT64_MAX % n + 1) % n;
    }
    uint64_t processed = 0;
    for (size_t row = 0; row < row_count; ++row) {
        uint64_t *row_counts = counts + row * experts;
        for (uint64_t token = 0; token < row_tokens[row]; ++token) {
            char suffix[42];  /* Two decimal uint64_t values, colon and terminator. */
            int start = snprintf(suffix, sizeof(suffix), "%" PRIu64 ":", offset + processed + token);
            if (start < 0 || start > 21) goto done;
            for (size_t i = 0; i < experts; ++i) available[i] = (uint32_t)i;
            uint64_t counter = 0;
            for (size_t pick = 0; pick < topk; ++pick) {
                uint64_t value;
                do {
                    int digits;
                    if (counter < 10) {
                        suffix[start] = (char)('0' + counter);
                        digits = 1;
                    } else {
                        digits = snprintf(suffix + start, sizeof(suffix) - start, "%" PRIu64, counter);
                        if (digits < 0 || digits > 20) goto done;
                    }
                    unsigned char digest[EVP_MAX_MD_SIZE];
                    unsigned int size;
                    if (!EVP_MD_CTX_copy_ex(draw, base) ||
                            !EVP_DigestUpdate(draw, suffix, start + digits) ||
                            !EVP_DigestFinal_ex(draw, digest, &size) || size != 32) goto done;
                    value = 0;
                    for (size_t i = 0; i < 8; ++i) value = (value << 8) | digest[i];
                    if (++counter == 0) goto done;
                } while (value > limits[pick]);
                size_t remaining = experts - pick;
                size_t index = value % remaining;
                ++row_counts[available[index]];
                if (index + 1 < remaining)
                    memmove(available + index, available + index + 1,
                        (remaining - index - 1) * sizeof(*available));
            }
        }
        processed += row_tokens[row];
    }
    status = 0;
done:
    EVP_MD_CTX_free(draw);
    EVP_MD_CTX_free(base);
    free(limits);
    free(available);
    return status;
}

int midlayer_uniform_counts(const unsigned char *prefix, size_t length,
        uint64_t offset, uint64_t tokens, size_t experts, size_t topk, uint64_t *counts) {
    return midlayer_uniform_rows(prefix, length, offset, &tokens, 1, experts, topk, counts);
}

int midlayer_uniform_histograms(const unsigned char *prefix, size_t length,
        uint64_t offset, const uint64_t *row_tokens, size_t row_count,
        size_t experts, size_t topk, uint64_t *histograms) {
    return midlayer_uniform_rows(prefix, length, offset, row_tokens, row_count,
        experts, topk, histograms);
}
#endif
