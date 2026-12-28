/* Compiled max-plus instructions for the Fast operator DAG.
 * Dependencies are strictly earlier registers, with register zero at t=0.
 * No live network state. Only dependency-ordered, isolated transfers can
 * use a measured duration from the current Cell routing frame.
 */
#include <stddef.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

typedef unsigned char *(*digest_fn)(const unsigned char *, size_t, unsigned char *);

static size_t decimal(unsigned char *dst, uint32_t value) {
    unsigned char tmp[10];
    size_t count = 0;
    do {
        tmp[count++] = '0' + value % 10;
        value /= 10;
    } while (value);
    for (size_t i = 0; i < count; ++i) dst[i] = tmp[count-i-1];
    return count;
}

/* Encode one contiguous run of full native KV blocks. The parent of each
 * block remains its predecessor's SHA-256, including across turn changes.
 * No key, token, digest or allocator state survives this function. */
int astermind_token_blocks_v1(const unsigned char *label, size_t length,
                              uint32_t first, uint32_t width, uint32_t count,
                              const unsigned char *parent, unsigned char *output,
                              size_t output_size, unsigned char *scratch,
                              size_t capacity, digest_fn digest) {
    if (!label || !parent || !output || !scratch || !digest || !width || !count ||
        length > 65536 || width > 65536 || (uint64_t)count * 32 > output_size ||
        (uint64_t)width * count + first > UINT32_MAX ||
        32 + (uint64_t)width * (length + 18) > capacity) return 0;
    for (uint32_t block = 0; block < count; ++block) {
        memcpy(scratch, parent, 32);
        unsigned char *pos = scratch + 32;
        for (uint32_t row = 0; row < width; ++row) {
            size_t bytes = length + decimal(pos + 8 + length, first++);
            uint64_t encoded = bytes;
            for (int i = 7; i >= 0; --i) {
                pos[i] = (unsigned char)encoded;
                encoded >>= 8;
            }
            memcpy(pos + 8, label, length);
            pos += bytes + 8;
        }
        if (!digest(scratch, (size_t)(pos - scratch), output)) return 0;
        parent = output;
        output += 32;
    }
    return 1;
}

/* A routing group shares a long immutable label. Let the same libcrypto
 * as Python clone a public EVP digest context for each token and draw.
 * These callbacks are optional; older providers keep the one-shot path. */
typedef struct evp_md_ctx_st md_context;
typedef struct evp_md_st md_algorithm;
typedef struct engine_st md_engine;
typedef struct {
    md_context *(*create)(void);
    void (*destroy)(md_context *);
    const md_algorithm *(*algorithm)(void);
    int (*init)(md_context *, const md_algorithm *, md_engine *);
    int (*update)(md_context *, const void *, size_t);
    int (*copy)(md_context *, const md_context *);
    int (*finish)(md_context *, unsigned char *, unsigned int *);
} digest_ops;

typedef struct {
    const digest_ops *ops;
    md_context *prefix, *scratch;
} label_digest;

/* Same per-token, ordered sampling as the native uniform router. The
 * caller supplies the ordinary library digest function and the complete
 * step-specific prefix. No previous draws or model-dependent shortcuts.
 * Keep the pool in order: swap-and-remove would change later choices. */
static int32_t uniform_samples(const unsigned char *prefix, size_t length,
                                    uint32_t tokens, uint32_t experts, uint32_t topk,
                                    uint32_t *counts, size_t capacity, digest_fn digest, int active_only,
                                    const label_digest *label) {
    uint32_t active = 0;
    if (!prefix || (!digest && !label) || !counts || length > 1024 || !topk || topk > experts ||
            experts > 4096 || capacity != experts || tokens > (1u << 24)) return 0;
    unsigned char message[1024+22], hash[32];
    uint32_t pool[4096];
    memset(counts, 0, experts*sizeof(*counts));
    memcpy(message, prefix, length);
    message[length++] = ':';
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t e = 0; e < experts; ++e) pool[e] = e;
        size_t n = length + decimal(message + length, t);
        message[n++] = ':';
        uint32_t counter = 0;
        for (uint32_t j = 0; j < topk; ++j) {
            const uint32_t left = experts-j;
            const uint64_t excess = (UINT64_MAX % left + 1) % left;
            uint64_t value;
            do {
                if (counter == UINT32_MAX) return 0;
                size_t len = n + decimal(message+n, counter++);
                if (label) {
                    unsigned int size;
                    if (label->ops->copy(label->scratch, label->prefix) != 1 ||
                        label->ops->update(label->scratch, message + length, len - length) != 1 ||
                        label->ops->finish(label->scratch, hash, &size) != 1 || size != 32)
                        return 0;
                } else if (!digest(message, len, hash)) return 0;
                value = 0;
                for (int i = 0; i < 8; ++i) value = (value << 8) | hash[i];
            } while (value > UINT64_MAX - excess);
            uint32_t index = (uint32_t)(value % left);
            if (counts[pool[index]]++ == 0 && active_only && ++active == experts)
                return (int32_t)active;
            memmove(pool+index, pool+index+1, (left-index-1)*sizeof(*pool));
        }
    }
    return active_only ? (int32_t)active : 1;
}

int32_t astermind_uniform_counts_v1(const unsigned char *prefix, size_t length,
                                    uint32_t tokens, uint32_t experts, uint32_t topk,
                                    uint32_t *counts, size_t capacity, digest_fn digest) {
    return uniform_samples(prefix, length, tokens, experts, topk, counts, capacity, digest, 0, NULL);
}

/* Once every expert has appeared, no remaining draw can change the number
 * of active experts. Do not use this interface for a histogram or traffic. */
int32_t astermind_uniform_active_v1(const unsigned char *prefix, size_t length,
                                   uint32_t tokens, uint32_t experts, uint32_t topk,
                                   digest_fn digest) {
    uint32_t counts[4096];
    return uniform_samples(prefix, length, tokens, experts, topk, counts, experts, digest, 1, NULL);
}

int32_t astermind_routing_v2(const unsigned char *prefix, size_t length,
                              uint32_t tokens, uint32_t experts, uint32_t topk,
                              uint32_t *counts, size_t capacity, const digest_ops *ops) {
    if (!ops || !prefix || length > 1024 || !ops->create || !ops->destroy ||
        !ops->algorithm || !ops->init || !ops->update || !ops->copy || !ops->finish) return 0;
    uint32_t scratch[4096];
    const md_algorithm *algorithm = ops->algorithm();
    label_digest label = {ops, ops->create(), ops->create()};
    int32_t result = 0;
    if (algorithm && label.prefix && label.scratch &&
        ops->init(label.prefix, algorithm, NULL) == 1 &&
        ops->update(label.prefix, prefix, length) == 1 &&
        ops->update(label.prefix, ":", 1) == 1)
        result = uniform_samples(prefix, length, tokens, experts, topk,
                    counts ? counts : scratch, capacity, NULL, counts == NULL, &label);
    if (label.scratch) ops->destroy(label.scratch);
    if (label.prefix) ops->destroy(label.prefix);
    return result;
}

/* One adapter crossing for independent rank groups of a single decision.
 * Each group keeps its own full label, token count, and sampling stream. */
int32_t astermind_active_groups_v1(const unsigned char *labels, size_t bytes,
                                   const uint32_t *tokens, size_t groups,
                                   uint32_t experts, uint32_t topk,
                                   uint32_t *out, const digest_ops *ops) {
    if (!labels || !tokens || !out || !groups || groups > 256 || !bytes ||
        bytes % groups || bytes / groups > 1024) return 0;
    const size_t stride = bytes / groups;
    for (size_t i = 0; i < groups; ++i) {
        int32_t active = astermind_routing_v2(labels + i * stride, stride,
                                              tokens[i], experts, topk,
                                              NULL, experts, ops);
        if (active <= 0) return 0;
        out[i] = (uint32_t)active;
    }
    return 1;
}

/* Negative means retry with the unbounded Python clock. Never round the
 * attosecond clock through binary64 (which loses ticks after ~9 ms). */
int64_t astermind_tick_dag_v1(const int32_t *code, size_t length,
                              const int64_t *cost, size_t count, int64_t *ends) {
    int64_t finish = 0;
    ends[0] = 0;
    for (size_t i = 0; i < length; ++i, code += 3) {
        const int32_t op = code[0];
        const uint32_t a = (uint32_t)code[1], b = (uint32_t)code[2];
        if (a > i || b > i || op < -1 || (op >= 0 && (size_t)op >= count))
            return -1;
        const int64_t price = op == -1 ? 0 : cost[op];
        const int64_t start = ends[a] > ends[b] ? ends[a] : ends[b];
        if (price < 0 || price > INT64_MAX - start)
            return -1;
        ends[i + 1] = start + price;
        if (ends[i + 1] > finish) finish = ends[i + 1];
    }
    return finish;
}

double astermind_dag_v1(const int32_t *code, size_t length,
                        const double *cost, size_t count, double *ends) {
    double finish = 0.;
    ends[0] = 0.;
    for (size_t i = 0; i < length; ++i, code += 3) {
        const int32_t op = code[0];
        const uint32_t a = (uint32_t)code[1], b = (uint32_t)code[2];
        if (a > i || b > i || op < -1 || (op >= 0 && (size_t)op >= count))
            return -1.;
        const double price = op == -1 ? 0. : cost[op];
        const double end = (ends[a] > ends[b] ? ends[a] : ends[b]) + price;
        if (price < 0. || !isfinite(end))
            return -1.;
        ends[i + 1] = end;
        if (end > finish) finish = end;
    }
    return finish;
}
