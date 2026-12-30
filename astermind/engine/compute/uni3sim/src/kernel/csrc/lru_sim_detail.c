/* Detailed companion to lru_sim.c; the native prediction API is unchanged.
 *
 * Build: cc -O3 -shared -fPIC -o build/lru_sim_detail.so \
 *            src/kernel/csrc/lru_sim_detail.c
 *
 * Reuse the existing cache implementation rather than maintain a second copy
 * of its replacement rules. Each input key names one immutable cache object
 * (often a tile). The caller retains its allocation, region and rank; source
 * indices below refer back to those inputs, never to a physical address.
 */
#include "lru_sim.c"

typedef struct {
    uint64_t key;
    int32_t source_index;   /* original read, or latest write of a dirty victim */
    int32_t trigger_index;  /* access causing this record; count for final drain */
    int32_t dependency_index; /* resident fill/latest writer supplying this hit */
    int64_t size_bytes;
    int32_t operation;      /* 0=read, 1=write */
    int32_t kind;           /* 0=access, 1=dirty eviction, 2=explicit final drain */
    int32_t exact;          /* 0: expected traffic, not a resolved missing region */
    double miss_bytes;     /* shared miss-core result, including write misses */
    double dram_bytes;     /* downstream reads or dirty writes, not cache hits */
} LruDetailRecord;

static void detail_record(
    LruDetailRecord *records, int64_t *count, uint64_t key,
    int32_t source, int32_t trigger, int64_t size, int operation,
    int kind, int exact, int32_t dependency, double miss_bytes, double dram_bytes
) {
    records[(*count)++] = (LruDetailRecord){
        key, source, trigger, dependency, size, operation, kind, exact,
        miss_bytes, dram_bytes};
}

/* Replay one cold-cache stream. records must hold 2*access_count entries:
 * one per access, plus at most one dirty writeback per input write. There is
 * no arbitrary trace-length limit. Exact dirty victims are observed before
 * the unchanged LRU primitive removes them; replacement itself runs once.
 *
 * Stores follow the existing stateful API: a full-object store dirties its
 * object without a downstream read-for-ownership. Resident dirty data stays
 * in cache unless flush_dirty explicitly requests an end-of-stream drain.
 * Graded residency has no definite resident set and cannot be drained as an
 * exact request stream. Its records remain diagnostic expected traffic.
 * out = [requested bytes, read-miss bytes, dirty-evicted bytes, resident dirty].
 */
void simulate_lru_trace_detail(
    const uint64_t *keys, const int64_t *sizes, const uint8_t *operations,
    int32_t access_count, int64_t capacity_bytes,
    const int64_t *profile_occupancy, const double *profile_fraction,
    int32_t profile_points, int32_t flush_dirty,
    LruDetailRecord *records, int64_t *record_count, int64_t *out
) {
    if (access_count <= 0 || access_count >= (1 << 29)
            || (flush_dirty != 0 && flush_dirty != 1)) {
        fail_loud("detail replay needs accesses and an explicit drain mode");
    }
    if (profile_points > 0 && flush_dirty) {
        fail_loud("graded residency cannot produce an exact dirty drain");
    }
    MissCore core;
    miss_core_init_sized(
        &core, capacity_bytes, profile_occupancy, profile_fraction,
        profile_points, access_count, access_count);
    SlotMap writers;
    sm_init(&writers, access_count);
    SlotMap owners;
    sm_init(&owners, access_count);
    int64_t count = 0, requested = 0, dirty_evicted = 0;
    double read_misses = 0.0;
    for (int32_t index = 0; index < access_count; index++) {
        uint64_t key = keys[index];
        int64_t size = sizes[index];
        int operation = operations[index];
        if (size <= 0 || operation > 1) {
            fail_loud("detail replay requires positive sizes and read/write kinds");
        }
        if (!core.graded && hash_find(&core.occupancy, key) < 0) {
            /* The cache inserts the new object at MRU, then evicts its tail.
             * This also covers a single object larger than the capacity. */
            LRU *cache = &core.occupancy;
            int64_t excess = cache->cur_bytes + size - capacity_bytes;
            for (int32_t victim = cache->lru_tail;
                    excess > 0 && victim >= 0;
                    victim = cache->slots[victim].lru_prev) {
                const Slot *slot = &cache->slots[victim];
                if (slot->dirty) {
                    detail_record(records, &count, slot->key,
                        writers.slot[sm_bucket(&writers, slot->key)], index,
                        slot->size, 1, 1, 1, -1, 0.0, slot->size);
                }
                excess -= slot->size;
            }
        }
        int32_t writer_bucket = sm_bucket(&writers, key);
        int32_t previous_writer = writers.slot[writer_bucket];
        if (operation) writers.slot[writer_bucket] = index;
        int64_t evicted = 0;
        double missed = miss_core_touch_stateful(
            &core, key, size, operation, &evicted);
        int32_t owner_bucket = sm_bucket(&owners, key);
        int32_t dependency = missed == 0.0 ? owners.slot[owner_bucket] : -1;
        if (missed > 0.0 || operation) owners.slot[owner_bucket] = index;
        if (core.graded && evicted > 0) {
            detail_record(records, &count, key, previous_writer, index,
                size, 1, 1, 0, -1, 0.0, (double)evicted);
        }
        detail_record(records, &count, key, index, index, size, operation,
            0, !core.graded, dependency, missed, operation ? 0.0 : missed);
        if (!core.graded && operation && size > capacity_bytes) {
            detail_record(records, &count, key, index, index,
                size, 1, 1, 1, -1, 0.0, size);
        }
        requested += size;
        if (!operation) read_misses += missed;
        dirty_evicted += evicted;
    }
    int64_t resident_dirty = miss_core_resident_dirty_bytes(&core);
    if (flush_dirty) {
        LRU *cache = &core.occupancy;
        for (int32_t slot = cache->lru_tail; slot >= 0;
                slot = cache->slots[slot].lru_prev) {
            const Slot *item = &cache->slots[slot];
            if (item->dirty) {
                detail_record(records, &count, item->key,
                    writers.slot[sm_bucket(&writers, item->key)], access_count,
                    item->size, 1, 2, 1, -1, 0.0, item->size);
            }
        }
    }
    out[0] = requested;
    out[1] = (int64_t)(read_misses + 0.5);
    out[2] = dirty_evicted;
    out[3] = flush_dirty ? 0 : resident_dirty;
    *record_count = count;
    sm_free(&writers);
    sm_free(&owners);
    miss_core_free(&core);
}
