// Exact, cold, byte-capacity, write-back LRU over dev's validated loop ABI.
// Keep a list ordered by recency, with consecutive equal-size, equal-dirty
// keys in a single run. The ordered index finds the next *current* hit.
// A gap is streamed once: appending that run and evicting its excess prefix
// in object units preserves the same queue as inserting one object at a time.
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <list>
#include <map>
#include <stdexcept>

namespace {
using i64 = std::int64_t;
using u64 = std::uint64_t;
struct Run {
    u64 start, stop;
    i64 size;
    bool dirty;
};
class Cache {
    using It = std::list<Run>::iterator;
    std::list<Run> age;  // oldest first
    std::map<u64, It> index;
    i64 capacity;
    i64 used = 0;
    It add(It where, Run run) {
        auto it = age.insert(where, run);
        if (!index.emplace(run.start, it).second)
            throw std::logic_error("overlap");
        return it;
    }
    It split(It it, u64 pos) {
        const Run right{pos, it->stop, it->size, it->dirty};
        it->stop = pos;
        return add(std::next(it), right);
    }
    void join_tail() {
        auto it = std::prev(age.end());
        if (it == age.begin()) return;
        auto prior = std::prev(it);
        if (prior->stop == it->start && prior->size == it->size && prior->dirty == it->dirty) {
            prior->stop = it->stop;
            index.erase(it->start);
            age.erase(it);
        }
    }
    void evict(i64 *stage) {
        while (used > capacity) {
            Run &r = age.front();
            const i64 amount = std::min<i64>(r.stop - r.start, 1+(used-capacity-1)/r.size);
            const i64 bytes = amount*r.size;
            used -= bytes;
            if (r.dirty) {
                dirty -= bytes;
                stage[3] += bytes;
            }
            index.erase(r.start);
            r.start += amount;
            if (r.start == r.stop) age.pop_front();
            else index.emplace(r.start, age.begin());
        }
    }
public:
    i64 dirty = 0;
    explicit Cache(i64 bytes) : capacity(bytes) {}
    void stream(i64 *stage, u64 first, i64 count, i64 size, i64 req, bool write) {
        if (count == 0) return;
        stage[write ? 2 : 0] += count*req;
        const u64 stop = first + count;
        while (first < stop) {
            auto greater = index.upper_bound(first);
            if (greater != index.begin()) {
                auto it = std::prev(greater)->second;
                if (it->stop > first) {
                    if (it->size != size) throw std::logic_error("size mismatch");
                    if (first != it->start) it = split(it, first);
                    if (it->stop > stop) split(it, stop);
                    if (write && !it->dirty) {
                        it->dirty = true;
                        dirty += size*i64(it->stop - first);
                    }
                    first = it->stop;
                    age.splice(age.end(), age, it);
                    join_tail();
                    continue;
                }
            }
            // Stop *before* a possible hit. Its residency must be rechecked
            // after admitting this gap, since earlier misses can evict it.
            const u64 end = greater == index.end() ? stop : std::min(stop, greater->first);
            const i64 n = end-first;
            add(age.end(), Run{first,end,size,write});
            if (write) dirty += n*size;
            else {
                stage[1] += n*req;
                stage[4] += n*size;
            }
            used += n*size;
            join_tail();
            evict(stage);
            first = end;
        }
    }
};
} // namespace

extern "C" int interval_lru(const i64 *p, int groups, int stages, i64 capacity, int, i64 *out) {
    try {
        if (groups < 1 || stages < 1 || capacity < 1) return 1;
        std::fill_n(out, 5*stages+1, 0);
        Cache state(capacity);
        for (int group=0; group<groups; ++group) {
            auto repeat = p[0], stage = p[1], streams = p[2];
            if (stage < 0 || stage >= stages || repeat < 1 || streams < 1) return 2;
            p += 3;
            i64 *row = out+stage*5;
            bool read_only = repeat > 1;
            i64 physical=0, request=0;
            for (i64 i=0; i<streams; ++i) {
                const auto d = p+i*8;
                if (d[1] || d[7]) read_only=false;
                physical += (d[2]-1)*d[3]+d[4];
                request += (d[2]-1)*d[5]+d[6];
            }
            // Further identical passes are hits, leaving the same MRU order.
            const i64 rounds = read_only && physical <= capacity ? 1 : repeat;
            row[0] += (repeat-rounds)*request;
            for (i64 j=0; j<rounds; ++j) {
                for (i64 i=0; i<streams; ++i) {
                    const auto d = p+i*8;
                    const u64 key = d[0]+j*d[1];
                    if (d[3]==d[4] && d[5]==d[6]) {
                        state.stream(row,key,d[2],d[3],d[5],d[7]);
                    } else {
                        state.stream(row,key,d[2]-1,d[3],d[5],d[7]);
                        state.stream(row,key+d[2]-1,1,d[4],d[6],d[7]);
                    }
                }
            }
            p += 8*streams;
        }
        out[5*stages] = state.dirty;
        return 0;
    } catch (...) {
        return 3;
    }
}
