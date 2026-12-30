/* Replay the FA3 owner's scalar dependencies. No kernel geometry, launch
 * choices or capacity parameters are selected here. One workspace per solve.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static double later(double a, double b) { return a < b ? b : a; }
static double earlier(double a, double b) { return a > b ? b : a; }

/* Same ordered overlap integral as _fa3_ss_ex2_delay. */
static double delay(double start, double work, const int *ss, int count,
                    const double *times, double loss, int *cursor) {
    if (!work) return 0.;
    /* Tensor intervals are ordered. The next scalar usually advances,
       but locate the same first end strictly after start in either direction. */
    int low = *cursor;
    while (low > 0 && start < times[ss[2*low-1]]) --low;
    while (low < count && start >= times[ss[2*low+1]]) ++low;
    *cursor = low;
    double remaining = work, now = start;
    for (int i = low; i < count; ++i) {
        double begin = times[ss[2*i]], end = times[ss[2*i+1]];
        if (begin >= now + remaining) break;
        if (begin > now) {
            remaining -= begin - now;
            now = begin;
        }
        double available = end - now;
        if (available <= 0) continue;
        double elapsed = earlier(available, remaining / (1. - loss));
        remaining = later(0., remaining - elapsed * (1. - loss));
        now += elapsed;
        if (!remaining) break;
    }
    return later(0., now + remaining - start - work);
}

int midlayer_fa3_solve(int nodes, int count, int phases, int result,
                       const int *edges, const double *terms, const int *ss,
                       const int *starts, const double *work, double loss, double cycle, double *output) {
    if (nodes <= 0 || count <= 0 || phases <= 0 || result < 0 || result >= nodes ||
        nodes > INT32_MAX/2 || count > nodes || phases > nodes ||
        !isfinite(loss) || loss < 0. || loss >= 1. || !isfinite(cycle) || cycle <= 0.) return 2;
    int ordered_starts = 1;
    for (int i = 0; i < nodes; ++i) {
        int a = edges[2*i], b = edges[2*i+1];
        if (!isfinite(terms[i]) || a < -1 || a >= i || b < -1 - phases || b >= i || (a < 0 && b != -1)) return 3;
        if (b < -1 && starts[-2-b] > i) ordered_starts = 0;
    }
    for (int i = 0; i < 2*count; ++i) if (ss[i] < 0 || ss[i] >= nodes) return 4;
    for (int i = 0; i < phases; ++i)
        if (starts[i] < 0 || starts[i] >= nodes || !isfinite(work[i]) || work[i] < 0.) return 5;
    double *times = calloc((size_t)nodes + phases, sizeof(double));
    if (!times) return 6;
    double *extra = times + nodes;
    double previous = 0., tolerance = cycle / (phases + 1);
    int first = 0;
    for (int64_t round = 0; round <= 64 + 4LL * phases; ++round) {
        for (int i = first; i < nodes; ++i) {
            int a = edges[2*i], b = edges[2*i+1];
            if (a < 0) times[i] = terms[i];
            else if (b == -1) times[i] = times[a] + terms[i];
            else if (b < -1) times[i] = times[a] + terms[i] + extra[-2-b];
            else times[i] = terms[i] ? earlier(times[a], times[b]) : later(times[a], times[b]);
        }
        /* Edges only point backwards. In the source schedule each phase
           start precedes every use of its correction. An unchanged prefix
           therefore has exactly the same clocks on the next iteration. */
        first = ordered_starts ? nodes : 0;
        int cursor = 0;
        double error = 0.;
        for (int i = 0; i < phases; ++i) {
            if (!work[i]) continue;
            double updated = delay(times[starts[i]], work[i], ss, count, times, loss, &cursor);
            error = later(error, fabs(extra[i] - updated));
            double old = extra[i];
            extra[i] = round ? (old + updated) / 2. : updated;
            if (extra[i] != old && starts[i] < first) first = starts[i];
        }
        if (round && error <= tolerance && fabs(times[result] - previous) <= cycle) {
            *output = times[result];
            free(times);
            return 0;
        }
        previous = times[result];
    }
    free(times);
    return 1;
}
