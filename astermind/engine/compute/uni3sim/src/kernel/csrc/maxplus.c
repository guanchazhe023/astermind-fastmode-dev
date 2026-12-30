/* Apply a DAG of max-plus row operations to an identity matrix.
 * The source program carries only input row and scalar indices. The caller
 * owns the live service vector and result. No matrix survives this solve. */
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

int midlayer_maxplus_rows(int width, int count, int nprice, const char *program,
                          const double *prices, double *out) {
    if (width <= 0 || count < 0 || nprice < 1 || count > INT32_MAX - width)
        return 1;
    size_t rows = (size_t)width + count;
    if (rows > SIZE_MAX / sizeof(double) / width) return 1;
    for (int i = 0; i < nprice; ++i)
        if (!isfinite(prices[i]) || prices[i] < 0.) return 2;
    double *matrix = malloc(rows * width * sizeof(double));
    if (!matrix) return 3;
    for (int i = 0; i < width; ++i)
        for (int j = 0; j < width; ++j)
            matrix[(size_t)i * width + j] = i == j ? 0. : -INFINITY;
    for (int i = width; i < width + count; ++i) {
        int32_t op[4];
        memcpy(op, program, sizeof op);
        program += sizeof op;
        if (op[0] < 0 || op[0] >= i || op[1] < 0 || op[1] >= i ||
            op[2] < 0 || op[2] >= i || op[3] < 0 || op[3] >= nprice) {
            free(matrix);
            return 4;
        }
        const double *a = matrix + (size_t)op[0] * width;
        const double *b = matrix + (size_t)op[1] * width;
        const double *c = matrix + (size_t)op[2] * width;
        const double cost = prices[op[3]];
        double *row = matrix + (size_t)i * width;
        for (int j = 0; j < width; ++j) {
            double ready = a[j] >= b[j] ? a[j] : b[j];
            row[j] = (ready >= c[j] ? ready : c[j]) + cost;
        }
    }
    for (int i = 0; i < width; ++i) {
        int32_t index;
        memcpy(&index, program, sizeof index);
        program += sizeof index;
        if (index < 0 || (size_t)index >= rows) {
            free(matrix);
            return 5;
        }
        memcpy(out + (size_t)i * width, matrix + (size_t)index * width,
               (size_t)width * sizeof(double));
    }
    free(matrix);
    return 0;
}

/* Reduce each output over k in order, without an n-by-n-by-n temporary. */
static void compose(size_t n, const double *a, const double *b,
                    double *restrict out) {
    for (size_t i = 0; i < n; ++i) {
        double *row = out + i * n;
        for (size_t j = 0; j < n; ++j) row[j] = -INFINITY;
        for (size_t k = 0; k < n; ++k) {
            const double left = a[i * n + k];
            const double *right = b + k * n;
            for (size_t j = 0; j < n; ++j) {
                double value = left + right[j];
                row[j] = row[j] > value ? row[j] : value;
            }
        }
    }
}

/* Keep NumPy arithmetic and its error policy outside the service domain. */
static int eligible(size_t n, const double *matrix, double limit) {
    for (size_t i = 0; i < n * n; ++i) {
        double x = matrix[i];
        if (x != -INFINITY && (signbit(x) || !(x <= limit))) return 0;
    }
    return 1;
}

int midlayer_maxplus_product(size_t n, const double *a, const double *b,
                             double *out) {
    if (!n || n > SIZE_MAX / n / sizeof(double) ||
            !eligible(n, a, DBL_MAX / 2) ||
            (a != b && !eligible(n, b, DBL_MAX / 2))) return 1;
    compose(n, a, b, out);
    return 0;
}

/* The caller allocated exactly (steps + 1) square layers. */
int midlayer_square_ladder(size_t n, size_t steps, double *layers) {
    if (!n || steps > 1023 || n > SIZE_MAX / n / sizeof(double) / (steps + 1))
        return 1;
    if (!eligible(n, layers, ldexp(DBL_MAX, -(int)steps))) return 1;
    while (steps--) {
        const double *a = layers;
        layers += n * n;
        compose(n, a, a, layers);
    }
    return 0;
}

/* Index pairs specify add or maximum (complemented left index).
 * Every scalar, including the initial state, is supplied per invocation. */
int midlayer_maxplus_chain(int inputs, int count, int outputs, const char *code,
                           const double *values, double *out) {
    if (inputs <= 0 || count < 0 || outputs <= 0 || count > INT32_MAX - inputs)
        return 1;
    for (int i = 0; i < inputs; i++) {
        double v = values[i];
        if (v != -INFINITY && (signbit(v) || !isfinite(v))) return 2;
    }
    double *slots = malloc(((size_t)inputs + count) * sizeof(double));
    if (!slots) return 3;
    memcpy(slots, values, (size_t)inputs * sizeof(double));
    for (int i = inputs; i < inputs + count; i++) {
        int32_t pair[2];
        memcpy(pair, code, sizeof pair);
        code += sizeof pair;
        int a = pair[0] < 0 ? ~pair[0] : pair[0], b = pair[1];
        if (a >= i || b < 0 || b >= i) { free(slots); return 1; }
        double x = slots[a], y = slots[b];
        slots[i] = pair[0] < 0 ? (x >= y ? x : y) : x + y;
        if (slots[i] == INFINITY) { free(slots); return 2; }
    }
    for (int i = 0; i < outputs; i++) {
        int32_t k;
        memcpy(&k, code, sizeof k);
        code += sizeof k;
        if (k < -1 || k >= inputs + count) { free(slots); return 1; }
        out[i] = k < 0 ? -INFINITY : slots[k];
    }
    free(slots);
    return 0;
}

/* Advance one repeated task using the same rows for its transition and
 * its first and last stage clocks. No powers or prices survive the call. */
int midlayer_task_run(int width, int count, int nprice, const char *code,
                      uint64_t exponent, const double *values, double *out) {
    if (width <= 0 || count < 0 || count > INT32_MAX - width ||
        nprice < 3 || !(nprice & 1) || !exponent) return 1;
    size_t n = width, rows = n + count, outputs = n + nprice - 1;
    size_t capacity = SIZE_MAX / sizeof(double);
    if (rows > capacity || n > (capacity - rows) / 2 / n) return 1;
    /* A path takes at most 2^31 additions per task and 2^64 tasks.
     * Leave one bit for the initial state and rounding. Use the ordinary
     * solver for overflow, signed zero, and non-service inputs. */
    double limit = ldexp(DBL_MAX, -(31 + 64 + 1));
    for (size_t i = 0; i < nprice + n; ++i) {
        double x = values[i];
        if (i >= (size_t)nprice && x == -INFINITY) continue;
        if (signbit(x) || !(x <= limit)) return 2;
    }
    double *storage = malloc((2*n*n + rows) * sizeof(double));
    if (!storage) return 3;
    double *power = storage, *square = power + n*n, *slots = square + n*n;
    /* This also checks all the instruction operands before scalar replay. */
    int status = midlayer_maxplus_rows(width, count, nprice, code, values, power);
    if (status) goto done;
    memcpy(slots, values + nprice, n * sizeof(double));
    for (int pass = 0; pass < 2; ++pass) {
        const char *p = code;
        for (size_t i = n; i < rows; ++i) {
            int32_t op[4];
            memcpy(op, p, sizeof op);
            p += sizeof op;
            double a = slots[op[0]], b = slots[op[1]], c = slots[op[2]];
            double ready = a >= b ? a : b;
            slots[i] = (ready >= c ? ready : c) + values[op[3]];
        }
        for (size_t j = 0; j < outputs; ++j) {
            int32_t pos;
            memcpy(&pos, p, sizeof pos);
            p += sizeof pos;
            if (pos < 0 || (size_t)pos >= rows) { status = 1; goto done; }
            *out++ = slots[pos];
        }
        /* The first n slots still hold the original input. Apply the set
         * bits of T^(repeats-1) low to high, then replay the final task. */
        while (exponent) {
            if (exponent & 1) {
                for (size_t i = 0; i < n; ++i) {
                    double best = -INFINITY;
                    for (size_t j = 0; j < n; ++j) {
                        double value = power[i*n+j] + slots[j];
                        if (value > best) best = value;
                    }
                    out[i] = best;
                }
                memcpy(slots, out, n * sizeof(double));
            }
            exponent >>= 1;
            if (exponent) {
                compose(n, power, power, square);
                double *swap = power;
                power = square;
                square = swap;
            }
        }
    }
done:
    free(storage);
    return status;
}
