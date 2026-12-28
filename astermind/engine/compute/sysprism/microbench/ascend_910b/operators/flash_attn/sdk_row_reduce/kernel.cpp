// Pin the same installed v220 helper used by SoftmaxFlashV2. Only the row
// reduction and its terminating PIPE_V barrier run inside the measured loop.
#include "kernel_operator.h"
#include "include/adv_api/activation/softmaxflashv2.h"
#include "result_layout.h"

KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

// The AICore compiler rejects runtime unsigned-to-float scalar casts.
// Each synthetic row keeps its original, distinct FP32 value.
template <uint32_t row>
__aicore__ inline void InitializeRows(const AscendC::LocalTensor<float>& source,
                                      uint32_t rows, uint32_t stride) {
    if (row < rows) {
        constexpr float values[] = {1.F, 2.F, 3.F, 4.F, 5.F, 6.F, 7.F, 8.F};
        AscendC::Duplicate<float>(source[row * stride], values[row], stride);
        if constexpr (row + 1 < 8) {
            InitializeRows<row + 1>(source, rows, stride);
        }
    }
}

template <bool sum>
__aicore__ inline void RunReduction(
        const AscendC::LocalTensor<float>& result,
        const AscendC::LocalTensor<float>& source,
        const AscendC::LocalTensor<float>& temporary,
        const AscendC::ReduceLastND& shape, uint32_t iterations) {
    for (uint32_t iteration = 0; iteration < iterations; ++iteration) {
        if constexpr (sum) {
            AscendC::NewReduceSumLastNDImpl<false>(result, source, temporary, shape);
        } else {
            AscendC::NewReduceMaxLastNDImpl<false>(result, source, temporary, shape);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }
}

extern "C" __global__ __aicore__ void sdk_row_reduce(
        __gm__ int64_t* ticks, __gm__ float* values, uint32_t rows,
        uint32_t columns, uint32_t sum, uint32_t iterations) {
    const uint32_t stride = (columns + 31) / 32 * 32;
    const uint32_t worker = AscendC::GetBlockIdx();
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECIN> inputBuffer;
    AscendC::TBuf<AscendC::TPosition::VECCALC> temporaryBuffer, resultBuffer;
    pipe.InitBuffer(inputBuffer, 8192 * sizeof(float));
    pipe.InitBuffer(temporaryBuffer, 8192 * sizeof(float));
    pipe.InitBuffer(resultBuffer, 8 * 8 * sizeof(float));
    auto src = inputBuffer.Get<float>();
    auto tmp = temporaryBuffer.Get<float>();
    auto dst = resultBuffer.Get<float>();
    InitializeRows<0>(src, rows, stride);
    AscendC::PipeBarrier<PIPE_V>();
    // originalSrcM/K, srcM/K, dstM/K. dstK is eight FP32 lanes in the SDK.
    AscendC::ReduceLastND shape = { rows, columns, rows, stride, rows, 8 };
    if (sum) {
        RunReduction<true>(dst, src, tmp, shape, 1);
    } else {
        RunReduction<false>(dst, src, tmp, shape, 1);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    const int64_t begin = AscendC::GetSystemCycle();
    if (sum) {
        RunReduction<true>(dst, src, tmp, shape, iterations);
    } else {
        RunReduction<false>(dst, src, tmp, shape, iterations);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    const int64_t elapsed = AscendC::GetSystemCycle() - begin;
    AscendC::GlobalTensor<int64_t> cycles;
    AscendC::GlobalTensor<float> validation;
    // Publish the private scalar cache lines after the measured interval.
    cycles.SetGlobalBuffer(ticks + worker * result_layout::tick_stride);
    validation.SetGlobalBuffer(values + worker * result_layout::value_stride);
    cycles.SetValue(0, elapsed);
    for (uint32_t row = 0; row < rows; ++row) {
        validation.SetValue(row, dst.GetValue(row));
    }
    AscendC::DataCacheCleanAndInvalid<
        int64_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(cycles);
    AscendC::DataCacheCleanAndInvalid<
        float, AscendC::CacheLine::SINGLE_CACHE_LINE,
        AscendC::DcciDst::CACHELINE_OUT>(validation);
}
