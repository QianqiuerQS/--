#include "kernel_operator.h"
using namespace AscendC;

constexpr int32_t BUFFER_NUM = 1;

constexpr uint32_t DTYPE_FLOAT = 0;
constexpr uint32_t DTYPE_INT32 = 1;
constexpr uint32_t DTYPE_INT8  = 2;
constexpr uint32_t DTYPE_INT64 = 3;
constexpr uint32_t DTYPE_INT16 = 4;
constexpr uint32_t DTYPE_UINT8 = 5;

// -------------------------------------------------------------------------
// KernelTrace: Integer Types (Pad to 32B -> Cast -> ReduceSum)
// -------------------------------------------------------------------------
template<typename T>
class KernelTrace {
private:
    TPipe* pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueData;
    TQue<QuePosition::VECIN, BUFFER_NUM> midQueue;    
    TQue<QuePosition::VECIN, BUFFER_NUM> castQueue;   
    TQue<QuePosition::VECCALC, BUFFER_NUM> workQueue; 
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueOutput;

    GlobalTensor<T> dataGm;
    GlobalTensor<int64_t> outputGm;

    uint32_t N1, N2;
    uint32_t maxTileElements;

    static constexpr bool NeedHalfCast = (sizeof(T) < 4);

public:
    __aicore__ inline KernelTrace() {}

    __aicore__ inline void Init(GM_ADDR data, GM_ADDR output, uint32_t N1, uint32_t N2, uint32_t tileLen, TPipe* pipeIn) {
        this->pipe = pipeIn;
        this->N1 = N1;
        this->N2 = N2;
        this->maxTileElements = tileLen;
        
        dataGm.SetGlobalBuffer((__gm__ T*)data);
        outputGm.SetGlobalBuffer((__gm__ int64_t*)output);
        
        // Input Buffer: Always 32B per element (Padded)
        uint32_t inSize = maxTileElements * 32;
        pipe->InitBuffer(inQueueData, BUFFER_NUM, inSize);

        // Determine intermediate sizes
        uint32_t expandedCount = maxTileElements * (32 / sizeof(T));

        if constexpr (NeedHalfCast) {
            uint32_t midSize = expandedCount * sizeof(half);
            pipe->InitBuffer(midQueue, BUFFER_NUM, midSize);
        }

        uint32_t floatSize = expandedCount * sizeof(float);
        pipe->InitBuffer(castQueue, BUFFER_NUM, floatSize);
        pipe->InitBuffer(workQueue, BUFFER_NUM, floatSize);
        pipe->InitBuffer(outQueueOutput, BUFFER_NUM, 32);
    }

    __aicore__ inline void Process() {
        float total_sum_float = 0.0f;
        uint32_t matrix_row = this->N1 <= this->N2 ? this->N1 : this->N2;
        
        // Use int8_t for safe DataCopyPad on 310B
        uint32_t blockLenBytes = sizeof(T);
        uint32_t srcStrideBytes = (this->N2 + 1) * sizeof(T) - blockLenBytes;
        
        DataCopyExtParams copyParams;
        copyParams.blockLen = blockLenBytes;
        copyParams.srcStride = srcStrideBytes;
        copyParams.dstStride = 0; 
        copyParams.rsv = 0;

        // Pad to 32 Bytes using int8_t params
        DataCopyPadExtParams<int8_t> padParams;
        padParams.isPad = true;
        padParams.leftPadding = 0;
        padParams.rightPadding = 32 - blockLenBytes; 
        padParams.paddingValue = 0; 

        // 【关键修正】预先创建一个指向 int8_t 的 GlobalTensor 引用
        // 通过地址强转实现 GlobalTensor 的类型转换
        GlobalTensor<int8_t> dataGmByte;
        // 获取原始 GlobalTensor 的地址，强转后设置给新的 Tensor
        // 注意：dataGm.GetPhyAddr() 返回的是地址，直接用 SetGlobalBuffer
        // 或者 dataGm 是 T 类型，dataGm[0] 返回 T& 或 GlobalTensor<T>
        // AscendC 中 GlobalTensor 的赋值和地址操作比较灵活
        // 最安全的方式：直接重新 SetGlobalBuffer
        // 但这里我们是在循环中动态计算 offset，所以需要在循环内处理
        
        for (uint32_t i = 0; i < matrix_row; i += maxTileElements) {
            uint32_t currentTile = (matrix_row - i < maxTileElements) ? (matrix_row - i) : maxTileElements;
            
            uint32_t totalElements = currentTile * (32 / sizeof(T));

            LocalTensor<T> dataLocal = inQueueData.AllocTensor<T>();
            LocalTensor<float> floatLocal = castQueue.AllocTensor<float>();
            LocalTensor<float> workLocal = workQueue.AllocTensor<float>();

            // Step 1: Copy & Pad (Cast to int8_t for safe transport)
            copyParams.blockCount = (uint16_t)currentTile;
            uint64_t gmOffset = (uint64_t)i * this->N2 + i;
            
            // Reinterpret LocalTensor to int8_t
            LocalTensor<int8_t> dstByte = dataLocal.template ReinterpretCast<int8_t>();
            
            // 【关键修正】GlobalTensor 类型转换
            // 获取当前偏移的 GlobalTensor<T>
            GlobalTensor<T> srcOffsetT = dataGm[gmOffset];
            // 获取其地址指针，强转为 int8_t*
            __gm__ int8_t* srcPtrByte = (__gm__ int8_t*)srcOffsetT.GetPhyAddr(); 
            // 构造临时的 GlobalTensor<int8_t>
            GlobalTensor<int8_t> srcOffsetByte;
            srcOffsetByte.SetGlobalBuffer(srcPtrByte);

            DataCopyPad(dstByte, srcOffsetByte, copyParams, padParams);
            
            inQueueData.EnQue(dataLocal);
            dataLocal = inQueueData.DeQue<T>();

            // Step 2: Cast 
            if constexpr (NeedHalfCast) {
                LocalTensor<half> halfLocal = midQueue.AllocTensor<half>();
                Cast(halfLocal, dataLocal, RoundMode::CAST_NONE, totalElements);
                midQueue.EnQue(halfLocal);
                halfLocal = midQueue.DeQue<half>();
                Cast(floatLocal, halfLocal, RoundMode::CAST_NONE, totalElements);
                midQueue.FreeTensor(halfLocal);
            } else {
                Cast(floatLocal, dataLocal, RoundMode::CAST_NONE, totalElements);
            }

            castQueue.EnQue(floatLocal);
            floatLocal = castQueue.DeQue<float>();

            // Step 3: ReduceSum
            LocalTensor<float> reduceRes = outQueueOutput.AllocTensor<float>();
            ReduceSum<float>(reduceRes, floatLocal, workLocal, totalElements);
            
            outQueueOutput.EnQue(reduceRes);
            reduceRes = outQueueOutput.DeQue<float>();
            
            total_sum_float += reduceRes.GetValue(0);

            inQueueData.FreeTensor(dataLocal);
            castQueue.FreeTensor(floatLocal);
            workQueue.FreeTensor(workLocal);
            outQueueOutput.FreeTensor(reduceRes);
        }

        // Step 4: Output
        LocalTensor<int64_t> outVal = outQueueOutput.AllocTensor<int64_t>();
        outVal.SetValue(0, static_cast<int64_t>(total_sum_float));
        outQueueOutput.EnQue(outVal);
        outVal = outQueueOutput.DeQue<int64_t>();

        DataCopyExtParams outParams = { 1, (uint32_t)sizeof(int64_t), 0, 0, 0 };
        DataCopyPad(outputGm[0], outVal, outParams);

        outQueueOutput.FreeTensor(outVal);
    }
};

// -------------------------------------------------------------------------
// KernelTraceFP32: Float32 Optimized
// -------------------------------------------------------------------------
class KernelTraceFP32 {
private:
    TPipe* pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueData;
    TQue<QuePosition::VECCALC, BUFFER_NUM> workQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueOutput;

    GlobalTensor<float> dataGm;
    GlobalTensor<float> outputGm;

    uint32_t N1, N2;
    uint32_t maxTileElements;

public:
    __aicore__ inline KernelTraceFP32() {}

    __aicore__ inline void Init(GM_ADDR data, GM_ADDR output, uint32_t N1, uint32_t N2, uint32_t tileLen, TPipe* pipeIn) {
        this->pipe = pipeIn;
        this->N1 = N1;
        this->N2 = N2;
        this->maxTileElements = tileLen;

        dataGm.SetGlobalBuffer((__gm__ float*)data);
        outputGm.SetGlobalBuffer((__gm__ float*)output);

        uint32_t floatSize = maxTileElements * 8 * sizeof(float);
        pipe->InitBuffer(inQueueData, BUFFER_NUM, floatSize);
        pipe->InitBuffer(workQueue, BUFFER_NUM, floatSize);
        pipe->InitBuffer(outQueueOutput, BUFFER_NUM, 32);
    }

    __aicore__ inline void Process() {
        float total_sum = 0.0f;
        uint32_t matrix_row = this->N1 <= this->N2 ? this->N1 : this->N2;
        
        uint32_t blockLen = sizeof(float);
        uint32_t srcStride = (this->N2 + 1) * sizeof(float) - blockLen;
        
        DataCopyExtParams copyParams;
        copyParams.blockLen = blockLen;
        copyParams.srcStride = srcStride;
        copyParams.dstStride = 0;
        copyParams.rsv = 0;

        DataCopyPadExtParams<int8_t> padParams;
        padParams.isPad = true;
        padParams.leftPadding = 0;
        padParams.rightPadding = 32 - blockLen; 
        padParams.paddingValue = 0;

        for (uint32_t i = 0; i < matrix_row; i += maxTileElements) {
            uint32_t currentTile = (matrix_row - i < maxTileElements) ? (matrix_row - i) : maxTileElements;

            LocalTensor<float> dataLocal = inQueueData.AllocTensor<float>();
            LocalTensor<float> workLocal = workQueue.AllocTensor<float>();
            
            copyParams.blockCount = (uint16_t)currentTile;
            uint64_t gmOffset = (uint64_t)i * this->N2 + i;
            
            // Reinterpret to int8_t
            LocalTensor<int8_t> dstByte = dataLocal.template ReinterpretCast<int8_t>();
            
            // 【关键修正】GlobalTensor 类型转换
            GlobalTensor<float> srcOffsetT = dataGm[gmOffset];
            __gm__ int8_t* srcPtrByte = (__gm__ int8_t*)srcOffsetT.GetPhyAddr();
            GlobalTensor<int8_t> srcOffsetByte;
            srcOffsetByte.SetGlobalBuffer(srcPtrByte);

            DataCopyPad(dstByte, srcOffsetByte, copyParams, padParams);
            inQueueData.EnQue(dataLocal);
            dataLocal = inQueueData.DeQue<float>();

            LocalTensor<float> reduceRes = outQueueOutput.AllocTensor<float>();
            uint32_t totalElements = currentTile * 8; 
            ReduceSum<float>(reduceRes, dataLocal, workLocal, totalElements);

            outQueueOutput.EnQue(reduceRes);
            reduceRes = outQueueOutput.DeQue<float>();
            total_sum += reduceRes.GetValue(0);

            inQueueData.FreeTensor(dataLocal);
            workQueue.FreeTensor(workLocal);
            outQueueOutput.FreeTensor(reduceRes);
        }

        LocalTensor<float> outVal = outQueueOutput.AllocTensor<float>();
        outVal.SetValue(0, total_sum);
        outQueueOutput.EnQue(outVal);
        outVal = outQueueOutput.DeQue<float>();

        DataCopyExtParams outParams = { 1, (uint32_t)sizeof(float), 0, 0, 0 };
        DataCopyPad(outputGm[0], outVal, outParams);
        
        outQueueOutput.FreeTensor(outVal);
    }
};

extern "C" __global__ __aicore__ void trace(GM_ADDR data, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    TPipe pipe;

    if (tiling_data.tilingKey == 1) { // Float32
        KernelTraceFP32 op;
        op.Init(data, output, tiling_data.N1, tiling_data.N2, tiling_data.maxTileElements, &pipe);
        op.Process();
    } else { // Integer
        switch(tiling_data.dtype) {
            case DTYPE_INT32: {
                KernelTrace<int32_t> op;
                op.Init(data, output, tiling_data.N1, tiling_data.N2, tiling_data.maxTileElements, &pipe);
                op.Process();
                break;
            }
            case DTYPE_INT8: {
                KernelTrace<int8_t> op;
                op.Init(data, output, tiling_data.N1, tiling_data.N2, tiling_data.maxTileElements, &pipe);
                op.Process();
                break;
            }
            case DTYPE_INT64: {
                KernelTrace<int64_t> op;
                op.Init(data, output, tiling_data.N1, tiling_data.N2, tiling_data.maxTileElements, &pipe);
                op.Process();
                break;
            }
            case DTYPE_INT16: {
                KernelTrace<int16_t> op;
                op.Init(data, output, tiling_data.N1, tiling_data.N2, tiling_data.maxTileElements, &pipe);
                op.Process();
                break;
            }
            case DTYPE_UINT8: {
                KernelTrace<uint8_t> op;
                op.Init(data, output, tiling_data.N1, tiling_data.N2, tiling_data.maxTileElements, &pipe);
                op.Process();
                break;
            }
            default: { 
                KernelTrace<int32_t> op;
                op.Init(data, output, tiling_data.N1, tiling_data.N2, tiling_data.maxTileElements, &pipe);
                op.Process();
                break;
            }
        }
    }
}