#include "kernel_operator.h"  // AscendC Kernel 编程接口（Tensor/队列/算子原语等）
#include <type_traits>  // std::is_same_v 类型判定

using namespace AscendC;  // 使用 AscendC 命名空间，简化 API 调用

namespace {  // 匿名命名空间：仅本文件可见的实现细节

// ====== 常量区：控制队列深度、对齐粒度等 ======
constexpr int32_t kOutBufNum = 1;  // 输出/计算队列的 buf 数（本算子按 1 份缓冲组织）
constexpr int32_t kAlignBytes = 32;  // 数据搬运/向量计算常用对齐字节数
constexpr int32_t kCalcAlignNum = 256;  // 计算侧对齐基准（用于 tile 对齐）

// 功能：计算“标量广播 copy”至少需要拷贝的元素数（避免不足 32B 对齐导致的非法访问）
template <typename T>
__aicore__ inline uint32_t MinScalarCopyElems()
{
    uint32_t elems = static_cast<uint32_t>(kAlignBytes / sizeof(T));  // 32B 对齐对应的最小元素数
    return (elems < 1) ? 1 : elems;  // 至少为 1
}

// 功能：根据 shape 与 broadcast mask 生成 stride（d 为全 stride，dn 为忽略广播维后的 stride）
__aicore__ inline void BuildStride(uint32_t *d, uint32_t *dn, const uint32_t *reduceMask, uint32_t dim, const uint32_t *shape)
{
    d[dim] = 1;  // 最后一个“哨兵”维的 stride 设为 1
    dn[dim] = 1;  // 同上：用于 dn 的哨兵
    for (int32_t k = static_cast<int32_t>(dim) - 1; k >= 0; --k) {  // 从后向前累乘
        d[k] = d[k + 1] * shape[k];  // 常规 stride：包含该维度大小
        dn[k] = (reduceMask[k] == 0) ? (dn[k + 1] * shape[k]) : dn[k + 1];  // 若该维不广播则累乘，否则跳过
    }
}

// 功能：将局部 Tensor 以广播方式填充为常量值（用于“标量->向量”的广播展开）
template <typename T>
__aicore__ inline void BroadcastFill(LocalTensor<T> &tensor, T value, uint32_t len)
{
    // 注意：当前设备 Duplicate 指令不支持 __bf16（编译期 static_assert），因此 __bf16 走标量填充。
    if constexpr (std::is_same_v<T, half> || std::is_same_v<T, float>) {
        constexpr uint32_t alignUnit = static_cast<uint32_t>(kAlignBytes / sizeof(T));  // 32B 对齐对应的元素粒度
        uint32_t aligned = (len / alignUnit) * alignUnit;  // 可按对齐粒度处理的长度
        if (aligned > 0) {  // 对齐段使用向量 Duplicate
            Duplicate(tensor, value, aligned);  // 将 [0, aligned) 全部置为 value
        }
        for (uint32_t i = aligned; i < len; ++i) {  // tail 段逐元素写
            tensor.SetValue(i, value);  // 写入剩余元素
        }
    } else {  // __bf16 以及其他类型：直接逐元素写（保证可编译与正确性）
        for (uint32_t i = 0; i < len; ++i) {  // 遍历全部元素
            tensor.SetValue(i, value);  // 写入 value
        }
    }
}

// 功能：计算 |x-target| 并输出 float Tensor（float 输入直接原地算；非 float 通过 Cast 输出 float）
template <typename T>
__aicore__ inline void ComputeAbsDiffToFloat(LocalTensor<T> &xLocal,
                                            LocalTensor<T> &targetLocal,
                                            uint32_t count,
                                            TQue<QuePosition::VECCALC, kOutBufNum> &castQueueDiff,
                                            LocalTensor<float> &diffOutFloat,
                                            bool &diffFromQueue)
{
    diffFromQueue = false;  // 标记 diffOutFloat 是否来自队列分配（需要释放）

    // float：直接在 xLocal 上做 Sub+Abs（避免额外 Cast/队列）
    if constexpr (std::is_same_v<T, float>) {
        constexpr uint32_t alignUnit = static_cast<uint32_t>(kAlignBytes / sizeof(float));  // float 对齐粒度
        uint32_t aligned = (count / alignUnit) * alignUnit;  // 对齐长度

        if (aligned > 0) {  // 对齐段用向量原语
            Sub(xLocal, xLocal, targetLocal, aligned);  // xLocal = xLocal - targetLocal
            Abs(xLocal, xLocal, aligned);  // xLocal = abs(xLocal)
        }
        for (uint32_t i = aligned; i < count; ++i) {  // tail 段逐元素处理
            float diff = xLocal.GetValue(i) - targetLocal.GetValue(i);  // 取差值
            xLocal.SetValue(i, (diff >= 0) ? diff : -diff);  // 写回绝对值
        }
        diffOutFloat = xLocal;  // 直接复用 xLocal 作为 diffOutFloat
        return;  // float 路径结束
    }

    // 非 float：先在原类型上算差与绝对值，再 Cast 到 float 做后续 Reduce
    Sub(xLocal, xLocal, targetLocal, count);  // xLocal = xLocal - targetLocal
    Abs(xLocal, xLocal, count);  // xLocal = abs(xLocal)

    diffOutFloat = castQueueDiff.AllocTensor<float>();  // 从队列申请 float buffer
    Cast(diffOutFloat, xLocal, RoundMode::CAST_NONE, count);  // 将 abs(diff) Cast 到 float（不需要舍入）
    diffFromQueue = true;  // 标记需要释放 diffOutFloat
}

// 功能：bf16 特化：先把 x/target 各自 cast 到 float，再做 Sub+Abs 得到 float diff（并返回 target float 临时用于释放）
template <typename T>
__aicore__ inline void ComputeAbsDiffToFloatBf16(LocalTensor<T> &xLocal,
                                                LocalTensor<T> &targetLocal,
                                                uint32_t count,
                                                TQue<QuePosition::VECCALC, kOutBufNum> &castQueueX,
                                                TQue<QuePosition::VECCALC, kOutBufNum> &castQueueTarget,
                                                LocalTensor<float> &diffOutFloat,
                                                LocalTensor<float> &targetFloatTmp)
{
    LocalTensor<float> xF = castQueueX.AllocTensor<float>();  // 申请 x 的 float buffer
    LocalTensor<float> tF = castQueueTarget.AllocTensor<float>();  // 申请 target 的 float buffer
    Cast(xF, xLocal, RoundMode::CAST_NONE, count);  // x bf16 -> float
    Cast(tF, targetLocal, RoundMode::CAST_NONE, count);  // target bf16 -> float
    castQueueX.EnQue(xF);  // 入队：保持与 DeQue 配对
    castQueueTarget.EnQue(tF);  // 入队：保持与 DeQue 配对

    xF = castQueueX.DeQue<float>();  // 出队得到可用 xF
    tF = castQueueTarget.DeQue<float>();  // 出队得到可用 tF

    Sub(xF, xF, tF, count);  // xF = xF - tF
    Abs(xF, xF, count);  // xF = abs(xF)
    diffOutFloat = xF;  // diff 为 xF
    targetFloatTmp = tF;  // 返回 tF 以便释放
}

// ====== Kernel 路径 1：reduction=mean/sum 且无广播 => 标量输出（单核） ======
template <typename T>
class KernelL1LossReduceScalar {
private:
    static constexpr int32_t kInBufNum = 2;  // 输入队列双缓冲：便于 DMA 与计算 overlap

    TPipe *pipe_ = nullptr;  // Pipeline 指针（由 kernel 入口创建）
    TQue<QuePosition::VECIN, kInBufNum> xQ_;  // x 输入队列
    TQue<QuePosition::VECIN, kInBufNum> tQ_;  // target 输入队列

    // 计算/中间队列：用于 cast、sum 等临时张量管理
    TQue<QuePosition::VECCALC, kOutBufNum> sumQ_;  // ReduceSum 输出暂存队列
    TQue<QuePosition::VECCALC, kOutBufNum> castXQ_;  // bf16/half 用：x cast 到 float 的队列
    TQue<QuePosition::VECCALC, kOutBufNum> castTQ_;  // bf16/half 用：target cast 到 float 的队列
    TQue<QuePosition::VECCALC, kOutBufNum> castDiffQ_;  // half 用：abs diff cast 到 float 的队列
    TQue<QuePosition::VECCALC, kOutBufNum> workQ_;  // ReduceSum 的 work buffer 队列

    // 输出队列：用于把 float sum cast 回 T 并写回 GM
    TQue<QuePosition::VECOUT, kOutBufNum> outQ_;  // 输出 tensor 队列（T 类型）
    TQue<QuePosition::VECOUT, kOutBufNum> outFloatQ_;  // 输出/累加 tensor 队列（float）

    // GM 地址映射：x/target/output
    GlobalTensor<T> xGm_;  // x 全局内存 Tensor
    GlobalTensor<T> tGm_;  // target 全局内存 Tensor
    GlobalTensor<T> outGm_;  // output 全局内存 Tensor

    uint32_t total_ = 0;  // 总元素数
    uint32_t tile_ = 0;  // 每次处理的 tile 大小（元素数）
    uint32_t reduction_ = 0;  // reduction 类型：1 mean，2 sum（此路径不处理 none）

public:
    __aicore__ inline KernelL1LossReduceScalar() = default;  // 默认构造

    // 功能：初始化 kernel（绑定 GM、计算 tile、初始化队列 buffer）
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR target, GM_ADDR output, uint32_t n1, uint32_t n2, uint32_t n3, uint32_t n4,
                               uint32_t reduction, uint32_t tile2B, uint32_t tile4B, TPipe *pipe)
    {
        pipe_ = pipe;  // 保存 pipe
        reduction_ = reduction;  // 保存 reduction
        total_ = n1 * n2 * n3 * n4;  // 计算总元素（host 折叠后的 4D）

        // 关键点：tile 由 host 侧下发，kernel 侧不再硬编码 maxTile/对齐过程
        if constexpr (std::is_same_v<T, float>) {  // float
            tile_ = tile4B;  // 直接使用 host 下发的 float tile
        } else {  // bf16/half
            tile_ = tile2B;  // 直接使用 host 下发的 2B tile
        }

        xGm_.SetGlobalBuffer((__gm__ T *)x);  // 绑定 x GM
        tGm_.SetGlobalBuffer((__gm__ T *)target);  // 绑定 target GM
        outGm_.SetGlobalBuffer((__gm__ T *)output);  // 绑定 output GM

        pipe_->InitBuffer(xQ_, kInBufNum, tile_ * sizeof(T));  // 初始化 x 输入队列 buffer
        pipe_->InitBuffer(tQ_, kInBufNum, tile_ * sizeof(T));  // 初始化 target 输入队列 buffer

        pipe_->InitBuffer(outQ_, 1, kAlignBytes);  // 初始化 T 输出队列（写回标量 1 个）
        pipe_->InitBuffer(sumQ_, 1, kAlignBytes);  // 初始化 sumQ（标量 1 个）
        pipe_->InitBuffer(outFloatQ_, 1, kAlignBytes);  // 初始化 float 输出队列（标量 1 个）

        if constexpr (std::is_same_v<T, __bf16> || std::is_same_v<T, half>) {  // bf16/half 需要 float cast buffer
            pipe_->InitBuffer(castXQ_, 1, tile_ * sizeof(float));  // 初始化 x float buffer
            pipe_->InitBuffer(castTQ_, 1, tile_ * sizeof(float));  // 初始化 target float buffer
            pipe_->InitBuffer(castDiffQ_, 1, tile_ * sizeof(float));  // 初始化 diff float buffer（half 使用）
        }
        pipe_->InitBuffer(workQ_, 1, tile_ * sizeof(float));  // 初始化 ReduceSum work buffer
    }

    // 功能：执行计算：分 tile 读取 x/target，计算 abs diff，ReduceSum 累加，最后按 reduction 写回标量
    __aicore__ inline void Process()
    {
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};  // GM->Local 的 pad 参数（此处不启用 pad）

        LocalTensor<float> totalSum = outFloatQ_.AllocTensor<float>();  // 申请 float 累加器
        totalSum.SetValue(0, 0.0f);  // 初始化总和为 0

        uint32_t first = (total_ < tile_) ? total_ : tile_;  // 首 tile 实际长度
        DataCopyExtParams cpFirst = {1, static_cast<uint32_t>(first * sizeof(T)), 0, 0, 0};  // 首 tile 拷贝参数
        {
            LocalTensor<T> xPref = xQ_.AllocTensor<T>();  // 申请 x tile buffer
            LocalTensor<T> tPref = tQ_.AllocTensor<T>();  // 申请 target tile buffer
            DataCopyPad(xPref, xGm_[0], cpFirst, padParams);  // 预取第一个 x tile
            DataCopyPad(tPref, tGm_[0], cpFirst, padParams);  // 预取第一个 target tile
            xQ_.EnQue(xPref);  // x 入队
            tQ_.EnQue(tPref);  // target 入队
        }

        for (uint32_t off = 0; off < total_; off += tile_) {  // 按 tile 遍历全量
            uint32_t cur = (total_ - off < tile_) ? (total_ - off) : tile_;  // 当前 tile 实际长度

            // 关键点：在处理当前 tile 时预取下一 tile，实现读写流水
            uint32_t nextOff = off + tile_;  // 下一 tile 起始 offset
            if (nextOff < total_) {  // 若存在下一 tile
                uint32_t next = (total_ - nextOff < tile_) ? (total_ - nextOff) : tile_;  // 下一 tile 实际长度
                DataCopyExtParams cpNext = {1, static_cast<uint32_t>(next * sizeof(T)), 0, 0, 0};  // 下一 tile 拷贝参数
                LocalTensor<T> xPref = xQ_.AllocTensor<T>();  // 申请下一 tile x buffer
                LocalTensor<T> tPref = tQ_.AllocTensor<T>();  // 申请下一 tile target buffer
                DataCopyPad(xPref, xGm_[nextOff], cpNext, padParams);  // 预取下一 tile x
                DataCopyPad(tPref, tGm_[nextOff], cpNext, padParams);  // 预取下一 tile target
                xQ_.EnQue(xPref);  // x 入队
                tQ_.EnQue(tPref);  // target 入队
            }

            LocalTensor<T> xLocal = xQ_.DeQue<T>();  // 出队得到当前 tile 的 x
            LocalTensor<T> tLocal = tQ_.DeQue<T>();  // 出队得到当前 tile 的 target

            LocalTensor<float> diffFloat;  // abs diff 的 float 视图
            LocalTensor<float> bf16TargetFloat;  // bf16 特化：保存 target float 临时
            bool diffFromQueue = false;  // half 特化：diffFloat 是否来自队列（需要释放）

            // 关键点：不同 dtype 的 abs diff 转 float 逻辑（保持与原实现一致）
            if constexpr (std::is_same_v<T, __bf16>) {  // bf16：x/target 均先 cast float
                LocalTensor<float> diff;  // diff float
                LocalTensor<float> tmpT;  // target float tmp
                ComputeAbsDiffToFloatBf16(xLocal, tLocal, cur, castXQ_, castTQ_, diff, tmpT);  // 计算 float diff
                diffFloat = diff;  // 绑定 diff
                bf16TargetFloat = tmpT;  // 绑定 target float tmp
            } else {  // float/half：通用路径（float 原地；half 先 abs 再 cast）
                ComputeAbsDiffToFloat(xLocal, tLocal, cur, castDiffQ_, diffFloat, diffFromQueue);  // 计算 diffFloat
            }

            LocalTensor<float> work = workQ_.AllocTensor<float>();  // ReduceSum work buffer
            LocalTensor<float> sum = sumQ_.AllocTensor<float>();  // ReduceSum 输出标量 buffer
            sum.SetValue(0, 0.0f);  // 初始化 sum 为 0（安全）

            ReduceSum<float>(sum, diffFloat, work, cur);  // 对当前 tile 的 abs diff 求和
            sumQ_.EnQue(sum);  // sum 入队（与 DeQue 配对）
            sum = sumQ_.DeQue<float>();  // 出队得到 sum
            Add(totalSum, totalSum, sum, 1);  // totalSum += sum

            workQ_.FreeTensor(work);  // 释放 work buffer
            sumQ_.FreeTensor(sum);  // 释放 sum buffer

            xQ_.FreeTensor(xLocal);  // 释放 x tile buffer
            tQ_.FreeTensor(tLocal);  // 释放 target tile buffer

            // 关键点：按 dtype 释放 diffFloat 对应的队列 buffer（保持申请/释放配对）
            if constexpr (std::is_same_v<T, __bf16>) {  // bf16：xF/tF 两个队列都需释放
                castXQ_.FreeTensor(diffFloat);  // 释放 xF（当前承载 diff）
                castTQ_.FreeTensor(bf16TargetFloat);  // 释放 tF
            } else if constexpr (std::is_same_v<T, half>) {  // half：仅当 diff 来自队列才释放
                if (diffFromQueue) {  // diff 是 AllocTensor<float>() 得到
                    castDiffQ_.FreeTensor(diffFloat);  // 释放 diff float buffer
                }
            }
        }

        // reduction=mean：需要除以元素总数（注意 AscendC 禁止 unsigned->float 直接 cast，故先转 int32）
        if (reduction_ == 1) {  // mean
            int32_t totalI = static_cast<int32_t>(total_);  // uint32 -> int32（规避 aicore cast 限制）
            float inv = 1.0f / static_cast<float>(totalI);  // 计算 1/total
            Muls(totalSum, totalSum, inv, 1);  // totalSum *= inv
        }

        outFloatQ_.EnQue(totalSum);  // totalSum 入队（与 DeQue 配对）
        totalSum = outFloatQ_.DeQue<float>();  // 出队得到 totalSum

        DataCopyExtParams outCp = {1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};  // 写回标量的拷贝参数（1 个元素）
        if constexpr (std::is_same_v<T, float>) {  // float：直接写回
            DataCopyPad(outGm_[0], totalSum, outCp);  // 将 float 标量写回 GM
        } else {  // half/bf16：先 cast 回 T 再写回
            LocalTensor<T> outLocal = outQ_.AllocTensor<T>();  // 申请 T 输出 buffer
            Cast(outLocal, totalSum, RoundMode::CAST_ROUND, 1);  // float -> T（按舍入规则）
            outQ_.EnQue(outLocal);  // 入队
            outLocal = outQ_.DeQue<T>();  // 出队得到 outLocal
            DataCopyPad(outGm_[0], outLocal, outCp);  // 写回 GM
            outQ_.FreeTensor(outLocal);  // 释放 outLocal
        }
        outFloatQ_.FreeTensor(totalSum);  // 释放 totalSum buffer
    }
};

// ====== Kernel 路径 2：reduction=none 且（可能）广播 => 输出为逐元素 abs diff ======
// 说明：该类处理 “reduce=none” 的常规输出（每行 lastDim_ 元素），并支持 x/target 最后维广播。
// kBf16ScalarCopy1 用于 bf16 的“单元素拷贝特化”（匹配原实现的特殊分支）。
template <typename T, bool kBf16ScalarCopy1>
class KernelL1LossNoneBroadcastBase {
private:
    static constexpr int32_t kInBufNum = 2;  // 输入队列双缓冲

    TPipe *pipe_ = nullptr;  // Pipeline
    TQue<QuePosition::VECIN, kInBufNum> xQ_;  // x 输入队列
    TQue<QuePosition::VECIN, kInBufNum> tQ_;  // target 输入队列
    TQue<QuePosition::VECCALC, kInBufNum> castXQ_;  // bf16/half：x float buffer 队列
    TQue<QuePosition::VECCALC, kInBufNum> castTQ_;  // bf16/half：target float buffer 队列

    GlobalTensor<T> xGm_;  // x GM
    GlobalTensor<T> tGm_;  // target GM
    GlobalTensor<T> outGm_;  // out GM

    uint32_t total_ = 0;  // 输出总长度（元素数）
    uint32_t dim_ = 0;  // 广播对齐后的维度数
    uint32_t lastDim_ = 0;  // 最后一维长度（按行处理）
    uint32_t tile_ = 0;  // tile（对齐后的 lastDim_，并限制 max）

    uint32_t startRow_ = 0;  // 本 block 起始 row
    uint32_t endRow_ = 0;  // 本 block 结束 row（开区间）

    uint32_t curIdx_[16] = {0};  // 当前行对应的多维索引（仅缓存前 16 维）

    const uint32_t *shape_ = nullptr;  // 输出 shape（右对齐后）
    const uint32_t *reduceX_ = nullptr;  // x 广播 mask
    const uint32_t *reduceT_ = nullptr;  // target 广播 mask

    bool bcastXLast_ = false;  // x 是否在最后一维广播
    bool bcastTLast_ = false;  // target 是否在最后一维广播

    // 标量广播缓存：当最后维广播时，同一个 startX/startT 可能重复使用
    bool hasCacheX_ = false;  // x 缓存是否有效
    bool hasCacheT_ = false;  // target 缓存是否有效
    uint32_t cacheStartX_ = 0;  // x 缓存对应的 GM 起始 offset
    uint32_t cacheStartT_ = 0;  // target 缓存对应的 GM 起始 offset
    T cacheX_{};  // 缓存的 x 标量
    T cacheT_{};  // 缓存的 target 标量

public:
    __aicore__ inline KernelL1LossNoneBroadcastBase() = default;  // 默认构造

    // 功能：初始化（计算行划分、tile、队列 buffer，并绑定 GM）
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR target, GM_ADDR output, uint32_t totalLength, uint32_t dim, const uint32_t *shape,
                               const uint32_t *reduceX, const uint32_t *reduceTarget, uint32_t tile2B, uint32_t tile4B, TPipe *pipe)
    {
        pipe_ = pipe;  // 保存 pipe

        total_ = totalLength;  // 保存输出总长度
        dim_ = dim;  // 保存维度数
        shape_ = shape;  // 保存 shape 指针
        reduceX_ = reduceX;  // 保存 x mask
        reduceT_ = reduceTarget;  // 保存 target mask

        lastDim_ = shape_[dim_ - 1];  // 最后一维为行宽

        // 关键点：tile 由 host 侧下发，kernel 侧不再硬编码 maxTile/对齐过程
        if constexpr (std::is_same_v<T, float>) {  // float
            tile_ = tile4B;  // 使用 host 下发的 float tile
        } else {  // bf16/half
            tile_ = tile2B;  // 使用 host 下发的 2B tile
        }

        // 关键点：按 block 维度划分行范围（与原实现一致：按 row 划分）
        uint32_t totalRows = total_ / lastDim_;  // 总行数（假设总长度可被 lastDim_ 整除）
        uint32_t blockNum = AscendC::GetBlockNum();  // 获取 block 数
        uint32_t blockIdx = AscendC::GetBlockIdx();  // 获取当前 blockIdx
        if (blockNum == 0) {  // 防御：避免除 0
            blockNum = 1;  // 兜底设为 1
        }
        uint32_t rowsPerBlock = (totalRows + blockNum - 1) / blockNum;  // 每 block 处理行数（向上取整）
        startRow_ = blockIdx * rowsPerBlock;  // 起始行
        uint32_t end = startRow_ + rowsPerBlock;  // 结束行候选
        endRow_ = (end > totalRows) ? totalRows : end;  // clamp 到总行数

        xGm_.SetGlobalBuffer((__gm__ T *)x);  // 绑定 x GM
        tGm_.SetGlobalBuffer((__gm__ T *)target);  // 绑定 target GM
        outGm_.SetGlobalBuffer((__gm__ T *)output);  // 绑定 out GM

        pipe_->InitBuffer(xQ_, kInBufNum, tile_ * sizeof(T));  // 初始化 x 队列 buffer（按 tile）
        pipe_->InitBuffer(tQ_, kInBufNum, tile_ * sizeof(T));  // 初始化 target 队列 buffer

        if constexpr (std::is_same_v<T, __bf16> || std::is_same_v<T, half>) {  // bf16/half 需要 float cast buffer
            pipe_->InitBuffer(castXQ_, kInBufNum, tile_ * sizeof(float));  // 初始化 x float buffer
            pipe_->InitBuffer(castTQ_, kInBufNum, tile_ * sizeof(float));  // 初始化 target float buffer
        }
    }

    // 功能：主流程：为每一行计算对应 x/target 起始 offset，拷入、计算 abs diff、写回 out
    __aicore__ inline void Process()
    {
        uint32_t d[21] = {0};  // stride 临时数组（长度 21 用于 d[dim] 哨兵）
        uint32_t dnX[21] = {0};  // x 的“忽略广播维”stride
        uint32_t dnT[21] = {0};  // target 的“忽略广播维”stride

        BuildStride(d, dnX, reduceX_, dim_, shape_);  // 构建 d 与 x 的 dnX
        BuildStride(d, dnT, reduceT_, dim_, shape_);  // 构建 d 与 target 的 dnT

        bcastXLast_ = (reduceX_[dim_ - 1] == 1);  // 判断 x 是否最后维广播
        bcastTLast_ = (reduceT_[dim_ - 1] == 1);  // 判断 target 是否最后维广播

        // 关键点：初始化 curIdx_ 为 startRow_ 对应的多维索引（用于遍历每行的高维坐标）
        uint32_t linear = startRow_ * lastDim_;  // 将 row 映射到线性 index
        for (int32_t k = static_cast<int32_t>(dim_) - 1; k >= 0; --k) {  // 从后向前求每一维索引
            uint32_t idx = (linear / d[k + 1]) % shape_[k];  // 第 k 维索引
            if (k < 16) {  // 仅缓存前 16 维
                curIdx_[k] = idx;  // 保存索引
            }
        }

        for (uint32_t row = startRow_; row < endRow_; ++row) {  // 遍历本 block 负责的行
            uint32_t offX = 0;  // 当前行对应的 x 起始 offset（按元素）
            uint32_t offT = 0;  // 当前行对应的 target 起始 offset（按元素）

            // 关键点：除最后一维外，按广播 mask 计算 x/target 的高维偏移
            for (uint32_t k = 0; k + 1 < dim_; ++k) {  // 遍历除最后维之外的维度
                if (reduceX_[k] == 0) {  // x 在该维不广播，则偏移随 idx 增长
                    offX += curIdx_[k] * dnX[k + 1];  // 累加 x 偏移
                }
                if (reduceT_[k] == 0) {  // target 在该维不广播
                    offT += curIdx_[k] * dnT[k + 1];  // 累加 target 偏移
                }
            }

            CopyIn(offX, offT);  // 将当前行需要的 x/target 拷入 Local
            ComputeAndWriteBack(row);  // 计算 abs diff 并写回 out

            // 关键点：更新 curIdx_（类似多维计数器，自低维向高维进位；最后维由行内处理）
            for (int32_t k = static_cast<int32_t>(dim_) - 2; k >= 0; --k) {  // 从倒数第二维开始进位
                curIdx_[k]++;  // 该维 +1
                if (curIdx_[k] < shape_[k]) {  // 未溢出则结束进位
                    break;  // 退出
                }
                curIdx_[k] = 0;  // 溢出则清 0 并向更高维进位
            }
        }
    }

private:
    // 功能：将当前行对应的 x/target 数据拷入 LocalTensor（支持最后维广播的标量/向量拷贝）
    __aicore__ inline void CopyIn(uint32_t startX, uint32_t startT)
    {
        LocalTensor<T> xLocal = xQ_.AllocTensor<T>();  // 申请 x Local buffer
        LocalTensor<T> tLocal = tQ_.AllocTensor<T>();  // 申请 target Local buffer

        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};  // 常规拷贝：不启用 pad

        uint32_t scalarElems = MinScalarCopyElems<T>();  // 标量广播至少需要拷贝的元素数（对齐）

        // ===== x 拷贝：最后维广播 => 只需读标量；否则读整行 lastDim_ =====
        if (bcastXLast_) {  // x 在最后维广播：输入该行只有 1 个标量有效
            if (hasCacheX_ && startX == cacheStartX_) {  // 缓存命中：直接复用
                xLocal.SetValue(0, cacheX_);  // 写入缓存值到 xLocal[0]
            } else {  // 缓存未命中：从 GM 读入
                if constexpr (std::is_same_v<T, __bf16> && kBf16ScalarCopy1) {  // bf16 特化：只拷 1 个元素
                    DataCopyExtParams cp = {1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};  // 拷贝 1 个元素
                    DataCopyPadExtParams<T> padB{true, 0, 0, 0};  // pad 参数（保持与原特化一致）
                    DataCopyPad(xLocal, xGm_[startX], cp, padB);  // 从 GM 拷贝到 Local
                } else {  // 通用标量拷贝：拷 scalarElems 个元素以满足对齐
                    DataCopyExtParams cp = {1, static_cast<uint32_t>(scalarElems * sizeof(T)), 0, 0, 0};  // 拷 scalarElems 个
                    DataCopyPad(xLocal, xGm_[startX], cp, padParams);  // 拷贝到 Local
                }
                cacheX_ = xLocal.GetValue(0);  // 更新缓存值
                cacheStartX_ = startX;  // 更新缓存 offset
                hasCacheX_ = true;  // 标记缓存有效
            }
        } else {  // x 不在最后维广播：需要拷整行
            DataCopyExtParams cp = {1, static_cast<uint32_t>(lastDim_ * sizeof(T)), 0, 0, 0};  // 拷 lastDim_ 个元素
            DataCopyPad(xLocal, xGm_[startX], cp, padParams);  // GM->Local
        }

        // ===== target 拷贝：逻辑同 x =====
        if (bcastTLast_) {  // target 在最后维广播
            if (hasCacheT_ && startT == cacheStartT_) {  // 缓存命中
                tLocal.SetValue(0, cacheT_);  // 写入缓存值
            } else {  // 缓存未命中则从 GM 读
                if constexpr (std::is_same_v<T, __bf16> && kBf16ScalarCopy1) {  // bf16 单元素特化
                    DataCopyExtParams cp = {1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};  // 拷贝 1 个元素
                    DataCopyPadExtParams<T> padB{true, 0, 0, 0};  // pad 参数（保持一致）
                    DataCopyPad(tLocal, tGm_[startT], cp, padB);  // GM->Local
                } else {  // 通用标量拷贝（对齐）
                    DataCopyExtParams cp = {1, static_cast<uint32_t>(scalarElems * sizeof(T)), 0, 0, 0};  // 拷 scalarElems 个
                    DataCopyPad(tLocal, tGm_[startT], cp, padParams);  // GM->Local
                }
                cacheT_ = tLocal.GetValue(0);  // 更新缓存值
                cacheStartT_ = startT;  // 更新缓存 offset
                hasCacheT_ = true;  // 标记缓存有效
            }
        } else {  // target 不在最后维广播：拷整行
            DataCopyExtParams cp = {1, static_cast<uint32_t>(lastDim_ * sizeof(T)), 0, 0, 0};  // 拷 lastDim_ 个元素
            DataCopyPad(tLocal, tGm_[startT], cp, padParams);  // GM->Local
        }

        xQ_.EnQue(xLocal);  // xLocal 入队
        tQ_.EnQue(tLocal);  // tLocal 入队
    }

    // 功能：对当前行执行 abs diff，并写回 output（按 dtype 分别实现以保证性能/资源正确释放）
    __aicore__ inline void ComputeAndWriteBack(uint32_t row)
    {
        LocalTensor<T> xLocal = xQ_.DeQue<T>();  // 取出 xLocal
        LocalTensor<T> tLocal = tQ_.DeQue<T>();  // 取出 tLocal

        const uint32_t count = lastDim_;  // 本行元素数

        // 关键点：若最后维广播，则将标量扩展为向量（BroadcastFill）
        if (bcastXLast_) {  // x 需要广播
            BroadcastFill(xLocal, xLocal.GetValue(0), count);  // 用 xLocal[0] 填充整行
        }
        if (bcastTLast_) {  // target 需要广播
            BroadcastFill(tLocal, tLocal.GetValue(0), count);  // 用 tLocal[0] 填充整行
        }

        // ===== float：直接在 xLocal 上算 Sub/Abs 并写回，避免额外 Cast =====
        if constexpr (std::is_same_v<T, float>) {
            constexpr uint32_t alignUnit = static_cast<uint32_t>(kAlignBytes / sizeof(float));  // float 对齐粒度
            uint32_t aligned = (count / alignUnit) * alignUnit;  // 对齐段长度

            if (aligned > 0) {  // 对齐段用向量原语
                Sub(xLocal, xLocal, tLocal, aligned);  // xLocal = xLocal - tLocal
                Abs(xLocal, xLocal, aligned);  // xLocal = abs(xLocal)
            }
            for (uint32_t i = aligned; i < count; ++i) {  // tail 段逐元素处理
                float diff = xLocal.GetValue(i) - tLocal.GetValue(i);  // 差值
                xLocal.SetValue(i, (diff >= 0) ? diff : -diff);  // 绝对值写回
            }

            DataCopyExtParams cp = {1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};  // 写回整行拷贝参数
            uint32_t outOff = row * lastDim_;  // out 的行起始 offset
            DataCopyPad(outGm_[outOff], xLocal, cp);  // Local->GM（GM dst 版本仅 3 参数）

            xQ_.FreeTensor(xLocal);  // 释放 xLocal
            tQ_.FreeTensor(tLocal);  // 释放 tLocal
            return;  // float 路径结束
        }

        // ===== bf16：cast 到 float 计算，再 cast 回 bf16 写回 =====
        if constexpr (std::is_same_v<T, __bf16>) {
            LocalTensor<float> xF = castXQ_.AllocTensor<float>();  // 申请 x float buffer
            LocalTensor<float> tF = castTQ_.AllocTensor<float>();  // 申请 target float buffer
            Cast(xF, xLocal, RoundMode::CAST_NONE, count);  // bf16 -> float
            Cast(tF, tLocal, RoundMode::CAST_NONE, count);  // bf16 -> float

            xQ_.FreeTensor(xLocal);  // bf16 输入已 cast 完成，释放 xLocal
            tQ_.FreeTensor(tLocal);  // 释放 tLocal

            castXQ_.EnQue(xF);  // 入队配对
            castTQ_.EnQue(tF);  // 入队配对

            xF = castXQ_.DeQue<float>();  // 出队得到 xF
            tF = castTQ_.DeQue<float>();  // 出队得到 tF

            Sub(xF, xF, tF, count);  // xF = xF - tF
            Abs(xF, xF, count);  // xF = abs(xF)

            LocalTensor<T> outLocal = tQ_.AllocTensor<T>();  // 复用 tQ_ 申请输出 bf16 buffer
            Cast(outLocal, xF, RoundMode::CAST_ROUND, count);  // float -> bf16
            tQ_.EnQue(outLocal);  // 入队
            outLocal = tQ_.DeQue<T>();  // 出队得到 outLocal

            DataCopyExtParams cp = {1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};  // 写回整行拷贝参数
            uint32_t outOff = row * lastDim_;  // out offset
            DataCopyPad(outGm_[outOff], outLocal, cp);  // Local->GM

            tQ_.FreeTensor(outLocal);  // 释放 outLocal
            castXQ_.FreeTensor(xF);  // 释放 xF（承载 diff）
            castTQ_.FreeTensor(tF);  // 释放 tF
            return;  // bf16 路径结束
        }

        // ===== half：在 half 上 Sub/Abs，再 cast float->half 以满足原实现/资源策略 =====
        Sub(xLocal, xLocal, tLocal, count);  // half 差值
        Abs(xLocal, xLocal, count);  // half 绝对值
        tQ_.FreeTensor(tLocal);  // target 已无用，释放

        LocalTensor<float> tmpF = castTQ_.AllocTensor<float>();  // 申请 float 临时 buffer（复用 castTQ_）
        Cast(tmpF, xLocal, RoundMode::CAST_NONE, count);  // half -> float（作为中间格式）
        xQ_.FreeTensor(xLocal);  // half diff 已 cast 完成，释放 xLocal

        LocalTensor<T> outLocal = tQ_.AllocTensor<T>();  // 申请 half 输出 buffer
        Cast(outLocal, tmpF, RoundMode::CAST_ROUND, count);  // float -> half
        tQ_.EnQue(outLocal);  // 入队
        outLocal = tQ_.DeQue<T>();  // 出队得到 outLocal

        DataCopyExtParams cp = {1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};  // 写回参数
        uint32_t outOff = row * lastDim_;  // out offset
        DataCopyPad(outGm_[outOff], outLocal, cp);  // 写回 GM

        tQ_.FreeTensor(outLocal);  // 释放 outLocal
        castTQ_.FreeTensor(tmpF);  // 释放 tmpF
    }
};

// ====== Kernel 路径 3：reduction=mean/sum 且存在广播 => 标量输出（遍历广播输出后 ReduceSum） ======
template <typename T>
class KernelL1LossReduceScalarBroadcast {
private:
    static constexpr int32_t kInBufNum = 1;  // 此路径按行串行处理，输入队列可用 1 个 buffer

    TPipe *pipe_ = nullptr;  // Pipeline
    TQue<QuePosition::VECIN, kInBufNum> xQ_;  // x 输入队列
    TQue<QuePosition::VECIN, kInBufNum> tQ_;  // target 输入队列
    TQue<QuePosition::VECOUT, kOutBufNum> outQ_;  // 输出队列（用于 float->T cast）

    // 中间队列：sum/work/cast 等
    TQue<QuePosition::VECCALC, kOutBufNum> sumQ_;  // ReduceSum 输出
    TQue<QuePosition::VECOUT, kOutBufNum> outFloatQ_;  // 总和累加器
    TQue<QuePosition::VECCALC, kOutBufNum> castXQ_;  // bf16/half x float buffer
    TQue<QuePosition::VECCALC, kOutBufNum> castTQ_;  // bf16/half target float buffer
    TQue<QuePosition::VECCALC, kOutBufNum> castDiffQ_;  // half diff float buffer
    TQue<QuePosition::VECCALC, kOutBufNum> workQ_;  // ReduceSum work buffer

    GlobalTensor<T> xGm_;  // x GM
    GlobalTensor<T> tGm_;  // target GM
    GlobalTensor<T> outGm_;  // out GM

    uint32_t total_ = 0;  // 输出总长度（元素数）
    uint32_t dim_ = 0;  // 对齐维度数
    uint32_t lastDim_ = 0;  // 最后一维
    uint32_t tile_ = 0;  // tile（对齐后的 lastDim_）

    const uint32_t *shape_ = nullptr;  // 输出 shape
    const uint32_t *reduceX_ = nullptr;  // x 广播 mask
    const uint32_t *reduceT_ = nullptr;  // target 广播 mask

    uint32_t curIdx_[16] = {0};  // 当前行多维索引缓存

    bool bcastXLast_ = false;  // x 最后维是否广播
    bool bcastTLast_ = false;  // target 最后维是否广播

    uint32_t reduction_ = 0;  // reduction：1 mean，2 sum

public:
    __aicore__ inline KernelL1LossReduceScalarBroadcast() = default;  // 默认构造

    // 功能：初始化（保存 tiling 参数、绑定 GM、计算 tile、初始化队列 buffer）
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR target, GM_ADDR output, uint32_t totalLength, uint32_t dim, const uint32_t *shape,
                               const uint32_t *reduceX, const uint32_t *reduceTarget, uint32_t reduction, uint32_t tile2B,
                               uint32_t tile4B, TPipe *pipe)
    {
        pipe_ = pipe;  // 保存 pipe
        total_ = totalLength;  // 保存总长度
        dim_ = dim;  // 保存维度数
        shape_ = shape;  // 保存 shape
        reduceX_ = reduceX;  // 保存 x mask
        reduceT_ = reduceTarget;  // 保存 target mask
        reduction_ = reduction;  // 保存 reduction

        lastDim_ = shape_[dim_ - 1];  // 行宽

        // 关键点：tile 由 host 侧下发，kernel 侧不再硬编码 maxTile/对齐过程
        if constexpr (std::is_same_v<T, float>) {  // float
            tile_ = tile4B;  // 使用 host 下发的 float tile
        } else {  // bf16/half
            tile_ = tile2B;  // 使用 host 下发的 2B tile
        }

        xGm_.SetGlobalBuffer((__gm__ T *)x);  // 绑定 x GM
        tGm_.SetGlobalBuffer((__gm__ T *)target);  // 绑定 target GM
        outGm_.SetGlobalBuffer((__gm__ T *)output);  // 绑定 out GM

        pipe_->InitBuffer(xQ_, kInBufNum, tile_ * sizeof(T));  // 初始化 x 输入 buffer
        pipe_->InitBuffer(tQ_, kInBufNum, tile_ * sizeof(T));  // 初始化 target 输入 buffer
        pipe_->InitBuffer(outQ_, 1, kAlignBytes);  // 初始化 T 输出 buffer（标量）
        pipe_->InitBuffer(sumQ_, 1, kAlignBytes);  // 初始化 sum buffer（标量）
        pipe_->InitBuffer(outFloatQ_, 1, kAlignBytes);  // 初始化 float 累加器 buffer（标量）
        pipe_->InitBuffer(workQ_, 1, tile_ * sizeof(float));  // 初始化 ReduceSum work buffer

        if constexpr (std::is_same_v<T, __bf16> || std::is_same_v<T, half>) {  // bf16/half 需要 cast buffer
            pipe_->InitBuffer(castXQ_, 1, tile_ * sizeof(float));  // 初始化 x float buffer
            pipe_->InitBuffer(castTQ_, 1, tile_ * sizeof(float));  // 初始化 target float buffer
            pipe_->InitBuffer(castDiffQ_, 1, tile_ * sizeof(float));  // 初始化 diff float buffer（half 使用）
        }
    }

    // 功能：遍历广播输出的每一行，计算 abs diff，并累加成标量输出
    __aicore__ inline void Process()
    {
        uint32_t d[21] = {0};  // stride
        uint32_t dnX[21] = {0};  // x dn
        uint32_t dnT[21] = {0};  // target dn

        BuildStride(d, dnX, reduceX_, dim_, shape_);  // 构建 x stride
        BuildStride(d, dnT, reduceT_, dim_, shape_);  // 构建 target stride

        bcastXLast_ = (reduceX_[dim_ - 1] == 1);  // 是否最后维广播
        bcastTLast_ = (reduceT_[dim_ - 1] == 1);  // 是否最后维广播

        uint32_t totalRows = total_ / lastDim_;  // 总行数
        uint32_t linear = 0;  // 从第 0 行开始
        for (int32_t k = static_cast<int32_t>(dim_) - 1; k >= 0; --k) {  // 初始化 curIdx_（第 0 行）
            uint32_t idx = (linear / d[k + 1]) % shape_[k];  // 当前维索引
            if (k < 16) {  // 仅缓存前 16 维
                curIdx_[k] = idx;  // 写入 curIdx_
            }
        }

        LocalTensor<float> totalSum = outFloatQ_.AllocTensor<float>();  // 申请 float 累加器
        totalSum.SetValue(0, 0.0f);  // 初始化为 0

        for (uint32_t row = 0; row < totalRows; ++row) {  // 遍历全部行（该路径通常单核）
            uint32_t offX = 0;  // 本行 x offset
            uint32_t offT = 0;  // 本行 target offset

            for (uint32_t k = 0; k + 1 < dim_; ++k) {  // 计算高维偏移（不含最后维）
                if (reduceX_[k] == 0) {  // x 不广播
                    offX += curIdx_[k] * dnX[k + 1];  // 叠加偏移
                }
                if (reduceT_[k] == 0) {  // target 不广播
                    offT += curIdx_[k] * dnT[k + 1];  // 叠加偏移
                }
            }

            LocalTensor<T> xLocal = xQ_.AllocTensor<T>();  // 申请 x Local
            LocalTensor<T> tLocal = tQ_.AllocTensor<T>();  // 申请 target Local
            DataCopyPadExtParams<T> padParams{false, 0, 0, 0};  // 常规 copy pad 参数（不启用 pad）

            // 关键点：若最后维广播，只需读取标量；否则读取整行
            uint32_t scalarElems = MinScalarCopyElems<T>();  // 标量拷贝对齐元素数
            if (bcastXLast_) {  // x 最后维广播：按标量拷贝
                DataCopyExtParams cp = {1, static_cast<uint32_t>(scalarElems * sizeof(T)), 0, 0, 0};  // 标量对齐拷贝
                DataCopyPad(xLocal, xGm_[offX], cp, padParams);  // GM->Local
            } else {  // x 不广播：拷整行
                DataCopyExtParams cp = {1, static_cast<uint32_t>(lastDim_ * sizeof(T)), 0, 0, 0};  // 整行拷贝
                DataCopyPad(xLocal, xGm_[offX], cp, padParams);  // GM->Local
            }
            if (bcastTLast_) {  // target 最后维广播：标量对齐拷贝
                DataCopyExtParams cp = {1, static_cast<uint32_t>(scalarElems * sizeof(T)), 0, 0, 0};  // 标量拷贝
                DataCopyPad(tLocal, tGm_[offT], cp, padParams);  // GM->Local
            } else {  // target 不广播：整行拷贝
                DataCopyExtParams cp = {1, static_cast<uint32_t>(lastDim_ * sizeof(T)), 0, 0, 0};  // 整行拷贝
                DataCopyPad(tLocal, tGm_[offT], cp, padParams);  // GM->Local
            }

            xQ_.EnQue(xLocal);  // x 入队
            tQ_.EnQue(tLocal);  // target 入队

            xLocal = xQ_.DeQue<T>();  // 出队得到 xLocal
            tLocal = tQ_.DeQue<T>();  // 出队得到 tLocal
            const uint32_t count = lastDim_;  // 行内元素数

            if (bcastXLast_) {  // 若 x 广播：展开为向量
                BroadcastFill(xLocal, xLocal.GetValue(0), count);  // 标量填充
            }
            if (bcastTLast_) {  // 若 target 广播：展开为向量
                BroadcastFill(tLocal, tLocal.GetValue(0), count);  // 标量填充
            }

            LocalTensor<float> diffFloat;  // abs diff float
            LocalTensor<float> bf16TargetFloat;  // bf16 target float tmp
            bool diffFromQueue = false;  // half diff 是否来自队列

            if constexpr (std::is_same_v<T, __bf16>) {  // bf16：两路 cast float 再 Sub/Abs
                LocalTensor<float> diff;  // diff
                LocalTensor<float> tmpT;  // target tmp
                ComputeAbsDiffToFloatBf16(xLocal, tLocal, count, castXQ_, castTQ_, diff, tmpT);  // 得到 diff
                diffFloat = diff;  // 绑定 diff
                bf16TargetFloat = tmpT;  // 绑定 tmpT
            } else {  // float/half：通用 diff 计算
                ComputeAbsDiffToFloat(xLocal, tLocal, count, castDiffQ_, diffFloat, diffFromQueue);  // 得到 diffFloat
            }

            LocalTensor<float> work = workQ_.AllocTensor<float>();  // ReduceSum work buffer
            LocalTensor<float> sum = sumQ_.AllocTensor<float>();  // ReduceSum 输出
            sum.SetValue(0, 0.0f);  // 初始化 sum

            // 关键点：为减少 ReduceSum 处理尾部非对齐开销，这里对齐段用 ReduceSum，tail 手动累加（与原实现一致）
            constexpr uint32_t alignUnit = static_cast<uint32_t>(kAlignBytes / sizeof(float));  // float 对齐粒度
            uint32_t aligned = (count / alignUnit) * alignUnit;  // 对齐长度
            if (aligned > 0) {  // 对齐段用 ReduceSum
                ReduceSum<float>(sum, diffFloat, work, aligned);  // 求和对齐段
            }
            float tailSum = 0.0f;  // tail 累加器
            for (uint32_t i = aligned; i < count; ++i) {  // tail 逐元素累加
                tailSum += diffFloat.GetValue(i);  // 加上 diffFloat[i]
            }
            sum.SetValue(0, sum.GetValue(0) + tailSum);  // 将 tailSum 合并到 sum

            sumQ_.EnQue(sum);  // sum 入队
            sum = sumQ_.DeQue<float>();  // 出队得到 sum
            Add(totalSum, totalSum, sum, 1);  // totalSum += sum

            sumQ_.FreeTensor(sum);  // 释放 sum
            workQ_.FreeTensor(work);  // 释放 work

            xQ_.FreeTensor(xLocal);  // 释放 xLocal
            tQ_.FreeTensor(tLocal);  // 释放 tLocal

            // 释放 diff 相关 buffer（按 dtype 配对释放）
            if constexpr (std::is_same_v<T, __bf16>) {
                castXQ_.FreeTensor(diffFloat);  // 释放 xF（diff）
                castTQ_.FreeTensor(bf16TargetFloat);  // 释放 tF
            } else if constexpr (std::is_same_v<T, half>) {
                if (diffFromQueue) {  // diffFloat 由队列 Alloc 得到
                    castDiffQ_.FreeTensor(diffFloat);  // 释放 diffFloat
                }
            }

            // 更新 curIdx_（多维计数器进位）
            for (int32_t k = static_cast<int32_t>(dim_) - 2; k >= 0; --k) {  // 从倒数第二维开始进位
                curIdx_[k]++;  // +1
                if (curIdx_[k] < shape_[k]) {  // 未溢出
                    break;  // 停止进位
                }
                curIdx_[k] = 0;  // 溢出清 0
            }
        }

        // mean：除以 total（同样规避 unsigned->float cast）
        if (reduction_ == 1) {  // mean
            int32_t totalI = static_cast<int32_t>(total_);  // uint32 -> int32
            float inv = 1.0f / static_cast<float>(totalI);  // 1/total
            Muls(totalSum, totalSum, inv, 1);  // totalSum *= inv
        }

        outFloatQ_.EnQue(totalSum);  // 入队
        totalSum = outFloatQ_.DeQue<float>();  // 出队得到 totalSum

        DataCopyExtParams outCp = {1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};  // 写回标量参数
        if constexpr (std::is_same_v<T, float>) {  // float：直接写回
            DataCopyPad(outGm_[0], totalSum, outCp);  // 写回 GM
        } else {  // half/bf16：cast 回 T 再写回
            LocalTensor<T> outLocal = outQ_.AllocTensor<T>();  // 申请 T 输出 buffer
            Cast(outLocal, totalSum, RoundMode::CAST_ROUND, 1);  // float -> T
            outQ_.EnQue(outLocal);  // 入队
            outLocal = outQ_.DeQue<T>();  // 出队
            DataCopyPad(outGm_[0], outLocal, outCp);  // 写回 GM
            outQ_.FreeTensor(outLocal);  // 释放 outLocal
        }
        outFloatQ_.FreeTensor(totalSum);  // 释放 totalSum
    }
};

// 功能：检查 reduce mask 是否存在任意广播维（用于分支选择）
__aicore__ inline bool HasBroadcast(uint32_t dim, const uint32_t *reduceX, const uint32_t *reduceT)
{
    for (uint32_t i = 0; i < dim; ++i) {  // 遍历所有维度
        if (reduceX[i] != 0 || reduceT[i] != 0) {  // 任意一方该维广播
            return true;  // 存在广播
        }
    }
    return false;  // 无广播
}

// 功能：根据 tiling 参数计算 dispatch key（用于 kernel 入口 switch/case 选择实现路径）
// 返回：0=mean/sum 且无广播；1=mean/sum 且有广播；2=none 常规；3=none 且 bf16 fold 触发 scalar-copy 特化
__aicore__ inline uint32_t ComputeDispatchKey(uint32_t reduction, uint32_t dim, const uint32_t *reduceX, const uint32_t *reduceT,
                                             uint32_t collapsedDimNum, const uint32_t *xFold, const uint32_t *tFold)
{
    bool bcast = HasBroadcast(dim, reduceX, reduceT);  // 是否存在广播（任意维）

    if (reduction == 0) {  // none：输出为逐元素
        if (collapsedDimNum == 2) {  // 特化条件：fold 后仅 2 维
            if (xFold[1] != tFold[1]) {  // 若第二维不一致（匹配原实现的 bf16 标量拷贝特化条件）
                return 3;  // none + 特化路径
            }
        }
        return 2;  // none 常规路径
    }

    return bcast ? 1 : 0;  // mean/sum：有广播用 1，否则用 0
}

} // namespace  // 匿名命名空间结束

// ====== kernel 入口：由框架调用，读取 tiling 并 dispatch 到具体实现 ======
extern "C" __global__ __aicore__ void l1_loss(GM_ADDR x, GM_ADDR target, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;  // 本算子不使用 workspace（保持接口一致）
    GET_TILING_DATA(tiling_data, tiling);  // 从 tiling GM 反序列化 tiling_data

    TPipe pipe;  // 创建 pipeline（用于队列 buffer 管理）

    // 关键点：计算分支 key（0/1/2/3）并 switch 到对应实现
    uint32_t key = ComputeDispatchKey(tiling_data.reduction, tiling_data.dim, tiling_data.reduceX, tiling_data.reduceTarget,
                                     tiling_data.collapsedDimNum, tiling_data.xFoldDims, tiling_data.targetFoldDims);

    switch (key) {  // 分支选择：不同 reduction/广播组合
        case 0: {  // mean/sum 且无广播：标量规约（单核）
            KernelL1LossReduceScalar<DTYPE_X> op;  // 实例化 kernel
            op.Init(x, target, output, tiling_data.n1, tiling_data.n2, tiling_data.n3, tiling_data.n4, tiling_data.reduction,
                    tiling_data.reduceScalarTile, tiling_data.reduceScalarTileFloat, &pipe);  // 初始化（tile 由 host 下发）
            op.Process();  // 执行
            break;  // 结束分支
        }
        case 1: {  // mean/sum 且有广播：遍历广播输出并规约为标量
            KernelL1LossReduceScalarBroadcast<DTYPE_X> op;  // 实例化 kernel
            op.Init(x, target, output, tiling_data.totalLength, tiling_data.dim, tiling_data.shape, tiling_data.reduceX,
                    tiling_data.reduceTarget, tiling_data.reduction, tiling_data.reduceBcastTile, tiling_data.reduceBcastTileFloat,
                    &pipe);  // 初始化（tile 由 host 下发）
            op.Process();  // 执行
            break;  // 结束分支
        }
        case 2: {  // none：逐元素输出 abs diff（常规）
            KernelL1LossNoneBroadcastBase<DTYPE_X, false> op;  // 实例化（不开启 bf16 单元素特化）
            op.Init(x, target, output, tiling_data.totalLength, tiling_data.dim, tiling_data.shape, tiling_data.reduceX,
                    tiling_data.reduceTarget, tiling_data.noneTile, tiling_data.noneTileFloat, &pipe);  // 初始化（tile 由 host 下发）
            op.Process();  // 执行
            break;  // 结束分支
        }
        case 3: {  // none：逐元素输出 abs diff（bf16 fold 特化）
            KernelL1LossNoneBroadcastBase<DTYPE_X, true> op;  // 实例化（开启 bf16 单元素拷贝特化）
            op.Init(x, target, output, tiling_data.totalLength, tiling_data.dim, tiling_data.shape, tiling_data.reduceX,
                    tiling_data.reduceTarget, tiling_data.noneTile, tiling_data.noneTileFloat, &pipe);  // 初始化（tile 由 host 下发）
            op.Process();  // 执行
            break;  // 结束分支
        }
        default:  // 防御：未知 key 不做任何处理
            break;  // 直接返回
    }
}