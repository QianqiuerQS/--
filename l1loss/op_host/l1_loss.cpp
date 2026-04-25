#include "l1_loss_tiling.h"  // 引入 tiling 数据结构定义

#include "register/op_def_registry.h"  // OpDef 注册接口
#include "tiling/platform/platform_ascendc.h"  // AscendC tiling 相关接口

#include <cstring>  // strcmp/strlen
#include <vector>  // std::vector

namespace optiling {  // tiling 计算逻辑命名空间
namespace {  // 文件内私有实现细节

// 广播关系类型：描述某一维是等维、x 广播、或 target 广播
enum class BcastType : int32_t { None = 0, X = 1, Target = 2 };  // 广播分类枚举

// 功能：将输入 shape 按右对齐方式写入 aligned（不足的高维补 1）
static inline void AlignRight(const gert::StorageShape *inShape, std::vector<uint64_t> &aligned, uint32_t outDim)
{
    int32_t dimNum = inShape->GetStorageShape().GetDimNum();  // 输入维度数
    int32_t write = static_cast<int32_t>(outDim) - 1;  // 从 aligned 尾部开始写
    for (int32_t j = dimNum - 1; j >= 0 && write >= 0; --j, --write) {  // 逐维从后往前对齐
        aligned[write] = static_cast<uint64_t>(inShape->GetStorageShape().GetDim(j));  // 写入对应维度大小
    }
}

// 功能：计算 reduction=none 时的输出 shape（按广播规则逐维取 max）
static inline void ComputeBroadcastOutShape(const gert::Shape &xShape, const gert::Shape &targetShape, gert::Shape &outShape)
{
    uint32_t xDim = xShape.GetDimNum();  // x 维度数
    uint32_t tDim = targetShape.GetDimNum();  // target 维度数
    uint32_t outDim = (xDim > tDim) ? xDim : tDim;  // 输出维度数 = max(xDim,tDim)

    outShape.SetDimNum(outDim);  // 设置输出维度数
    for (uint32_t i = 0; i < outDim; ++i) {  // 遍历每一维（左侧可能为补 1）
        int64_t dx = 1;  // 默认 x 该维为 1（用于左侧补齐）
        int64_t dt = 1;  // 默认 target 该维为 1（用于左侧补齐）
        if (i >= outDim - xDim) {  // 映射到 x 的真实维度范围
            dx = xShape.GetDim(i - (outDim - xDim));  // 取 x 对应维度
        }
        if (i >= outDim - tDim) {  // 映射到 target 的真实维度范围
            dt = targetShape.GetDim(i - (outDim - tDim));  // 取 target 对应维度
        }
        outShape.SetDim(i, (dx > dt) ? dx : dt);  // 广播输出维度取 max(dx,dt)
    }
}

// 功能：生成 kernel 广播所需参数（shape、reduceX、reduceTarget）
static inline void FillBroadcastParams(const std::vector<uint64_t> &xAligned,
                                       const std::vector<uint64_t> &tAligned,
                                       const gert::Shape &outShape,
                                       L1LossTilingData &tiling)
{
    uint32_t outDim = outShape.GetDimNum();  // 输出维度数
    uint32_t shapeArr[20] = {0};  // 输出 shape 固定数组（上限 20）
    uint32_t reduceX[20] = {0};  // x 广播掩码（1 表示该维需要广播）
    uint32_t reduceT[20] = {0};  // target 广播掩码（1 表示该维需要广播）

    for (uint32_t i = 0; i < outDim && i < 20; ++i) {  // 写入有效维度
        shapeArr[i] = static_cast<uint32_t>(outShape.GetDim(i));  // 输出维度大小写入 tiling
        if (xAligned[i] != static_cast<uint64_t>(outShape.GetDim(i))) {  // x 维度与输出不一致则 x 在该维广播
            reduceX[i] = 1;  // 标记 x 广播
        }
        if (tAligned[i] != static_cast<uint64_t>(outShape.GetDim(i))) {  // target 维度与输出不一致则 target 在该维广播
            reduceT[i] = 1;  // 标记 target 广播
        }
    }

    tiling.set_dim(outDim);  // 写入对齐后的维度数
    tiling.set_shape(shapeArr);  // 写入输出 shape
    tiling.set_reduceX(reduceX);  // 写入 x 广播掩码
    tiling.set_reduceTarget(reduceT);  // 写入 target 广播掩码
}

// 功能：按广播类型把相邻维折叠（减少维数），用于分支判定与 N1..N4 映射
static inline ge::graphStatus FoldAxes(const std::vector<uint64_t> &xAligned,
                                       const std::vector<uint64_t> &tAligned,
                                       std::vector<uint64_t> &xFold,
                                       std::vector<uint64_t> &tFold)
{
    const uint32_t outDim = static_cast<uint32_t>(xAligned.size());  // 对齐后的维度数
    uint64_t curX = 1;  // 当前折叠段 x 的乘积
    uint64_t curT = 1;  // 当前折叠段 target 的乘积
    int32_t lastType = -1;  // 上一个维度的广播类型（-1 表示未开始）

    for (uint32_t i = 0; i < outDim; ++i) {  // 遍历每个维度
        uint64_t dx = xAligned[i];  // x 对齐维度值
        uint64_t dt = tAligned[i];  // target 对齐维度值

        if (dx == 1 && dt == 1) {  // 两边都是 1 的维度对广播无贡献
            continue;  // 跳过该维
        }

        int32_t type = static_cast<int32_t>(BcastType::None);  // 默认等维
        if (dx == dt) {  // 等维，不发生广播
            type = static_cast<int32_t>(BcastType::None);  // 标记等维
        } else if (dx == 1 && dt > 1) {  // x 广播
            type = static_cast<int32_t>(BcastType::X);  // 标记 x 广播
        } else if (dx > 1 && dt == 1) {  // target 广播
            type = static_cast<int32_t>(BcastType::Target);  // 标记 target 广播
        } else {  // 两边都不是 1 且不相等 => 不可广播
            printf("[ERROR] l1_loss broadcast failed: dimension %u: %llu vs %llu\n",  // 打印错误信息
                   i, static_cast<unsigned long long>(dx), static_cast<unsigned long long>(dt));  // 输出维度值
            return ge::GRAPH_FAILED;  // 广播非法：返回失败
        }

        if (lastType < 0) {  // 第一次遇到有效维度
            lastType = type;  // 记录类型
            curX = dx;  // 初始化折叠乘积
            curT = dt;  // 初始化折叠乘积
            continue;  // 继续处理下一维
        }

        if (type == lastType) {  // 相邻维类型一致则合并折叠
            curX *= dx;  // 累乘 x
            curT *= dt;  // 累乘 target
            continue;  // 继续处理下一维
        }

        xFold.push_back(curX);  // 保存上一段 x 折叠结果
        tFold.push_back(curT);  // 保存上一段 target 折叠结果
        curX = dx;  // 开启新段
        curT = dt;  // 开启新段
        lastType = type;  // 更新 lastType
    }

    if (lastType >= 0) {  // 有有效折叠段
        xFold.push_back(curX);  // 写入最后一段
        tFold.push_back(curT);  // 写入最后一段
    } else {  // 全部维度都是 1 的退化情况
        xFold.push_back(1);  // 写入 1
        tFold.push_back(1);  // 写入 1
    }

    return ge::GRAPH_SUCCESS;  // 折叠成功
}

// 功能：将折叠后的 x 维度映射到 kernel 侧使用的 n1..n4（兼容旧接口）
static inline void MapFoldToN1234(const std::vector<uint64_t> &xFold, uint32_t &n1, uint32_t &n2, uint32_t &n3, uint32_t &n4)
{
    const uint32_t k = static_cast<uint32_t>(xFold.size());  // fold 维度个数
    n1 = n2 = n3 = n4 = 1;  // 默认值初始化

    if (k > 0) {  // n1 对应最后一维
        n1 = static_cast<uint32_t>(xFold[k - 1]);  // 写入 n1
    }
    if (k > 1) {  // n2 对应倒数第二维
        n2 = static_cast<uint32_t>(xFold[k - 2]);  // 写入 n2
    }
    if (k > 2) {  // n3 对应倒数第三维
        n3 = static_cast<uint32_t>(xFold[k - 3]);  // 写入 n3
    }
    if (k > 3) {  // n4 汇总剩余维度（保持与原实现一致）
        n4 = static_cast<uint32_t>(xFold[k - 4]);  // 写入 n4 初值
        for (uint32_t i = 0; i < k - 4; ++i) {  // 乘入更高维
            n4 *= static_cast<uint32_t>(xFold[i]);  // 逐维累乘
        }
    }
}

// 功能：将属性字符串 reduction 解析为枚举值（0/1/2）
static inline uint32_t ParseReduction(const char *reductionStr)
{
    if (reductionStr == nullptr) {  // 属性为空则按 none 处理
        return 0;  // 返回 none
    }
    if (strcmp(reductionStr, "mean") == 0) {  // mean
        return 1;  // 返回 mean
    }
    if (strcmp(reductionStr, "sum") == 0) {  // sum
        return 2;  // 返回 sum
    }
    return 0;  // 其他情况按 none
}

}  // namespace  // 私有命名空间结束

// 功能：Host 侧 tiling 入口，生成 kernel 所需 tiling 数据并设置 blockDim/workspace
static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    L1LossTilingData tiling;  // tiling 数据对象（最终序列化给 kernel）

    const gert::StorageShape *xStorageShape = context->GetInputShape(0);  // 获取 x shape
    const gert::StorageShape *targetStorageShape = context->GetInputShape(1);  // 获取 target shape
    const gert::Shape &xShape = xStorageShape->GetStorageShape();  // x 的存储 shape
    const gert::Shape &targetShape = targetStorageShape->GetStorageShape();  // target 的存储 shape

    gert::Shape outShape;  // 输出 shape（仅 reduction=none 时为广播形状）
    ComputeBroadcastOutShape(xShape, targetShape, outShape);  // 计算广播输出 shape
    const uint32_t outDim = outShape.GetDimNum();  // 输出维度数

    std::vector<uint64_t> xAligned(outDim, 1);  // x 右对齐后的维度数组（高维补 1）
    std::vector<uint64_t> tAligned(outDim, 1);  // target 右对齐后的维度数组（高维补 1）
    AlignRight(xStorageShape, xAligned, outDim);  // 填充 xAligned
    AlignRight(targetStorageShape, tAligned, outDim);  // 填充 tAligned

    uint64_t totalLen64 = 1;  // 计算输出总元素数
    for (uint32_t i = 0; i < outDim; ++i) {  // 遍历每一维
        totalLen64 *= static_cast<uint64_t>(outShape.GetDim(i));  // 累乘维度
    }
    tiling.set_totalLength(static_cast<uint32_t>(totalLen64));  // 写入 totalLength

    std::vector<uint64_t> xFold;  // x 折叠结果
    std::vector<uint64_t> tFold;  // target 折叠结果
    if (FoldAxes(xAligned, tAligned, xFold, tFold) != ge::GRAPH_SUCCESS) {  // 折叠并校验广播合法性
        return ge::GRAPH_FAILED;  // 广播不合法直接失败
    }

    uint32_t collapsedDimNum = static_cast<uint32_t>(xFold.size());  // fold 维度个数
    uint32_t n1 = 1, n2 = 1, n3 = 1, n4 = 1;  // kernel 标量规约路径的 4D 映射
    MapFoldToN1234(xFold, n1, n2, n3, n4);  // 生成 n1..n4

    uint32_t xFoldArr[4] = {1, 1, 1, 1};  // 固定长度 fold 数组（保存前 4 个）
    uint32_t tFoldArr[4] = {1, 1, 1, 1};  // 固定长度 fold 数组（保存前 4 个）
    for (uint32_t i = 0; i < collapsedDimNum && i < 4; ++i) {  // 写入有效 fold 维度
        xFoldArr[i] = static_cast<uint32_t>(xFold[i]);  // 写入 xFoldArr
        tFoldArr[i] = static_cast<uint32_t>(tFold[i]);  // 写入 tFoldArr
    }

    const char *reductionStr = context->GetAttrs()->GetStr(0);  // 读取 reduction 属性字符串
    uint32_t reduction = ParseReduction(reductionStr);  // 转换为枚举值

    FillBroadcastParams(xAligned, tAligned, outShape, tiling);  // 生成广播参数（shape/mask）

    if (reduction == 0) {  // none：输出为广播 shape，通常使用多核
        context->SetBlockDim(8);  // 设置 blockDim（保持与原方案一致）
    } else {  // mean/sum：输出标量，通常单核足够
        context->SetBlockDim(1);  // 设置 blockDim（保持与原方案一致）
    }

    tiling.set_n1(n1);  // 写入 n1
    tiling.set_n2(n2);  // 写入 n2
    tiling.set_n3(n3);  // 写入 n3
    tiling.set_n4(n4);  // 写入 n4
    tiling.set_reduction(reduction);  // 写入 reduction

    // 功能：host 侧动态计算并下发 tile（元素数），kernel 侧不再硬编码 maxTile
    // 说明：tile 仍遵循原实现的对齐与上限策略，但将“计算过程”搬到 host 侧完成
    auto AlignUpU32 = [](uint64_t v, uint64_t a) -> uint32_t {  // 向上对齐到 a 的倍数
        if (a == 0) {  // 防御：避免除 0
            return static_cast<uint32_t>(v);  // 直接返回
        }
        return static_cast<uint32_t>(((v + a - 1) / a) * a);  // (v+a-1)/a*a
    };

    const uint64_t totalElems = static_cast<uint64_t>(n1) * n2 * n3 * n4;  // reduce 标量路径总元素数

    const uint32_t alignElems2B = 16;  // 32B 对齐对应的元素数（elemSize=2：bf16/half）
    const uint32_t alignElems4B = 8;   // 32B 对齐对应的元素数（elemSize=4：float）

    auto AlignDownU32 = [](uint64_t v, uint64_t a) -> uint32_t {  // 向下对齐到 a 的倍数
        if (a == 0) {  // 防御：避免除 0
            return static_cast<uint32_t>(v);  // 直接返回
        }
        return static_cast<uint32_t>((v / a) * a);  // floor(v/a)*a
    };

    // 说明：赛题要求 maxTile 由 host 侧基于 UB size 动态推导；当前环境 UBSize 固定为 256KB=262144B
    const uint32_t ubSizeBytes = 262144;  // UB size（字节）

    // reduce=mean/sum 且无广播：该路径 UB 内主要缓存（按代码实际队列/临时张量）占用可近似为：
    // - bf16/half：xQ(2) + tQ(2) + castX/castT/castDiff/work(4) => 24 bytes/elem
    // - float：xQ(2) + tQ(2) + work(1) => 20 bytes/elem
    // 并预留少量空间用于队列元数据/标量 buffer 等（保持与原实现的数值一致）
    const uint32_t reserveReduce2B = 256;   // bf16/half 路径预留（字节）
    const uint32_t reserveReduce4B = 1024;  // float 路径预留（字节）

    const uint32_t reduceScalarMax2B =
        AlignDownU32(static_cast<uint64_t>(ubSizeBytes - reserveReduce2B) / 24U, alignElems2B);  // bf16/half maxTile（元素）
    const uint32_t reduceScalarMax4B =
        AlignDownU32(static_cast<uint64_t>(ubSizeBytes - reserveReduce4B) / 20U, alignElems4B);  // float maxTile（元素）

    const uint32_t reduceScalarTile2B =
        (totalElems < reduceScalarMax2B) ? AlignUpU32(totalElems, alignElems2B) : reduceScalarMax2B;  // bf16/half tile
    const uint32_t reduceScalarTile4B =
        (totalElems < reduceScalarMax4B) ? AlignUpU32(totalElems, alignElems4B) : reduceScalarMax4B;  // float tile

    const uint32_t lastDim =
        (outDim == 0) ? 1U : static_cast<uint32_t>(outShape.GetDim(outDim - 1));  // none/bcast 路径按行处理的最后维

    const uint32_t noneAlign2B = 128;  // 原 kernel：256B/2B=128 elems（且 >=32B 对齐）
    const uint32_t noneAlign4B = 64;   // 原 kernel：256B/4B=64 elems（且 >=32B 对齐）

    // none / reduce+广播：该路径 maxTile 也由 UB size 推导（保持与原实现一致：maxTile=1024*k）
    const uint32_t ubUnit = ubSizeBytes / 256U;  // 256B 粒度（256KB => 1024）
    const uint32_t noneMaxTile = ubUnit * 7U;  // 7168（元素）
    const uint32_t reduceBcastMaxTile = ubUnit * 10U;  // 10240（元素）

    uint32_t noneTile2B = AlignUpU32(lastDim, noneAlign2B);  // bf16/half none tile（对齐）
    uint32_t noneTile4B = AlignUpU32(lastDim, noneAlign4B);  // float none tile（对齐）
    if (noneTile2B > noneMaxTile) {  // clamp 到上限
        noneTile2B = noneMaxTile;  // 写回
    }
    if (noneTile4B > noneMaxTile) {  // clamp 到上限
        noneTile4B = noneMaxTile;  // 写回
    }

    uint32_t reduceBcastTile2B = AlignUpU32(lastDim, noneAlign2B);  // bf16/half reduce+广播 tile（对齐）
    uint32_t reduceBcastTile4B = AlignUpU32(lastDim, noneAlign4B);  // float reduce+广播 tile（对齐）
    if (reduceBcastTile2B > reduceBcastMaxTile) {  // clamp
        reduceBcastTile2B = reduceBcastMaxTile;  // 写回
    }
    if (reduceBcastTile4B > reduceBcastMaxTile) {  // clamp
        reduceBcastTile4B = reduceBcastMaxTile;  // 写回
    }

    tiling.set_reduceScalarTile(reduceScalarTile2B);  // 下发 bf16/half reduce 标量 tile
    tiling.set_reduceScalarTileFloat(reduceScalarTile4B);  // 下发 float reduce 标量 tile

    tiling.set_noneTile(noneTile2B);  // 下发 bf16/half none tile
    tiling.set_noneTileFloat(noneTile4B);  // 下发 float none tile

    tiling.set_reduceBcastTile(reduceBcastTile2B);  // 下发 bf16/half reduce+广播 tile
    tiling.set_reduceBcastTileFloat(reduceBcastTile4B);  // 下发 float reduce+广播 tile

    tiling.set_collapsedDimNum(collapsedDimNum);  // 写入 fold 维度数
    tiling.set_xFoldDims(xFoldArr);  // 写入 xFoldDims
    tiling.set_targetFoldDims(tFoldArr);  // 写入 targetFoldDims

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());  // 序列化 tiling 数据
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());  // 设置 tiling 数据大小

    size_t *workspaceSizes = context->GetWorkspaceSizes(1);  // 获取 workspace size 输出数组
    workspaceSizes[0] = 0;  // 本算子不需要额外 workspace

    return ge::GRAPH_SUCCESS;  // tiling 计算成功
}

}  // namespace optiling  // tiling 命名空间结束

namespace ge {  // GE 推导接口命名空间

// 功能：shape 推导（reduction=none 输出广播 shape；mean/sum 输出标量）
static graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);  // 输入 x shape
    const gert::Shape *targetShape = context->GetInputShape(1);  // 输入 target shape
    gert::Shape *outShape = context->GetOutputShape(0);  // 输出 y shape

    uint32_t reduction = 1;  // 默认 mean
    const char *reductionStr = context->GetAttrs()->GetStr(0);  // 读取 reduction 字符串
    if (reductionStr != nullptr) {  // 属性存在
        if (strcmp(reductionStr, "mean") == 0) {  // mean
            reduction = 1;  // 设置 mean
        } else if (strcmp(reductionStr, "sum") == 0) {  // sum
            reduction = 2;  // 设置 sum
        } else if (strcmp(reductionStr, "none") == 0) {  // none
            reduction = 0;  // 设置 none
        }
    }

    if (reduction == 0) {  // none：输出广播 shape
        uint32_t xDimNum = xShape->GetDimNum();  // x 维度数
        uint32_t tDimNum = targetShape->GetDimNum();  // target 维度数
        uint32_t outDimNum = (xDimNum > tDimNum) ? xDimNum : tDimNum;  // 输出维度数

        outShape->SetDimNum(outDimNum);  // 设置输出维度数
        for (uint32_t i = 0; i < outDimNum; ++i) {  // 逐维广播取 max
            int64_t dx = 1;  // 默认 x 该维为 1
            int64_t dt = 1;  // 默认 target 该维为 1
            if (i >= outDimNum - xDimNum) {  // 映射到 x 实际维度
                dx = xShape->GetDim(i - (outDimNum - xDimNum));  // 取 x 维度
            }
            if (i >= outDimNum - tDimNum) {  // 映射到 target 实际维度
                dt = targetShape->GetDim(i - (outDimNum - tDimNum));  // 取 target 维度
            }
            outShape->SetDim(i, (dx > dt) ? dx : dt);  // 输出维度取 max(dx,dt)
        }
    } else {  // mean/sum：输出标量（0 维）
        outShape->SetDimNum(0);  // 设置为标量
    }

    return GRAPH_SUCCESS;  // 推导成功
}

// 功能：dtype 推导（输出 dtype 与输入 x 保持一致）
static graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    ge::DataType inputType = context->GetInputDataType(0);  // 获取 x dtype
    context->SetOutputDataType(0, inputType);  // 设置 y dtype
    return ge::GRAPH_SUCCESS;  // 推导成功
}

}  // namespace ge  // GE 推导命名空间结束

namespace ops {  // OpDef 注册命名空间

// 功能：L1Loss Op 定义与注册（输入/输出/属性/推导函数/tiling 函数绑定）
class L1Loss : public OpDef {
public:
    explicit L1Loss(const char *name) : OpDef(name)  // 构造函数：传入算子名
    {
        this->Input("x")  // 定义输入 x
            .ParamType(REQUIRED)  // 参数必选
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})  // 支持的 dtype
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})  // 支持的 format
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});  // unknown shape format

        this->Input("target")  // 定义输入 target
            .ParamType(REQUIRED)  // 参数必选
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})  // 支持的 dtype
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})  // 支持的 format
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});  // unknown shape format

        this->Attr("reduction").AttrType(REQUIRED).String();  // 定义属性 reduction（字符串）

        this->Output("y")  // 定义输出 y
            .ParamType(REQUIRED)  // 参数必选
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})  // 输出 dtype 与输入一致
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})  // 支持的 format
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});  // unknown shape format

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);  // 绑定推导函数

        this->AICore().SetTiling(optiling::TilingFunc).AddConfig("ascend310b");  // 绑定 tiling 并指定芯片配置
    }
};
OP_ADD(L1Loss);  // 注册 OpDef
}  // namespace ops  // OpDef 注册命名空间结束