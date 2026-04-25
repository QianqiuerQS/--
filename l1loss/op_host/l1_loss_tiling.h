#ifndef L1_LOSS_TILING_H  // 头文件保护：避免重复包含
#define L1_LOSS_TILING_H  // 头文件保护：宏定义开始

#include "register/tilingdata_base.h"  // TilingData 基类与字段宏定义

namespace optiling {  // 命名空间：tiling 数据定义归属

// Tiling 数据结构：Host 侧生成并序列化，Kernel 侧反序列化读取
BEGIN_TILING_DATA_DEF(L1LossTilingData)
// 4D 折叠后维度：用于 reduce=mean/sum 且无广播的标量规约路径
TILING_DATA_FIELD_DEF(uint32_t, n1);  // 折叠维度 1
TILING_DATA_FIELD_DEF(uint32_t, n2);  // 折叠维度 2
TILING_DATA_FIELD_DEF(uint32_t, n3);  // 折叠维度 3
TILING_DATA_FIELD_DEF(uint32_t, n4);  // 折叠维度 4

// reduction 类型：0=none，1=mean，2=sum
TILING_DATA_FIELD_DEF(uint32_t, reduction);  // reduction 枚举值

// ===== tile 下发区（元素数）=====
// 目的：避免 kernel 内硬编码 maxTile/对齐逻辑，host 侧根据 shape 与 dtype 计算好 tile 并下发
TILING_DATA_FIELD_DEF(uint32_t, reduceScalarTile);       // reduce=mean/sum 且无广播：elemSize=2（bf16/half）时的 tile（元素数）
TILING_DATA_FIELD_DEF(uint32_t, reduceScalarTileFloat);  // reduce=mean/sum 且无广播：elemSize=4（float）时的 tile（元素数）

TILING_DATA_FIELD_DEF(uint32_t, noneTile);       // reduce=none：elemSize=2（bf16/half）时的 tile（元素数）
TILING_DATA_FIELD_DEF(uint32_t, noneTileFloat);  // reduce=none：elemSize=4（float）时的 tile（元素数）

TILING_DATA_FIELD_DEF(uint32_t, reduceBcastTile);       // reduce=mean/sum 且有广播：elemSize=2（bf16/half）时的 tile（元素数）
TILING_DATA_FIELD_DEF(uint32_t, reduceBcastTileFloat);  // reduce=mean/sum 且有广播：elemSize=4（float）时的 tile（元素数）

// 广播 axis folding 的折叠维度数量：用于 kernel 侧分支判定（含 bf16 特化）
TILING_DATA_FIELD_DEF(uint32_t, collapsedDimNum);  // fold 后轴数量（<=4 有效）

// 折叠后的 x/target 维度数组：仅保存前 4 个 fold 维度
TILING_DATA_FIELD_DEF_ARR(uint32_t, 4, xFoldDims);       // x 的 fold 维度（用于分支判定）
TILING_DATA_FIELD_DEF_ARR(uint32_t, 4, targetFoldDims);  // target 的 fold 维度（用于分支判定）

// 广播输出总元素数：用于广播路径的遍历
TILING_DATA_FIELD_DEF(uint32_t, totalLength);  // 输出总长度（元素个数）

// 广播对齐后的维度数（右对齐后）：<=20
TILING_DATA_FIELD_DEF(uint32_t, dim);  // 广播对齐后的维度数

// 广播输出 shape（右对齐后）：shape[i] 为输出维度大小
TILING_DATA_FIELD_DEF_ARR(uint32_t, 20, shape);  // 输出 shape

// 广播 mask：reduceX[i]==1 表示 x 在该维度广播（对应维度为 1）
TILING_DATA_FIELD_DEF_ARR(uint32_t, 20, reduceX);  // x 的广播掩码

// 广播 mask：reduceTarget[i]==1 表示 target 在该维度广播（对应维度为 1）
TILING_DATA_FIELD_DEF_ARR(uint32_t, 20, reduceTarget);  // target 的广播掩码
END_TILING_DATA_DEF;  // tiling 数据结构定义结束

// 注册 tiling 数据：将 Op 名称与 tiling 数据类型绑定
REGISTER_TILING_DATA_CLASS(L1Loss, L1LossTilingData)  // 框架注册入口

}  // namespace optiling  // 命名空间结束

#endif  // L1_LOSS_TILING_H  // 头文件保护：宏结束