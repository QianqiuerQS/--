#ifndef TRACE_TILING_H
#define TRACE_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(TraceTilingData)
    TILING_DATA_FIELD_DEF(uint32_t, N1);              // 矩阵行数
    TILING_DATA_FIELD_DEF(uint32_t, N2);              // 矩阵列数
    TILING_DATA_FIELD_DEF(uint32_t, maxTileElements); // 动态计算的 Tile 长度
    TILING_DATA_FIELD_DEF(uint32_t, tilingKey);       // 1: Float32, 0: Integer
    TILING_DATA_FIELD_DEF(uint32_t, dtype);           // 具体数据类型标识
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Trace, TraceTilingData)
}

#endif // TRACE_TILING_H