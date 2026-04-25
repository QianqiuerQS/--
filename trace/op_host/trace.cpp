#include "trace_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

const uint32_t BLOCK_DIM = 1;

constexpr uint32_t KEY_INTEGER = 0;
constexpr uint32_t KEY_FLOAT   = 1;

constexpr uint32_t DTYPE_FLOAT = 0;
constexpr uint32_t DTYPE_INT32 = 1;
constexpr uint32_t DTYPE_INT8  = 2;
constexpr uint32_t DTYPE_INT64 = 3;
constexpr uint32_t DTYPE_INT16 = 4;
constexpr uint32_t DTYPE_UINT8 = 5;

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    TraceTilingData tiling;
    
    const gert::StorageShape* x_shape = context->GetInputShape(0);
    if (x_shape == nullptr) return ge::GRAPH_FAILED;
    
    int64_t dim0 = x_shape->GetStorageShape().GetDim(0);
    int64_t dim1 = x_shape->GetStorageShape().GetDim(1);
    
    auto input_desc = context->GetInputDesc(0);
    auto x_type = input_desc->GetDataType();

    auto ascendc_platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ub_size;
    ascendc_platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
    
    // Reserve space for Output(32B) + Stack
    uint64_t available_ub = 262144 - 32;

    uint32_t tilingKey = KEY_INTEGER;
    uint32_t dtypeCode = DTYPE_INT32;
    uint32_t bytesPerElement = 0;

    // 核心策略：
    // 所有输入元素，无论大小，都在 UB 中 Pad 到 32 Bytes。
    // 这保证了 DataCopyPad 的 blockLen >= 32 (padding case) 或紧密排列后方便 Cast。
    // 对于 Integer，我们填充 0，然后把整个 32B Block Cast 为 Float 求和。
    
    if (x_type == ge::DT_FLOAT) {
        tilingKey = KEY_FLOAT;
        dtypeCode = DTYPE_FLOAT;
        // Input(32B Padded) + ReduceWork(32B Padded) = 64 Bytes
        bytesPerElement = 64;
    } else {
        tilingKey = KEY_INTEGER;
        // Input: 32 Bytes
        uint32_t inputSize = 32;
        uint32_t castOutFloatSize = 0;
        uint32_t midHalfSize = 0;
        
        switch(x_type) {
            case ge::DT_INT32:
                dtypeCode = DTYPE_INT32;
                // 32B Input (8 ints) -> Cast -> 32B Float
                castOutFloatSize = 32;
                break;
            case ge::DT_INT64:
                dtypeCode = DTYPE_INT64;
                // 32B Input (4 int64s) -> Cast -> 16B Float -> Align 32B
                castOutFloatSize = 32;
                break;
            case ge::DT_INT8:
                dtypeCode = DTYPE_INT8;
                // 32B Input (32 int8s) -> Half(64B) -> Float(128B)
                midHalfSize = 64;
                castOutFloatSize = 128;
                break;
            case ge::DT_UINT8:
                dtypeCode = DTYPE_UINT8;
                midHalfSize = 64;
                castOutFloatSize = 128;
                break;
            case ge::DT_INT16:
                dtypeCode = DTYPE_INT16;
                // 32B Input (16 int16s) -> Half(32B) -> Float(64B)
                midHalfSize = 32;
                castOutFloatSize = 64;
                break;
            default:
                dtypeCode = DTYPE_INT32;
                castOutFloatSize = 32;
                break;
        }
        
        // Total = Input + Mid + Float + Work(Float)
        bytesPerElement = inputSize + midHalfSize + castOutFloatSize + castOutFloatSize;
    }

    uint32_t maxElements = available_ub / bytesPerElement;

    if (maxElements > 4095) maxElements = 4095;
    // Align to 32
    if (maxElements > 32) maxElements = (maxElements / 32) * 32;
    if (maxElements == 0) maxElements = 32; 

    tiling.set_N1(dim0);
    tiling.set_N2(dim1);
    tiling.set_tilingKey(tilingKey);
    tiling.set_dtype(dtypeCode);
    tiling.set_maxTileElements(maxElements);

    context->SetBlockDim(BLOCK_DIM);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    gert::Shape* y_shape = context->GetOutputShape(0);
    y_shape->SetDimNum(0);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    const ge::DataType x_type = context->GetInputDataType(0);
    if (x_type == ge::DT_FLOAT) {
        context->SetOutputDataType(0, ge::DT_FLOAT);
    } else {
        context->SetOutputDataType(0, ge::DT_INT64);
    }
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class Trace : public OpDef {
public:
    explicit Trace(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_INT32, ge::DT_INT8, ge::DT_INT64, ge::DT_INT16, ge::DT_UINT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape);
        this->SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend310b");
    }
};

OP_ADD(Trace);
} // namespace ops