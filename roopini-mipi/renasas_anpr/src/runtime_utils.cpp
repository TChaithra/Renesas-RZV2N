#include "runtime_utils.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <tuple>

namespace anpr
{

float float16_to_float32(unsigned short half)
{
    const std::uint32_t value = half;
    const std::uint32_t sign = (value & 0x8000U) << 16U;
    int exponent = static_cast<int>((value >> 10U) & 0x1FU);
    std::uint32_t mantissa = value & 0x03FFU;
    std::uint32_t bits = 0;
    if (exponent == 0)
    {
        if (mantissa == 0)
        {
            bits = sign;
        }
        else
        {
            exponent = 1;
            while ((mantissa & 0x0400U) == 0)
            {
                mantissa <<= 1U;
                --exponent;
            }
            mantissa &= 0x03FFU;
            bits = sign | (static_cast<std::uint32_t>(exponent + 112) << 23U) |
                   (mantissa << 13U);
        }
    }
    else if (exponent == 31)
    {
        bits = sign | 0x7F800000U | (mantissa << 13U);
    }
    else
    {
        bits = sign | (static_cast<std::uint32_t>(exponent + 112) << 23U) |
               (mantissa << 13U);
    }
    float result = 0.0F;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

bool collect_output(MeraDrpRuntimeWrapper& runtime,
                    int output_index,
                    std::size_t expected_elements,
                    const std::string& model_name,
                    std::vector<float>& output)
{
    if (output_index < 0 || output_index >= runtime.GetNumOutput())
    {
        std::cerr << "[ERROR] " << model_name << " output index " << output_index
                  << " is unavailable.\n";
        return false;
    }
    const auto tensor = runtime.GetOutput(output_index);
    const InOutDataType type = std::get<0>(tensor);
    void* data = std::get<1>(tensor);
    const std::int64_t count = std::get<2>(tensor);
    if (data == nullptr || count != static_cast<std::int64_t>(expected_elements))
    {
        std::cerr << "[ERROR] " << model_name << " output has " << count
                  << " values; expected " << expected_elements << ".\n";
        return false;
    }

    output.resize(expected_elements);
    if (type == InOutDataType::FLOAT32)
    {
        const auto* source = static_cast<const float*>(data);
        std::copy(source, source + count, output.begin());
        return true;
    }
    if (type == InOutDataType::FLOAT16)
    {
        const auto* source = static_cast<const unsigned short*>(data);
        for (std::int64_t index = 0; index < count; ++index)
        {
            output[static_cast<std::size_t>(index)] = float16_to_float32(source[index]);
        }
        return true;
    }

    std::cerr << "[ERROR] " << model_name << " output must be FLOAT16 or FLOAT32.\n";
    return false;
}

}  // namespace anpr
