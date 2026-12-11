#ifndef ANPR_RUNTIME_UTILS_H
#define ANPR_RUNTIME_UTILS_H

#include <cstddef>
#include <string>
#include <vector>

#include "drp-ai_tvm_v251/MeraDrpRuntimeWrapper.h"

namespace anpr
{

float float16_to_float32(unsigned short half);

bool collect_output(MeraDrpRuntimeWrapper& runtime,
                    int output_index,
                    std::size_t expected_elements,
                    const std::string& model_name,
                    std::vector<float>& output);

}  // namespace anpr

#endif  // ANPR_RUNTIME_UTILS_H
