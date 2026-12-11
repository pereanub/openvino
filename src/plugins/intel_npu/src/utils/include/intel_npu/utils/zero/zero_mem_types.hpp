// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>

namespace intel_npu {

/**
 * @brief What a level zero memory allocation is used for. It is only reported in the memory allocation logs.
 * @details input and output are the memory of a tensor of a network port. input_output is the memory of a tensor that
 * is bound to a port as both. file_backed is the memory filled with the data of a file, either imported from a
 * memory-mapped file or copied from the file; what the data is used for is not known. cpu_va is the memory of an
 * application CPU virtual address imported into the level zero context. shared_buf is the memory of a shared handle
 * (DMA-BUF on Linux, NT handle on Windows) imported into the level zero context. user_tensor is the memory of a tensor
 * provided by the user and imported into the level zero context; whether it is an input or an output is not known
 * there. weightless_input and weightless_output are the buffers that hold the inputs and the outputs of the init
 * schedules of a weightless graph. variable_state is the memory of a variable state of a network.
 */
enum class memory_purpose : uint8_t {
    unknown = 0,
    input,
    output,
    input_output,
    file_backed,
    cpu_va,
    shared_buf,
    user_tensor,
    weightless_input,
    weightless_output,
    variable_state
};

inline const char* memory_purpose_to_string(memory_purpose purpose) {
    switch (purpose) {
    case memory_purpose::input:
        return "input";
    case memory_purpose::output:
        return "output";
    case memory_purpose::input_output:
        return "input_output";
    case memory_purpose::file_backed:
        return "file_backed";
    case memory_purpose::cpu_va:
        return "cpu_va";
    case memory_purpose::shared_buf:
        return "shared_buf";
    case memory_purpose::user_tensor:
        return "user_tensor";
    case memory_purpose::weightless_input:
        return "weightless_input";
    case memory_purpose::weightless_output:
        return "weightless_output";
    case memory_purpose::variable_state:
        return "variable_state";
    default:
        return "unknown";
    }
}

}  // namespace intel_npu
