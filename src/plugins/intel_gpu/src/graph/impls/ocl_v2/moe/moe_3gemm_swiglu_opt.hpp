// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <utility>

#include "intel_gpu/primitives/activation.hpp"
#include "intel_gpu/primitives/eltwise.hpp"
#include "intel_gpu/primitives/moe_3gemm_fused_compressed.hpp"
#include "moe_3gemm_base.hpp"
#include "program_node.h"
#include "registry/implementation_manager.hpp"
#include "../utils/kernel_generator.hpp"

using namespace cldnn;  // TODO: Remove once namespaces are aligned
namespace ov::intel_gpu::ocl {

class MoE3GemmSwigluGgufTranscode : public KernelGenerator {
public:
    MoE3GemmSwigluGgufTranscode(MOE3GemmInputIndex weight_idx, bool is_shared)
        : KernelGenerator("moe_gguf_transcode"), m_weight_idx(weight_idx), m_is_shared(is_shared) {}

protected:
    [[nodiscard]] std::string get_entry_point(const RuntimeParams& params) const override;
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override;
    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override;
    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override;

private:
    MOE3GemmInputIndex m_weight_idx;
    bool m_is_shared;
};

struct moe_3gemm_swiglu_opt : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::moe::moe_3gemm_swiglu_opt")
    explicit moe_3gemm_swiglu_opt(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, std::move(vf)) {}
    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const RuntimeParams& params) const override;
    [[nodiscard]] bool validate_impl(const program_node& node) const override {
        static constexpr std::array supported_fmts = {
            format::bfyx,
        };

        // TODO(MOE): support more precision
        static constexpr std::array supported_types = {
            ov::element::f16,
        };

        const auto& in0_layout = node.get_input_layout(static_cast<size_t>(MOE3GemmInputIndex::HIDDEN_STATES));
        const auto& out_layout = node.get_output_layout(0);
        if (!one_of(in0_layout.format, supported_fmts) || !one_of(out_layout.format, supported_fmts)) {
            return false;
        }

        if (!one_of(in0_layout.data_type, supported_types) || !one_of(out_layout.data_type, supported_types)) {
            return false;
        }

        const auto desc = std::static_pointer_cast<const moe_3gemm_fused_compressed>(node.get_primitive());
        if (desc->_gguf_sg_weights) {
            const auto& config = desc->_config;
            if (config.expert_type != ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU ||
                config.activation_type != ov::op::internal::MOE::Activation_type::SWIGLU || config.num_shared_expert > 1 || desc->_otd.lru_expert_num != 0 ||
                desc->input.size() != (config.num_shared_expert == 1 ? 22 : 12) || config.num_expert == 0 || config.hidden_size == 0 ||
                config.inter_size == 0 || config.hidden_size % 256 != 0 || config.inter_size % 256 != 0 || config.top_k == 0 ||
                config.top_k > config.num_expert) {
                return false;
            }
            static constexpr std::array sg_types = {ov::element::gguf_q4_k, ov::element::gguf_q5_k, ov::element::gguf_q6_k};
            const auto gate_type = node.get_input_layout(3).data_type;
            if (node.get_input_layout(6).data_type != gate_type || node.get_input_layout(1).data_type != ov::element::f16 ||
                node.get_input_layout(2).data_type != ov::element::i32) {
                return false;
            }
            for (size_t index : {size_t{3}, size_t{6}, size_t{9}}) {
                const auto& weight = node.get_input_layout(index);
                const ov::Shape expected = index == 9 ? ov::Shape{config.num_expert, config.hidden_size, config.inter_size}
                                                      : ov::Shape{config.num_expert, config.inter_size, config.hidden_size};
                if (!node.get_dependency(index).is_constant() || !one_of(weight.data_type, sg_types) || weight.is_dynamic() || weight.get_shape() != expected ||
                    weight.format != format::bfyx || weight.data_padding != padding()) {
                    return false;
                }
            }
            if (config.num_shared_expert == 1) {
                for (size_t index : {size_t{12}, size_t{15}, size_t{18}}) {
                    const auto& weight = node.get_input_layout(index);
                    const ov::Shape expected =
                        index == 18 ? ov::Shape{config.hidden_size, config.inter_size} : ov::Shape{config.inter_size, config.hidden_size};
                    if (!node.get_dependency(index).is_constant() || weight.data_type != ov::element::gguf_q8_0 || weight.is_dynamic() ||
                        weight.get_shape() != expected || weight.format != format::bfyx || weight.data_padding != padding()) {
                        return false;
                    }
                }
                const auto& scalar = node.get_input_layout(21);
                if (!node.get_dependency(21).is_constant() || scalar.data_type != ov::element::f16 || scalar.is_dynamic() ||
                    scalar.count() != config.hidden_size || scalar.format != format::bfyx || scalar.data_padding != padding()) {
                    return false;
                }
            }
            return in0_layout.data_padding == padding() && out_layout.data_padding == padding();
        }

        using Idx = MOE3GemmInputIndex;
        const auto dt_of = [&](Idx idx) {
            return ov::element::Type(node.get_input_layout(static_cast<size_t>(idx)).data_type);
        };
        const auto is_signed = [](ov::element::Type dt) {
            return dt == ov::element::i4 || dt == ov::element::i8;
        };

        // Only support weight: u4, i4, u8, i8, u3 (u3 prefill runs on OneDNN grouped GEMM, and so does its decode where the
        // u3 batched GEMV doesn't apply)
        static constexpr std::array supported_wei_type = {
            ov::element::u4,
            ov::element::i4,
            ov::element::u8,
            ov::element::i8,
            ov::element::u3,
        };
        // Only support scale: f16
        static constexpr std::array supported_scale_type = {
            ov::element::f16,
        };
        // Only support zp: u4, i4, u8, i8 (skip check for symmetric quantization where ZP is element::dynamic placeholder)
        static constexpr std::array supported_zp_type = {
            ov::element::u4,  // asym-quant type
            ov::element::i4,  // sym-quant type
            ov::element::u8,  // asym-quant type
            ov::element::i8,  // sym-quant type
        };
        const auto& config = std::static_pointer_cast<const moe_3gemm_fused_compressed>(node.get_primitive())->_config;

        static constexpr std::array weights = {Idx::WEIGHT_0, Idx::WEIGHT_1, Idx::WEIGHT_2};
        static constexpr std::array scales = {Idx::SCALE_0, Idx::SCALE_1, Idx::SCALE_2};
        static constexpr std::array zps = {Idx::ZP_0, Idx::ZP_1, Idx::ZP_2};
        for (size_t i = 0; i < weights.size(); ++i) {
            const auto wei_dt = dt_of(weights[i]);
            if (!one_of(wei_dt, supported_wei_type) || !one_of(dt_of(scales[i]), supported_scale_type)) {
                return false;
            }
            // WEIGHT_IS_SIGNED is derived from WEIGHT_0 and applied to all three GEMMs.
            if (is_signed(wei_dt) != is_signed(dt_of(weights[0]))) {
                return false;
            }
            if (config.has_zp) {
                const auto zp_dt = dt_of(zps[i]);
                // The batched GEMV strides zp by the weight's bit width (MOE_EXPERT_ZP_BYTES), so they must match.
                // u3 never runs it (OneDNN grouped GEMM) and its zp is u8, so it is exempt.
                const bool zp_width_ok = wei_dt == ov::element::u3 || zp_dt.bitwidth() == wei_dt.bitwidth();
                if (!one_of(zp_dt, supported_zp_type) || !zp_width_ok) {
                    return false;
                }
            }
        }

        return true;
    }
};

}  // namespace ov::intel_gpu::ocl
