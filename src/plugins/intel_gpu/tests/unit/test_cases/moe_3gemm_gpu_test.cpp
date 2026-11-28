// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <cstdlib>
#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/fully_connected.hpp>
#include <intel_gpu/primitives/moe_3gemm_fused_compressed.hpp>
#include <intel_gpu/primitives/moe_router_fused.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/runtime/engine.hpp>
#include <intel_gpu/runtime/layout.hpp>
#include <intel_gpu/runtime/memory.hpp>
#include <iostream>
#include <numeric>

#include "../../common/random_generator.hpp"
#include "../test_utils/test_utils.h"
#include "common_test_utils/common_utils.hpp"
#include "moe_3gemm_fused_inst.h"
#include "moe_3gemm_test_data.h"
#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/core/model.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/openvino.hpp"
#include "plugin/transformations/repack_gguf_moe_weights.hpp"
#include "impls/ocl_v2/moe/moe_3gemm_swiglu_opt.hpp"
#include "kernel_base.h"
#include "primitive_inst.h"
#include <cstring>
#ifdef OV_GPU_GGUF_MOE_ORACLE_TESTS
#    include "cnpy.h"
#endif

using namespace cldnn;
using namespace ::tests;

// tokens, u4 weights, shared expert, offloaded expert slots (0: resident)
using moe_3gemm_offload_params = std::tuple<size_t, bool, bool, size_t>;

class moe_3gemm_offload_fallback : public ::testing::TestWithParam<moe_3gemm_offload_params> {
protected:
    static constexpr size_t hidden = 128;
    static constexpr size_t experts = 4;
    static constexpr size_t top_k = 2;
    std::filesystem::path weights_path;

    void TearDown() override {
        if (!weights_path.empty()) {
            std::error_code error;
            std::filesystem::remove(weights_path, error);
            EXPECT_FALSE(error) << error.message();
        }
    }

    // Distinct per expert so that a scale or zero point read for another expert changes the result
    static float routed_scale(size_t expert) {
        return static_cast<float>(ov::float16(0.01f * (1.0f + 0.25f * static_cast<float>(expert))));
    }
    static uint8_t routed_zp(size_t expert) {
        return static_cast<uint8_t>(expert % 2);
    }
    static uint8_t routed_weight(size_t expert, size_t projection) {
        return static_cast<uint8_t>(expert + projection + 1);
    }

    // Only the routed weights are streamed from the weights file (partially uploaded constants), scales and zero points stay resident
    topology build_topology(size_t tokens, bool is_u4, bool shared, size_t capacity) {
        auto& engine = get_test_engine();
        auto& stream = get_test_stream();
        const auto weight_type = is_u4 ? data_types::u4 : data_types::u8;
        topology topo;
        topo.add(input_layout("hidden", layout{ov::Shape{1, tokens, hidden}, data_types::f16, format::bfyx}));
        topo.add(input_layout("routing", layout{ov::Shape{1, tokens, top_k}, data_types::f16, format::bfyx}));
        topo.add(input_layout("indices", layout{ov::Shape{1, tokens, top_k}, data_types::i32, format::bfyx}));
        std::vector<input_info> inputs{input_info("hidden"), input_info("routing"), input_info("indices")};

        weights_path = std::filesystem::temp_directory_path() / (ov::test::utils::generateTestFilePrefix() + ".bin");
        std::ofstream file(weights_path, std::ios::binary);
        OPENVINO_ASSERT(file.is_open());
        std::vector<size_t> offsets(moe_3gemm_fused_compressed::serialized_weight_offset_count);
        size_t file_offset = 0;
        const auto pack = [is_u4](uint8_t value) {
            return is_u4 ? static_cast<uint8_t>(value | (value << 4)) : value;
        };
        for (size_t part = 0; part < (shared ? 2U : 1U); ++part) {
            const bool routed = part == 0;
            const size_t count = routed ? experts : 1;
            for (size_t projection = 0; projection < 3; ++projection) {
                for (size_t kind = 0; kind < 3; ++kind) {
                    const auto type = kind == 1 ? data_types::f16 : weight_type;
                    const ov::Shape shape = kind == 0 ? ov::Shape{count, hidden, 1, hidden} : ov::Shape{count, hidden, 1};
                    const layout full_layout{shape, type, format::bfyx};
                    auto full = engine.allocate_memory(full_layout);
                    if (kind == 1) {
                        std::vector<ov::float16> scales(count * hidden);
                        for (size_t e = 0; e < count; ++e) {
                            std::fill_n(scales.begin() + e * hidden, hidden, ov::float16(routed ? routed_scale(e) : 0.01f));
                        }
                        set_values(full, scales);
                    } else {
                        std::vector<uint8_t> bytes(full_layout.bytes_count(), 0);
                        const size_t expert_bytes = bytes.size() / count;
                        for (size_t e = 0; e < count; ++e) {
                            const uint8_t value = kind == 0 ? (routed ? routed_weight(e, projection) : 2) : (routed ? routed_zp(e) : 0);
                            std::fill_n(bytes.begin() + e * expert_bytes, expert_bytes, pack(value));
                        }
                        set_values(full, bytes);
                    }
                    stream.finish();
                    const std::string name = "weight_" + std::to_string(part) + "_" + std::to_string(projection) + "_" + std::to_string(kind);
                    if (routed && kind == 0 && capacity > 0) {
                        offsets[projection] = file_offset;
                        mem_lock<uint8_t, mem_lock_type::read> bytes(full, stream);
                        file.write(reinterpret_cast<const char*>(bytes.data()), full_layout.bytes_count());
                        OPENVINO_ASSERT(file.good());
                        file_offset += full_layout.bytes_count();
                        auto slot_shape = shape;
                        slot_shape[0] = capacity;
                        auto slot = engine.allocate_memory(layout{slot_shape, type, format::bfyx}, engine.get_preferred_memory_allocation_type(), false);
                        topo.add(data(name, engine.reinterpret_buffer(*slot, full_layout), true));
                    } else {
                        topo.add(data(name, full));
                    }
                    inputs.emplace_back(name);
                }
            }
        }
        file.close();
        OPENVINO_ASSERT(!file.fail());
        if (shared) {
            auto scalar = engine.allocate_memory(layout{ov::PartialShape{1, hidden}, data_types::f16, format::bfyx});
            set_values(scalar, std::vector<ov::float16>(hidden, ov::float16(0)));
            topo.add(data("shared_scalar", scalar));
            inputs.emplace_back("shared_scalar");
        }

        MOECompressed::Config config{};
        config.hidden_size = hidden;
        config.inter_size = hidden;
        config.num_expert = experts;
        config.top_k = top_k;
        config.group_size = hidden;
        config.num_shared_expert = shared ? 1 : 0;
        config.has_zp = true;
        config.out_type = data_types::f16;
        topo.add(moe_3gemm_fused_compressed("moe", inputs, config, offsets, weights_path, capacity));
        return topo;
    }

    static ExecutionConfig get_config() {
        auto config = get_test_default_config(get_test_engine());
        config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        return config;
    }

    // Runs `iterations` steps with experts {0, 1} or {2, 3}, so the slots are reloaded, and checks the outputs
    static void run_and_check(network& net, size_t tokens, bool shared, size_t iterations) {
        auto& engine = get_test_engine();
        auto& stream = net.get_stream();
        auto input = engine.allocate_memory(layout{ov::Shape{1, tokens, hidden}, data_types::f16, format::bfyx});
        auto routing = engine.allocate_memory(layout{ov::Shape{1, tokens, top_k}, data_types::f16, format::bfyx});
        auto indices = engine.allocate_memory(layout{ov::Shape{1, tokens, top_k}, data_types::i32, format::bfyx});
        net.set_input_data("hidden", input);
        net.set_input_data("routing", routing);
        net.set_input_data("indices", indices);
        for (size_t iteration = 0; iteration < iterations; ++iteration) {
            SCOPED_TRACE(iteration);
            const size_t first_expert = iteration % 2 == 1 ? 2 : 0;
            const ov::float16 x(0.1f * static_cast<float>(iteration % 3 + 1));
            set_values(input, std::vector<ov::float16>(tokens * hidden, x));
            std::vector<int32_t> ids(tokens * top_k);
            std::vector<ov::float16> routes(tokens * top_k);
            for (size_t t = 0; t < tokens; ++t) {
                ids[t * top_k] = static_cast<int32_t>(first_expert);
                ids[t * top_k + 1] = static_cast<int32_t>(first_expert + 1);
                routes[t * top_k] = ov::float16(0.25f);
                routes[t * top_k + 1] = ov::float16(0.75f);
            }
            set_values(indices, ids);
            set_values(routing, routes);
            stream.finish();
            const auto outputs = net.execute();
            auto output = outputs.at("moe").get_memory();
            mem_lock<ov::float16, mem_lock_type::read> result(output, stream);
            auto expert_output = [&](float gate_weight, float up_weight, float down_weight, float scale) {
                const float gate = hidden * static_cast<float>(x) * gate_weight * scale;
                const float up = hidden * static_cast<float>(x) * up_weight * scale;
                return hidden * (gate / (1.0f + std::exp(-gate))) * up * down_weight * scale;
            };
            auto routed_output = [&](size_t e) {
                const auto w = [&](size_t projection) {
                    return static_cast<float>(routed_weight(e, projection)) - static_cast<float>(routed_zp(e));
                };
                return expert_output(w(0), w(1), w(2), routed_scale(e));
            };
            float expected = 0.25f * routed_output(first_expert) + 0.75f * routed_output(first_expert + 1);
            if (shared) {
                expected += 0.5f * expert_output(2, 2, 2, static_cast<float>(ov::float16(0.01f)));
            }
            ASSERT_EQ(output->get_layout().count(), tokens * hidden);
            for (size_t i = 0; i < tokens * hidden; ++i) {
                ASSERT_NEAR(static_cast<float>(result[i]), expected, std::abs(expected) * 0.01f + 0.002f) << i;
            }
            mem_lock<ov::float16, mem_lock_type::read> routing_result(routing, stream);
            for (size_t i = 0; i < routes.size(); ++i) {
                EXPECT_EQ(routing_result[i], routes[i]);
            }
        }
    }
};

TEST_P(moe_3gemm_offload_fallback, one_slot_matches_reference) {
    const auto [tokens, is_u4, shared, capacity] = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }
    network net(engine, build_topology(tokens, is_u4, shared, capacity), get_config());
    const auto moe_inst = net.get_primitive("moe");
    std::vector<memory::ptr> constant_inputs;
    for (size_t i = 3; i < moe_inst->dependencies().size(); ++i) {
        constant_inputs.push_back(moe_inst->input_memory_ptr(i));
    }

    run_and_check(net, tokens, shared, 3);

    for (size_t i = 3; i < moe_inst->dependencies().size(); ++i) {
        EXPECT_EQ(moe_inst->input_memory_ptr(i), constant_inputs[i - 3]) << "input " << i << " was replaced";
    }
}

class moe_3gemm_offload_streams : public moe_3gemm_offload_fallback {};

// The expert slots are bound to the first network that executes; another network of the program fails explicitly
TEST_F(moe_3gemm_offload_streams, second_network_is_rejected) {
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }
    constexpr size_t tokens = 1;
    auto prog = program::build_program(engine, build_topology(tokens, false, false, 2), get_config());
    network first(prog, 0);
    network second(prog, 1);
    run_and_check(first, tokens, false, 2);
    OV_EXPECT_THROW(run_and_check(second, tokens, false, 1), ov::Exception, ::testing::HasSubstr("supports a single stream only"));
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_offload_fallback,
                         ::testing::Combine(::testing::Values(size_t{1}, size_t{2}, size_t{16}, size_t{33}),
                                            ::testing::Bool(),
                                            ::testing::Bool(),
                                            ::testing::Values(size_t{0}, size_t{1}, size_t{2})));

namespace {
class gguf_scoped_env_var {
public:
    gguf_scoped_env_var(const char* name, const char* value) : name(name) {
        if (const char* previous = std::getenv(name)) {
            had_previous = true;
            previous_value = previous;
        }
        set(value);
    }
    ~gguf_scoped_env_var() { set(had_previous ? previous_value.c_str() : nullptr); }
    gguf_scoped_env_var(const gguf_scoped_env_var&) = delete;
    gguf_scoped_env_var& operator=(const gguf_scoped_env_var&) = delete;

private:
    void set(const char* value) {
#ifdef _WIN32
        _putenv_s(name, value ? value : "");
#else
        if (value)
            ::setenv(name, value, 1);
        else
            ::unsetenv(name);
#endif
    }
    const char* name;
    std::string previous_value;
    bool had_previous = false;
};
}

static void test_gguf_sg_cpu_oracle(bool shared, bool transcode = false, bool requantized_reference = false, bool mixed_down = false, bool full_size = false) {
#ifndef OV_GPU_GGUF_MOE_ORACLE_TESTS
    GTEST_SKIP() << "GGUF MoE oracle requires OCL, oneDNN and the existing cnpy target";
#else
    auto& engine = get_test_engine();
    const size_t experts = full_size ? 256 : 2;
    const size_t hidden = full_size ? 2048 : 512;
    const size_t intermediate = full_size ? 512 : 256;
    const std::vector<size_t> selected_experts = full_size ? std::vector<size_t>{0, 1, 31, 64, 127, 128, 191, 255} : std::vector<size_t>{0, 1};
    const size_t top_k = selected_experts.size();
    if (full_size) {
        ASSERT_TRUE(shared && mixed_down && !transcode && !requantized_reference);
    }
    cnpy::NpyArray shared_bytes;
    cnpy::NpyArray shared_decoded;
    if (shared) {
        shared_bytes = cnpy::npy_load(std::string(GGUF_MOE_TEST_DATA_DIR) + "/q8_0_qbytes.npy");
        shared_decoded = cnpy::npy_load(std::string(GGUF_MOE_TEST_DATA_DIR) + "/q8_0_deq.npy");
        ASSERT_EQ(shared_bytes.word_size, 1u);
        ASSERT_EQ(shared_bytes.num_vals, 4 * 8 * 34);
        ASSERT_EQ(shared_decoded.word_size, sizeof(float));
        ASSERT_EQ(shared_decoded.num_vals, 4 * 256);
    }
    std::vector<ov::float16> scalar_weights(hidden);
    for (size_t column = 0; column < hidden; ++column)
        scalar_weights[column] = ov::float16(static_cast<float>(static_cast<int>(column * 5 % 11) - 5) * 16.f);
    for (const auto& format : std::vector<std::pair<std::string, ov::element::Type>>{{"q4_k", ov::element::gguf_q4_k},
                                                                                     {"q5_k", ov::element::gguf_q5_k},
                                                                                     {"q6_k", ov::element::gguf_q6_k}}) {
        if (mixed_down && format.second == ov::element::gguf_q4_k)
            continue;
        const auto bytes = cnpy::npy_load(std::string(GGUF_MOE_TEST_DATA_DIR) + "/" + format.first + "_qbytes.npy");
        const auto decoded = cnpy::npy_load(std::string(GGUF_MOE_TEST_DATA_DIR) + "/" + format.first + "_deq.npy");
        const size_t routed_block_bytes = format.second.block_byte_size();
        ASSERT_EQ(bytes.word_size, 1u);
        ASSERT_EQ(decoded.word_size, sizeof(float));
        ASSERT_EQ(bytes.num_vals, 4 * routed_block_bytes);
        ASSERT_EQ(decoded.num_vals, 4 * 256);
        const auto gate_type = mixed_down ? ov::element::Type(ov::element::gguf_q4_k) : format.second;
        const auto gate_bytes = mixed_down ? cnpy::npy_load(std::string(GGUF_MOE_TEST_DATA_DIR) + "/q4_k_qbytes.npy") : bytes;
        const auto gate_decoded = mixed_down ? cnpy::npy_load(std::string(GGUF_MOE_TEST_DATA_DIR) + "/q4_k_deq.npy") : decoded;
        ASSERT_EQ(gate_bytes.num_vals, 4 * gate_type.block_byte_size());
        ASSERT_EQ(gate_decoded.num_vals, 4 * 256);
        std::vector<std::vector<float>> reference_weights;
        std::vector<std::shared_ptr<ov::op::v0::Constant>> raw_weights;
        for (size_t projection = 0; projection < (shared ? 6 : 3); ++projection) {
            const bool shared_projection = projection >= 3;
            const size_t rows = projection % 3 == 2 ? hidden : intermediate;
            const size_t columns = projection % 3 == 2 ? intermediate : hidden;
            const size_t weight_experts = shared_projection ? 1 : experts;
            const auto type = shared_projection ? ov::element::gguf_q8_0 : projection == 2 ? format.second : gate_type;
            const size_t block_bytes = shared_projection ? 8 * 34 : type.block_byte_size();
            const auto& source_bytes = shared_projection ? shared_bytes : projection == 2 ? bytes : gate_bytes;
            const auto& source_decoded = shared_projection ? shared_decoded : projection == 2 ? decoded : gate_decoded;
            std::vector<uint8_t> block_templates(source_bytes.data<uint8_t>(), source_bytes.data<uint8_t>() + source_bytes.num_vals);
            std::vector<float> decoded_templates(source_decoded.data<float>(), source_decoded.data<float>() + source_decoded.num_vals);
            if (full_size && projection == 5) {
                for (size_t offset = 0; offset < block_templates.size(); offset += 34) {
                    ov::float16 scale;
                    std::memcpy(&scale, block_templates.data() + offset, sizeof(scale));
                    scale = ov::float16(static_cast<float>(scale) * 2.f);
                    std::memcpy(block_templates.data() + offset, &scale, sizeof(scale));
                }
                for (auto& value : decoded_templates)
                    value *= 2.f;
            }
            std::vector<uint8_t> payload(weight_experts * rows * (columns / 256) * block_bytes);
            std::vector<float> values((shared_projection ? 1 : top_k) * rows * columns);
            for (size_t expert = 0; expert < weight_experts; ++expert) {
                const auto active = std::find(selected_experts.begin(), selected_experts.end(), expert);
                for (size_t row = 0; row < rows; ++row) {
                    for (size_t block = 0; block < columns / 256; ++block) {
                        const size_t expert_pattern = full_size ? expert >> (2 * ((row + block + projection) % 4)) : expert;
                        const size_t source_row = (expert_pattern + row + projection + block) % 4;
                        std::memcpy(payload.data() + ((expert * rows + row) * (columns / 256) + block) * block_bytes,
                                    block_templates.data() + source_row * block_bytes,
                                    block_bytes);
                        if (active != selected_experts.end()) {
                            const size_t ref_expert = static_cast<size_t>(active - selected_experts.begin());
                            std::copy_n(decoded_templates.data() + source_row * 256, 256, values.begin() + (ref_expert * rows + row) * columns + block * 256);
                        }
                        if (transcode && expert == 0 && row == 0 && block == 0) {
                            std::fill_n(payload.begin(), block_bytes, uint8_t{0});
                            std::fill_n(values.begin(), 256, 0.f);
                        }
                    }
                }
            }
            const auto shape = shared_projection ? ov::Shape{rows, columns} : ov::Shape{experts, rows, columns};
            raw_weights.push_back(std::make_shared<ov::op::v0::Constant>(type, shape, payload.data()));
            reference_weights.push_back(std::move(values));
        }
        const auto raw_reference_weights = requantized_reference ? reference_weights : std::vector<std::vector<float>>{};
        if (requantized_reference) {
            for (size_t projection = 0; projection < reference_weights.size(); ++projection) {
                const int qmax = raw_weights[projection]->get_element_type() == ov::element::gguf_q4_k ? 7 : 127;
                auto& values = reference_weights[projection];
                for (size_t offset = 0; offset < values.size(); offset += 32) {
                    float amax = 0.f;
                    for (size_t column = 0; column < 32; ++column)
                        amax = std::max(amax, std::abs(static_cast<float>(ov::float16(values[offset + column]))));
                    const float scale = static_cast<float>(ov::float16(amax > 0.f ? amax / qmax : 1.f));
                    for (size_t column = 0; column < 32; ++column) {
                        const float value = static_cast<float>(ov::float16(values[offset + column]));
                        const float quantized = std::round(amax > 0.f ? value * (qmax / amax) : 0.f);
                        values[offset + column] = std::max(static_cast<float>(qmax == 7 ? -8 : -128),
                                                           std::min(static_cast<float>(qmax), quantized)) * scale;
                    }
                }
            }
        }
        for (size_t scenario = 0; scenario < 6; ++scenario) {
            if (full_size && scenario != 4)
                continue;
            const bool dynamic = scenario >= 4;
            const bool cached = scenario == 2 || scenario == 3 || scenario == 5;
            const size_t compile_tokens = scenario % 2 == 0 ? 1 : 33;
            SCOPED_TRACE(format.first + " scenario=" + std::to_string(scenario));
            auto hidden_node = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, compile_tokens, hidden});
            auto routing_node = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1, compile_tokens, top_k});
            auto indices_node = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1, compile_tokens, top_k});
            auto absent = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{experts, 0, 1}, {});
            ov::OutputVector inputs{hidden_node, routing_node, indices_node};
            for (const auto& weight : raw_weights) {
                inputs.insert(inputs.end(), {weight, absent, absent});
            }
            if (shared)
                inputs.push_back(std::make_shared<ov::op::v0::Constant>(ov::element::f16, ov::Shape{1, hidden}, scalar_weights.data()));
            MOECompressed::Config config{};
            config.expert_type = ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU;
            config.activation_type = ov::op::internal::MOE::Activation_type::SWIGLU;
            config.hidden_size = hidden;
            config.inter_size = intermediate;
            config.num_expert = experts;
            config.num_shared_expert = shared ? 1 : 0;
            config.top_k = top_k;
            config.group_size = std::numeric_limits<size_t>::max();
            config.has_zp = true;
            config.out_type = ov::element::f16;
            auto moe = std::make_shared<MOECompressed>(inputs, config);
            auto model = std::make_shared<ov::Model>(ov::OutputVector{moe}, ov::ParameterVector{hidden_node, routing_node, indices_node});
            ov::pass::Manager passes;
            passes.register_pass<ov::intel_gpu::RepackGGUFMoEWeights>();
            passes.run_passes(model);
            const bool public_api = !transcode && (scenario == 0 || scenario == 4);
            ov::Core core;
            ov::CompiledModel compiled;
            ov::InferRequest request;
            if (public_api) {
                if (dynamic) {
                    hidden_node->set_partial_shape(ov::PartialShape{1, -1, hidden});
                    routing_node->set_partial_shape(ov::PartialShape{1, -1, top_k});
                    indices_node->set_partial_shape(ov::PartialShape{1, -1, top_k});
                    model->validate_nodes_and_infer_types();
                } else {
                    for (size_t index : shared ? std::vector<size_t>{6, 12, 15, 18} : std::vector<size_t>{6}) {
                        auto weight = moe->get_input_node_shared_ptr(index);
                        weight->get_rt_info().erase("intel_gpu_gguf_moe_weights_sg");
                        try {
                            core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f16));
                            FAIL() << "Public factory admitted a partial SG group at input " << index;
                        } catch (const std::exception& error) {
                            EXPECT_NE(std::string(error.what()).find("complete GGUF SG weight group"), std::string::npos) << error.what();
                        }
                        weight->get_rt_info()["intel_gpu_gguf_moe_weights_sg"] = true;
                    }
                }
                compiled = core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f16), ov::enable_profiling(true));
                request = compiled.create_infer_request();
            }
            topology graph;
            const ov::Dimension token_dimension = dynamic ? ov::Dimension::dynamic() : ov::Dimension(compile_tokens);
            graph.add(input_layout("hidden", {ov::PartialShape{1, token_dimension, hidden}, data_types::f16, format::bfyx}));
            graph.add(input_layout("routing", {ov::PartialShape{1, token_dimension, top_k}, data_types::f16, format::bfyx}));
            graph.add(input_layout("indices", {ov::PartialShape{1, token_dimension, top_k}, data_types::i32, format::bfyx}));
            auto placeholder = engine.allocate_memory({ov::PartialShape{1}, data_types::f16, format::bfyx});
            set_values(placeholder, std::vector<ov::float16>{1.f});
            graph.add(data("absent", placeholder));
            std::vector<input_info> primitive_inputs{input_info("hidden"), input_info("routing"), input_info("indices")};
            for (size_t projection = 0; projection < raw_weights.size(); ++projection) {
                const auto packed = ov::as_type_ptr<ov::op::v0::Constant>(moe->get_input_node_shared_ptr(3 + projection * 3));
                ASSERT_TRUE(packed->get_rt_info().count("intel_gpu_gguf_moe_weights_sg"));
                auto memory = engine.allocate_memory({ov::PartialShape(packed->get_shape()), packed->get_element_type(), format::bfyx});
                {
                    mem_lock<uint8_t, mem_lock_type::write> lock(memory, get_test_stream());
                    std::memcpy(lock.data(), packed->get_data_ptr(), packed->get_byte_size());
                }
                const std::string id = "weight" + std::to_string(projection);
                graph.add(data(id, memory));
                primitive_inputs.insert(primitive_inputs.end(), {input_info(id), input_info("absent"), input_info("absent")});
            }
            if (shared) {
                auto scalar = engine.allocate_memory({ov::PartialShape{1, hidden}, data_types::f16, format::bfyx});
                set_values(scalar, scalar_weights);
                graph.add(data("scalar", scalar));
                primitive_inputs.push_back(input_info("scalar"));
            }
            graph.add(moe_3gemm_fused_compressed("moe", primitive_inputs, config, {}, {}, 0, true));
            auto net_config = get_test_default_config(engine);
            net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
            auto network = get_network(engine, graph, net_config, get_test_stream_ptr(), cached);
            auto& net = *network;
            if (transcode) {
                auto& stream = get_test_stream();
                auto& cache = net.get_program()->get_kernels_cache();
                for (size_t projection = 0; projection < raw_weights.size(); ++projection) {
                    const size_t weight_index = 3 + projection * 3;
                    const bool shared_projection = projection >= 3;
                    const auto& shape = raw_weights[projection]->get_shape();
                    const size_t weight_experts = shared_projection ? 1 : experts;
                    const size_t rows = shape[shape.size() - 2];
                    const size_t columns = shape.back();
                    const bool to_i4 = raw_weights[projection]->get_element_type() == ov::element::gguf_q4_k;
                    const int qmax = to_i4 ? 7 : 127;
                    const size_t weight_bytes = weight_experts * rows * columns / (to_i4 ? 2 : 1);
                    const size_t scale_count = weight_experts * (columns / 32) * rows;
                    std::vector<uint8_t> expected_weights(weight_bytes, 0);
                    std::vector<uint8_t> boundary_weights(weight_bytes, 0);
                    std::vector<ov::float16> expected_scales(scale_count);
                    for (size_t expert = 0; expert < weight_experts; ++expert) {
                        for (size_t row = 0; row < rows; ++row) {
                            for (size_t group = 0; group < columns / 32; ++group) {
                                const size_t offset = (expert * rows + row) * columns + group * 32;
                                float amax = 0.f;
                                for (size_t column = 0; column < 32; ++column)
                                    amax = std::max(amax, std::abs(static_cast<float>(ov::float16(reference_weights[projection][offset + column]))));
                                expected_scales[(expert * (columns / 32) + group) * rows + row] =
                                    ov::float16(amax > 0.f ? amax / qmax : 1.f);
                                for (size_t column = 0; column < 32; ++column) {
                                    const float value = static_cast<float>(ov::float16(reference_weights[projection][offset + column]));
                                    const float scaled = amax > 0.f ? value * (qmax / amax) : 0.f;
                                    const int quantized = std::max(to_i4 ? -8 : -128,
                                                                  std::min(qmax, static_cast<int>(std::round(scaled))));
                                    const bool at_boundary = std::abs(std::abs(scaled) - (std::floor(std::abs(scaled)) + 0.5f)) <=
                                                             2.f * std::numeric_limits<float>::epsilon() * std::abs(scaled);
                                    const int toward_zero = static_cast<int>(scaled);
                                    const int boundary_quantized = at_boundary
                                                                       ? (quantized == toward_zero ? toward_zero + (scaled < 0.f ? -1 : 1) : toward_zero)
                                                                       : quantized;
                                    if (to_i4) {
                                        expected_weights[(offset + column) / 2] |= static_cast<uint8_t>((quantized & 15) << ((column % 2) * 4));
                                        boundary_weights[(offset + column) / 2] |= static_cast<uint8_t>((boundary_quantized & 15) << ((column % 2) * 4));
                                    } else {
                                        expected_weights[offset + column] = static_cast<uint8_t>(quantized);
                                        boundary_weights[offset + column] = static_cast<uint8_t>(boundary_quantized);
                                    }
                                }
                            }
                        }
                    }
                    std::vector<uint8_t> first_weights;
                    std::vector<ov::float16> first_scales;
                    size_t boundary_choices = 0;
                    for (bool sg_layout : {false, true}) {
                        SCOPED_TRACE("projection=" + std::to_string(projection) + (sg_layout ? " SG" : " raw"));
                        const auto weight = sg_layout ? ov::as_type_ptr<ov::op::v0::Constant>(moe->get_input_node_shared_ptr(weight_index))
                                                      : raw_weights[projection];
                        auto input = engine.allocate_memory({ov::PartialShape(shape), weight->get_element_type(), format::bfyx});
                        {
                            mem_lock<uint8_t, mem_lock_type::write> lock(input, stream);
                            std::memcpy(lock.data(), weight->get_data_ptr(), weight->get_byte_size());
                        }
                        auto output = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(weight_bytes + 64)}, data_types::u8, format::bfyx});
                        auto scales = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(scale_count + 32)}, data_types::f16, format::bfyx});
                        auto params = *net.get_primitive("moe")->get_impl_params();
                        params.desc = std::make_shared<moe_3gemm_fused_compressed>("transcode_" + std::to_string(projection),
                                                                                 primitive_inputs,
                                                                                 config,
                                                                                 std::vector<uint64_t>{},
                                                                                 std::filesystem::path{},
                                                                                 0,
                                                                                 sg_layout);
                        ov::intel_gpu::ocl::MoE3GemmSwigluGgufTranscode generator(
                            static_cast<ov::intel_gpu::ocl::MOE3GemmInputIndex>(weight_index), shared_projection);
                        if (!shared_projection) {
                            auto overflow_params = params;
                            overflow_params.input_layouts[weight_index] =
                                layout(ov::Shape{std::numeric_limits<uint32_t>::max(), rows, columns}, weight->get_element_type(), format::bfyx);
                            EXPECT_THROW(static_cast<void>(generator.get_kernel_data(overflow_params)), ov::Exception);
                        }
                        auto kd = generator.get_kernel_data(params);
                        cache.add_kernels_source(params, {kd.code}, false);
                        cache.build_all();
                        auto kernels = cache.get_kernels(params);
                        const auto selected = std::find_if(kernels.begin(), kernels.end(), [&](const auto& kernel) {
                            return kernel->get_id() == kd.code->entry_point;
                        });
                        ASSERT_NE(selected, kernels.end()) << kd.code->entry_point;
                        kernel_arguments_desc desc;
                        desc.arguments = {{argument_desc::Types::INPUT, 0}, {argument_desc::Types::OUTPUT, 0}, {argument_desc::Types::OUTPUT, 1}};
                        desc.workGroups.global = {rows, columns / weight->get_element_type().block_elem_count(), weight_experts};
                        desc.workGroups.local = {16, 1, 1};
                        kernel_arguments_data args;
                        args.inputs = {input};
                        args.outputs = {output, scales};
                        for (size_t repetition = 0; repetition < 2; ++repetition) {
                            output->fill(stream, 0xa5);
                            scales->fill(stream, 0xa5);
                            stream.set_arguments(**selected, desc, args);
                            stream.enqueue_kernel(**selected, desc, args, {}, true)->wait();
                            mem_lock<uint8_t, mem_lock_type::read> actual_weights(output, stream);
                            mem_lock<ov::float16, mem_lock_type::read> actual_scales(scales, stream);
                            for (size_t index = 0; index < weight_bytes; ++index) {
                                if (to_i4) {
                                    for (uint8_t mask : {uint8_t{15}, uint8_t{240}})
                                        ASSERT_TRUE((actual_weights[index] & mask) == (expected_weights[index] & mask) ||
                                                    (actual_weights[index] & mask) == (boundary_weights[index] & mask))
                                            << "weight byte " << index;
                                } else {
                                    ASSERT_TRUE(actual_weights[index] == expected_weights[index] || actual_weights[index] == boundary_weights[index])
                                        << "weight byte " << index << ": actual=" << static_cast<int>(actual_weights[index])
                                        << " expected=" << static_cast<int>(expected_weights[index]);
                                }
                                boundary_choices += actual_weights[index] != expected_weights[index];
                            }
                            for (size_t index = 0; index < scale_count; ++index)
                                ASSERT_EQ(actual_scales[index], expected_scales[index]) << "scale " << index;
                            if (first_weights.empty()) {
                                first_weights.assign(actual_weights.data(), actual_weights.data() + weight_bytes);
                                first_scales.assign(actual_scales.data(), actual_scales.data() + scale_count);
                            } else {
                                for (size_t index = 0; index < weight_bytes; ++index)
                                    ASSERT_EQ(actual_weights[index], first_weights[index]) << "raw/SG/repeat weight byte " << index;
                                for (size_t index = 0; index < scale_count; ++index)
                                    ASSERT_EQ(actual_scales[index], first_scales[index]) << "raw/SG/repeat scale " << index;
                            }
                            for (size_t index = weight_bytes; index < weight_bytes + 64; ++index)
                                ASSERT_EQ(actual_weights[index], 0xa5) << "weight overrun " << index;
                            const auto* scale_bytes = reinterpret_cast<const uint8_t*>(actual_scales.data());
                            for (size_t index = scale_count * sizeof(ov::float16); index < (scale_count + 32) * sizeof(ov::float16); ++index)
                                ASSERT_EQ(scale_bytes[index], 0xa5) << "scale overrun " << index;
                        }
                    }
                    testing::Test::RecordProperty(format.first + "_projection_" + std::to_string(projection) + "_round_boundary_choices",
                                                  std::to_string(boundary_choices));
                }
                break;
            }
            const std::vector<size_t> token_counts = dynamic ? std::vector<size_t>{1, 33, 1, 1, 33, 32} : std::vector<size_t>{compile_tokens, compile_tokens};
            for (size_t iteration = 0; iteration < token_counts.size(); ++iteration) {
                const size_t tokens = token_counts[iteration];
                const std::string case_id = format.first + "_" + std::to_string(scenario) + "_" + std::to_string(iteration);
                SCOPED_TRACE(case_id);
                auto activation = engine.allocate_memory({ov::PartialShape{1, tokens, hidden}, data_types::f16, format::bfyx});
                auto routing = engine.allocate_memory({ov::PartialShape{1, tokens, top_k}, data_types::f16, format::bfyx});
                auto indices = engine.allocate_memory({ov::PartialShape{1, tokens, top_k}, data_types::i32, format::bfyx});
                std::vector<ov::float16> activation_values(tokens * hidden);
                std::vector<ov::float16> routing_values(tokens * top_k);
                std::vector<int32_t> index_values(tokens * top_k);
                for (size_t token = 0; token < tokens; ++token) {
                    for (size_t column = 0; column < hidden; ++column)
                        activation_values[token * hidden + column] =
                            ov::float16(static_cast<float>(static_cast<int>((column * 7 + token + iteration % 2) % 17) - 8) / 1024.f);
                    for (size_t slot = 0; slot < top_k; ++slot) {
                        routing_values[token * top_k + slot] = ov::float16(full_size ? static_cast<float>(slot + 1) / 36.f : (slot == 0 ? 0.25f : 0.75f));
                        index_values[token * top_k + slot] = static_cast<int32_t>(selected_experts[(token + slot + (full_size ? iteration : 0)) % top_k]);
                    }
                }
                set_values(activation, activation_values);
                set_values(routing, routing_values);
                set_values(indices, index_values);
                net.set_input_data("hidden", activation);
                net.set_input_data("routing", routing);
                net.set_input_data("indices", indices);
                ov::Tensor public_output;
                if (public_api) {
                    ov::Tensor public_hidden(ov::element::f16, ov::Shape{1, tokens, hidden});
                    ov::Tensor public_routing(ov::element::f16, ov::Shape{1, tokens, top_k});
                    ov::Tensor public_indices(ov::element::i32, ov::Shape{1, tokens, top_k});
                    std::memcpy(public_hidden.data(), activation_values.data(), activation_values.size() * sizeof(ov::float16));
                    std::memcpy(public_routing.data(), routing_values.data(), routing_values.size() * sizeof(ov::float16));
                    std::memcpy(public_indices.data(), index_values.data(), index_values.size() * sizeof(int32_t));
                    request.set_input_tensor(0, public_hidden);
                    request.set_input_tensor(1, public_routing);
                    request.set_input_tensor(2, public_indices);
                    request.infer();
                    public_output = request.get_output_tensor();
                    ASSERT_EQ(public_output.get_shape(), (ov::Shape{1, tokens, hidden}));
                }
                auto outputs = net.execute();
                auto result = outputs.at("moe").get_memory();
                mem_lock<ov::float16, mem_lock_type::read> actual(result, get_test_stream());
                const auto primitive = net.get_primitive("moe");
                const auto executed = primitive->get_impl()->get_kernels_dump_info(*primitive->get_impl_params()).get_entries();
                const auto* transcode_env = std::getenv("OV_GPU_GGUF_MOE_PREFILL_TRANSCODE");
                const bool transcode_prefill = tokens > 32 && engine.get_device_info().arch >= gpu_arch::xe2 &&
                                               transcode_env && std::atol(transcode_env) != 0;
                if (transcode_prefill) {
                    EXPECT_NE(executed.find("moe_gguf_transcode"), std::string::npos);
                    EXPECT_EQ(executed.find("gate_up_sg"), std::string::npos);
                    EXPECT_EQ(executed.find("down_merge_sg"), std::string::npos);
                } else {
                    EXPECT_NE(executed.find("gate_up_sg"), std::string::npos);
                    EXPECT_NE(executed.find("down_merge_sg"), std::string::npos);
                    if (shared) {
                        EXPECT_NE(executed.find("shared_gate_scalar_q8_0"), std::string::npos);
                        EXPECT_NE(executed.find("shared_gate_up_q8_0"), std::string::npos);
                        EXPECT_NE(executed.find("shared_down_merge_q8_0"), std::string::npos);
                    }
                }
                EXPECT_EQ(executed.find("moe_3gemm_swiglu_mlp"), std::string::npos);
                ::testing::Test::RecordProperty("executed_" + case_id, executed);
                const auto& evaluation_weights = requantized_reference && !transcode_prefill ? raw_reference_weights : reference_weights;
                double error_energy = 0;
                double reference_energy = 0;
                double max_abs_error = 0;
                double public_error_energy = 0;
                double shared_energy = 0;
                for (size_t token = 0; token < tokens; ++token) {
                    std::vector<float> expected(hidden, 0.f);
                    for (size_t slot = 0; slot < top_k; ++slot) {
                        const auto expert_id = static_cast<size_t>(index_values[token * top_k + slot]);
                        const size_t expert = static_cast<size_t>(std::find(selected_experts.begin(), selected_experts.end(), expert_id) - selected_experts.begin());
                        ASSERT_LT(expert, top_k);
                        std::vector<float> intermediate_values(intermediate);
                        for (size_t row = 0; row < intermediate; ++row) {
                            float gate = 0;
                            float up = 0;
                            for (size_t column = 0; column < hidden; ++column) {
                                const float input = static_cast<float>(activation_values[token * hidden + column]);
                                gate += input * evaluation_weights[0][(expert * intermediate + row) * hidden + column];
                                up += input * evaluation_weights[1][(expert * intermediate + row) * hidden + column];
                            }
                            intermediate_values[row] = up * gate / (1.f + std::exp(-gate));
                        }
                        for (size_t row = 0; row < hidden; ++row) {
                            float down = 0;
                            for (size_t column = 0; column < intermediate; ++column)
                                down += intermediate_values[column] * evaluation_weights[2][(expert * hidden + row) * intermediate + column];
                            expected[row] += down * static_cast<float>(routing_values[token * top_k + slot]);
                        }
                    }
                    if (shared) {
                        float scalar = 0;
                        std::vector<float> shared_values(intermediate);
                        for (size_t column = 0; column < hidden; ++column)
                            scalar += static_cast<float>(activation_values[token * hidden + column]) * static_cast<float>(scalar_weights[column]);
                        scalar = 1.f / (1.f + std::exp(-scalar));
                        for (size_t row = 0; row < intermediate; ++row) {
                            float gate = 0;
                            float up = 0;
                            for (size_t column = 0; column < hidden; ++column) {
                                const float input = static_cast<float>(activation_values[token * hidden + column]);
                                gate += input * evaluation_weights[3][row * hidden + column];
                                up += input * evaluation_weights[4][row * hidden + column];
                            }
                            shared_values[row] = up * gate / (1.f + std::exp(-gate));
                        }
                        for (size_t row = 0; row < hidden; ++row) {
                            float down = 0;
                            for (size_t column = 0; column < intermediate; ++column)
                                down += shared_values[column] * evaluation_weights[5][row * intermediate + column];
                            const float contribution = down * scalar;
                            expected[row] += contribution;
                            shared_energy += contribution * contribution;
                        }
                    }
                    for (size_t row = 0; row < hidden; ++row) {
                        const float output = static_cast<float>(actual[token * hidden + row]);
                        ASSERT_TRUE(std::isfinite(output));
                        ASSERT_NEAR(output, expected[row], 0.1f);
                        max_abs_error = std::max(max_abs_error, static_cast<double>(std::abs(output - expected[row])));
                        error_energy += (output - expected[row]) * (output - expected[row]);
                        reference_energy += expected[row] * expected[row];
                        if (public_api) {
                            const float public_value = static_cast<float>(public_output.data<ov::float16>()[token * hidden + row]);
                            ASSERT_TRUE(std::isfinite(public_value));
                            ASSERT_NEAR(public_value, expected[row], 0.1f);
                            public_error_energy += (public_value - expected[row]) * (public_value - expected[row]);
                        }
                    }
                }
                ASSERT_GT(reference_energy, 0.01);
                EXPECT_LT(error_energy / reference_energy, 1e-3);
                if (shared) {
                    EXPECT_GT(shared_energy / reference_energy, 0.01);
                    ::testing::Test::RecordProperty("shared_energy_ratio_" + case_id, std::to_string(shared_energy / reference_energy));
                }
                ::testing::Test::RecordProperty("nmse_" + case_id, std::to_string(error_energy / reference_energy));
                ::testing::Test::RecordProperty("max_abs_" + case_id, std::to_string(max_abs_error));
                if (public_api) {
                    EXPECT_LT(public_error_energy / reference_energy, 1e-3);
                    ::testing::Test::RecordProperty("public_nmse_" + case_id, std::to_string(public_error_energy / reference_energy));
                }
            }
        }
    }
#endif
}

TEST(moe_3gemm_gpu, gguf_sg_cpu_oracle) {
    test_gguf_sg_cpu_oracle(false);
}

TEST(moe_3gemm_gpu, gguf_transcode_cpu_oracle) {
    test_gguf_sg_cpu_oracle(false, true);
}

TEST(moe_3gemm_gpu, gguf_transcode_shared_cpu_oracle) {
    test_gguf_sg_cpu_oracle(true, true);
}

TEST(moe_3gemm_gpu, gguf_transcode_prefill_requantized_cpu_oracle) {
    gguf_scoped_env_var sg("OV_GPU_GGUF_MOE_SG", "1");
    gguf_scoped_env_var transcode("OV_GPU_GGUF_MOE_PREFILL_TRANSCODE", "1");
    test_gguf_sg_cpu_oracle(false, false, true, true);
}

TEST(moe_3gemm_gpu, gguf_transcode_shared_prefill_requantized_cpu_oracle) {
    gguf_scoped_env_var sg("OV_GPU_GGUF_MOE_SG", "1");
    gguf_scoped_env_var transcode("OV_GPU_GGUF_MOE_PREFILL_TRANSCODE", "1");
    test_gguf_sg_cpu_oracle(true, false, true, true);
}

TEST(moe_3gemm_gpu, gguf_sg_shared_cpu_oracle) {
    test_gguf_sg_cpu_oracle(true);
}

TEST(moe_3gemm_gpu, gguf_sg_mixed_down_cpu_oracle) {
    test_gguf_sg_cpu_oracle(false, false, false, true);
}

TEST(moe_3gemm_gpu, gguf_sg_shared_mixed_down_cpu_oracle) {
    test_gguf_sg_cpu_oracle(true, false, false, true);
}

TEST(moe_3gemm_gpu, DISABLED_gguf_sg_35b_top8_layer) {
    gguf_scoped_env_var sg("OV_GPU_GGUF_MOE_SG", "1");
    gguf_scoped_env_var transcode("OV_GPU_GGUF_MOE_PREFILL_TRANSCODE", "0");
    test_gguf_sg_cpu_oracle(true, false, false, true, true);
}

TEST(moe_3gemm_gpu, gguf_sg_rejects_invalid_groups) {
#ifndef OV_GPU_GGUF_MOE_ORACLE_TESTS
    GTEST_SKIP() << "GGUF MoE requires OCL and oneDNN build support";
#else
    auto& engine = get_test_engine();
    const std::vector<std::string> weight_failures{"type", "rows", "columns", "parameter", "padding", "format"};
    const std::vector<std::string> group_failures{"raw", "shared", "offload", "activation", "routing", "indices", "input_padding", "mixed_gate_up"};
    const std::vector<std::string>
        shared_failures{"scalar_type", "scalar_size", "scalar_parameter", "scalar_padding", "scalar_format", "shared_count", "shared_inputs"};
    for (size_t scenario = 0; scenario < 51; ++scenario) {
        const bool shared_case = scenario >= 26;
        const bool weight_failure = scenario < 18 || (scenario >= 26 && scenario < 44);
        const size_t projection = scenario < 18 ? scenario / 6 : scenario < 44 && shared_case ? 3 + (scenario - 26) / 6 : 6;
        const std::string failure = scenario < 18    ? weight_failures[scenario % 6]
                                    : !shared_case   ? group_failures[scenario - 18]
                                    : weight_failure ? weight_failures[(scenario - 26) % 6]
                                                     : shared_failures[scenario - 44];
        SCOPED_TRACE(failure + " projection=" + std::to_string(projection));
        MOECompressed::Config config{};
        config.expert_type = ov::op::internal::MOE::Expert_type::GEMM3_SWIGLU;
        config.activation_type = failure == "activation" ? ov::op::internal::MOE::Activation_type::GEGLU_TANH : ov::op::internal::MOE::Activation_type::SWIGLU;
        config.hidden_size = 256;
        config.inter_size = 256;
        config.num_expert = 2;
        config.top_k = 2;
        config.group_size = 256;
        config.out_type = data_types::f16;
        config.num_shared_expert = failure == "shared_count" ? 2 : shared_case || failure == "shared" ? 1 : 0;
        topology graph;
        auto input = layout(ov::PartialShape{1, 1, 256}, data_types::f16, format::bfyx);
        if (failure == "input_padding")
            input.data_padding = padding({0, 0, 0, 0}, {0, 0, 0, 1});
        graph.add(input_layout("hidden", input));
        graph.add(input_layout("routing", {ov::PartialShape{1, 1, 2}, failure == "routing" ? data_types::f32 : data_types::f16, format::bfyx}));
        graph.add(input_layout("indices", {ov::PartialShape{1, 1, 2}, failure == "indices" ? data_types::i64 : data_types::i32, format::bfyx}));
        auto placeholder = engine.allocate_memory({ov::PartialShape{1}, data_types::f16, format::bfyx});
        graph.add(data("absent", placeholder));
        std::vector<input_info> inputs{input_info("hidden"), input_info("routing"), input_info("indices")};
        for (size_t index = 0; index < (shared_case ? 6 : 3); ++index) {
            const bool changed = index == projection;
            const auto type = changed && failure == "type"               ? (index >= 3 ? ov::element::gguf_q4_k : ov::element::gguf_q8_0)
                              : index >= 3                               ? ov::element::gguf_q8_0
                              : failure == "mixed_gate_up" && index == 1 ? ov::element::gguf_q5_k
                                                                         : ov::element::gguf_q4_k;
            const int64_t rows = changed && failure == "rows" ? 272 : 256;
            const int64_t columns = changed && failure == "columns" ? 512 : 256;
            const auto shape = index >= 3 ? ov::PartialShape{rows, columns} : ov::PartialShape{2, rows, columns};
            auto weight_layout = layout(shape, type, changed && failure == "format" ? format::byxf : format::bfyx);
            if (changed && failure == "padding")
                weight_layout.data_padding = padding({0, 0, 0, 0}, {0, 0, 0, 1});
            const auto id = "weight" + std::to_string(index);
            if (changed && failure == "parameter") {
                graph.add(input_layout(id, weight_layout));
            } else {
                auto memory = engine.allocate_memory(weight_layout);
                graph.add(data(id, memory));
            }
            inputs.insert(inputs.end(), {input_info(id), input_info("absent"), input_info("absent")});
        }
        if (shared_case && failure != "shared_inputs") {
            auto scalar_layout = layout(ov::PartialShape{1, failure == "scalar_size" ? 512 : 256},
                                        failure == "scalar_type" ? data_types::f32 : data_types::f16,
                                        failure == "scalar_format" ? format::byxf : format::bfyx);
            if (failure == "scalar_padding")
                scalar_layout.data_padding = padding({0, 0, 0, 0}, {0, 0, 0, 1});
            if (failure == "scalar_parameter") {
                graph.add(input_layout("scalar", scalar_layout));
            } else {
                graph.add(data("scalar", engine.allocate_memory(scalar_layout)));
            }
            inputs.push_back(input_info("scalar"));
        } else if (!shared_case && config.num_shared_expert) {
            inputs.insert(inputs.end(), 10, input_info("absent"));
        }
        graph.add(moe_3gemm_fused_compressed("moe", inputs, config, {}, {}, failure == "offload" ? 1 : 0, failure != "raw"));
        auto net_config = get_test_default_config(engine);
        net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
        try {
            network net(engine, graph, net_config);
            FAIL() << "Invalid SG group was admitted";
        } catch (const std::exception& error) {
            const std::string message = error.what();
            EXPECT_TRUE(message.find("Failed to select implementation") != std::string::npos ||
                        message.find("No layout format available for moe") != std::string::npos)
                << message;
        }
    }
#endif
}

struct Moe3GemmConfig {
    size_t batch_size;
    size_t seq_len;
    size_t hidden_size;
    size_t inter_size;
    size_t num_experts;
    size_t top_k;
    size_t group_size;
    bool is_u4;
    bool is_signed = false;
    bool has_shared_expert = false;
};

struct Moe3GemmReference {
    Moe3GemmConfig config;
    tests::random_generator& rg;

    Moe3GemmReference(Moe3GemmConfig config, tests::random_generator& rg) : config(config), rg(rg) {}

    std::vector<uint8_t> pack(const std::vector<uint8_t>& unpacked) {
        if (!config.is_u4)
            return unpacked;

        std::vector<uint8_t> packed;
        packed.reserve((unpacked.size() + 1) / 2);
        for (size_t i = 0; i < unpacked.size(); i += 2) {
            uint8_t val1 = unpacked[i] & 0xF;
            uint8_t val2 = (i + 1 < unpacked.size()) ? (unpacked[i + 1] & 0xF) : 0;
            packed.push_back(val1 | (val2 << 4));
        }
        return packed;
    }

    std::tuple<std::vector<uint8_t>, std::vector<ov::float16>, std::vector<uint8_t>> quantize(const std::vector<float>& data,
                                                                                              size_t expert_num,
                                                                                              size_t rows,
                                                                                              size_t cols,
                                                                                              size_t group_size) {
        std::vector<uint8_t> q_data(expert_num * rows * cols);
        std::vector<ov::float16> scales;
        std::vector<uint8_t> zps;

        size_t num_groups_per_row = rows / group_size;
        size_t num_groups = cols * num_groups_per_row;
        float max_range = config.is_u4 ? 7.0f : 255.0f;
        float zp_max_range = config.is_u4 ? 127.0f : 255.0f;

        scales.resize(expert_num * num_groups);
        zps.resize(expert_num * num_groups);

        for (size_t e = 0; e < expert_num; ++e) {
            size_t offset = e * rows * cols;
            for (size_t c = 0; c < cols; ++c) {
                for (size_t g = 0; g < num_groups_per_row; ++g) {
                    float min_val = std::numeric_limits<float>::max();
                    float max_val = std::numeric_limits<float>::lowest();

                    size_t group_start = g * group_size;
                    for (size_t i = 0; i < group_size; ++i) {
                        float val = data[offset + (group_start + i) * cols + c];
                        if (val < min_val)
                            min_val = val;
                        if (val > max_val)
                            max_val = val;
                    }

                    float scale = (max_val - min_val) / max_range;
                    if (scale < 1e-5f)
                        scale = 1e-5f;
                    float zp = -min_val / scale;

                    uint8_t zp_val = static_cast<uint8_t>(std::round(std::max(0.0f, std::min(zp_max_range, zp))));

                    // Scales: [expert_num, num_groups_per_row, cols](Row-Major)
                    scales[e * num_groups + g * cols + c] = static_cast<ov::float16>(scale);
                    // ZPs: [expert_num, num_groups_per_row, cols](Row-Major)
                    zps[e * num_groups + g * cols + c] = zp_val;

                    for (size_t i = 0; i < group_size; ++i) {
                        float val = data[offset + (group_start + i) * cols + c];
                        float q_val = val / scale + zp_val;
                        uint8_t q = static_cast<uint8_t>(std::round(std::max(0.0f, std::min(max_range, q_val))));

                        // Store at [expert_num, cols, row] (Cols-Major)
                        size_t r = group_start + i;
                        q_data[offset + c * rows + r] = q;
                    }
                }
            }
        }
        return {q_data, scales, zps};
    }

    // Quantized-then-dequantized weights differ from the original ones by ~7% RMS for u4 (~0.3% for u8),
    // enough to exceed the tolerance on its own.
    std::vector<float> dequantize(const std::vector<uint8_t>& q_data,
                                  const std::vector<ov::float16>& scales,
                                  const std::vector<uint8_t>& zps,
                                  size_t expert_num,
                                  size_t rows,
                                  size_t cols,
                                  size_t group_size) {
        std::vector<float> out(expert_num * rows * cols);
        size_t num_groups_per_row = rows / group_size;
        size_t num_groups = cols * num_groups_per_row;
        for (size_t e = 0; e < expert_num; ++e) {
            size_t offset = e * rows * cols;
            for (size_t c = 0; c < cols; ++c) {
                for (size_t r = 0; r < rows; ++r) {
                    size_t g = r / group_size;
                    float s = static_cast<float>(scales[e * num_groups + g * cols + c]);
                    float z = static_cast<float>(zps[e * num_groups + g * cols + c]);
                    out[offset + r * cols + c] = (static_cast<float>(q_data[offset + c * rows + r]) - z) * s;
                }
            }
        }
        return out;
    }

    std::tuple<std::vector<uint8_t>, std::vector<ov::float16>> quantize_symmetric(const std::vector<float>& data,
                                                                                  size_t expert_num,
                                                                                  size_t rows,
                                                                                  size_t cols,
                                                                                  size_t group_size) {
        std::vector<uint8_t> q_data(expert_num * rows * cols);
        std::vector<ov::float16> scales;

        size_t num_groups_per_row = rows / group_size;
        size_t num_groups = cols * num_groups_per_row;
        int max_range = config.is_u4 ? 7 : 127;
        int min_range = config.is_u4 ? -8 : -128;

        scales.resize(expert_num * num_groups);

        for (size_t e = 0; e < expert_num; ++e) {
            size_t offset = e * rows * cols;
            for (size_t c = 0; c < cols; ++c) {
                for (size_t g = 0; g < num_groups_per_row; ++g) {
                    float max_abs = 0.0f;
                    size_t group_start = g * group_size;

                    for (size_t i = 0; i < group_size; ++i) {
                        float val = std::abs(data[offset + (group_start + i) * cols + c]);
                        if (val > max_abs)
                            max_abs = val;
                    }

                    float scale = max_abs / static_cast<float>(max_range);
                    if (scale < 1e-5f)
                        scale = 1e-5f;

                    // Scales: [expert_num, num_groups_per_row, cols](Row-Major)
                    scales[e * num_groups + g * cols + c] = static_cast<ov::float16>(scale);

                    for (size_t i = 0; i < group_size; ++i) {
                        float val = data[offset + (group_start + i) * cols + c];
                        float q_val = val / scale;
                        int q = static_cast<int>(std::round(std::max(static_cast<float>(min_range), std::min(static_cast<float>(max_range), q_val))));

                        // Store at [expert_num, cols, row] (Cols-Major) as two's complement
                        size_t r = group_start + i;
                        q_data[offset + c * rows + r] = static_cast<uint8_t>(static_cast<int8_t>(q));
                    }
                }
            }
        }
        return {q_data, scales};
    }

    std::vector<ov::float16> run_reference_softmax(const std::vector<ov::float16>& hidden_states,
                                                   const std::vector<ov::float16>& routing_weights,
                                                   const std::vector<float>& w0_data,
                                                   const std::vector<float>& w1_data,
                                                   const std::vector<float>& w2_data,
                                                   const std::vector<float>& s_gate_data = {},
                                                   const std::vector<float>& s_up_data = {},
                                                   const std::vector<float>& s_down_data = {},
                                                   const std::vector<float>& s_gate_scalar_data = {}) {
        size_t batch_size = config.batch_size;
        size_t seq_len = config.seq_len;
        size_t hidden_size = config.hidden_size;
        size_t inter_size = config.inter_size;
        size_t num_experts = config.num_experts;
        size_t top_k = config.top_k;

        std::vector<ov::float16> output(batch_size * seq_len * hidden_size, 0);

        for (size_t b = 0; b < batch_size; ++b) {
            for (size_t s = 0; s < seq_len; ++s) {
                // Do softmax for routing weights
                std::vector<float> logits(num_experts);
                float max_val = std::numeric_limits<float>::lowest();
                for (size_t e = 0; e < num_experts; ++e) {
                    logits[e] = static_cast<float>(routing_weights[b * seq_len * num_experts + s * num_experts + e]);
                    if (logits[e] > max_val)
                        max_val = logits[e];
                }

                float sum_exp = 0.0f;
                for (size_t e = 0; e < num_experts; ++e) {
                    logits[e] = std::exp(logits[e] - max_val);
                    sum_exp += logits[e];
                }

                // Get routing weights and top-k
                std::vector<std::pair<float, size_t>> expert_weights;
                for (size_t e = 0; e < num_experts; ++e) {
                    expert_weights.push_back({logits[e] / sum_exp, e});
                }
                // Sort descending
                std::partial_sort(expert_weights.begin(),
                                  expert_weights.begin() + top_k,
                                  expert_weights.end(),
                                  [](const std::pair<float, size_t>& a, const std::pair<float, size_t>& b) {
                                      return a.first > b.first;
                                  });

                // Normalize top-k weights
                float sum_weights = 0.0f;
                for (size_t k = 0; k < top_k; ++k)
                    sum_weights += expert_weights[k].first;

                std::vector<std::pair<float, size_t>> top_k_normalized(top_k);
                for (size_t k = 0; k < top_k; ++k)
                    top_k_normalized[k] = {expert_weights[k].first / sum_weights, expert_weights[k].second};
                apply_top_k_experts(b, s, hidden_states, w0_data, w1_data, w2_data, top_k_normalized, output);

                // Shared Expert
                if (config.has_shared_expert) {
                    std::vector<float> shared_gate(inter_size);
                    std::vector<float> shared_up(inter_size);
                    float shared_scalar_gate = 0.0f;

                    // Compute scalar gate
                    for (size_t j = 0; j < hidden_size; ++j) {
                        float x = static_cast<float>(hidden_states[b * seq_len * hidden_size + s * hidden_size + j]);
                        shared_scalar_gate += x * s_gate_scalar_data[j];
                    }
                    shared_scalar_gate = 1.0f / (1.0f + std::exp(-shared_scalar_gate));

                    // Compute gate and up
                    for (size_t i = 0; i < inter_size; ++i) {
                        float gate_val = 0.0f;
                        float up_val = 0.0f;
                        for (size_t j = 0; j < hidden_size; ++j) {
                            float x_val = static_cast<float>(hidden_states[b * seq_len * hidden_size + s * hidden_size + j]);
                            gate_val += x_val * s_gate_data[j * inter_size + i];
                            up_val += x_val * s_up_data[j * inter_size + i];
                        }
                        shared_gate[i] = gate_val;
                        shared_up[i] = up_val;
                    }

                    std::vector<float> shared_act(inter_size);
                    for (size_t i = 0; i < inter_size; ++i) {
                        float silu = shared_gate[i] / (1.0f + std::exp(-shared_gate[i]));
                        shared_act[i] = silu * shared_up[i];
                    }

                    // Compute out = act @ s_down * scalar_gate
                    for (size_t j = 0; j < hidden_size; ++j) {
                        float out_val = 0.0f;
                        for (size_t i = 0; i < inter_size; ++i) {
                            out_val += shared_act[i] * s_down_data[i * hidden_size + j];
                        }
                        output[b * seq_len * hidden_size + s * hidden_size + j] += static_cast<ov::float16>(out_val * shared_scalar_gate);
                    }
                }
            }
        }
        return output;
    }

    std::vector<ov::float16> run_reference_sigmoid(const std::vector<ov::float16>& hidden_states,
                                                   const std::vector<ov::float16>& routing_logits,
                                                   const std::vector<ov::float16>& routing_bias,
                                                   ov::float16 epsilon,
                                                   const std::vector<float>& w0_data,
                                                   const std::vector<float>& w1_data,
                                                   const std::vector<float>& w2_data) {
        size_t batch_size = config.batch_size;
        size_t seq_len = config.seq_len;
        size_t num_experts = config.num_experts;
        size_t top_k = config.top_k;

        std::vector<ov::float16> output(batch_size * seq_len * config.hidden_size, 0);

        for (size_t b = 0; b < batch_size; ++b) {
            for (size_t s = 0; s < seq_len; ++s) {
                // Apply sigmoid to logits
                std::vector<float> sigmoid_scores(num_experts);
                for (size_t e = 0; e < num_experts; ++e) {
                    float logit = static_cast<float>(routing_logits[b * seq_len * num_experts + s * num_experts + e]);
                    sigmoid_scores[e] = 1.0f / (1.0f + std::exp(-logit));
                }

                // Add bias and select top-k by (sigmoid + bias)
                std::vector<std::pair<float, size_t>> expert_weights;
                for (size_t e = 0; e < num_experts; ++e) {
                    float score = sigmoid_scores[e] + static_cast<float>(routing_bias[e]);
                    expert_weights.push_back({score, e});
                }
                std::partial_sort(expert_weights.begin(),
                                  expert_weights.begin() + top_k,
                                  expert_weights.end(),
                                  [](const std::pair<float, size_t>& a, const std::pair<float, size_t>& b) {
                                      return a.first > b.first;
                                  });

                // Gather sigmoid scores at top-k indices and normalize
                float sum_weights = 0.0f;
                for (size_t k = 0; k < top_k; ++k)
                    sum_weights += sigmoid_scores[expert_weights[k].second];
                sum_weights += static_cast<float>(epsilon);

                std::vector<std::pair<float, size_t>> top_k_normalized(top_k);
                for (size_t k = 0; k < top_k; ++k)
                    top_k_normalized[k] = {sigmoid_scores[expert_weights[k].second] / sum_weights, expert_weights[k].second};
                apply_top_k_experts(b, s, hidden_states, w0_data, w1_data, w2_data, top_k_normalized, output);
            }
        }
        return output;
    }

private:
    void apply_top_k_experts(size_t b,
                             size_t s,
                             const std::vector<ov::float16>& hidden_states,
                             const std::vector<float>& w0_data,
                             const std::vector<float>& w1_data,
                             const std::vector<float>& w2_data,
                             const std::vector<std::pair<float, size_t>>& top_k_normalized,
                             std::vector<ov::float16>& output) {
        const size_t hidden_size = config.hidden_size;
        const size_t inter_size = config.inter_size;

        for (const auto& [weight, expert_idx] : top_k_normalized) {
            std::vector<float> gate(inter_size);
            std::vector<float> up(inter_size);

            // Compute gate and up
            for (size_t i = 0; i < inter_size; ++i) {
                float gate_val = 0.0f;
                float up_val = 0.0f;
                for (size_t j = 0; j < hidden_size; ++j) {
                    float x_val = static_cast<float>(hidden_states[b * config.seq_len * hidden_size + s * hidden_size + j]);

                    // w0_data is Row-Major: [num_experts, hidden_size, inter_size]
                    size_t w0_cols = inter_size;
                    size_t w0_r = expert_idx * hidden_size + j;
                    float w0_val = w0_data[w0_r * w0_cols + i];
                    gate_val += x_val * w0_val;

                    // w1_data is Row-Major: [num_experts, hidden_size, inter_size]
                    size_t w1_cols = inter_size;
                    size_t w1_r = expert_idx * hidden_size + j;
                    float w1_val = w1_data[w1_r * w1_cols + i];
                    up_val += x_val * w1_val;
                }
                gate[i] = gate_val;
                up[i] = up_val;
            }

            // SwiGLU
            std::vector<float> act(inter_size);
            for (size_t i = 0; i < inter_size; ++i) {
                float silu = gate[i] / (1.0f + std::exp(-gate[i]));
                act[i] = silu * up[i];
            }

            // Compute out = act @ w2
            for (size_t j = 0; j < hidden_size; ++j) {
                float out_val = 0.0f;
                for (size_t i = 0; i < inter_size; ++i) {
                    // w2_data is Row-Major: [num_experts, inter_size, hidden_size]
                    size_t w2_cols = hidden_size;
                    size_t w2_r = expert_idx * inter_size + i;
                    float w2_val = w2_data[w2_r * w2_cols + j];
                    out_val += act[i] * w2_val;
                }
                output[b * config.seq_len * hidden_size + s * hidden_size + j] += static_cast<ov::float16>(out_val * weight);
            }
        }
    }
};

struct Moe3GemmTestParams {
    size_t seq_len;
    bool is_u4;
    size_t hidden_size;
    size_t inter_size;
    size_t num_experts;
    size_t top_k;
    size_t group_size;
    bool is_signed = false;
    size_t lru_expert_num = 0;        // > 0: expert weights are offloaded to disk (OFFLOAD_RATIO path)
    bool micro_gemm_prefill = false;  // true: prefill uses the micro-GEMM path (grouped GEMM off)
    size_t routed_experts = 0;        // > 0: tokens are routed only to the first routed_experts experts
    size_t executions = 1;            // > 1: execute() again on new inputs of the same shape
};

class moe_3gemm_compressed_gpu_random : public ::testing::TestWithParam<std::tuple<cldnn::MoERouterFused::RoutingType, Moe3GemmTestParams>> {};

TEST_P(moe_3gemm_compressed_gpu_random, moe_accuracy_test_random) {
    const auto& [routing_type, param] = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }
    if (param.micro_gemm_prefill && engine.get_device_info().arch < gpu_arch::xe2) {
        GTEST_SKIP() << "Micro-GEMM prefill needs Xe2 or newer";
    }

    tests::random_generator rg(GET_SUITE_NAME);
    Moe3GemmConfig config;
    config.batch_size = 1;
    config.seq_len = param.seq_len;
    config.hidden_size = param.hidden_size;
    config.inter_size = param.inter_size;
    config.num_experts = param.num_experts;
    config.top_k = param.top_k;
    config.group_size = param.group_size;
    config.is_u4 = param.is_u4;

    Moe3GemmReference ref(config, rg);

    // Generate random data
    auto hidden_states = rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.hidden_size, -1.0f, 1.0f, 1000);
    auto routing_weights = rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.num_experts, 0.0f, 1.0f, 1000);
    // Experts after the first routed_experts get a logit below every random one, so top-k never selects them.
    const size_t routed_experts = param.routed_experts;
    auto restrict_routing = [&](std::vector<ov::float16>& logits) {
        if (routed_experts == 0) {
            return;
        }
        for (size_t t = 0; t < config.batch_size * config.seq_len; ++t) {
            for (size_t e = routed_experts; e < config.num_experts; ++e) {
                logits[t * config.num_experts + e] = ov::float16(-1.0f);
            }
        }
    };
    restrict_routing(routing_weights);

    auto w0_data = rg.generate_random_1d<float>(config.num_experts * config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto w1_data = rg.generate_random_1d<float>(config.num_experts * config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto w2_data = rg.generate_random_1d<float>(config.num_experts * config.inter_size * config.hidden_size, -1.0f, 0.0f, 1000);
    for (size_t i = 0; i < config.num_experts * config.hidden_size * config.inter_size; ++i) {
        w0_data[i] /= 7.0f;
        w1_data[i] /= 11.0f;
        w2_data[i] /= 7.0f;
    }
    auto [w0_q, w0_scale, w0_zp] = ref.quantize(w0_data, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto [w1_q, w1_scale, w1_zp] = ref.quantize(w1_data, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto [w2_q, w2_scale, w2_zp] = ref.quantize(w2_data, config.num_experts, config.inter_size, config.hidden_size, config.group_size);

    auto w0_qdq = ref.dequantize(w0_q, w0_scale, w0_zp, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto w1_qdq = ref.dequantize(w1_q, w1_scale, w1_zp, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto w2_qdq = ref.dequantize(w2_q, w2_scale, w2_zp, config.num_experts, config.inter_size, config.hidden_size, config.group_size);

    auto w0_q_packed = ref.pack(w0_q);
    auto w0_zp_packed = ref.pack(w0_zp);
    auto w1_q_packed = ref.pack(w1_q);
    auto w1_zp_packed = ref.pack(w1_zp);
    auto w2_q_packed = ref.pack(w2_q);
    auto w2_zp_packed = ref.pack(w2_zp);

    // Create tensors
    auto create_weight_tensor = [&](const std::vector<uint8_t>& values, int64_t b, int64_t f, int64_t y, int64_t x) {
        auto dt = config.is_u4 ? data_types::u4 : data_types::u8;
        auto mem = engine.allocate_memory({dt, format::bfyx, {b, f, y, x}});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };


    auto create_f16_tensor = [&](const std::vector<ov::float16>& values, int64_t b, int64_t f, int64_t y, int64_t x) {
        auto mem = engine.allocate_memory({data_types::f16, format::bfyx, {b, f, y, x}});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    auto create_f16_tensor_3d = [&](const std::vector<ov::float16>& values, int64_t d0, int64_t d1, int64_t d2) {
        auto mem = engine.allocate_memory(layout{ov::PartialShape{d0, d1, d2}, data_types::f16, format::bfyx});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    auto hidden_states_mem = create_f16_tensor_3d(hidden_states, config.batch_size, config.seq_len, config.hidden_size);
    auto routing_weights_mem = create_f16_tensor_3d(routing_weights, config.batch_size, config.seq_len, config.num_experts);
    auto routing_bias_data = rg.generate_random_1d<ov::float16>(config.num_experts, -0.5f, 0.5f, 1000);
    auto routing_bias_mem = create_f16_tensor(routing_bias_data, 1, 1, 1, config.num_experts);
    ov::float16 routing_eps_val = ov::float16(1e-6f);

    size_t group_num = config.hidden_size / config.group_size;
    size_t group_num2 = config.inter_size / config.group_size;

    // Logical [E, ofm, G]; physical [E, G, ofm] via byfx for G>1, plain bfyx for per-channel.
    auto make_scale = [&](const std::vector<ov::float16>& v, int64_t E, int64_t ofm, int64_t G) {
        auto fmt = G > 1 ? format::byfx : format::bfyx;
        auto shape = G > 1 ? ov::PartialShape{E, ofm, G, 1} : ov::PartialShape{E, ofm, 1};
        auto mem = engine.allocate_memory(layout{shape, data_types::f16, fmt});
        set_values(mem, v);
        get_test_stream().finish();
        return mem;
    };
    auto make_zp = [&](const std::vector<uint8_t>& v, int64_t E, int64_t ofm, int64_t G) {
        auto dt = config.is_u4 ? data_types::u4 : data_types::u8;
        auto fmt = G > 1 ? format::byfx : format::bfyx;
        auto shape = G > 1 ? ov::PartialShape{E, ofm, G, 1} : ov::PartialShape{E, ofm, 1};
        auto mem = engine.allocate_memory(layout{shape, dt, fmt});
        set_values(mem, v);
        get_test_stream().finish();
        return mem;
    };

    auto w0_weight_mem = create_weight_tensor(w0_q_packed, config.num_experts, config.inter_size, config.group_size, group_num);
    auto w0_scale_mem = make_scale(w0_scale, config.num_experts, config.inter_size, group_num);
    auto w0_zp_mem = make_zp(w0_zp_packed, config.num_experts, config.inter_size, group_num);

    auto w1_weight_mem = create_weight_tensor(w1_q_packed, config.num_experts, config.inter_size, config.group_size, group_num);
    auto w1_scale_mem = make_scale(w1_scale, config.num_experts, config.inter_size, group_num);
    auto w1_zp_mem = make_zp(w1_zp_packed, config.num_experts, config.inter_size, group_num);

    auto w2_weight_mem = create_weight_tensor(w2_q_packed, config.num_experts, config.hidden_size, config.group_size, group_num2);
    auto w2_scale_mem = make_scale(w2_scale, config.num_experts, config.hidden_size, group_num2);
    auto w2_zp_mem = make_zp(w2_zp_packed, config.num_experts, config.hidden_size, group_num2);

    // Build topology
    topology topology;
    topology.add(input_layout("hidden_states", hidden_states_mem->get_layout()));
    topology.add(input_layout("routing_weights", routing_weights_mem->get_layout()));
    topology.add(data("w0_weight", w0_weight_mem));
    topology.add(data("w0_scale", w0_scale_mem));
    topology.add(data("w0_zp", w0_zp_mem));
    topology.add(data("w1_weight", w1_weight_mem));
    topology.add(data("w1_scale", w1_scale_mem));
    topology.add(data("w1_zp", w1_zp_mem));
    topology.add(data("w2_weight", w2_weight_mem));
    topology.add(data("w2_scale", w2_scale_mem));
    topology.add(data("w2_zp", w2_zp_mem));

    // Create MoERouterFused primitive
    MoERouterFused::Config router_config;
    router_config.num_expert = config.num_experts;
    router_config.top_k = config.top_k;
    std::vector<input_info> router_inputs{input_info("routing_weights")};
    if (routing_type == cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS) {
        router_config.routing_type = MoERouterFused::RoutingType::SIGMOID_BIAS;
        topology.add(data("routing_bias", routing_bias_mem));
        auto routing_eps_mem = engine.allocate_memory({data_types::f16, format::bfyx, {1, 1, 1, 1}});
        set_values(routing_eps_mem, {routing_eps_val});
        get_test_stream().finish();
        topology.add(data("routing_eps", routing_eps_mem));
        router_inputs.push_back(input_info("routing_bias"));
        router_inputs.push_back(input_info("routing_eps"));
    }
    topology.add(moe_router_fused("router", router_inputs, router_config));

    // Create MOE3GemmFusedCompressed primitive
    cldnn::MOECompressed::Config moe_config;
    moe_config.hidden_size = config.hidden_size;
    moe_config.inter_size = config.inter_size;
    moe_config.num_expert = config.num_experts;
    moe_config.top_k = config.top_k;
    moe_config.group_size = config.group_size;
    moe_config.out_type = data_types::f16;
    moe_config.has_zp = true;

    std::vector<input_info> moe_inputs{input_info("hidden_states"),
                                       input_info("router", 0),  // topk_weights
                                       input_info("router", 1),  // topk_indices
                                       input_info("w0_weight"),
                                       input_info("w0_scale"),
                                       input_info("w0_zp"),
                                       input_info("w1_weight"),
                                       input_info("w1_scale"),
                                       input_info("w1_zp"),
                                       input_info("w2_weight"),
                                       input_info("w2_scale"),
                                       input_info("w2_zp")};

    // Offload: resident slots are refilled from a weights file holding the routed weights (gate/up/down) in plugin order.
    // Scales and zero points are not streamed: they stay resident and the slot copies are made from them.
    // One quantization group per row keeps the file layout identical to the device layout.
    std::vector<size_t> weight_bin_offsets;
    // One file per test process: parallel test runners execute these cases at the same time.
    auto weights_path = std::filesystem::temp_directory_path() / (ov::test::utils::generateTestFilePrefix() + "_moe_3gemm_otd_weights.bin");
    // Declared before the network so it runs after the network has closed the file.
    struct remove_file_on_exit {
        std::filesystem::path path;
        ~remove_file_on_exit() {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    } weights_file_cleanup{param.lru_expert_num > 0 ? weights_path : std::filesystem::path{}};
    if (param.lru_expert_num > 0) {
        ASSERT_TRUE(group_num == 1 && group_num2 == 1);
        std::ofstream ofs(weights_path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(ofs.is_open()) << "Cannot create temp file: " << weights_path;
        auto append = [&](const void* data, size_t bytes) {
            weight_bin_offsets.push_back(static_cast<size_t>(ofs.tellp()));
            ofs.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
        };
        append(w0_q_packed.data(), w0_q_packed.size());
        append(w1_q_packed.data(), w1_q_packed.size());
        append(w2_q_packed.data(), w2_q_packed.size());
    }

    topology.add(moe_3gemm_fused_compressed("moe_3gemm_fused_compressed",
                                            moe_inputs,
                                            moe_config,
                                            weight_bin_offsets,
                                            param.lru_expert_num > 0 ? weights_path : std::filesystem::path{},
                                            param.lru_expert_num));

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    if (param.micro_gemm_prefill) {
        net_config.set_property(ov::intel_gpu::moe_use_micro_gemm_prefill(true));
        net_config.set_property(ov::intel_gpu::moe_use_grouped_gemm_prefill(false));
    }
    network network(engine, topology, net_config);
    network.set_input_data("hidden_states", hidden_states_mem);
    network.set_input_data("routing_weights", routing_weights_mem);

    // When all routed experts fit in the resident slots, the batched GEMV kernels (seq_len <= 32) and the
    // micro-GEMM prefill kernels read remapped slot ids from a host buffer. They may still be running when
    // execute() returns, so the buffer must stay alive. A later call of the same size reuses it.
    const size_t slot_id_bytes = config.seq_len * config.top_k * sizeof(uint32_t);
    const bool fits_resident_slots =
        config.seq_len * config.top_k <= param.lru_expert_num || (param.routed_experts > 0 && param.routed_experts <= param.lru_expert_num);
    // An offloaded layer never runs the micro-GEMM prefill (it reads the scales / zero points of every expert, not of the
    // slots): with it requested, the per-expert oneDNN prefill runs and reads no slot ids.
    const bool reads_slot_ids = config.seq_len <= 32;
    const bool checks_slot_ids = param.lru_expert_num > 0 && fits_resident_slots && reads_slot_ids;
    // SigmoidBias routing performs all routing math (sigmoid, bias, normalization) in f16 on the kernel side,
    // while the reference uses f32, leading to slightly larger numerical divergence than Softmax.
    const float base_tolerance = routing_type == cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS ? 0.3f : 0.15f;
    const float tolerance = base_tolerance * (config.hidden_size / 128);

    // Inputs of every call are allocated before the host USM baseline: on an iGPU they are host USM themselves.
    std::vector<std::vector<ov::float16>> run_hidden{hidden_states};
    std::vector<std::vector<ov::float16>> run_routing{routing_weights};
    std::vector<memory::ptr> run_inputs;
    for (size_t run = 1; run < param.executions; ++run) {
        run_hidden.push_back(rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.hidden_size, -1.0f, 1.0f, 1000));
        run_routing.push_back(rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.num_experts, 0.0f, 1.0f, 1000));
        restrict_routing(run_routing.back());
        run_inputs.push_back(create_f16_tensor_3d(run_hidden.back(), config.batch_size, config.seq_len, config.hidden_size));
        run_inputs.push_back(create_f16_tensor_3d(run_routing.back(), config.batch_size, config.seq_len, config.num_experts));
    }

    const auto usm_host_before = engine.get_used_device_memory(allocation_type::usm_host);
    uint64_t usm_host_after_first = 0;
    for (size_t run = 0; run < param.executions; ++run) {
        if (run > 0) {
            network.set_input_data("hidden_states", run_inputs[2 * (run - 1)]);
            network.set_input_data("routing_weights", run_inputs[2 * (run - 1) + 1]);
        }
        auto outputs = network.execute();
        auto output_prim = outputs.begin()->second.get_memory();
        get_test_stream().flush();
        cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_prim, get_test_stream());

        if (checks_slot_ids) {
            const auto usm_host_after = engine.get_used_device_memory(allocation_type::usm_host);
            ASSERT_GE(usm_host_after, usm_host_before + slot_id_bytes) << "execute() #" << run + 1;
            if (run == 0) {
                usm_host_after_first = usm_host_after;
            } else {
                ASSERT_EQ(usm_host_after, usm_host_after_first) << "execute() #" << run + 1 << " grew host USM";
            }
        }

        auto ref_output = routing_type == cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS
                              ? ref.run_reference_sigmoid(run_hidden[run], run_routing[run], routing_bias_data, routing_eps_val, w0_qdq, w1_qdq, w2_qdq)
                              : ref.run_reference_softmax(run_hidden[run], run_routing[run], w0_qdq, w1_qdq, w2_qdq);
        for (size_t i = 0; i < ref_output.size(); ++i) {
            ASSERT_NEAR(static_cast<float>(output_ptr[i]), static_cast<float>(ref_output[i]), tolerance) << "execute() #" << run + 1;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_compressed_gpu_random,
                         ::testing::Combine(::testing::Values(cldnn::MoERouterFused::RoutingType::SOFTMAX,
                                                              cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS),
                                            ::testing::Values(Moe3GemmTestParams{1, true, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{16, true, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{1, false, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{16, false, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{1, true, 256, 512, 4, 2, 256},
                                                              Moe3GemmTestParams{1, false, 256, 512, 4, 2, 256},
                                                              Moe3GemmTestParams{1, true, 512, 512, 4, 2, 512},
                                                              Moe3GemmTestParams{1, false, 512, 512, 4, 2, 512},
                                                              Moe3GemmTestParams{33, true, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{33, false, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{48, true, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{48, false, 128, 256, 4, 2, 128})));

// Sub-128 weight quantization group size (e.g. trinity-mini afmoe uses group_size=64
// with SIGMOID_BIAS routing). Limited to SIGMOID_BIAS to mirror real model usage and
// to avoid known accuracy noise of the SOFTMAX path on some platforms.
INSTANTIATE_TEST_SUITE_P(smoke_sub128_group_size,
                         moe_3gemm_compressed_gpu_random,
                         ::testing::Combine(::testing::Values(cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS),
                                            ::testing::Values(Moe3GemmTestParams{1, true, 128, 256, 4, 2, 64},
                                                              Moe3GemmTestParams{16, true, 128, 256, 4, 2, 64},
                                                              Moe3GemmTestParams{1, false, 128, 256, 4, 2, 64},
                                                              Moe3GemmTestParams{1, true, 256, 512, 4, 2, 64},
                                                              Moe3GemmTestParams{1, false, 256, 512, 4, 2, 64})));

// Batched GEMV: MTP/speculative decoding scenarios where token_num is 2-16.
// These small batch sizes exercise the batched GEMV path (exec_batched_gemv)
// which avoids gather/scatter/CPU-sync overhead of the prefill GEMM path.
INSTANTIATE_TEST_SUITE_P(smoke_batched_gemv_mtp,
                         moe_3gemm_compressed_gpu_random,
                         ::testing::Combine(::testing::Values(cldnn::MoERouterFused::RoutingType::SOFTMAX,
                                                              cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS),
                                            ::testing::Values(Moe3GemmTestParams{2, true, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{4, true, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{8, true, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{2, false, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{4, false, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{8, false, 128, 256, 4, 2, 128},
                                                              Moe3GemmTestParams{2, true, 256, 512, 4, 2, 256},
                                                              Moe3GemmTestParams{4, true, 256, 512, 4, 2, 256},
                                                              Moe3GemmTestParams{2, false, 256, 512, 4, 2, 256},
                                                              Moe3GemmTestParams{4, false, 256, 512, 4, 2, 256},
                                                              // Sub-128 group_size batched GEMV coverage.
                                                              Moe3GemmTestParams{2, true, 128, 256, 4, 2, 64},
                                                              Moe3GemmTestParams{2, false, 128, 256, 4, 2, 64})));

// Batched GEMV with a hidden_size that is not a multiple of 1024 (Gemma-4-26B-A4B: 2816).
// The mlp_reduce local size must divide hidden_size; some drivers reject non-uniform work-groups.
INSTANTIATE_TEST_SUITE_P(smoke_batched_gemv_hidden_not_multiple_of_1024,
                         moe_3gemm_compressed_gpu_random,
                         ::testing::Combine(::testing::Values(cldnn::MoERouterFused::RoutingType::SOFTMAX,
                                                              cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS),
                                            ::testing::Values(Moe3GemmTestParams{1, true, 2816, 512, 4, 2, 128},
                                                              Moe3GemmTestParams{2, true, 2816, 512, 4, 2, 128})));

// Expert weights offloaded to disk (OFFLOAD_RATIO) with 4 of 8 experts resident. Two tokens with top-2 routing
// always fit the resident slots, so the batched GEMV kernels run on remapped slot ids; eight tokens can exceed
// them and fall back to the per-expert loop. The fourth case calls execute() twice with new inputs of the same size,
// so the second call's kernels read the slot-id buffer the first call allocated.
INSTANTIATE_TEST_SUITE_P(smoke_batched_gemv_offload,
                         moe_3gemm_compressed_gpu_random,
                         ::testing::Combine(::testing::Values(cldnn::MoERouterFused::RoutingType::SOFTMAX),
                                            ::testing::Values(Moe3GemmTestParams{2, false, 256, 256, 8, 2, 256, false, 4},
                                                              Moe3GemmTestParams{2, true, 256, 256, 8, 2, 256, false, 4},
                                                              Moe3GemmTestParams{8, false, 256, 256, 8, 2, 256, false, 4},
                                                              Moe3GemmTestParams{2, true, 256, 256, 8, 2, 256, false, 4, false, 0, 2})));

// Offloaded expert weights on the micro-GEMM prefill path: 40 tokens is above the batched GEMV threshold (32), and
// micro-GEMM needs Xe2 and 4-bit weights. Routing restricted to 4 experts fits the 4 resident slots, so the prefill
// kernels run on remapped slot ids; unrestricted routing can exceed them and fall back to the per-expert loop.
// The third case calls execute() twice with new inputs of the same size, so the second call reuses the slot-id buffer.
INSTANTIATE_TEST_SUITE_P(smoke_prefill_micro_gemm_offload,
                         moe_3gemm_compressed_gpu_random,
                         ::testing::Combine(::testing::Values(cldnn::MoERouterFused::RoutingType::SOFTMAX),
                                            ::testing::Values(Moe3GemmTestParams{40, true, 256, 256, 8, 2, 256, false, 4, true, 4},
                                                              Moe3GemmTestParams{40, true, 256, 256, 8, 2, 256, false, 4, true, 0},
                                                              Moe3GemmTestParams{40, true, 256, 256, 8, 2, 256, false, 4, true, 4, 2})));

class moe_3gemm_compressed_gpu_u4 : public ::testing::TestWithParam<cldnn::MoERouterFused::RoutingType> {};

class moe_3gemm_compressed_gpu_shared_random : public ::testing::TestWithParam<Moe3GemmTestParams> {};

TEST_P(moe_3gemm_compressed_gpu_shared_random, moe_accuracy_test_shared_expert_random) {
    auto param = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        return;
    }

    tests::random_generator rg(GET_SUITE_NAME);
    Moe3GemmConfig config;
    config.batch_size = 1;
    config.seq_len = param.seq_len;
    config.hidden_size = param.hidden_size;
    config.inter_size = param.inter_size;
    config.num_experts = param.num_experts;
    config.top_k = param.top_k;
    config.group_size = param.group_size;
    config.is_u4 = param.is_u4;
    config.has_shared_expert = true;

    Moe3GemmReference ref(config, rg);

    // Generate random data
    auto hidden_states = rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.hidden_size, -1.0f, 1.0f, 1000);
    auto routing_weights = rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.num_experts, 0.0f, 1.0f, 1000);

    auto w0_data = rg.generate_random_1d<float>(config.num_experts * config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto w1_data = rg.generate_random_1d<float>(config.num_experts * config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto w2_data = rg.generate_random_1d<float>(config.num_experts * config.inter_size * config.hidden_size, -1.0f, 0.0f, 1000);

    // Shared Expert Data
    auto s_gate_data = rg.generate_random_1d<float>(config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto s_up_data = rg.generate_random_1d<float>(config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);    // [hidden, inter]
    auto s_down_data = rg.generate_random_1d<float>(config.inter_size * config.hidden_size, -1.0f, 0.0f, 1000);  // [inter, hidden]
    auto s_gate_scalar_data = rg.generate_random_1d<float>(config.hidden_size, -1.0f, 0.0f, 1000);

    for (size_t i = 0; i < config.num_experts * config.hidden_size * config.inter_size; ++i) {
        w0_data[i] /= 7.0f;
        w1_data[i] /= 11.0f;
        w2_data[i] /= 7.0f;
        if (i < config.hidden_size * config.inter_size) {
            s_gate_data[i] /= 7.0f;
            s_up_data[i] /= 11.0f;
            s_down_data[i] /= 7.0f;
        }
    }

    // Quantize Experts
    auto [w0_q, w0_scale, w0_zp] = ref.quantize(w0_data, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto [w1_q, w1_scale, w1_zp] = ref.quantize(w1_data, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto [w2_q, w2_scale, w2_zp] = ref.quantize(w2_data, config.num_experts, config.inter_size, config.hidden_size, config.group_size);

    // Quantize Shared Experts (Treat as 1 expert)
    auto [s_gate_q, s_gate_scale, s_gate_zp] = ref.quantize(s_gate_data, 1, config.hidden_size, config.inter_size, config.group_size);
    auto [s_up_q, s_up_scale, s_up_zp] = ref.quantize(s_up_data, 1, config.hidden_size, config.inter_size, config.group_size);
    auto [s_down_q, s_down_scale, s_down_zp] = ref.quantize(s_down_data, 1, config.inter_size, config.hidden_size, config.group_size);

    auto w0_q_packed = ref.pack(w0_q);
    auto w0_zp_packed = ref.pack(w0_zp);
    auto w1_q_packed = ref.pack(w1_q);
    auto w1_zp_packed = ref.pack(w1_zp);
    auto w2_q_packed = ref.pack(w2_q);
    auto w2_zp_packed = ref.pack(w2_zp);

    auto s_gate_q_packed = ref.pack(s_gate_q);
    auto s_gate_zp_packed = ref.pack(s_gate_zp);
    auto s_up_q_packed = ref.pack(s_up_q);
    auto s_up_zp_packed = ref.pack(s_up_zp);
    auto s_down_q_packed = ref.pack(s_down_q);
    auto s_down_zp_packed = ref.pack(s_down_zp);

    // Create tensors
    auto create_weight_tensor = [&](const std::vector<uint8_t>& values, int64_t b, int64_t f, int64_t y, int64_t x) {
        auto dt = config.is_u4 ? data_types::u4 : data_types::u8;
        auto mem = engine.allocate_memory({dt, format::bfyx, {b, f, y, x}});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };


    auto create_f16_tensor = [&](const std::vector<ov::float16>& values, int64_t b, int64_t f, int64_t y, int64_t x) {
        auto mem = engine.allocate_memory({data_types::f16, format::bfyx, {b, f, y, x}});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    // For Scalar Gate Weights - assuming 1D tensor [hidden_size]
    auto create_scalar_gate_tensor = [&](const std::vector<float>& values) {
        std::vector<ov::float16> fp16_values;
        for (float v : values)
            fp16_values.push_back(static_cast<ov::float16>(v));
        // Shape: [hidden_size]
        auto mem = engine.allocate_memory({data_types::f16, format::bfyx, {1, 1, 1, static_cast<int64_t>(values.size())}});
        set_values(mem, fp16_values);
        get_test_stream().finish();
        return mem;
    };

    auto hidden_states_mem = create_f16_tensor(hidden_states, config.batch_size, config.seq_len, config.hidden_size, 1);
    auto routing_weights_mem = create_f16_tensor(routing_weights, config.batch_size, config.seq_len, config.num_experts, 1);

    size_t group_num = config.hidden_size / config.group_size;
    size_t group_num2 = config.inter_size / config.group_size;

    // Expert Weights
    // Logical [E, ofm, G]; physical [E, G, ofm] via byfx for G>1, plain bfyx for per-channel.
    auto make_scale = [&](const std::vector<ov::float16>& v, int64_t E, int64_t ofm, int64_t G) {
        auto fmt = G > 1 ? format::byfx : format::bfyx;
        auto shape = G > 1 ? ov::PartialShape{E, ofm, G, 1} : ov::PartialShape{E, ofm, 1};
        auto mem = engine.allocate_memory(layout{shape, data_types::f16, fmt});
        set_values(mem, v);
        get_test_stream().finish();
        return mem;
    };
    auto make_zp = [&](const std::vector<uint8_t>& v, int64_t E, int64_t ofm, int64_t G) {
        auto dt = config.is_u4 ? data_types::u4 : data_types::u8;
        auto fmt = G > 1 ? format::byfx : format::bfyx;
        auto shape = G > 1 ? ov::PartialShape{E, ofm, G, 1} : ov::PartialShape{E, ofm, 1};
        auto mem = engine.allocate_memory(layout{shape, dt, fmt});
        set_values(mem, v);
        get_test_stream().finish();
        return mem;
    };

    auto w0_weight_mem = create_weight_tensor(w0_q_packed, config.num_experts, config.inter_size, config.group_size, group_num);
    auto w0_scale_mem = make_scale(w0_scale, config.num_experts, config.inter_size, group_num);
    auto w0_zp_mem = make_zp(w0_zp_packed, config.num_experts, config.inter_size, group_num);

    auto w1_weight_mem = create_weight_tensor(w1_q_packed, config.num_experts, config.inter_size, config.group_size, group_num);
    auto w1_scale_mem = make_scale(w1_scale, config.num_experts, config.inter_size, group_num);
    auto w1_zp_mem = make_zp(w1_zp_packed, config.num_experts, config.inter_size, group_num);

    auto w2_weight_mem = create_weight_tensor(w2_q_packed, config.num_experts, config.hidden_size, config.group_size, group_num2);
    auto w2_scale_mem = make_scale(w2_scale, config.num_experts, config.hidden_size, group_num2);
    auto w2_zp_mem = make_zp(w2_zp_packed, config.num_experts, config.hidden_size, group_num2);

    // Shared Expert Weights (num_experts = 1)
    auto s_gate_weight_mem = create_weight_tensor(s_gate_q_packed, 1, config.inter_size, config.group_size, group_num);
    auto s_gate_scale_mem = make_scale(s_gate_scale, 1, config.inter_size, group_num);
    auto s_gate_zp_mem = make_zp(s_gate_zp_packed, 1, config.inter_size, group_num);

    auto s_up_weight_mem = create_weight_tensor(s_up_q_packed, 1, config.inter_size, config.group_size, group_num);
    auto s_up_scale_mem = make_scale(s_up_scale, 1, config.inter_size, group_num);
    auto s_up_zp_mem = make_zp(s_up_zp_packed, 1, config.inter_size, group_num);

    auto s_down_weight_mem = create_weight_tensor(s_down_q_packed, 1, config.hidden_size, config.group_size, group_num2);
    auto s_down_scale_mem = make_scale(s_down_scale, 1, config.hidden_size, group_num2);
    auto s_down_zp_mem = make_zp(s_down_zp_packed, 1, config.hidden_size, group_num2);

    auto s_gate_scalar_mem = create_scalar_gate_tensor(s_gate_scalar_data);

    // Build topology
    topology topology;
    topology.add(input_layout("hidden_states", hidden_states_mem->get_layout()));
    topology.add(input_layout("routing_weights", routing_weights_mem->get_layout()));

    topology.add(data("w0_weight", w0_weight_mem));
    topology.add(data("w0_scale", w0_scale_mem));
    topology.add(data("w0_zp", w0_zp_mem));
    topology.add(data("w1_weight", w1_weight_mem));
    topology.add(data("w1_scale", w1_scale_mem));
    topology.add(data("w1_zp", w1_zp_mem));
    topology.add(data("w2_weight", w2_weight_mem));
    topology.add(data("w2_scale", w2_scale_mem));
    topology.add(data("w2_zp", w2_zp_mem));

    // Add shared inputs
    topology.add(data("s_gate_weight", s_gate_weight_mem));
    topology.add(data("s_gate_scale", s_gate_scale_mem));
    topology.add(data("s_gate_zp", s_gate_zp_mem));
    topology.add(data("s_up_weight", s_up_weight_mem));
    topology.add(data("s_up_scale", s_up_scale_mem));
    topology.add(data("s_up_zp", s_up_zp_mem));
    topology.add(data("s_down_weight", s_down_weight_mem));
    topology.add(data("s_down_scale", s_down_scale_mem));
    topology.add(data("s_down_zp", s_down_zp_mem));
    topology.add(data("s_gate_scalar", s_gate_scalar_mem));

    // Create MoERouterFused primitive (softmax for shared expert tests)
    MoERouterFused::Config router_config;
    router_config.num_expert = config.num_experts;
    router_config.top_k = config.top_k;
    router_config.routing_type = MoERouterFused::RoutingType::SOFTMAX;
    topology.add(moe_router_fused("router", {input_info("routing_weights")}, router_config));

    cldnn::MOECompressed::Config moe_config;
    moe_config.hidden_size = config.hidden_size;
    moe_config.inter_size = config.inter_size;
    moe_config.num_expert = config.num_experts;
    moe_config.top_k = config.top_k;
    moe_config.group_size = config.group_size;
    moe_config.out_type = data_types::f16;
    moe_config.num_shared_expert = 1;
    moe_config.has_zp = true;

    // Create Primitive with new input layout
    topology.add(moe_3gemm_fused_compressed("moe_3gemm_fused_compressed",
                                            {input_info("hidden_states"),
                                             input_info("router", 0),  // topk_weights
                                             input_info("router", 1),  // topk_indices
                                             input_info("w0_weight"),
                                             input_info("w0_scale"),
                                             input_info("w0_zp"),
                                             input_info("w1_weight"),
                                             input_info("w1_scale"),
                                             input_info("w1_zp"),
                                             input_info("w2_weight"),
                                             input_info("w2_scale"),
                                             input_info("w2_zp"),
                                             // Shared Expert Inputs (indices 12-21)
                                             input_info("s_gate_weight"),
                                             input_info("s_gate_scale"),
                                             input_info("s_gate_zp"),
                                             input_info("s_up_weight"),
                                             input_info("s_up_scale"),
                                             input_info("s_up_zp"),
                                             input_info("s_down_weight"),
                                             input_info("s_down_scale"),
                                             input_info("s_down_zp"),
                                             input_info("s_gate_scalar")},
                                            moe_config));

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, net_config);
    network.set_input_data("hidden_states", hidden_states_mem);
    network.set_input_data("routing_weights", routing_weights_mem);

    auto outputs = network.execute();
    auto output_prim = outputs.begin()->second.get_memory();
    get_test_stream().flush();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_prim, get_test_stream());

    auto ref_output =
        ref.run_reference_softmax(hidden_states, routing_weights, w0_data, w1_data, w2_data, s_gate_data, s_up_data, s_down_data, s_gate_scalar_data);

    // Check accuracy
    const float tolerance = 0.5f * (config.hidden_size / 128);
    for (size_t i = 0; i < ref_output.size(); ++i) {
        EXPECT_NEAR(static_cast<float>(output_ptr[i]), static_cast<float>(ref_output[i]), tolerance);
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_compressed_gpu_shared_random,
                         ::testing::Values(Moe3GemmTestParams{1, true, 128, 256, 4, 2, 128},
                                           Moe3GemmTestParams{16, true, 128, 256, 4, 2, 128},
                                           Moe3GemmTestParams{1, false, 128, 256, 4, 2, 128},
                                           Moe3GemmTestParams{16, false, 128, 256, 4, 2, 128},
                                           Moe3GemmTestParams{1, true, 256, 512, 4, 2, 256},
                                           Moe3GemmTestParams{1, false, 256, 512, 4, 2, 256},
                                           Moe3GemmTestParams{1, true, 512, 512, 4, 2, 512},
                                           Moe3GemmTestParams{1, false, 512, 512, 4, 2, 512},
                                           // Sub-128 group_size (trinity-mini afmoe shape).
                                           Moe3GemmTestParams{1, true, 128, 256, 4, 2, 64},
                                           Moe3GemmTestParams{1, false, 128, 256, 4, 2, 64},
                                           Moe3GemmTestParams{1, true, 256, 512, 4, 2, 64}));

// Batched GEMV with shared expert: MTP/speculative decoding scenarios with shared expert enabled.
// Exercises the batched GEMV path with EXPERTS_PER_TOKEN = MAX_TOPK + 1.
INSTANTIATE_TEST_SUITE_P(smoke_batched_gemv_mtp_shared,
                         moe_3gemm_compressed_gpu_shared_random,
                         ::testing::Values(Moe3GemmTestParams{2, true, 128, 256, 4, 2, 128},
                                           Moe3GemmTestParams{4, true, 128, 256, 4, 2, 128},
                                           Moe3GemmTestParams{8, true, 128, 256, 4, 2, 128},
                                           Moe3GemmTestParams{2, false, 128, 256, 4, 2, 128},
                                           Moe3GemmTestParams{4, false, 128, 256, 4, 2, 128},
                                           Moe3GemmTestParams{8, false, 128, 256, 4, 2, 128},
                                           Moe3GemmTestParams{2, true, 256, 512, 4, 2, 256},
                                           Moe3GemmTestParams{4, true, 256, 512, 4, 2, 256},
                                           Moe3GemmTestParams{2, false, 256, 512, 4, 2, 256},
                                           Moe3GemmTestParams{4, false, 256, 512, 4, 2, 256},
                                           // Sub-128 group_size batched GEMV coverage.
                                           Moe3GemmTestParams{2, true, 128, 256, 4, 2, 64},
                                           Moe3GemmTestParams{2, false, 128, 256, 4, 2, 64}));

// Shared-expert variant of smoke_batched_gemv_hidden_not_multiple_of_1024 (REDUCE_COUNT = MAX_TOPK + 1).
INSTANTIATE_TEST_SUITE_P(smoke_batched_gemv_hidden_not_multiple_of_1024_shared,
                         moe_3gemm_compressed_gpu_shared_random,
                         ::testing::Values(Moe3GemmTestParams{1, true, 2816, 512, 4, 2, 128},
                                           Moe3GemmTestParams{2, true, 2816, 512, 4, 2, 128}));

TEST_P(moe_3gemm_compressed_gpu_u4, moe_accuracy_test_u4) {
    auto routing_type = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }

    const size_t batch_size = 1;
    const size_t seq_len = 1;
    const size_t hidden_size = 128;
    const size_t inter_size = 128;
    const size_t num_experts = 4;
    const size_t top_k = 2;
    const size_t group_size = 128;
    const size_t group_num = hidden_size / group_size;
    const size_t group_num2 = inter_size / group_size;

    auto create_u4_tensor = [&](const std::vector<uint8_t>& values, int64_t b, int64_t f, int64_t y, int64_t x) {
        auto mem = engine.allocate_memory({data_types::u4, format::bfyx, {b, f, y, x}});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    auto create_f16_tensor = [&](const std::vector<ov::float16>& values, int64_t b, int64_t f, int64_t y, int64_t x) {
        auto mem = engine.allocate_memory({data_types::f16, format::bfyx, {b, f, y, x}});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    auto create_f16_tensor_3d = [&](const std::vector<ov::float16>& values, int64_t d0, int64_t d1, int64_t d2) {
        auto mem = engine.allocate_memory(layout{ov::PartialShape{d0, d1, d2}, data_types::f16, format::bfyx});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    auto hidden_states = create_f16_tensor_3d(hidden_states_data, batch_size, seq_len, hidden_size);

    // Input 1: routing_weights [batch_size, seq_len, num_experts]
    auto routing_weights = create_f16_tensor_3d(router_weights_data, batch_size, seq_len, num_experts);
    auto routing_bias = create_f16_tensor(routing_bias_data, 1, 1, 1, num_experts);

    // Input 3: w0_weight [num_experts, inter_size, group_num, group_size]
    auto w0_weight = create_u4_tensor(w0_weights_data, num_experts, inter_size, group_num, group_size);

    // Input 4: w0_scale [num_experts, inter_size, group_num, 1]
    auto w0_scale = create_f16_tensor(w0_scale_data, num_experts, inter_size, group_num, 1);

    // Input 5: w0_zp [num_experts, inter_size, group_num, 1]
    auto w0_zp = create_u4_tensor(w0_zp_data, num_experts, inter_size, group_num, 1);

    // Input 6: w1_weight [num_experts, inter_size, group_num, group_size]
    auto w1_weight = create_u4_tensor(w1_weights_data, num_experts, inter_size, group_num, group_size);

    // Input 7: w1_scale [num_experts, inter_size, group_num, 1]
    auto w1_scale = create_f16_tensor(w1_scale_data, num_experts, inter_size, group_num, 1);
    // Input 8: w1_zp [num_experts, inter_size, group_num, 1]
    auto w1_zp = create_u4_tensor(w1_zp_data, num_experts, inter_size, group_num, 1);

    // Input 9: w2_weight [num_experts, hidden_size, group_num, group_size]
    auto w2_weight = create_u4_tensor(w2_weights_data, num_experts, hidden_size, group_num2, group_size);

    // Input 10: w2_scale [num_experts, hidden_size, group_num, 1]
    auto w2_scale = create_f16_tensor(w2_scale_data, num_experts, hidden_size, group_num2, 1);
    // Input 11: w2_zp [num_experts, hidden_size, group_num, 1]
    auto w2_zp = create_u4_tensor(w2_zp_data, num_experts, hidden_size, group_num2, 1);

    // Build topology
    topology topology;

    // Add input layouts
    topology.add(input_layout("hidden_states", hidden_states->get_layout()));
    topology.add(input_layout("routing_weights", routing_weights->get_layout()));

    // Add weight data
    topology.add(data("w0_weight", w0_weight));
    topology.add(data("w0_scale", w0_scale));
    topology.add(data("w0_zp", w0_zp));
    topology.add(data("w1_weight", w1_weight));
    topology.add(data("w1_scale", w1_scale));
    topology.add(data("w1_zp", w1_zp));
    topology.add(data("w2_weight", w2_weight));
    topology.add(data("w2_scale", w2_scale));
    topology.add(data("w2_zp", w2_zp));

    // Create MOE3GemmFusedCompressed config
    cldnn::MOECompressed::Config config;
    config.hidden_size = hidden_size;
    config.inter_size = inter_size;
    config.num_expert = num_experts;
    config.top_k = top_k;
    config.group_size = group_size;
    config.out_type = data_types::f16;
    config.has_zp = true;

    // Create MoERouterFused primitive
    MoERouterFused::Config router_config;
    router_config.num_expert = num_experts;
    router_config.top_k = top_k;
    std::vector<input_info> router_inputs{input_info("routing_weights")};
    if (routing_type == cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS) {
        router_config.routing_type = MoERouterFused::RoutingType::SIGMOID_BIAS;
        topology.add(data("routing_bias", routing_bias));
        auto routing_eps_mem = engine.allocate_memory({data_types::f16, format::bfyx, {1, 1, 1, 1}});
        set_values(routing_eps_mem, {ov::float16(1e-6f)});
        get_test_stream().finish();
        topology.add(data("routing_eps", routing_eps_mem));
        router_inputs.push_back(input_info("routing_bias"));
        router_inputs.push_back(input_info("routing_eps"));
    }
    topology.add(moe_router_fused("router", router_inputs, router_config));

    std::vector<input_info> moe_inputs{input_info("hidden_states"),
                                       input_info("router", 0),  // topk_weights
                                       input_info("router", 1),  // topk_indices
                                       input_info("w0_weight"),
                                       input_info("w0_scale"),
                                       input_info("w0_zp"),
                                       input_info("w1_weight"),
                                       input_info("w1_scale"),
                                       input_info("w1_zp"),
                                       input_info("w2_weight"),
                                       input_info("w2_scale"),
                                       input_info("w2_zp")};

    // Create MOECompressed primitive
    topology.add(moe_3gemm_fused_compressed("moe_3gemm_fused_compressed", moe_inputs, config));

    // Create and execute network
    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, net_config);
    network.set_input_data("hidden_states", hidden_states);
    network.set_input_data("routing_weights", routing_weights);

    // Verify output shape should be [batch_size, seq_len, hidden_size]
    auto outputs = network.execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "moe_3gemm_fused_compressed");

    auto output_prim = outputs.begin()->second.get_memory();
    get_test_stream().flush();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_prim, get_test_stream());

    auto output_layout = output_prim->get_layout();
    EXPECT_EQ(output_layout.batch(), batch_size);
    EXPECT_EQ(output_layout.feature(), seq_len);

    const auto& output_reference = routing_type == cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS ? output_ref_sigmoid_bias : output_ref_softmax;
    for (size_t i = 0; i < batch_size * seq_len * hidden_size; ++i) {
        EXPECT_NEAR(static_cast<float>(output_ptr[i]), static_cast<float>(output_reference[i]), 1e-3f);
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_compressed_gpu_u4,
                         ::testing::Values(cldnn::MoERouterFused::RoutingType::SOFTMAX, cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS));

// Symmetric quantization tests (i4/i8 weights, no zero points)
class moe_3gemm_compressed_gpu_symmetric_random : public ::testing::TestWithParam<std::tuple<cldnn::MoERouterFused::RoutingType, Moe3GemmTestParams>> {
};

TEST_P(moe_3gemm_compressed_gpu_symmetric_random, moe_accuracy_test_symmetric) {
    const auto& [routing_type, param] = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }

    tests::random_generator rg(GET_SUITE_NAME);
    Moe3GemmConfig config;
    config.batch_size = 1;
    config.seq_len = param.seq_len;
    config.hidden_size = param.hidden_size;
    config.inter_size = param.inter_size;
    config.num_experts = param.num_experts;
    config.top_k = param.top_k;
    config.group_size = param.group_size;
    config.is_u4 = param.is_u4;
    config.is_signed = true;

    Moe3GemmReference ref(config, rg);

    // Generate random data
    auto hidden_states = rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.hidden_size, -1.0f, 1.0f, 1000);
    auto routing_weights = rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.num_experts, 0.0f, 1.0f, 1000);

    auto w0_data = rg.generate_random_1d<float>(config.num_experts * config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto w1_data = rg.generate_random_1d<float>(config.num_experts * config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto w2_data = rg.generate_random_1d<float>(config.num_experts * config.inter_size * config.hidden_size, -1.0f, 0.0f, 1000);
    for (size_t i = 0; i < config.num_experts * config.hidden_size * config.inter_size; ++i) {
        w0_data[i] /= 7.0f;
        w1_data[i] /= 11.0f;
        w2_data[i] /= 7.0f;
    }

    // Quantize symmetrically (no zero points)
    auto [w0_q, w0_scale] = ref.quantize_symmetric(w0_data, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto [w1_q, w1_scale] = ref.quantize_symmetric(w1_data, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto [w2_q, w2_scale] = ref.quantize_symmetric(w2_data, config.num_experts, config.inter_size, config.hidden_size, config.group_size);

    auto w0_q_packed = ref.pack(w0_q);
    auto w1_q_packed = ref.pack(w1_q);
    auto w2_q_packed = ref.pack(w2_q);

    // Create tensors
    auto weight_dt = config.is_u4 ? data_types::i4 : data_types::i8;

    auto create_weight_tensor = [&](const std::vector<uint8_t>& values, int64_t b, int64_t f, int64_t y, int64_t x) {
        auto mem = engine.allocate_memory({weight_dt, format::bfyx, {b, f, y, x}});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    // Symmetric: ZP is element::dynamic placeholder (matches real model where the transformation
    // creates Constant(element::dynamic, Shape{0}) for absent ZP in symmetric quantization).
    auto create_dynamic_zp_placeholder = [&]() {
        auto one_byte_mem = engine.allocate_memory(cldnn::layout(ov::PartialShape{1}, data_types::u8, format::bfyx), false);
        return engine.reinterpret_buffer(*one_byte_mem, cldnn::layout(ov::PartialShape{0}, data_types::dynamic, format::bfyx));
    };
    auto make_scale_sym = [&](const std::vector<ov::float16>& v, int64_t E, int64_t ofm, int64_t G) {
        auto fmt = G > 1 ? format::byfx : format::bfyx;
        auto shape = G > 1 ? ov::PartialShape{E, ofm, G, 1} : ov::PartialShape{E, ofm, 1};
        auto mem = engine.allocate_memory(layout{shape, data_types::f16, fmt});
        set_values(mem, v);
        get_test_stream().finish();
        return mem;
    };

    auto create_f16_tensor = [&](const std::vector<ov::float16>& values, int64_t b, int64_t f, int64_t y, int64_t x) {
        auto mem = engine.allocate_memory({data_types::f16, format::bfyx, {b, f, y, x}});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    auto create_f16_tensor_3d = [&](const std::vector<ov::float16>& values, int64_t d0, int64_t d1, int64_t d2) {
        auto mem = engine.allocate_memory(layout{ov::PartialShape{d0, d1, d2}, data_types::f16, format::bfyx});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    auto hidden_states_mem = create_f16_tensor_3d(hidden_states, config.batch_size, config.seq_len, config.hidden_size);
    auto routing_weights_mem = create_f16_tensor_3d(routing_weights, config.batch_size, config.seq_len, config.num_experts);
    auto routing_bias_data = rg.generate_random_1d<ov::float16>(config.num_experts, -0.5f, 0.5f, 1000);
    auto routing_bias_mem = create_f16_tensor(routing_bias_data, 1, 1, 1, config.num_experts);
    ov::float16 routing_eps_val = ov::float16(1e-6f);

    size_t group_num = config.hidden_size / config.group_size;
    size_t group_num2 = config.inter_size / config.group_size;

    auto w0_weight_mem = create_weight_tensor(w0_q_packed, config.num_experts, config.inter_size, config.group_size, group_num);
    auto w0_scale_mem = make_scale_sym(w0_scale, config.num_experts, config.inter_size, group_num);
    auto w0_zp_mem = create_dynamic_zp_placeholder();

    auto w1_weight_mem = create_weight_tensor(w1_q_packed, config.num_experts, config.inter_size, config.group_size, group_num);
    auto w1_scale_mem = make_scale_sym(w1_scale, config.num_experts, config.inter_size, group_num);
    auto w1_zp_mem = create_dynamic_zp_placeholder();

    auto w2_weight_mem = create_weight_tensor(w2_q_packed, config.num_experts, config.hidden_size, config.group_size, group_num2);
    auto w2_scale_mem = make_scale_sym(w2_scale, config.num_experts, config.hidden_size, group_num2);
    auto w2_zp_mem = create_dynamic_zp_placeholder();

    // Build topology
    topology topology;
    topology.add(input_layout("hidden_states", hidden_states_mem->get_layout()));
    topology.add(input_layout("routing_weights", routing_weights_mem->get_layout()));
    topology.add(data("w0_weight", w0_weight_mem));
    topology.add(data("w0_scale", w0_scale_mem));
    topology.add(data("w0_zp", w0_zp_mem));
    topology.add(data("w1_weight", w1_weight_mem));
    topology.add(data("w1_scale", w1_scale_mem));
    topology.add(data("w1_zp", w1_zp_mem));
    topology.add(data("w2_weight", w2_weight_mem));
    topology.add(data("w2_scale", w2_scale_mem));
    topology.add(data("w2_zp", w2_zp_mem));

    // Create MoERouterFused primitive
    MoERouterFused::Config router_config;
    router_config.num_expert = config.num_experts;
    router_config.top_k = config.top_k;
    std::vector<input_info> router_inputs{input_info("routing_weights")};
    if (routing_type == cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS) {
        router_config.routing_type = MoERouterFused::RoutingType::SIGMOID_BIAS;
        topology.add(data("routing_bias", routing_bias_mem));
        auto routing_eps_mem = engine.allocate_memory({data_types::f16, format::bfyx, {1, 1, 1, 1}});
        set_values(routing_eps_mem, {routing_eps_val});
        get_test_stream().finish();
        topology.add(data("routing_eps", routing_eps_mem));
        router_inputs.push_back(input_info("routing_bias"));
        router_inputs.push_back(input_info("routing_eps"));
    }
    topology.add(moe_router_fused("router", router_inputs, router_config));

    cldnn::MOECompressed::Config moe_config;
    moe_config.hidden_size = config.hidden_size;
    moe_config.inter_size = config.inter_size;
    moe_config.num_expert = config.num_experts;
    moe_config.top_k = config.top_k;
    moe_config.group_size = config.group_size;
    moe_config.out_type = data_types::f16;
    moe_config.has_zp = false;

    std::vector<input_info> moe_inputs{input_info("hidden_states"),
                                       input_info("router", 0),  // topk_weights
                                       input_info("router", 1),  // topk_indices
                                       input_info("w0_weight"),
                                       input_info("w0_scale"),
                                       input_info("w0_zp"),
                                       input_info("w1_weight"),
                                       input_info("w1_scale"),
                                       input_info("w1_zp"),
                                       input_info("w2_weight"),
                                       input_info("w2_scale"),
                                       input_info("w2_zp")};

    topology.add(moe_3gemm_fused_compressed("moe_3gemm_fused_compressed", moe_inputs, moe_config));

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, net_config);
    network.set_input_data("hidden_states", hidden_states_mem);
    network.set_input_data("routing_weights", routing_weights_mem);

    auto outputs = network.execute();
    auto output_prim = outputs.begin()->second.get_memory();
    get_test_stream().flush();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_prim, get_test_stream());

    auto ref_output = routing_type == cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS
                          ? ref.run_reference_sigmoid(hidden_states, routing_weights, routing_bias_data, routing_eps_val, w0_data, w1_data, w2_data)
                          : ref.run_reference_softmax(hidden_states, routing_weights, w0_data, w1_data, w2_data);

    const float base_tolerance = routing_type == cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS ? 0.25f : 0.15f;
    const float tolerance = base_tolerance * std::max(1, static_cast<int>(config.hidden_size / 128));
    for (size_t i = 0; i < ref_output.size(); ++i) {
        ASSERT_NEAR(static_cast<float>(output_ptr[i]), static_cast<float>(ref_output[i]), tolerance);
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_compressed_gpu_symmetric_random,
                         ::testing::Combine(::testing::Values(cldnn::MoERouterFused::RoutingType::SOFTMAX,
                                                              cldnn::MoERouterFused::RoutingType::SIGMOID_BIAS),
                                            ::testing::Values(Moe3GemmTestParams{1, true, 128, 256, 4, 2, 128, true},
                                                              Moe3GemmTestParams{16, true, 128, 256, 4, 2, 128, true},
                                                              Moe3GemmTestParams{1, false, 128, 256, 4, 2, 128, true},
                                                              Moe3GemmTestParams{16, false, 128, 256, 4, 2, 128, true},
                                                              Moe3GemmTestParams{1, true, 256, 512, 4, 2, 256, true},
                                                              Moe3GemmTestParams{1, false, 256, 512, 4, 2, 256, true},
                                                              Moe3GemmTestParams{1, true, 512, 512, 4, 2, 512, true},
                                                              Moe3GemmTestParams{1, false, 512, 512, 4, 2, 512, true},
                                                              // Sub-128 group_size for symmetric quantization.
                                                              Moe3GemmTestParams{1, true, 128, 256, 4, 2, 64, true},
                                                              Moe3GemmTestParams{1, false, 128, 256, 4, 2, 64, true})));

// Symmetric quantization test with shared expert
class moe_3gemm_compressed_gpu_shared_symmetric_random : public ::testing::TestWithParam<Moe3GemmTestParams> {};

TEST_P(moe_3gemm_compressed_gpu_shared_symmetric_random, moe_accuracy_test_shared_expert_symmetric) {
    auto param = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        return;
    }

    tests::random_generator rg(GET_SUITE_NAME);
    Moe3GemmConfig config;
    config.batch_size = 1;
    config.seq_len = param.seq_len;
    config.hidden_size = param.hidden_size;
    config.inter_size = param.inter_size;
    config.num_experts = param.num_experts;
    config.top_k = param.top_k;
    config.group_size = param.group_size;
    config.is_u4 = param.is_u4;
    config.is_signed = true;
    config.has_shared_expert = true;

    Moe3GemmReference ref(config, rg);

    // Generate random data
    auto hidden_states = rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.hidden_size, -1.0f, 1.0f, 1000);
    auto routing_weights = rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.num_experts, 0.0f, 1.0f, 1000);

    auto w0_data = rg.generate_random_1d<float>(config.num_experts * config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto w1_data = rg.generate_random_1d<float>(config.num_experts * config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto w2_data = rg.generate_random_1d<float>(config.num_experts * config.inter_size * config.hidden_size, -1.0f, 0.0f, 1000);

    // Shared Expert Data
    auto s_gate_data = rg.generate_random_1d<float>(config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto s_up_data = rg.generate_random_1d<float>(config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto s_down_data = rg.generate_random_1d<float>(config.inter_size * config.hidden_size, -1.0f, 0.0f, 1000);
    auto s_gate_scalar_data = rg.generate_random_1d<float>(config.hidden_size, -1.0f, 0.0f, 1000);

    for (size_t i = 0; i < config.num_experts * config.hidden_size * config.inter_size; ++i) {
        w0_data[i] /= 7.0f;
        w1_data[i] /= 11.0f;
        w2_data[i] /= 7.0f;
        if (i < config.hidden_size * config.inter_size) {
            s_gate_data[i] /= 7.0f;
            s_up_data[i] /= 11.0f;
            s_down_data[i] /= 7.0f;
        }
    }

    // Quantize symmetrically (no zero points)
    auto [w0_q, w0_scale] = ref.quantize_symmetric(w0_data, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto [w1_q, w1_scale] = ref.quantize_symmetric(w1_data, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto [w2_q, w2_scale] = ref.quantize_symmetric(w2_data, config.num_experts, config.inter_size, config.hidden_size, config.group_size);

    auto [s_gate_q, s_gate_scale] = ref.quantize_symmetric(s_gate_data, 1, config.hidden_size, config.inter_size, config.group_size);
    auto [s_up_q, s_up_scale] = ref.quantize_symmetric(s_up_data, 1, config.hidden_size, config.inter_size, config.group_size);
    auto [s_down_q, s_down_scale] = ref.quantize_symmetric(s_down_data, 1, config.inter_size, config.hidden_size, config.group_size);

    auto w0_q_packed = ref.pack(w0_q);
    auto w1_q_packed = ref.pack(w1_q);
    auto w2_q_packed = ref.pack(w2_q);
    auto s_gate_q_packed = ref.pack(s_gate_q);
    auto s_up_q_packed = ref.pack(s_up_q);
    auto s_down_q_packed = ref.pack(s_down_q);

    // Create tensors with signed weight types
    auto weight_dt = config.is_u4 ? data_types::i4 : data_types::i8;

    auto create_weight_tensor = [&](const std::vector<uint8_t>& values, int64_t b, int64_t f, int64_t y, int64_t x) {
        auto mem = engine.allocate_memory({weight_dt, format::bfyx, {b, f, y, x}});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    // Symmetric: ZP is element::dynamic placeholder (matches real model).
    auto create_dynamic_zp_placeholder = [&]() {
        auto one_byte_mem = engine.allocate_memory(cldnn::layout(ov::PartialShape{1}, data_types::u8, format::bfyx), false);
        return engine.reinterpret_buffer(*one_byte_mem, cldnn::layout(ov::PartialShape{0}, data_types::dynamic, format::bfyx));
    };
    auto make_scale_sym = [&](const std::vector<ov::float16>& v, int64_t E, int64_t ofm, int64_t G) {
        auto fmt = G > 1 ? format::byfx : format::bfyx;
        auto shape = G > 1 ? ov::PartialShape{E, ofm, G, 1} : ov::PartialShape{E, ofm, 1};
        auto mem = engine.allocate_memory(layout{shape, data_types::f16, fmt});
        set_values(mem, v);
        get_test_stream().finish();
        return mem;
    };

    auto create_f16_tensor = [&](const std::vector<ov::float16>& values, int64_t b, int64_t f, int64_t y, int64_t x) {
        auto mem = engine.allocate_memory({data_types::f16, format::bfyx, {b, f, y, x}});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    auto create_scalar_gate_tensor = [&](const std::vector<float>& values) {
        std::vector<ov::float16> fp16_values;
        for (float v : values)
            fp16_values.push_back(static_cast<ov::float16>(v));
        auto mem = engine.allocate_memory({data_types::f16, format::bfyx, {1, 1, 1, static_cast<int64_t>(values.size())}});
        set_values(mem, fp16_values);
        get_test_stream().finish();
        return mem;
    };

    auto hidden_states_mem = create_f16_tensor(hidden_states, config.batch_size, config.seq_len, config.hidden_size, 1);
    auto routing_weights_mem = create_f16_tensor(routing_weights, config.batch_size, config.seq_len, config.num_experts, 1);

    size_t group_num = config.hidden_size / config.group_size;
    size_t group_num2 = config.inter_size / config.group_size;

    // Expert Weights
    auto w0_weight_mem = create_weight_tensor(w0_q_packed, config.num_experts, config.inter_size, config.group_size, group_num);
    auto w0_scale_mem = make_scale_sym(w0_scale, config.num_experts, config.inter_size, group_num);
    auto w0_zp_mem = create_dynamic_zp_placeholder();

    auto w1_weight_mem = create_weight_tensor(w1_q_packed, config.num_experts, config.inter_size, config.group_size, group_num);
    auto w1_scale_mem = make_scale_sym(w1_scale, config.num_experts, config.inter_size, group_num);
    auto w1_zp_mem = create_dynamic_zp_placeholder();

    auto w2_weight_mem = create_weight_tensor(w2_q_packed, config.num_experts, config.hidden_size, config.group_size, group_num2);
    auto w2_scale_mem = make_scale_sym(w2_scale, config.num_experts, config.hidden_size, group_num2);
    auto w2_zp_mem = create_dynamic_zp_placeholder();

    // Shared Expert Weights
    auto s_gate_weight_mem = create_weight_tensor(s_gate_q_packed, 1, config.inter_size, config.group_size, group_num);
    auto s_gate_scale_mem = make_scale_sym(s_gate_scale, 1, config.inter_size, group_num);
    auto s_gate_zp_mem = create_dynamic_zp_placeholder();

    auto s_up_weight_mem = create_weight_tensor(s_up_q_packed, 1, config.inter_size, config.group_size, group_num);
    auto s_up_scale_mem = make_scale_sym(s_up_scale, 1, config.inter_size, group_num);
    auto s_up_zp_mem = create_dynamic_zp_placeholder();

    auto s_down_weight_mem = create_weight_tensor(s_down_q_packed, 1, config.hidden_size, config.group_size, group_num2);
    auto s_down_scale_mem = make_scale_sym(s_down_scale, 1, config.hidden_size, group_num2);
    auto s_down_zp_mem = create_dynamic_zp_placeholder();

    auto s_gate_scalar_mem = create_scalar_gate_tensor(s_gate_scalar_data);

    // Build topology
    topology topology;
    topology.add(input_layout("hidden_states", hidden_states_mem->get_layout()));
    topology.add(input_layout("routing_weights", routing_weights_mem->get_layout()));

    topology.add(data("w0_weight", w0_weight_mem));
    topology.add(data("w0_scale", w0_scale_mem));
    topology.add(data("w0_zp", w0_zp_mem));
    topology.add(data("w1_weight", w1_weight_mem));
    topology.add(data("w1_scale", w1_scale_mem));
    topology.add(data("w1_zp", w1_zp_mem));
    topology.add(data("w2_weight", w2_weight_mem));
    topology.add(data("w2_scale", w2_scale_mem));
    topology.add(data("w2_zp", w2_zp_mem));

    topology.add(data("s_gate_weight", s_gate_weight_mem));
    topology.add(data("s_gate_scale", s_gate_scale_mem));
    topology.add(data("s_gate_zp", s_gate_zp_mem));
    topology.add(data("s_up_weight", s_up_weight_mem));
    topology.add(data("s_up_scale", s_up_scale_mem));
    topology.add(data("s_up_zp", s_up_zp_mem));
    topology.add(data("s_down_weight", s_down_weight_mem));
    topology.add(data("s_down_scale", s_down_scale_mem));
    topology.add(data("s_down_zp", s_down_zp_mem));
    topology.add(data("s_gate_scalar", s_gate_scalar_mem));

    // Create MoERouterFused primitive (softmax for shared expert tests)
    MoERouterFused::Config router_config;
    router_config.num_expert = config.num_experts;
    router_config.top_k = config.top_k;
    router_config.routing_type = MoERouterFused::RoutingType::SOFTMAX;
    topology.add(moe_router_fused("router", {input_info("routing_weights")}, router_config));

    cldnn::MOECompressed::Config moe_config;
    moe_config.hidden_size = config.hidden_size;
    moe_config.inter_size = config.inter_size;
    moe_config.num_expert = config.num_experts;
    moe_config.top_k = config.top_k;
    moe_config.group_size = config.group_size;
    moe_config.out_type = data_types::f16;
    moe_config.num_shared_expert = 1;
    moe_config.has_zp = false;

    topology.add(moe_3gemm_fused_compressed("moe_3gemm_fused_compressed",
                                            {input_info("hidden_states"),
                                             input_info("router", 0),  // topk_weights
                                             input_info("router", 1),  // topk_indices
                                             input_info("w0_weight"),
                                             input_info("w0_scale"),
                                             input_info("w0_zp"),
                                             input_info("w1_weight"),
                                             input_info("w1_scale"),
                                             input_info("w1_zp"),
                                             input_info("w2_weight"),
                                             input_info("w2_scale"),
                                             input_info("w2_zp"),
                                             // Shared Expert Inputs (indices 12-21)
                                             input_info("s_gate_weight"),
                                             input_info("s_gate_scale"),
                                             input_info("s_gate_zp"),
                                             input_info("s_up_weight"),
                                             input_info("s_up_scale"),
                                             input_info("s_up_zp"),
                                             input_info("s_down_weight"),
                                             input_info("s_down_scale"),
                                             input_info("s_down_zp"),
                                             input_info("s_gate_scalar")},
                                            moe_config));

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, net_config);
    network.set_input_data("hidden_states", hidden_states_mem);
    network.set_input_data("routing_weights", routing_weights_mem);

    auto outputs = network.execute();
    auto output_prim = outputs.begin()->second.get_memory();
    get_test_stream().flush();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_prim, get_test_stream());

    auto ref_output =
        ref.run_reference_softmax(hidden_states, routing_weights, w0_data, w1_data, w2_data, s_gate_data, s_up_data, s_down_data, s_gate_scalar_data);

    const float tolerance = 0.5f * (config.hidden_size / 128);
    for (size_t i = 0; i < ref_output.size(); ++i) {
        EXPECT_NEAR(static_cast<float>(output_ptr[i]), static_cast<float>(ref_output[i]), tolerance);
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_compressed_gpu_shared_symmetric_random,
                         ::testing::Values(Moe3GemmTestParams{1, true, 128, 256, 4, 2, 128, true},
                                           Moe3GemmTestParams{16, true, 128, 256, 4, 2, 128, true},
                                           Moe3GemmTestParams{1, false, 128, 256, 4, 2, 128, true},
                                           Moe3GemmTestParams{16, false, 128, 256, 4, 2, 128, true},
                                           Moe3GemmTestParams{1, true, 256, 512, 4, 2, 256, true},
                                           Moe3GemmTestParams{1, false, 256, 512, 4, 2, 256, true},
                                           Moe3GemmTestParams{1, true, 512, 512, 4, 2, 512, true},
                                           Moe3GemmTestParams{1, false, 512, 512, 4, 2, 512, true},
                                           // Sub-128 group_size for symmetric shared expert.
                                           Moe3GemmTestParams{1, true, 128, 256, 4, 2, 64, true},
                                           Moe3GemmTestParams{1, false, 128, 256, 4, 2, 64, true},
                                           Moe3GemmTestParams{1, true, 256, 512, 4, 2, 64, true}));

// ----- get_expert_mask_from_gpu buffer overflow regression test -----
// Reproduces the bug where shape predictor flattens topk_id layout [N, top_k] ΓåÆ [N*top_k*1.1]
// and shape[0] is incorrectly used as token count, causing N*top_k*1.1 * top_k read overflow.
namespace {
struct expert_mask_test_result {
    std::vector<int8_t> pred_flag;
    std::vector<std::vector<int>> batch;
    std::vector<std::vector<int>> topk;
};

void build_expert_mask_cpu(const int32_t* topk_id_buf, int max_tokens, int max_topk, int max_expert_num,
                           expert_mask_test_result& result) {
    result.pred_flag.assign(max_expert_num, 0);
    result.batch.assign(max_expert_num, {});
    result.topk.assign(max_expert_num, {});
    for (int b = 0; b < max_tokens; b++) {
        auto* tok_p = &topk_id_buf[b * max_topk];
        for (int t = 0; t < max_topk; t++) {
            auto expert_no = tok_p[t];
            OPENVINO_ASSERT(expert_no >= 0 && expert_no < max_expert_num);
            result.batch[expert_no].push_back(b);
            result.topk[expert_no].push_back(t + b * max_topk);
            result.pred_flag[expert_no] = 1;
        }
    }
}
}  // namespace

TEST(moe_3gemm_expert_mask, shape_predictor_overflow_regression) {
    // Simulates Gemma4-26b MoE: 128 experts, top_k=8, 274 tokens in prefill
    constexpr int num_experts = 128;
    constexpr int top_k = 8;
    constexpr int actual_tokens = 274;
    // Shape predictor flattens [274,8]=2192 elements, applies ratio 1.1: 2411
    constexpr int predictor_shape0 = static_cast<int>(274 * 8 * 1.1);  // 2411

    // Buffer allocated by predictor: 2411 int32 elements (not 2411*8)
    std::vector<int32_t> buffer(predictor_shape0, 0);
    for (int i = 0; i < actual_tokens * top_k; i++) {
        buffer[i] = (i * 7) % num_experts;
    }

    // BUG: using predictor_shape0 as token count: reads 2411*8=19288 > buffer size 2411
    size_t buggy_read = static_cast<size_t>(predictor_shape0) * top_k;
    ASSERT_GT(buggy_read, buffer.size());

    // FIX: using actual_token_num from hidden_states: reads 274*8=2192 Γëñ buffer size 2411
    size_t correct_read = static_cast<size_t>(actual_tokens) * top_k;
    ASSERT_LE(correct_read, buffer.size());

    expert_mask_test_result result;
    ASSERT_NO_THROW(build_expert_mask_cpu(buffer.data(), actual_tokens, top_k, num_experts, result));

    int total = 0;
    for (int e = 0; e < num_experts; e++)
        total += static_cast<int>(result.batch[e].size());
    ASSERT_EQ(total, actual_tokens * top_k);
}

// ============================================================================
// Mixed weight dtypes across the three expert GEMMs.
//
// Each GEMM must be decoded with its own dtype. gate and up still have to agree on whether they are
// u4, because they read one SLM copy of the activations whose layout the gate dtype picks; down
// stages its own copy and is free.
//
// The reference uses the exact dequantized weights, so the tolerance only has to absorb f16
// accumulation, and a GEMM decoded with the other dtype's stride is far outside it.
// ============================================================================

struct MoeMixedDtypeParams {
    size_t seq_len;
    bool gate_up_u4;
    bool down_u4;
};

class moe_3gemm_compressed_gpu_mixed_dtype : public ::testing::TestWithParam<MoeMixedDtypeParams> {
public:
    static std::string GetTestCaseName(const testing::TestParamInfo<MoeMixedDtypeParams>& obj) {
        const auto& p = obj.param;
        return std::string(p.gate_up_u4 ? "gate_up_u4" : "gate_up_u8") + (p.down_u4 ? "_down_u4" : "_down_u8") + "_seq" +
               std::to_string(p.seq_len);
    }
};

TEST_P(moe_3gemm_compressed_gpu_mixed_dtype, per_gemm_decode_accuracy) {
    const auto& param = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }

    tests::random_generator rg(GET_SUITE_NAME);
    Moe3GemmConfig config;
    config.batch_size = 1;
    config.seq_len = param.seq_len;
    config.hidden_size = 128;
    config.inter_size = 256;
    config.num_experts = 4;
    config.top_k = 2;
    config.group_size = 128;
    // quantize(), pack() and dequantize() all key on config.is_u4, so each dtype gets its own reference.
    config.is_u4 = param.gate_up_u4;
    Moe3GemmReference gate_up_ref(config, rg);
    config.is_u4 = param.down_u4;
    Moe3GemmReference down_ref(config, rg);

    auto hidden_states = rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.hidden_size, -1.0f, 1.0f, 1000);
    auto routing_weights = rg.generate_random_1d<ov::float16>(config.batch_size * config.seq_len * config.num_experts, 0.0f, 1.0f, 1000);

    auto w0_data = rg.generate_random_1d<float>(config.num_experts * config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto w1_data = rg.generate_random_1d<float>(config.num_experts * config.hidden_size * config.inter_size, -1.0f, 0.0f, 1000);
    auto w2_data = rg.generate_random_1d<float>(config.num_experts * config.inter_size * config.hidden_size, -1.0f, 0.0f, 1000);
    for (size_t i = 0; i < config.num_experts * config.hidden_size * config.inter_size; ++i) {
        w0_data[i] /= 7.0f;
        w1_data[i] /= 11.0f;
        w2_data[i] /= 7.0f;
    }
    auto [w0_q, w0_scale, w0_zp] = gate_up_ref.quantize(w0_data, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto [w1_q, w1_scale, w1_zp] = gate_up_ref.quantize(w1_data, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto [w2_q, w2_scale, w2_zp] = down_ref.quantize(w2_data, config.num_experts, config.inter_size, config.hidden_size, config.group_size);
    auto w0_qdq = gate_up_ref.dequantize(w0_q, w0_scale, w0_zp, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto w1_qdq = gate_up_ref.dequantize(w1_q, w1_scale, w1_zp, config.num_experts, config.hidden_size, config.inter_size, config.group_size);
    auto w2_qdq = down_ref.dequantize(w2_q, w2_scale, w2_zp, config.num_experts, config.inter_size, config.hidden_size, config.group_size);

    const int64_t E = static_cast<int64_t>(config.num_experts);
    const int64_t group_num = static_cast<int64_t>(config.hidden_size / config.group_size);
    const int64_t group_num2 = static_cast<int64_t>(config.inter_size / config.group_size);

    auto make_weight = [&](Moe3GemmReference& r, const std::vector<uint8_t>& q, int64_t ofm, int64_t G) {
        auto dt = r.config.is_u4 ? data_types::u4 : data_types::u8;
        auto mem = engine.allocate_memory({dt, format::bfyx, {E, ofm, static_cast<int64_t>(config.group_size), G}});
        set_values(mem, r.pack(q));
        get_test_stream().finish();
        return mem;
    };
    // Logical [E, ofm, G]; physical [E, G, ofm] via byfx for G>1, plain bfyx for per-channel.
    auto make_scale = [&](const std::vector<ov::float16>& v, int64_t ofm, int64_t G) {
        auto fmt = G > 1 ? format::byfx : format::bfyx;
        auto shape = G > 1 ? ov::PartialShape{E, ofm, G, 1} : ov::PartialShape{E, ofm, 1};
        auto mem = engine.allocate_memory(layout{shape, data_types::f16, fmt});
        set_values(mem, v);
        get_test_stream().finish();
        return mem;
    };
    auto make_zp = [&](Moe3GemmReference& r, const std::vector<uint8_t>& v, int64_t ofm, int64_t G) {
        auto dt = r.config.is_u4 ? data_types::u4 : data_types::u8;
        auto fmt = G > 1 ? format::byfx : format::bfyx;
        auto shape = G > 1 ? ov::PartialShape{E, ofm, G, 1} : ov::PartialShape{E, ofm, 1};
        auto mem = engine.allocate_memory(layout{shape, dt, fmt});
        set_values(mem, r.pack(v));
        get_test_stream().finish();
        return mem;
    };
    auto create_f16_tensor_3d = [&](const std::vector<ov::float16>& values, int64_t d0, int64_t d1, int64_t d2) {
        auto mem = engine.allocate_memory(layout{ov::PartialShape{d0, d1, d2}, data_types::f16, format::bfyx});
        set_values(mem, values);
        get_test_stream().finish();
        return mem;
    };

    auto hidden_states_mem = create_f16_tensor_3d(hidden_states, config.batch_size, config.seq_len, config.hidden_size);
    auto routing_weights_mem = create_f16_tensor_3d(routing_weights, config.batch_size, config.seq_len, config.num_experts);

    const int64_t inter = static_cast<int64_t>(config.inter_size);
    const int64_t hidden = static_cast<int64_t>(config.hidden_size);

    topology topology;
    topology.add(input_layout("hidden_states", hidden_states_mem->get_layout()));
    topology.add(input_layout("routing_weights", routing_weights_mem->get_layout()));
    topology.add(data("w0_weight", make_weight(gate_up_ref, w0_q, inter, group_num)));
    topology.add(data("w0_scale", make_scale(w0_scale, inter, group_num)));
    topology.add(data("w0_zp", make_zp(gate_up_ref, w0_zp, inter, group_num)));
    topology.add(data("w1_weight", make_weight(gate_up_ref, w1_q, inter, group_num)));
    topology.add(data("w1_scale", make_scale(w1_scale, inter, group_num)));
    topology.add(data("w1_zp", make_zp(gate_up_ref, w1_zp, inter, group_num)));
    topology.add(data("w2_weight", make_weight(down_ref, w2_q, hidden, group_num2)));
    topology.add(data("w2_scale", make_scale(w2_scale, hidden, group_num2)));
    topology.add(data("w2_zp", make_zp(down_ref, w2_zp, hidden, group_num2)));

    MoERouterFused::Config router_config;
    router_config.num_expert = config.num_experts;
    router_config.top_k = config.top_k;
    router_config.routing_type = MoERouterFused::RoutingType::SOFTMAX;
    topology.add(moe_router_fused("router", std::vector<input_info>{input_info("routing_weights")}, router_config));

    cldnn::MOECompressed::Config moe_config;
    moe_config.hidden_size = config.hidden_size;
    moe_config.inter_size = config.inter_size;
    moe_config.num_expert = config.num_experts;
    moe_config.top_k = config.top_k;
    moe_config.group_size = config.group_size;
    moe_config.out_type = data_types::f16;
    moe_config.has_zp = true;

    std::vector<input_info> moe_inputs{input_info("hidden_states"),
                                       input_info("router", 0),
                                       input_info("router", 1),
                                       input_info("w0_weight"),
                                       input_info("w0_scale"),
                                       input_info("w0_zp"),
                                       input_info("w1_weight"),
                                       input_info("w1_scale"),
                                       input_info("w1_zp"),
                                       input_info("w2_weight"),
                                       input_info("w2_scale"),
                                       input_info("w2_zp")};
    topology.add(moe_3gemm_fused_compressed("moe", moe_inputs, moe_config));

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, net_config);
    network.set_input_data("hidden_states", hidden_states_mem);
    network.set_input_data("routing_weights", routing_weights_mem);

    auto outputs = network.execute();
    auto output_prim = outputs.begin()->second.get_memory();
    get_test_stream().flush();
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_prim, get_test_stream());

    auto ref_output = gate_up_ref.run_reference_softmax(hidden_states, routing_weights, w0_qdq, w1_qdq, w2_qdq);
    const float tolerance = 0.15f;
    bool all_zero = true;
    for (size_t i = 0; i < ref_output.size(); ++i) {
        if (static_cast<float>(output_ptr[i]) != 0.0f)
            all_zero = false;
        ASSERT_NEAR(static_cast<float>(output_ptr[i]), static_cast<float>(ref_output[i]), tolerance) << "i = " << i;
    }
    ASSERT_FALSE(all_zero) << "output is all zeros - the MoE stage was silently skipped";
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_compressed_gpu_mixed_dtype,
                         ::testing::Values(
                             // Decode GEMV, single token.
                             MoeMixedDtypeParams{1, false, true},
                             MoeMixedDtypeParams{1, true, false},
                             // Batched GEMV (MTP-style token counts).
                             MoeMixedDtypeParams{4, false, true},
                             MoeMixedDtypeParams{16, true, false},
                             // Just above the 32-token batched-GEMV threshold: the prefill GEMM path.
                             MoeMixedDtypeParams{33, false, true},
                             MoeMixedDtypeParams{33, true, false}),
                         moe_3gemm_compressed_gpu_mixed_dtype::GetTestCaseName);

// u3 experts: decode on the moe_3gemm_int3 batched GEMV, prefill on OneDNN grouped GEMM
struct Moe3GemmU3TestParams {
    size_t seq_len;
    size_t hidden_size;
    size_t inter_size;
    size_t num_experts;
    size_t top_k;
    size_t group_size;
    size_t batched_gemv_threshold = 32;
    bool has_zp = true;
    bool is_caching_test = false;
    bool has_shared_expert = false;
};

class moe_3gemm_compressed_gpu_u3 : public ::testing::TestWithParam<Moe3GemmU3TestParams> {};

// LSB-first bit stream: value i occupies bits [3i, 3i + 3)
static std::vector<uint8_t> pack_u3(const std::vector<uint8_t>& values) {
    std::vector<uint8_t> packed((values.size() * 3 + 7) / 8, 0);
    for (size_t i = 0; i < values.size(); ++i) {
        const size_t bit = 3 * i;
        const uint32_t v = static_cast<uint32_t>(values[i] & 7u) << (bit % 8);
        packed[bit / 8] |= static_cast<uint8_t>(v);
        if (v > 0xFF) {
            packed[bit / 8 + 1] |= static_cast<uint8_t>(v >> 8);
        }
    }
    return packed;
}

TEST_P(moe_3gemm_compressed_gpu_u3, moe_accuracy_test_u3) {
    const auto& param = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }

    tests::random_generator rg(GET_SUITE_NAME);
    Moe3GemmConfig config;
    config.batch_size = 1;
    config.seq_len = param.seq_len;
    config.hidden_size = param.hidden_size;
    config.inter_size = param.inter_size;
    config.num_experts = param.num_experts;
    config.top_k = param.top_k;
    config.group_size = param.group_size;
    config.is_u4 = true;  // quantizes to [0, 7], the u3 range
    config.has_shared_expert = param.has_shared_expert;
    Moe3GemmReference ref(config, rg);

    auto hidden_states = rg.generate_random_1d<ov::float16>(config.seq_len * config.hidden_size, -1.0f, 1.0f, 1000);
    auto routing_weights = rg.generate_random_1d<ov::float16>(config.seq_len * config.num_experts, 0.0f, 1.0f, 1000);

    const auto hidden = static_cast<int64_t>(config.hidden_size);
    const auto gs = static_cast<int64_t>(config.group_size);
    topology topology;
    std::vector<input_info> moe_inputs{input_info("hidden_states"), input_info("router", 0), input_info("router", 1)};
    // Gate, up and down of `experts` experts, quantized to u3 and added to the topology. Returns their dequantized
    // values for the reference.
    auto add_experts = [&](const std::string& prefix, size_t experts) {
        const auto E = static_cast<int64_t>(experts);
        // Weights [E, N, K] as a u3 stream; scales and zero points logically [E, N, G], physically [E, G, N]
        auto make_weight = [&](const std::vector<uint8_t>& values, int64_t n, int64_t groups) {
            auto mem = engine.allocate_memory({data_types::u3, format::bfyx, {E, n, gs, groups}});
            set_values(mem, pack_u3(values));
            return mem;
        };
        auto make_scale = [&](const std::vector<ov::float16>& v, int64_t n, int64_t groups) {
            auto mem = engine.allocate_memory(layout{ov::PartialShape{E, n, groups, 1}, data_types::f16, format::byfx});
            set_values(mem, v);
            return mem;
        };
        auto make_zp = [&](const std::vector<uint8_t>& v, int64_t n, int64_t groups) {
            if (!param.has_zp) {
                auto one_byte_mem = engine.allocate_memory(cldnn::layout(ov::PartialShape{1}, data_types::u8, format::bfyx), false);
                return engine.reinterpret_buffer(*one_byte_mem, cldnn::layout(ov::PartialShape{0}, data_types::dynamic, format::bfyx));
            }
            auto mem = engine.allocate_memory(layout{ov::PartialShape{E, n, groups, 1}, data_types::u8, format::byfx});
            set_values(mem, v);
            return mem;
        };
        std::array<std::vector<float>, 3> qdq;
        for (size_t i = 0; i < 3; ++i) {
            const bool down = i == 2;
            const size_t k = down ? config.inter_size : config.hidden_size;
            const size_t n = down ? config.hidden_size : config.inter_size;
            const auto groups = static_cast<int64_t>(k / config.group_size);
            auto values = rg.generate_random_1d<float>(experts * k * n, -1.0f, 1.0f, 1000);
            for (auto& v : values) {
                v /= i == 1 ? 11.0f : 7.0f;
            }
            auto [q, scale, zp] = ref.quantize(values, experts, k, n, config.group_size);
            // Without a zero point the weights dequantize as q * scale
            if (!param.has_zp) {
                std::fill(zp.begin(), zp.end(), uint8_t{0});
            }
            qdq[i] = ref.dequantize(q, scale, zp, experts, k, n, config.group_size);
            const std::string name = prefix + std::to_string(i);
            topology.add(data(name + "_weight", make_weight(q, static_cast<int64_t>(n), groups)));
            topology.add(data(name + "_scale", make_scale(scale, static_cast<int64_t>(n), groups)));
            topology.add(data(name + "_zp", make_zp(zp, static_cast<int64_t>(n), groups)));
            moe_inputs.insert(moe_inputs.end(), {input_info(name + "_weight"), input_info(name + "_scale"), input_info(name + "_zp")});
        }
        return qdq;
    };
    const auto w_qdq = add_experts("w", config.num_experts);
    std::array<std::vector<float>, 3> s_qdq;
    std::vector<float> s_gate_scalar;
    if (param.has_shared_expert) {
        s_qdq = add_experts("s", 1);
        auto s_gate_scalar_f16 = rg.generate_random_1d<ov::float16>(config.hidden_size, -0.1f, 0.1f, 1000);
        s_gate_scalar.assign(s_gate_scalar_f16.begin(), s_gate_scalar_f16.end());
        auto mem = engine.allocate_memory({data_types::f16, format::bfyx, {1, 1, 1, hidden}});
        set_values(mem, s_gate_scalar_f16);
        topology.add(data("s_gate_scalar", mem));
        moe_inputs.push_back(input_info("s_gate_scalar"));
    }

    auto hidden_states_mem = engine.allocate_memory(layout{ov::PartialShape{1, static_cast<int64_t>(config.seq_len), hidden}, data_types::f16, format::bfyx});
    set_values(hidden_states_mem, hidden_states);
    auto routing_weights_mem = engine.allocate_memory(
        layout{ov::PartialShape{1, static_cast<int64_t>(config.seq_len), static_cast<int64_t>(config.num_experts)}, data_types::f16, format::bfyx});
    set_values(routing_weights_mem, routing_weights);
    get_test_stream().finish();

    topology.add(input_layout("hidden_states", hidden_states_mem->get_layout()));
    topology.add(input_layout("routing_weights", routing_weights_mem->get_layout()));

    MoERouterFused::Config router_config;
    router_config.num_expert = config.num_experts;
    router_config.top_k = config.top_k;
    topology.add(moe_router_fused("router", {input_info("routing_weights")}, router_config));

    cldnn::MOECompressed::Config moe_config;
    moe_config.hidden_size = config.hidden_size;
    moe_config.inter_size = config.inter_size;
    moe_config.num_expert = config.num_experts;
    moe_config.top_k = config.top_k;
    moe_config.group_size = config.group_size;
    moe_config.out_type = data_types::f16;
    moe_config.has_zp = param.has_zp;
    moe_config.num_shared_expert = param.has_shared_expert ? 1 : 0;
    topology.add(moe_3gemm_fused_compressed("moe", moe_inputs, moe_config));

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    net_config.set_property(ov::intel_gpu::moe_batched_gemv_threshold(param.batched_gemv_threshold));
    auto network = get_network(engine, topology, net_config, get_test_stream_ptr(), param.is_caching_test);
    network->set_input_data("hidden_states", hidden_states_mem);
    network->set_input_data("routing_weights", routing_weights_mem);
    auto outputs = network->execute();
    auto output_mem = outputs.at("moe").get_memory();

    const auto moe_inst = network->get_primitive("moe");
    const auto executed_kernels = moe_inst->get_impl()->get_kernels_dump_info(*moe_inst->get_impl_params()).get_entries();
    // Threshold 0 selects the per-device default, which is at least 2 tokens
    const size_t threshold = param.batched_gemv_threshold != 0 ? param.batched_gemv_threshold : 2;
    const bool expect_gemv = param.seq_len <= threshold;
    for (const char* kernel_name : {"moe_3gemm_int3_gemv_gate_up", "moe_3gemm_int3_gemv_down"}) {
        ASSERT_EQ(executed_kernels.find(kernel_name) != std::string::npos, expect_gemv) << kernel_name << ", executed kernels: " << executed_kernels;
    }

    auto ref_output = ref.run_reference_softmax(hidden_states, routing_weights, w_qdq[0], w_qdq[1], w_qdq[2], s_qdq[0], s_qdq[1], s_qdq[2], s_gate_scalar);
    cldnn::mem_lock<ov::float16, mem_lock_type::read> output_ptr(output_mem, get_test_stream());
    ASSERT_EQ(output_ptr.size(), ref_output.size());
    // The batched GEMV and OneDNN compute on f16 activations and stay within ~0.2% of the output range
    float ref_max = 0.0f;
    for (const auto& v : ref_output) {
        ref_max = std::max(ref_max, std::abs(static_cast<float>(v)));
    }
    const float tolerance = 0.005f * ref_max + 0.01f;
    for (size_t i = 0; i < ref_output.size(); ++i) {
        ASSERT_NEAR(static_cast<float>(output_ptr[i]), static_cast<float>(ref_output[i]), tolerance) << "i = " << i;
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_compressed_gpu_u3,
                         ::testing::Values(
                             // decode: batched GEMV, one and several tokens
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128},
                             Moe3GemmU3TestParams{8, 512, 512, 8, 2, 128},
                             // prefill past the threshold: OneDNN grouped GEMM
                             Moe3GemmU3TestParams{4, 512, 512, 8, 2, 128, 1},
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128},
                             // 64- and 32-value weight groups, and per-channel scales and zero points
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 64},
                             Moe3GemmU3TestParams{4, 512, 512, 8, 2, 32},
                             Moe3GemmU3TestParams{2, 512, 512, 8, 2, 512},
                             // no zero point
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128, 32, false},
                             Moe3GemmU3TestParams{8, 512, 512, 8, 2, 64, 32, false},
                             // default threshold (per device)
                             Moe3GemmU3TestParams{2, 512, 512, 8, 2, 128, 0},
                             // model cache; the threshold must survive the import
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128, 32, true, true},
                             Moe3GemmU3TestParams{4, 512, 512, 8, 2, 128, 1, true, true},
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128, 32, true, true},
                             // u3 shared expert: an extra GEMV slot per token (decode), OneDNN (prefill)
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128, 32, true, false, true},
                             Moe3GemmU3TestParams{8, 512, 512, 8, 2, 128, 32, true, false, true},
                             Moe3GemmU3TestParams{4, 512, 512, 8, 2, 64, 32, false, false, true},
                             Moe3GemmU3TestParams{40, 512, 512, 4, 2, 128, 32, true, false, true},
                             Moe3GemmU3TestParams{1, 512, 512, 8, 2, 128, 32, true, true, true}));

// The batched GEMV kernels walk K in chunks of min(group sizes, 128) and run N in blocks of N_BLOCK * SUBGROUP_NUM (32).
// Per-channel quantization makes the group size equal to K, so an unaligned hidden_size or inter_size has no correct
// kernel path and would also enqueue a non-uniform mlp_gate_up / mlp_down work-group. Such shapes must fail to compile.
class moe_3gemm_unsupported_gemv_shape : public ::testing::TestWithParam<std::tuple<size_t, size_t, bool>> {};

TEST_P(moe_3gemm_unsupported_gemv_shape, per_channel_throws) {
    const auto [hidden_size, inter_size, is_dynamic] = GetParam();
    auto& engine = get_test_engine();
    if (!engine.get_device_info().supports_immad) {
        GTEST_SKIP() << "No immad support";
    }
    const int64_t e = 4, h = static_cast<int64_t>(hidden_size), in = static_cast<int64_t>(inter_size), tokens = 4;
    auto make_data = [&](data_types dt, ov::PartialShape shape) {
        return engine.allocate_memory(layout{shape, dt, format::bfyx});
    };

    topology topology;
    const auto token_dim = is_dynamic ? ov::Dimension::dynamic() : ov::Dimension(tokens);
    topology.add(input_layout("hidden_states", layout{ov::PartialShape{1, token_dim, h}, data_types::f16, format::bfyx}));
    topology.add(input_layout("routing_weights", layout{ov::PartialShape{1, token_dim, e}, data_types::f16, format::bfyx}));
    topology.add(data("w0_weight", make_data(data_types::u8, {e, in, h, 1})));
    topology.add(data("w0_scale", make_data(data_types::f16, {e, in, 1})));
    topology.add(data("w0_zp", make_data(data_types::u8, {e, in, 1})));
    topology.add(data("w1_weight", make_data(data_types::u8, {e, in, h, 1})));
    topology.add(data("w1_scale", make_data(data_types::f16, {e, in, 1})));
    topology.add(data("w1_zp", make_data(data_types::u8, {e, in, 1})));
    topology.add(data("w2_weight", make_data(data_types::u8, {e, h, in, 1})));
    topology.add(data("w2_scale", make_data(data_types::f16, {e, h, 1})));
    topology.add(data("w2_zp", make_data(data_types::u8, {e, h, 1})));

    MoERouterFused::Config router_config;
    router_config.num_expert = e;
    router_config.top_k = 2;
    topology.add(moe_router_fused("router", {input_info("routing_weights")}, router_config));

    cldnn::MOECompressed::Config moe_config;
    moe_config.hidden_size = hidden_size;
    moe_config.inter_size = inter_size;
    moe_config.num_expert = e;
    moe_config.top_k = 2;
    moe_config.group_size = std::numeric_limits<size_t>::max();  // per-channel
    moe_config.out_type = data_types::f16;
    moe_config.has_zp = true;
    topology.add(moe_3gemm_fused_compressed("moe",
                                            {input_info("hidden_states"),
                                             input_info("router", 0),
                                             input_info("router", 1),
                                             input_info("w0_weight"),
                                             input_info("w0_scale"),
                                             input_info("w0_zp"),
                                             input_info("w1_weight"),
                                             input_info("w1_scale"),
                                             input_info("w1_zp"),
                                             input_info("w2_weight"),
                                             input_info("w2_scale"),
                                             input_info("w2_zp")},
                                            moe_config));

    auto net_config = get_test_default_config(engine);
    net_config.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    if (is_dynamic) {
        // The model build succeeds for the dynamic shape case, even though there is no corresponding impl.
        network net(engine, topology, net_config);
        auto hidden_states_mem = make_data(data_types::f16, {1, tokens, h});
        auto routing_weights_mem = make_data(data_types::f16, {1, tokens, e});
        set_values(hidden_states_mem, std::vector<ov::float16>(tokens * h, ov::float16(0.1f)));
        std::vector<ov::float16> routing_weights(tokens * e);
        for (size_t i = 0; i < routing_weights.size(); ++i) {
            routing_weights[i] = ov::float16(static_cast<float>(i % e));
        }
        set_values(routing_weights_mem, routing_weights);
        net.set_input_data("hidden_states", hidden_states_mem);
        net.set_input_data("routing_weights", routing_weights_mem);
        // Must throw an explicit compile failure instead of a silent segfault for unsupported shapes.
        OV_EXPECT_THROW(net.execute(), ov::Exception, ::testing::HasSubstr("MoE GEMV kernel"));
    } else {
        OV_EXPECT_THROW(network net(engine, topology, net_config), ov::Exception, ::testing::HasSubstr("MoE GEMV kernel"));
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         moe_3gemm_unsupported_gemv_shape,
                         ::testing::Values(std::make_tuple(size_t{128}, size_t{1000}, false),   // mlp_gate_up N = inter_size
                                           std::make_tuple(size_t{128}, size_t{1000}, true),    // dynamic tokens
                                           std::make_tuple(size_t{1000}, size_t{128}, false),   // mlp_down N = hidden_size
                                           std::make_tuple(size_t{1000}, size_t{128}, true)));  // dynamic tokens
