// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <cstring>
#include <string>
#include <vector>

#include "common/functions.hpp"
#include "common/npu_test_env_cfg.hpp"
#include "common/utils.hpp"
#include "intel_npu/config/options.hpp"
#include "intel_npu/npu_private_properties.hpp"
#include "openvino/core/rt_info/weightless_caching_attributes.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "shared_test_classes/base/ov_behavior_test_utils.hpp"
#include "transformations/common_optimizations/convert_gguf_weights.hpp"
#include "transformations/utils/gguf_quants.hpp"

namespace {

class TestPluginCompilerCompilationNPU : public ov::test::behavior::OVPluginTestBase,
                                         public testing::WithParamInterface<std::tuple<std::string, ov::AnyMap>> {
public:
    void SetUp() override {
        std::tie(target_device, configuration) = GetParam();
        OVPluginTestBase::SetUp();
    }

    static std::string getTestCaseName(const testing::TestParamInfo<std::tuple<std::string, ov::AnyMap>>& obj) {
        std::string targetDevice;
        ov::AnyMap configuration;
        std::tie(targetDevice, configuration) = obj.param;
        std::replace(targetDevice.begin(), targetDevice.end(), ':', '.');
        std::ostringstream result;
        result << "targetDevice=" << targetDevice << "_";
        result << "targetPlatform=" << ov::test::utils::getTestsPlatformFromEnvironmentOr(targetDevice) << "_";
        if (!configuration.empty()) {
            using namespace ov::test::utils;
            for (auto& configItem : configuration) {
                result << "configItem=" << configItem.first << "_";
                configItem.second.print(result);
            }
        }
        return result.str();
    }

protected:
    ov::AnyMap configuration;
    std::shared_ptr<ov::Core> core = ov::test::utils::PluginCache::get().core();
};

TEST_P(TestPluginCompilerCompilationNPU, compileWithDefaultCompilerConfig) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED() {
        const auto& model = buildSingleLayerSoftMaxNetwork();
        ov::CompiledModel compiledModel;
        OV_ASSERT_NO_THROW(compiledModel = core->compile_model(model, target_device, configuration));
        std::stringstream modelStream;
        OV_ASSERT_NO_THROW(compiledModel.export_model(modelStream));
    }
}

TEST_P(TestPluginCompilerCompilationNPU, compileAndQueryGGUFFileWeights) {
    SKIP_IF_CURRENT_TEST_IS_DISABLED() {
        constexpr size_t channels = 32;
        constexpr size_t width = 256;
        constexpr size_t block_bytes = 144;
        const ov::float16 scale(1.f);
        std::vector<uint8_t> packed(channels * block_bytes, 0x11);
        for (size_t offset = 0; offset < packed.size(); offset += block_bytes) {
            std::memcpy(packed.data() + offset, &scale, sizeof(scale));
            std::memset(packed.data() + offset + sizeof(scale), 0, sizeof(scale));
        }
        auto bytes = ov::op::v0::Constant::create(ov::element::u8, {packed.size()}, packed);
        const auto& attribute_type = ov::WeightlessCacheAttribute::get_type_info_static();
        bytes->get_rt_info()[attribute_type] = ov::WeightlessCacheAttribute(bytes->get_byte_size(), 0, ov::element::u8);
        auto weights = std::make_shared<ov::op::internal::GGUFFileWeight>(bytes,
                                                                       ov::Shape{channels, width},
                                                                       ov::frontend::gguf::GGUF_TYPE_Q4_K,
                                                                       "projection.weight");
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, width});
        auto projection = std::make_shared<ov::op::v0::MatMul>(input, weights, false, true);
        projection->set_friendly_name("projection");
        auto model = std::make_shared<ov::Model>(ov::OutputVector{projection}, ov::ParameterVector{input});
        model->set_rt_info(std::string("GGUF"), "gguf_file", "source");

        ov::SupportedOpsMap supportedOps;
        OV_ASSERT_NO_THROW(supportedOps = core->query_model(model, target_device, configuration));
        EXPECT_EQ(supportedOps.count(projection->get_friendly_name()), 1u);
        EXPECT_EQ(projection->get_input_node_shared_ptr(1), weights);

        ov::CompiledModel compiledModel;
        OV_ASSERT_NO_THROW(compiledModel = core->compile_model(model, target_device, configuration));
        EXPECT_EQ(compiledModel.output().get_shape(), (ov::Shape{1, channels}));

        auto weightless_config = configuration;
        weightless_config.insert(ov::enable_weightless(true));
        OV_ASSERT_NO_THROW(compiledModel = core->compile_model(model, target_device, weightless_config));
        EXPECT_EQ(compiledModel.output().get_shape(), (ov::Shape{1, channels}));
        EXPECT_EQ(model->get_results().front()->get_input_node_shared_ptr(0), projection);
        EXPECT_EQ(projection->get_input_node_shared_ptr(1), weights);
        EXPECT_EQ(weights->get_input_node_shared_ptr(0), bytes);
        EXPECT_EQ(bytes->get_rt_info().at(attribute_type).as<ov::WeightlessCacheAttribute>().bin_offset, 0u);
    }
}

const std::vector<ov::AnyMap> configs = {
    {{"NPU_COMPILER_TYPE", "PLUGIN"}, {"NPU_PLATFORM", "NPU4000"}, {"NPU_CREATE_EXECUTOR", "0"}},
    {{"NPU_COMPILER_TYPE", "PLUGIN"}, {"NPU_PLATFORM", "NPU5010"}, {"NPU_CREATE_EXECUTOR", "0"}},
    {{"NPU_COMPILER_TYPE", "PLUGIN"}, {"NPU_PLATFORM", "NPU5020"}, {"NPU_CREATE_EXECUTOR", "0"}},
    {{"NPU_COMPILER_TYPE", "PLUGIN"}, {"NPU_PLATFORM", "NPU6010"}, {"NPU_CREATE_EXECUTOR", "0"}}};

INSTANTIATE_TEST_SUITE_P(smoke_BehaviorTest,
                         TestPluginCompilerCompilationNPU,
                         ::testing::Combine(::testing::Values(ov::test::utils::DEVICE_NPU),
                                            ::testing::ValuesIn(configs)),
                         TestPluginCompilerCompilationNPU::getTestCaseName);

}  // namespace
