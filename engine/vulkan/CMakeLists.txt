# vulkan/ - Strata on Linux Vulkan (Apple Silicon asahi first, then any
# conforming compute device). Own CMake project like metal/ and sycl/, never
# part of the CUDA / HIP / SYCL builds. See docs/PORT_PLAN.md.
#
# Layout mirrors metal/: vk_rt is the runtime face (the mtl_rt equivalent);
# strata_vulkan_host / strata_vulkan_kernels land with the Phase-2 model
# runner (src/inkling2/vulkan/).
cmake_minimum_required(VERSION 3.24)
project(strata_vulkan LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Vulkan REQUIRED)

# Runtime GLSL->SPIR-V via shaderc when present; otherwise kernels must be
# precompiled to .spv at build time (glslangValidator) and compile() loads them.
find_library(SHADERC_COMBINED shaderc_combined)
find_library(SHADERC_SHARED shaderc_shared shaderc)
if(SHADERC_SHARED)
  set(VK_SHADERC_LIB ${SHADERC_SHARED})
elseif(SHADERC_COMBINED)
  find_library(SPIRV_TOOLS_LIB SPIRV-Tools)
  find_library(SPIRV_TOOLS_OPT_LIB SPIRV-Tools-opt)
  set(VK_SHADERC_LIB ${SHADERC_COMBINED} ${SPIRV_TOOLS_OPT_LIB} ${SPIRV_TOOLS_LIB})
endif()

add_library(vk_rt STATIC src/vk_rt.cpp)
target_include_directories(vk_rt PUBLIC ${Vulkan_INCLUDE_DIRS})
target_link_libraries(vk_rt PUBLIC Vulkan::Vulkan)
if(VK_SHADERC_LIB)
  target_compile_definitions(vk_rt PRIVATE STRATA_VK_SHADERC=1)
  target_link_libraries(vk_rt PRIVATE ${VK_SHADERC_LIB})
endif()

add_executable(vk_hello tests/vk_hello.cpp)
target_link_libraries(vk_hello PRIVATE vk_rt)
add_executable(vk_transfer_test tests/vk_transfer_test.cpp)
target_link_libraries(vk_transfer_test PRIVATE vk_rt)
add_executable(vk_drain_budget_test tests/vk_drain_budget_test.cpp)
target_link_libraries(vk_drain_budget_test PRIVATE vk_rt)
add_executable(f32_mv_test tests/f32_mv_test.cpp)
target_link_libraries(f32_mv_test vk_rt)
add_executable(q4k_mv_test tests/q4k_mv_test.cpp)
target_link_libraries(q4k_mv_test PRIVATE vk_rt)
add_executable(q4k_gemm_test tests/q4k_gemm_test.cpp)
target_link_libraries(q4k_gemm_test PRIVATE vk_rt)
add_executable(q5_gemm_test tests/q5_gemm_test.cpp)
target_link_libraries(q5_gemm_test PRIVATE vk_rt)
add_executable(q8_gemm_test tests/q8_gemm_test.cpp)
target_link_libraries(q8_gemm_test PRIVATE vk_rt)
add_executable(q6_gemm_test tests/q6_gemm_test.cpp)
target_link_libraries(q6_gemm_test PRIVATE vk_rt)
add_executable(iq2xxs_mv_test tests/iq2xxs_mv_test.cpp)
target_link_libraries(iq2xxs_mv_test PRIVATE vk_rt)
add_executable(iq2xs_mv_test tests/iq2xs_mv_test.cpp)
target_link_libraries(iq2xs_mv_test PRIVATE vk_rt)
add_executable(iq2s_mv_test tests/iq2s_mv_test.cpp)
target_link_libraries(iq2s_mv_test PRIVATE vk_rt)
add_executable(q6k_mv_test tests/q6k_mv_test.cpp)
target_link_libraries(q6k_mv_test PRIVATE vk_rt)
add_executable(iq4nl_embed_test tests/iq4nl_embed_test.cpp)
target_link_libraries(iq4nl_embed_test PRIVATE vk_rt)
add_executable(q5k_unembed_test tests/q5k_unembed_test.cpp)
target_link_libraries(q5k_unembed_test PRIVATE vk_rt)
add_executable(iq3xxs_mv_test tests/iq3xxs_mv_test.cpp)
target_link_libraries(iq3xxs_mv_test PRIVATE vk_rt)
add_executable(q4_gguf_test tests/q4_gguf_test.cpp src/q4_gguf.cpp)
target_include_directories(q4_gguf_test PRIVATE src)
add_executable(gdn_prep_test tests/gdn_prep_test.cpp)
target_link_libraries(gdn_prep_test PRIVATE vk_rt)
add_executable(gdn_step_test tests/gdn_step_test.cpp)
target_link_libraries(gdn_step_test PRIVATE vk_rt)
add_executable(gdn_norm_gate_test tests/gdn_norm_gate_test.cpp)
target_link_libraries(gdn_norm_gate_test PRIVATE vk_rt)
add_executable(q8_0_mv_test tests/q8_0_mv_test.cpp)
target_link_libraries(q8_0_mv_test PRIVATE vk_rt)
add_executable(hc_glue_test tests/hc_glue_test.cpp)
target_link_libraries(hc_glue_test PRIVATE vk_rt)
add_executable(qsa_test tests/qsa_test.cpp)
target_link_libraries(qsa_test PRIVATE vk_rt)
add_executable(moe_glue_test tests/moe_glue_test.cpp)
target_link_libraries(moe_glue_test PRIVATE vk_rt)
add_executable(ple_test tests/ple_test.cpp)
target_link_libraries(ple_test PRIVATE vk_rt)
add_library(q4_runner STATIC src/q4_runner.cpp src/q4_gguf.cpp)
target_link_libraries(q4_runner PUBLIC vk_rt)
add_executable(q4_runner_test tests/q4_runner_test.cpp)
target_link_libraries(q4_runner_test PRIVATE q4_runner)

# Phase 2+: strata_vulkan_host (shared engine core from ../src compiled as
# CXX) + strata_vulkan_kernels (src/engine/*.cpp Vulkan impls + generated
# stubs via tools/gen_stubs.py --vulkan).
