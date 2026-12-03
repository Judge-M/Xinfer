cmake_minimum_required(VERSION 3.28)
if(POLICY CMP0141)
  cmake_policy(SET CMP0141 NEW)
endif()
if(WIN32)
  set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "Embedded" CACHE STRING "MSVC debug format")
  set(CMAKE_TRY_COMPILE_CONFIGURATION "Release" CACHE STRING "Try-compile configuration")
endif()

include(cmake/NinferPlatform.cmake)

project(ninfer LANGUAGES C CXX CUDA)
ninfer_validate_platform()

# --- Global settings ---------------------------------------------------------
option(NINFER_BUILD_ENGINE "Build models, frontend and Engine" ON)
option(NINFER_BUILD_APPS "Build the NInfer CLI, server and perplexity evaluator" ON)
option(BUILD_TESTING "Build NInfer tests" OFF)
option(NINFER_BUILD_BENCHMARKS "Build NInfer benchmarks" OFF)
option(NINFER_ENABLE_DISTRIBUTED "Build distributed execution and NCCL communication" OFF)
option(NINFER_DIRECTSTORAGE "Enable Microsoft DirectStorage 1.4.0 NVMe-to-GPU weight streaming and Disk KV" ON)

if(NINFER_BUILD_APPS AND NOT NINFER_BUILD_ENGINE)
  message(FATAL_ERROR "NINFER_BUILD_APPS requires NINFER_BUILD_ENGINE")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)        # clangd / IDE tooling
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL PROPERTY JOB_POOLS ninfer_link=1)
  set(CMAKE_JOB_POOL_LINK ninfer_link)
endif()

# Tests also exercise product input, logging and protocol adapters.
set(NINFER_BUILD_PRODUCT_SUPPORT OFF)
if(NINFER_BUILD_ENGINE AND (NINFER_BUILD_APPS OR BUILD_TESTING))
  set(NINFER_BUILD_PRODUCT_SUPPORT ON)
endif()

if(MSVC)
  add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>")
endif()

include(cmake/Dependencies.cmake)
include(cmake/NinferTargets.cmake)

# Project binaries share the same libraries and CUDA runtime. These defaults are
# set after third-party targets so their build policies remain independent.
if(WIN32)
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS
    CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING NINFER_TMA_STAGED_DESCRIPTORS=1)
  if(MSVC)
    add_compile_options(
      "$<$<COMPILE_LANGUAGE:C,CXX>:/Zc:preprocessor>"
      "$<$<COMPILE_LANGUAGE:C,CXX>:/Zc:__cplusplus>"
      "$<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>"
      "$<$<COMPILE_LANGUAGE:C,CXX>:/EHsc>"
      "$<$<COMPILE_LANGUAGE:C,CXX>:/bigobj>"
      "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor,/Zc:__cplusplus,/utf-8,/EHsc,/bigobj>"
    )
    add_link_options($<HOST_LINK:/NODEFAULTLIB:LIBCMT>)
  endif()
else()
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
endif()
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin")
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
set(CMAKE_LINK_DEPENDS_NO_SHARED ON)

# --- Subdirectories ----------------------------------------------------------
add_subdirectory(src)
if(NINFER_BUILD_APPS)
  add_subdirectory(apps)
endif()
if(BUILD_TESTING)
  enable_testing()
  add_subdirectory(tests)
endif()
if(NINFER_BUILD_BENCHMARKS)
  add_subdirectory(bench)
endif()
