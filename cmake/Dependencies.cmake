find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

if(WIN32)
  set(NINFER_CUDART_TARGET CUDA::cudart_static)
  set(_ninfer_default_vcpkg_root "${PROJECT_SOURCE_DIR}/vcpkg_installed/x64-windows")
  if(EXISTS "${_ninfer_default_vcpkg_root}" AND NOT DEFINED NINFER_VCPKG_INSTALLED)
    set(NINFER_VCPKG_INSTALLED "${_ninfer_default_vcpkg_root}")
  endif()
  if(DEFINED NINFER_VCPKG_INSTALLED AND EXISTS "${NINFER_VCPKG_INSTALLED}")
    list(PREPEND CMAKE_PREFIX_PATH "${NINFER_VCPKG_INSTALLED}")
    set(NINFER_VCPKG_BIN_DIR "${NINFER_VCPKG_INSTALLED}/bin" CACHE INTERNAL "vcpkg runtime DLL directory")
  endif()
else()
  set(NINFER_CUDART_TARGET CUDA::cudart)
endif()

if(WIN32 AND NINFER_DIRECTSTORAGE)
  set(NINFER_DS14_ROOT "${PROJECT_SOURCE_DIR}/third_party/directstorage-1.4.0/native")
  if(NOT EXISTS "${NINFER_DS14_ROOT}/include/dstorage.h" OR
     NOT EXISTS "${NINFER_DS14_ROOT}/lib/x64/dstorage.lib")
    message(FATAL_ERROR "DirectStorage 1.4.0 SDK not found under ${NINFER_DS14_ROOT}")
  endif()
  set(NINFER_DS14_BIN_DIR "${NINFER_DS14_ROOT}/bin/x64" CACHE INTERNAL "DirectStorage 1.4.0 DLL directory")
  add_library(ninfer::directstorage INTERFACE IMPORTED GLOBAL)
  target_include_directories(ninfer::directstorage INTERFACE "${NINFER_DS14_ROOT}/include")
  target_link_libraries(ninfer::directstorage INTERFACE
    "${NINFER_DS14_ROOT}/lib/x64/dstorage.lib"
    delayimp.lib)
  target_link_options(ninfer::directstorage INTERFACE "/DELAYLOAD:dstorage.dll")
endif()

if(NINFER_ENABLE_DISTRIBUTED)
  find_path(NCCL_INCLUDE_DIR nccl.h REQUIRED)
  find_library(NCCL_LIBRARY NAMES nccl REQUIRED)
  add_library(ninfer::nccl UNKNOWN IMPORTED GLOBAL)
  set_target_properties(ninfer::nccl PROPERTIES
    IMPORTED_LOCATION "${NCCL_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${NCCL_INCLUDE_DIR}")
endif()

if(NOT WIN32)
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(HWLOC REQUIRED IMPORTED_TARGET hwloc>=2.5)
  pkg_check_modules(URING REQUIRED IMPORTED_TARGET liburing>=2.5)
endif()

# Repository-pinned header dependencies. No configure-time downloads.
add_library(ninfer::json INTERFACE IMPORTED GLOBAL)
target_include_directories(ninfer::json INTERFACE
  ${PROJECT_SOURCE_DIR}/third_party)

if(NINFER_BUILD_ENGINE)
  find_package(JPEG REQUIRED)
  if(WIN32)
    list(PREPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
    find_package(FFMPEG REQUIRED)
    add_library(ninfer::ffmpeg INTERFACE IMPORTED GLOBAL)
    target_include_directories(ninfer::ffmpeg INTERFACE ${FFMPEG_INCLUDE_DIRS})
    target_link_directories(ninfer::ffmpeg INTERFACE ${FFMPEG_LIBRARY_DIRS})
    target_link_libraries(ninfer::ffmpeg INTERFACE ${FFMPEG_LIBRARIES})
  else()
    pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET
      libavformat libavcodec libavutil libswscale)
    add_library(ninfer::ffmpeg ALIAS PkgConfig::FFMPEG)
  endif()
  add_subdirectory(third_party/llama-jinja EXCLUDE_FROM_ALL)
  add_subdirectory(third_party/xgrammar EXCLUDE_FROM_ALL)
endif()

if(NINFER_BUILD_PRODUCT_SUPPORT)
  add_library(ninfer::toml INTERFACE IMPORTED GLOBAL)
  target_include_directories(ninfer::toml INTERFACE
    ${PROJECT_SOURCE_DIR}/third_party/tomlplusplus)
  target_compile_features(ninfer::toml INTERFACE cxx_std_17)

  # Media acquisition uses CURLOPT_PROTOCOLS_STR and CURLOPT_REDIR_PROTOCOLS_STR,
  # introduced in libcurl 7.85 (not merely the version of the maintainer environment).
  if(WIN32)
    find_package(CURL REQUIRED)
    set(NINFER_CURL_TARGET CURL::libcurl)
  else()
    pkg_check_modules(LIBCURL REQUIRED IMPORTED_TARGET libcurl>=7.85)
    set(NINFER_CURL_TARGET PkgConfig::LIBCURL)
  endif()
  add_library(ninfer::httplib INTERFACE IMPORTED GLOBAL)
  target_include_directories(ninfer::httplib INTERFACE
    ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
  add_subdirectory(third_party/spdlog)
endif()
