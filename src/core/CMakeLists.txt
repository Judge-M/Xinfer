if(WIN32)
  set(_ninfer_core_lib_type STATIC)
  set(_ninfer_cpu_sources cpu/system_win32.cpp cpu/task_pool.cpp)
  set(_ninfer_io_sources
    io/file_win32.cpp
    io/read_queue_ds14.cpp
    io/direct_storage_14.cpp
    io/disk_kv_store.cpp
    io/disk_kv_bridge.cpp)
else()
  set(_ninfer_core_lib_type SHARED)
  set(_ninfer_cpu_sources cpu/system.cpp cpu/task_pool.cpp)
  set(_ninfer_io_sources io/file.cpp io/read_queue.cpp)
endif()

add_library(ninfer_cpu ${_ninfer_core_lib_type} ${_ninfer_cpu_sources})
ninfer_internal_includes(ninfer_cpu)
target_link_libraries(ninfer_cpu PRIVATE Threads::Threads)
if(NOT WIN32)
  target_link_libraries(ninfer_cpu PRIVATE PkgConfig::HWLOC)
endif()

if(NINFER_TARGET STREQUAL "rtx5090")
  add_library(ninfer_cpu_executor ${_ninfer_core_lib_type} cpu/executor.cpp cpu/x86.cpp)
  ninfer_internal_includes(ninfer_cpu_executor)
  target_link_libraries(ninfer_cpu_executor PUBLIC ninfer_cpu)
endif()

add_library(ninfer_core ${_ninfer_core_lib_type}
  arena.cpp
  buffer.cpp
  buffer.cu
  memory.cpp
  transfer.cpp
  transfer.cu
  device.cu
  device_memory.cpp
  dtype.cpp
  nf4.cpp
  ${_ninfer_io_sources}
  gdn_replay_records.cpp
  kda_replay_records.cpp
  cyclic_kv_cache.cpp
  context_pool.cpp
  paged_kv_cache.cpp
  paged_kv_geometry.cpp
  linear_attention_state.cpp
  state_image.cpp
  layout.cpp
  tensor.cpp
  weight_view.cpp
  weight_bank.cpp
  expert_cache.cpp
  vmm_buffer.cpp
  pure_lru.cu
  decode_graph.cpp
  decode_graph.cu
)
ninfer_internal_includes(ninfer_core)
if(WIN32)
  ninfer_cuda_non_rdc_archive(ninfer_core)
else()
  ninfer_cuda_library(ninfer_core)
endif()
target_link_libraries(ninfer_core PUBLIC ninfer_cpu ${NINFER_CUDART_TARGET} CUDA::nvtx3 Threads::Threads)
if(WIN32)
  target_link_libraries(ninfer_core PUBLIC d3d12 dxgi)
  if(TARGET ninfer::directstorage)
    target_link_libraries(ninfer_core PUBLIC ninfer::directstorage)
    target_compile_definitions(ninfer_core PUBLIC NINFER_DIRECTSTORAGE=1 NINFER_HAS_DIRECTSTORAGE=1)
  endif()
else()
  target_link_libraries(ninfer_core PRIVATE PkgConfig::URING)
endif()
