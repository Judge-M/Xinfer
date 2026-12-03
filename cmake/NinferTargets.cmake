# Internal headers are private to each compile owner. External headers come from
# the dependency targets (or a component-local include for bundled C sources).
function(ninfer_internal_includes target)
  target_include_directories(${target} PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${PROJECT_BINARY_DIR}/generated)
endfunction()

function(ninfer_cuda_library target)
  set_target_properties(${target} PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endfunction()

function(ninfer_cuda_non_rdc_archive target)
  set_target_properties(${target} PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF)
  target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
endfunction()

function(ninfer_stage_runtime_dlls target)
  if(WIN32)
    if(DEFINED NINFER_DS14_BIN_DIR AND EXISTS "${NINFER_DS14_BIN_DIR}")
      add_custom_command(TARGET ${target} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${NINFER_DS14_BIN_DIR}/dstorage.dll"
          "${NINFER_DS14_BIN_DIR}/dstoragecore.dll"
          "$<TARGET_FILE_DIR:${target}>"
        VERBATIM)
    endif()
    if(DEFINED NINFER_VCPKG_BIN_DIR AND EXISTS "${NINFER_VCPKG_BIN_DIR}")
      file(GLOB _vcpkg_dlls "${NINFER_VCPKG_BIN_DIR}/*.dll")
      if(_vcpkg_dlls)
        add_custom_command(TARGET ${target} POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different
            ${_vcpkg_dlls}
            "$<TARGET_FILE_DIR:${target}>"
          VERBATIM)
      endif()
    endif()
  endif()
endfunction()
