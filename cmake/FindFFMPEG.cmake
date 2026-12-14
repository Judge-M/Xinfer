# FindFFMPEG.cmake - resolve vcpkg FFmpeg on Windows without requiring pkg-config.
include(FindPackageHandleStandardArgs)

set(_ffmpeg_triplet "x64-windows")
if(DEFINED VCPKG_TARGET_TRIPLET AND NOT "${VCPKG_TARGET_TRIPLET}" STREQUAL "")
  set(_ffmpeg_triplet "${VCPKG_TARGET_TRIPLET}")
elseif(DEFINED ENV{VCPKG_TARGET_TRIPLET} AND NOT "$ENV{VCPKG_TARGET_TRIPLET}" STREQUAL "")
  set(_ffmpeg_triplet "$ENV{VCPKG_TARGET_TRIPLET}")
endif()

set(_ffmpeg_vcpkg_tree "")
foreach(_ffmpeg_candidate IN ITEMS
    "${FFMPEG_VCPKG_TREE}"
    "${VCPKG_INSTALLED_DIR}/${_ffmpeg_triplet}"
    "${CMAKE_BINARY_DIR}/vcpkg_installed/${_ffmpeg_triplet}"
    "${CMAKE_BINARY_DIR}/vcpkg_installed/x64-windows"
    "${CMAKE_SOURCE_DIR}/vcpkg_installed/${_ffmpeg_triplet}"
    "${CMAKE_SOURCE_DIR}/vcpkg_installed/x64-windows"
    "$ENV{VCPKG_ROOT}/installed/${_ffmpeg_triplet}")
  if(_ffmpeg_candidate AND EXISTS "${_ffmpeg_candidate}/include/libavformat/avformat.h")
    set(_ffmpeg_vcpkg_tree "${_ffmpeg_candidate}")
    break()
  endif()
endforeach()

if(NOT _ffmpeg_vcpkg_tree)
  find_package_handle_standard_args(FFMPEG
    REQUIRED_VARS FFMPEG_INCLUDE_DIRS FFMPEG_LIBRARY_DIRS FFMPEG_LIBRARIES
    FAIL_MESSAGE "FFmpeg headers not found in vcpkg_installed/x64-windows or VCPKG_ROOT")
  return()
endif()

set(FFMPEG_VCPKG_TREE "${_ffmpeg_vcpkg_tree}")
set(_ffmpeg_needed avformat avcodec avutil swscale)
set(_ffmpeg_libs_found TRUE)
foreach(_lib IN LISTS _ffmpeg_needed)
  if(NOT EXISTS "${FFMPEG_VCPKG_TREE}/lib/${_lib}.lib")
    set(_ffmpeg_libs_found FALSE)
    set(_ffmpeg_reason "missing ${_lib}.lib in ${FFMPEG_VCPKG_TREE}/lib")
  endif()
endforeach()

if(NOT _ffmpeg_libs_found)
  find_package_handle_standard_args(FFMPEG
    REQUIRED_VARS FFMPEG_INCLUDE_DIRS FFMPEG_LIBRARY_DIRS FFMPEG_LIBRARIES
    FAIL_MESSAGE "${_ffmpeg_reason}")
  return()
endif()

set(FFMPEG_INCLUDE_DIRS "${FFMPEG_VCPKG_TREE}/include")
set(FFMPEG_LIBRARY_DIRS "${FFMPEG_VCPKG_TREE}/lib")
set(FFMPEG_LIBRARIES "")
foreach(_lib IN LISTS _ffmpeg_needed)
  add_library(FFMPEG_${_lib} STATIC IMPORTED)
  set_target_properties(FFMPEG_${_lib} PROPERTIES
    IMPORTED_LOCATION "${FFMPEG_VCPKG_TREE}/lib/${_lib}.lib")
  list(APPEND FFMPEG_LIBRARIES FFMPEG_${_lib})
endforeach()

add_library(FFMPEG::FFMPEG INTERFACE IMPORTED)
target_include_directories(FFMPEG::FFMPEG INTERFACE "${FFMPEG_INCLUDE_DIRS}")
target_link_libraries(FFMPEG::FFMPEG INTERFACE ${FFMPEG_LIBRARIES})

find_package_handle_standard_args(FFMPEG
  REQUIRED_VARS FFMPEG_INCLUDE_DIRS FFMPEG_LIBRARY_DIRS FFMPEG_LIBRARIES)
