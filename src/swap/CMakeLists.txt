add_library(xinfer_swap STATIC
  swap_config.cpp
  process_supervisor.cpp
  hardware_probe.cpp
  hf_downloader.cpp
  swap_server.cpp
)
ninfer_internal_includes(xinfer_swap)
target_link_libraries(xinfer_swap
  PUBLIC ninfer_artifact ninfer_core ninfer::json ninfer::httplib ninfer::toml
         ${NINFER_CURL_TARGET} Threads::Threads ${NINFER_CUDART_TARGET}
  PRIVATE ninfer_product_logging)
if(WIN32)
  target_link_libraries(xinfer_swap PUBLIC ws2_32)
endif()
