add_executable(xinfer cli/main.cpp)
ninfer_internal_includes(xinfer)
target_link_libraries(xinfer PRIVATE
  ninfer_engine
  ninfer_product_config
  ninfer_product_logging
  ninfer_product_prompt_input)

if(NINFER_ENABLE_DISTRIBUTED)
  add_executable(xinfer-worker worker/main.cpp)
  ninfer_internal_includes(xinfer-worker)
  target_link_libraries(xinfer-worker PRIVATE ninfer_engine ninfer_runtime_distributed)
endif()

add_executable(xinfer-serve serve/main.cpp)
ninfer_internal_includes(xinfer-serve)
target_link_libraries(xinfer-serve PRIVATE ninfer_serve ninfer_product_logging)

add_executable(xinfer-swap swap/main.cpp)
ninfer_internal_includes(xinfer-swap)
target_link_libraries(xinfer-swap PRIVATE xinfer_swap ninfer_cpu ninfer_product_logging)

add_executable(xinfer-perplexity
  perplexity/main.cpp
  perplexity/options.cpp
  perplexity/report.cpp
  perplexity/corpus.cpp
  perplexity/evaluation.cpp)
ninfer_internal_includes(xinfer-perplexity)
target_link_libraries(xinfer-perplexity PRIVATE
  ninfer_engine ninfer_product_config ninfer_product_logging ninfer::json)

add_executable(xinfer-pack pack/main.cpp)
ninfer_internal_includes(xinfer-pack)
target_link_libraries(xinfer-pack PRIVATE ninfer_artifact)

ninfer_stage_runtime_dlls(xinfer)
ninfer_stage_runtime_dlls(xinfer-serve)
ninfer_stage_runtime_dlls(xinfer-swap)
ninfer_stage_runtime_dlls(xinfer-perplexity)
ninfer_stage_runtime_dlls(xinfer-pack)
