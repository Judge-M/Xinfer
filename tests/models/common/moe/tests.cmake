ninfer_add_op_test(ninfer_moe_execution_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_execution.cpp"
          "${PROJECT_SOURCE_DIR}/tests/ops/moe/fixture.cpp"
  LIBRARIES ninfer_model_execution)
set_tests_properties(ninfer_moe_execution_test PROPERTIES
  LABELS "gpu" RUN_SERIAL TRUE RESOURCE_LOCK cpu_team)

ninfer_add_test(ninfer_hot_expert_profile_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_hot_expert_profile.cpp"
  LIBRARIES ninfer_model_execution)
set_tests_properties(ninfer_hot_expert_profile_test PROPERTIES TIMEOUT 30)

ninfer_add_test(ninfer_ngram_proposer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_ngram_proposer.cpp"
  LIBRARIES ninfer_model_execution)
set_tests_properties(ninfer_ngram_proposer_test PROPERTIES TIMEOUT 30)
