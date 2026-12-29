function(add_tinyllm_test name)
  add_executable(${name} ${name}.cpp)
  target_link_libraries(${name} PRIVATE tinyllm_core)
  add_test(NAME ${name} COMMAND ${name})
endfunction()

add_tinyllm_test(test_cpu_info)
add_tinyllm_test(test_model)

# Needs the downloaded model. Reported as skipped when the file is missing.
add_executable(test_stories15m test_stories15m.cpp)
target_link_libraries(test_stories15m PRIVATE tinyllm_core)
add_test(NAME test_stories15m
  COMMAND test_stories15m ${PROJECT_SOURCE_DIR}/models/stories15M.bin)
set_tests_properties(test_stories15m PROPERTIES SKIP_RETURN_CODE 77)
