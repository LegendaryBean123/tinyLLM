# add_tinyllm_test(name source [args...])
# A test returns 77 to report itself as skipped, when a downloaded file is missing.
function(add_tinyllm_test name source)
  if(NOT TARGET ${source})
    add_executable(${source} ${source}.cpp)
    target_link_libraries(${source} PRIVATE tinyllm_core)
  endif()
  add_test(NAME ${name} COMMAND ${source} ${ARGN})
  set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
endfunction()

set(MODELS ${PROJECT_SOURCE_DIR}/models)

add_tinyllm_test(test_cpu_info test_cpu_info)
add_tinyllm_test(test_model test_model)
add_tinyllm_test(test_kernels test_kernels)
add_tinyllm_test(test_stories15m test_stories15m ${MODELS}/stories15M.bin)
add_tinyllm_test(test_forward_260k test_forward
  ${MODELS}/stories260K/stories260K.bin ${MODELS}/stories260K/stories260K.ref)
add_tinyllm_test(test_forward_15m test_forward
  ${MODELS}/stories15M.bin ${MODELS}/stories15M.ref)
