function(add_tinyllm_test name)
  add_executable(${name} ${name}.cpp)
  target_link_libraries(${name} PRIVATE tinyllm_core)
  add_test(NAME ${name} COMMAND ${name})
endfunction()

add_tinyllm_test(test_cpu_info)
