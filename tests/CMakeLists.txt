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
add_tinyllm_test(test_gguf test_gguf)
add_tinyllm_test(test_model test_model)
add_tinyllm_test(test_kernels test_kernels)
add_tinyllm_test(test_stories15m test_stories15m ${MODELS}/stories15M.bin)
add_tinyllm_test(test_forward_260k test_forward
  ${MODELS}/stories260K/stories260K.bin ${MODELS}/stories260K/stories260K.ref)
add_tinyllm_test(test_forward_15m test_forward
  ${MODELS}/stories15M.bin ${MODELS}/stories15M.ref)
add_tinyllm_test(test_decoder_260k test_decoder ${MODELS}/stories260K/stories260K.bin 512)
add_tinyllm_test(test_decoder_15m test_decoder ${MODELS}/stories15M.bin 64)
add_tinyllm_test(test_decoder_15m_q8_0 test_decoder ${MODELS}/stories15M.bin 140 q8_0)
add_tinyllm_test(test_decoder_15m_q4_0 test_decoder ${MODELS}/stories15M.bin 140 q4_0)
add_tinyllm_test(test_quant test_quant)
add_tinyllm_test(test_sampler test_sampler)
add_tinyllm_test(test_threadpool test_threadpool)

set(TEXT_260K ${MODELS}/stories260K/stories260K.bin ${MODELS}/stories260K/tok512.bin
  ${MODELS}/stories260K/stories260K.text.ref)
set(TEXT_15M ${MODELS}/stories15M.bin ${MODELS}/tokenizer.bin ${MODELS}/stories15M.text.ref)
add_tinyllm_test(test_tokenizer_260k test_text tokenizer ${TEXT_260K})
add_tinyllm_test(test_tokenizer_15m test_text tokenizer ${TEXT_15M})
add_tinyllm_test(test_greedy_260k test_text greedy ${TEXT_260K})
add_tinyllm_test(test_greedy_15m test_text greedy ${TEXT_15M})
add_tinyllm_test(test_generate_260k test_text generate ${TEXT_260K})
add_tinyllm_test(test_generate_15m test_text generate ${TEXT_15M})
# The first few chunks only, because the scalar kernels are slow.
add_tinyllm_test(test_perplexity_260k test_text perplexity ${TEXT_260K} 0 8)
add_tinyllm_test(test_perplexity_15m test_text perplexity ${TEXT_15M} 0 1)
add_tinyllm_test(test_quantized_15m_q8_0 test_text q8_0 ${TEXT_15M})
add_tinyllm_test(test_quantized_15m_q4_0 test_text q4_0 ${TEXT_15M})

# SmolLM2-135M, made by tools/setup_smollm2.py and compared with llama.cpp and PyTorch.
set(SMOLLM2 ${MODELS}/smollm2/smollm2-135m)
set(TEXT_SMOLLM2 ${SMOLLM2}-f32.gguf ${SMOLLM2}-f32.gguf ${SMOLLM2}-f32.ref)
add_tinyllm_test(test_tokenizer_smollm2 test_text tokenizer ${TEXT_SMOLLM2})
add_tinyllm_test(test_generate_smollm2 test_text generate ${TEXT_SMOLLM2})
add_tinyllm_test(test_perplexity_smollm2 test_text perplexity ${TEXT_SMOLLM2} 0 1)
foreach(type f32 q8_0 q4_0)
  add_tinyllm_test(test_llamacpp_${type} test_text top
    ${SMOLLM2}-${type}.gguf ${SMOLLM2}-${type}.gguf ${SMOLLM2}-${type}.ref)
endforeach()
