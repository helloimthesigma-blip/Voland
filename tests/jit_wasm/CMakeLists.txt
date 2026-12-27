# The JIT's differential test built with Emscripten and run under Node
# (docs/JIT.md): the same tests/jit_diff_test.c, but here blocks really are
# compiled to wasm and executed. Node >= 24 runs memory64 + threads.
#
# The core's link flags (top-level CMakeLists.txt) target the browser
# worker; the overrides below make a plain Node program out of the test.
# Later -s settings win, and target options come after directory ones.

find_program(VOLAND_NODE node REQUIRED)

add_executable(jit_diff_test_wasm ../jit_diff_test.c)
target_link_libraries(jit_diff_test_wasm PRIVATE switch_core)
target_include_directories(jit_diff_test_wasm PRIVATE ..)
target_link_options(jit_diff_test_wasm PRIVATE
  -sENVIRONMENT=node,worker
  -sIMPORTED_MEMORY=0
  -sMODULARIZE=0
  -sEXPORT_ES6=0
  -sEXIT_RUNTIME=1
  -sPTHREAD_POOL_SIZE=0
  -sNODERAWFS=1
  "-sEXPORTED_FUNCTIONS=['_main']"
)
set_target_properties(jit_diff_test_wasm PROPERTIES OUTPUT_NAME "jit_diff_test" SUFFIX ".js")

# Micro-benchmark (not a test): node build/web-jit/tests/jit_wasm/jit_bench.js [N]
add_executable(jit_bench_wasm EXCLUDE_FROM_ALL ../jit_bench.c)
target_link_libraries(jit_bench_wasm PRIVATE switch_core)
target_include_directories(jit_bench_wasm PRIVATE ..)
target_link_options(jit_bench_wasm PRIVATE
  -sENVIRONMENT=node,worker -sIMPORTED_MEMORY=0 -sMODULARIZE=0 -sEXPORT_ES6=0 -sEXIT_RUNTIME=1
  -sPTHREAD_POOL_SIZE=0 -sNODERAWFS=1 "-sEXPORTED_FUNCTIONS=['_main']")
set_target_properties(jit_bench_wasm PROPERTIES OUTPUT_NAME "jit_bench" SUFFIX ".js")

# The same benchmark for a browser worker: Node bounds-checks memory64
# and Chromium does not, so JIT costs are measured here
# (platform/web/tools/jit-bench.mjs runs it in headless Chromium).
add_executable(jit_bench_web EXCLUDE_FROM_ALL ../jit_bench.c)
target_link_libraries(jit_bench_web PRIVATE switch_core)
target_include_directories(jit_bench_web PRIVATE ..)
target_link_options(jit_bench_web PRIVATE
  -sENVIRONMENT=worker -sIMPORTED_MEMORY=0 -sMODULARIZE=0 -sEXPORT_ES6=0 -sEXIT_RUNTIME=1
  -sPTHREAD_POOL_SIZE=0 "-sEXPORTED_FUNCTIONS=['_main']")
set_target_properties(jit_bench_web PROPERTIES OUTPUT_NAME "jit_bench_web" SUFFIX ".js")

add_test(NAME jit_diff_test_node
  COMMAND ${VOLAND_NODE} $<TARGET_FILE:jit_diff_test_wasm> 20000)
# The same with the guest's data across the end of the flat translation
# tables (VMM_FLAT_BYTES, 2^35: its second page is the first beyond), and
# with everything beyond it.
add_test(NAME jit_diff_test_edge_node
  COMMAND ${VOLAND_NODE} $<TARGET_FILE:jit_diff_test_wasm> 10000 0x51ED270B9F3C 0x7FFDFF000)
add_test(NAME jit_diff_test_far_node
  COMMAND ${VOLAND_NODE} $<TARGET_FILE:jit_diff_test_wasm> 10000 0x7C15F39CC060 0x1000000000)

# The A32 front end against the A32 interpreter, compiled for real.
add_executable(a32_jit_diff_test_wasm ../a32_jit_diff_test.c)
target_link_libraries(a32_jit_diff_test_wasm PRIVATE switch_core)
target_include_directories(a32_jit_diff_test_wasm PRIVATE ..)
target_link_options(a32_jit_diff_test_wasm PRIVATE
  -sENVIRONMENT=node,worker -sIMPORTED_MEMORY=0 -sMODULARIZE=0 -sEXPORT_ES6=0 -sEXIT_RUNTIME=1
  -sPTHREAD_POOL_SIZE=0 -sNODERAWFS=1 "-sEXPORTED_FUNCTIONS=['_main']")
set_target_properties(a32_jit_diff_test_wasm PROPERTIES OUTPUT_NAME "a32_jit_diff_test" SUFFIX ".js")
add_test(NAME a32_jit_diff_test_node
  COMMAND ${VOLAND_NODE} $<TARGET_FILE:a32_jit_diff_test_wasm> 20000)

# The translation cache across regions and a remap (serial and multicore).
add_executable(jit_tlb_test_wasm ../jit_tlb_test.c)
target_link_libraries(jit_tlb_test_wasm PRIVATE switch_core)
target_include_directories(jit_tlb_test_wasm PRIVATE ..)
target_link_options(jit_tlb_test_wasm PRIVATE
  -sENVIRONMENT=node,worker -sIMPORTED_MEMORY=0 -sMODULARIZE=0 -sEXPORT_ES6=0 -sEXIT_RUNTIME=1
  -sPTHREAD_POOL_SIZE=0 -sNODERAWFS=1 "-sEXPORTED_FUNCTIONS=['_main']")
set_target_properties(jit_tlb_test_wasm PROPERTIES OUTPUT_NAME "jit_tlb_test" SUFFIX ".js")
add_test(NAME jit_tlb_test_node COMMAND ${VOLAND_NODE} $<TARGET_FILE:jit_tlb_test_wasm>)

# Regions removed while others still jump to them; threads that exit (a pool of one).
add_executable(jit_evict_test_wasm ../jit_evict_test.c)
target_link_libraries(jit_evict_test_wasm PRIVATE switch_core)
target_include_directories(jit_evict_test_wasm PRIVATE ..)
target_link_options(jit_evict_test_wasm PRIVATE
  -sENVIRONMENT=node,worker -sIMPORTED_MEMORY=0 -sMODULARIZE=0 -sEXPORT_ES6=0 -sEXIT_RUNTIME=1
  -sPTHREAD_POOL_SIZE=1 -sNODERAWFS=1 "-sEXPORTED_FUNCTIONS=['_main']")
set_target_properties(jit_evict_test_wasm PROPERTIES OUTPUT_NAME "jit_evict_test" SUFFIX ".js")
add_test(NAME jit_evict_test_node COMMAND ${VOLAND_NODE} $<TARGET_FILE:jit_evict_test_wasm>)

# An imported hot offset compiles on first sight (jit.h jit_hot_*).
add_executable(jit_hot_test_wasm ../jit_hot_test.c)
target_link_libraries(jit_hot_test_wasm PRIVATE switch_core)
target_include_directories(jit_hot_test_wasm PRIVATE ..)
target_link_options(jit_hot_test_wasm PRIVATE
  -sENVIRONMENT=node,worker -sIMPORTED_MEMORY=0 -sMODULARIZE=0 -sEXPORT_ES6=0 -sEXIT_RUNTIME=1
  -sPTHREAD_POOL_SIZE=0 -sNODERAWFS=1 "-sEXPORTED_FUNCTIONS=['_main']")
set_target_properties(jit_hot_test_wasm PROPERTIES OUTPUT_NAME "jit_hot_test" SUFFIX ".js")
add_test(NAME jit_hot_test_node COMMAND ${VOLAND_NODE} $<TARGET_FILE:jit_hot_test_wasm>)

# A remap by another host thread while an A64 region runs (a pool of one).
add_executable(jit_tlb_fence_test_wasm ../jit_tlb_fence_test.c)
target_link_libraries(jit_tlb_fence_test_wasm PRIVATE switch_core)
target_include_directories(jit_tlb_fence_test_wasm PRIVATE ..)
target_link_options(jit_tlb_fence_test_wasm PRIVATE
  -sENVIRONMENT=node,worker -sIMPORTED_MEMORY=0 -sMODULARIZE=0 -sEXPORT_ES6=0 -sEXIT_RUNTIME=1
  -sPTHREAD_POOL_SIZE=1 -sNODERAWFS=1 "-sEXPORTED_FUNCTIONS=['_main']")
set_target_properties(jit_tlb_fence_test_wasm PROPERTIES OUTPUT_NAME "jit_tlb_fence_test" SUFFIX ".js")
add_test(NAME jit_tlb_fence_test_node COMMAND ${VOLAND_NODE} $<TARGET_FILE:jit_tlb_fence_test_wasm>)

# Programs shaped like compiled functions: how regions are laid out.
add_executable(jit_region_test_wasm ../jit_region_test.c)
target_link_libraries(jit_region_test_wasm PRIVATE switch_core)
target_include_directories(jit_region_test_wasm PRIVATE ..)
target_link_options(jit_region_test_wasm PRIVATE
  -sENVIRONMENT=node,worker -sIMPORTED_MEMORY=0 -sMODULARIZE=0 -sEXPORT_ES6=0 -sEXIT_RUNTIME=1
  -sPTHREAD_POOL_SIZE=0 -sNODERAWFS=1 "-sEXPORTED_FUNCTIONS=['_main']")
set_target_properties(jit_region_test_wasm PROPERTIES OUTPUT_NAME "jit_region_test" SUFFIX ".js")
add_test(NAME jit_region_test_node COMMAND ${VOLAND_NODE} $<TARGET_FILE:jit_region_test_wasm>)

# Bytecode interpreters: a table jump that stays inside its region.
add_executable(jit_switch_test_wasm ../jit_switch_test.c)
target_link_libraries(jit_switch_test_wasm PRIVATE switch_core)
target_include_directories(jit_switch_test_wasm PRIVATE ..)
target_link_options(jit_switch_test_wasm PRIVATE
  -sENVIRONMENT=node,worker -sIMPORTED_MEMORY=0 -sMODULARIZE=0 -sEXPORT_ES6=0 -sEXIT_RUNTIME=1
  -sPTHREAD_POOL_SIZE=0 -sNODERAWFS=1 "-sEXPORTED_FUNCTIONS=['_main']")
set_target_properties(jit_switch_test_wasm PROPERTIES OUTPUT_NAME "jit_switch_test" SUFFIX ".js")
add_test(NAME jit_switch_test_node COMMAND ${VOLAND_NODE} $<TARGET_FILE:jit_switch_test_wasm>)

# request_stop from another host thread ends a loop inside one region.
add_executable(jit_loop_stop_test_wasm ../jit_loop_stop_test.c)
target_link_libraries(jit_loop_stop_test_wasm PRIVATE switch_core)
target_include_directories(jit_loop_stop_test_wasm PRIVATE ..)
target_link_options(jit_loop_stop_test_wasm PRIVATE
  -sENVIRONMENT=node,worker -sIMPORTED_MEMORY=0 -sMODULARIZE=0 -sEXPORT_ES6=0 -sEXIT_RUNTIME=1
  -sPTHREAD_POOL_SIZE=1 -sNODERAWFS=1 "-sEXPORTED_FUNCTIONS=['_main']")
set_target_properties(jit_loop_stop_test_wasm PROPERTIES OUTPUT_NAME "jit_loop_stop_test" SUFFIX ".js")
add_test(NAME jit_loop_stop_test_node COMMAND ${VOLAND_NODE} $<TARGET_FILE:jit_loop_stop_test_wasm>)

# A32 exclusives on three host threads, the A32 JIT compiling on each
# (a pool, so pthread_create needs no event-loop turn on the main thread).
add_executable(a32_parallel_test_wasm ../a32_parallel_test.c)
target_link_libraries(a32_parallel_test_wasm PRIVATE switch_core)
target_include_directories(a32_parallel_test_wasm PRIVATE ..)
target_link_options(a32_parallel_test_wasm PRIVATE
  -sENVIRONMENT=node,worker -sIMPORTED_MEMORY=0 -sMODULARIZE=0 -sEXPORT_ES6=0 -sEXIT_RUNTIME=1
  -sPTHREAD_POOL_SIZE=4 -sNODERAWFS=1 "-sEXPORTED_FUNCTIONS=['_main']")
set_target_properties(a32_parallel_test_wasm PROPERTIES OUTPUT_NAME "a32_parallel_test" SUFFIX ".js")
add_test(NAME a32_parallel_test_node COMMAND ${VOLAND_NODE} $<TARGET_FILE:a32_parallel_test_wasm>)

# voland-cli as a Node program: the real-workload harness for the JIT
# (docs/JIT.md "Measuring"). Same core and flags as the browser build, so
# `--backend interpreter` vs `--backend jit` compares what the browser
# would run, in the same engine (V8). Not a test; build it explicitly:
#   cmake --build --preset web-jit --target voland-cli-node
add_executable(voland-cli-node EXCLUDE_FROM_ALL ${PROJECT_SOURCE_DIR}/platform/cli/voland_cli.c)
target_link_libraries(voland-cli-node PRIVATE switch_core)
target_link_options(voland-cli-node PRIVATE
  --profiling-funcs          # names in node --cpu-prof; no codegen change
  -sENVIRONMENT=node,worker
  -sIMPORTED_MEMORY=0
  -sMODULARIZE=0
  -sEXPORT_ES6=0
  -sEXIT_RUNTIME=1
  -sNODERAWFS=1
  "-sEXPORTED_FUNCTIONS=['_main']"
)
set_target_properties(voland-cli-node PROPERTIES OUTPUT_NAME "voland-cli" SUFFIX ".js")
