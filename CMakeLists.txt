cmake_minimum_required(VERSION 3.20)
project(juno LANGUAGES C CXX)

include(GNUInstallDirs)

option(JUNO_BUILD_RUNTIME "Build the llama.cpp runtime" OFF)

add_library(juno-sme2 OBJECT src/sme2.c)
target_include_directories(juno-sme2 PUBLIC include)
target_compile_options(juno-sme2 PRIVATE
  -mcpu=native+dotprod+i8mm+nosve+sme+sve+sve2+sme2+fp16)

add_library(juno-q2-k-sme2 OBJECT
  src/q2_k_pack.c
  src/q2_k_sme2.c)
target_include_directories(juno-q2-k-sme2 PUBLIC include)
target_compile_options(juno-q2-k-sme2 PRIVATE
  -mcpu=native+dotprod+i8mm+nosve+sme+sve+sve2+sme2+fp16)

add_library(juno-iq2-s-sme2 OBJECT
  src/iq2_s_pack.c
  src/iq2_s_sme2.c)
target_include_directories(juno-iq2-s-sme2 PUBLIC include)
target_compile_options(juno-iq2-s-sme2 PRIVATE
  -mcpu=native+dotprod+i8mm+nosve+sme+sve+sve2+sme2+fp16)

add_library(juno-iq2-xs-sme2 OBJECT
  src/iq2_xs_pack.c
  src/iq2_xs_sme2.c)
target_include_directories(juno-iq2-xs-sme2 PUBLIC include)
target_compile_options(juno-iq2-xs-sme2 PRIVATE
  -mcpu=native+dotprod+i8mm+nosve+sme+sve+sve2+sme2+fp16)

add_library(juno-iq3-xxs-sme2 OBJECT
  src/iq3_xxs_pack.c
  src/iq3_xxs_sme2.c)
target_include_directories(juno-iq3-xxs-sme2 PUBLIC include)
target_compile_options(juno-iq3-xxs-sme2 PRIVATE
  -mcpu=native+dotprod+i8mm+nosve+sme+sve+sve2+sme2+fp16)

add_library(juno-iq3-s-sme2 OBJECT
  src/iq3_s_pack.c
  src/iq3_s_sme2.c)
target_include_directories(juno-iq3-s-sme2 PUBLIC include)
target_compile_options(juno-iq3-s-sme2 PRIVATE
  -mcpu=native+dotprod+i8mm+nosve+sme+sve+sve2+sme2+fp16)

add_library(juno-iq4-xs-sme2 OBJECT
  src/iq4_xs_pack.c
  src/iq4_xs_sme2.c)
target_include_directories(juno-iq4-xs-sme2 PUBLIC include)
target_compile_options(juno-iq4-xs-sme2 PRIVATE
  -mcpu=native+dotprod+i8mm+nosve+sme+sve+sve2+sme2+fp16)

add_library(juno-source-pages STATIC src/source_pages.cpp)
target_include_directories(juno-source-pages PUBLIC src)
target_compile_features(juno-source-pages PUBLIC cxx_std_17)

add_executable(test-q2-k-sme2
  tests/test_q2_k_sme2.cpp
  $<TARGET_OBJECTS:juno-sme2>
  $<TARGET_OBJECTS:juno-q2-k-sme2>)
target_include_directories(test-q2-k-sme2 PRIVATE include)
target_compile_features(test-q2-k-sme2 PRIVATE cxx_std_17)

enable_testing()
add_test(NAME q2-k-sme2 COMMAND test-q2-k-sme2)

add_executable(test-iq2-s-sme2
  tests/test_iq2_s_sme2.cpp
  $<TARGET_OBJECTS:juno-sme2>
  $<TARGET_OBJECTS:juno-iq2-s-sme2>)
target_include_directories(test-iq2-s-sme2 PRIVATE include)
target_compile_features(test-iq2-s-sme2 PRIVATE cxx_std_17)
add_test(NAME iq2-s-sme2 COMMAND test-iq2-s-sme2)

add_executable(test-iq2-xs-sme2
  tests/test_iq2_xs_sme2.cpp
  $<TARGET_OBJECTS:juno-sme2>
  $<TARGET_OBJECTS:juno-iq2-s-sme2>
  $<TARGET_OBJECTS:juno-iq2-xs-sme2>)
target_include_directories(test-iq2-xs-sme2 PRIVATE include)
target_compile_features(test-iq2-xs-sme2 PRIVATE cxx_std_17)
add_test(NAME iq2-xs-sme2 COMMAND test-iq2-xs-sme2)

add_executable(test-iq3-xxs-sme2
  tests/test_iq3_xxs_sme2.cpp
  $<TARGET_OBJECTS:juno-sme2>
  $<TARGET_OBJECTS:juno-iq3-xxs-sme2>)
target_include_directories(test-iq3-xxs-sme2 PRIVATE include)
target_compile_features(test-iq3-xxs-sme2 PRIVATE cxx_std_17)
add_test(NAME iq3-xxs-sme2 COMMAND test-iq3-xxs-sme2)

add_executable(test-iq3-s-sme2
  tests/test_iq3_s_sme2.cpp
  $<TARGET_OBJECTS:juno-sme2>
  $<TARGET_OBJECTS:juno-iq3-s-sme2>)
target_include_directories(test-iq3-s-sme2 PRIVATE include)
target_compile_features(test-iq3-s-sme2 PRIVATE cxx_std_17)
add_test(NAME iq3-s-sme2 COMMAND test-iq3-s-sme2)

add_executable(test-iq4-xs-sme2
  tests/test_iq4_xs_sme2.cpp
  $<TARGET_OBJECTS:juno-sme2>
  $<TARGET_OBJECTS:juno-iq4-xs-sme2>)
target_include_directories(test-iq4-xs-sme2 PRIVATE include)
target_compile_features(test-iq4-xs-sme2 PRIVATE cxx_std_17)
add_test(NAME iq4-xs-sme2 COMMAND test-iq4-xs-sme2)

add_executable(test-dispatch-receipts
  tests/test_dispatch_receipts.cpp
  $<TARGET_OBJECTS:juno-sme2>)
target_include_directories(test-dispatch-receipts PRIVATE include)
target_compile_features(test-dispatch-receipts PRIVATE cxx_std_17)
add_test(NAME dispatch-receipts COMMAND test-dispatch-receipts)

add_executable(test-source-pages tests/test_source_pages.cpp)
target_link_libraries(test-source-pages PRIVATE juno-source-pages)
add_test(NAME source-pages COMMAND test-source-pages)

if(JUNO_BUILD_RUNTIME)
  if(APPLE)
    set(JUNO_INSTALL_RPATH "@executable_path/../${CMAKE_INSTALL_LIBDIR}")
    set(JUNO_LIBRARY_INSTALL_RPATH "@loader_path")
  else()
    set(JUNO_INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
    set(JUNO_LIBRARY_INSTALL_RPATH "$ORIGIN")
  endif()

  set(LLAMA_BUILD_COMMON ON)
  set(LLAMA_BUILD_TOOLS ON)
  set(LLAMA_BUILD_SERVER ON)
  set(LLAMA_BUILD_UI OFF)
  set(LLAMA_USE_PREBUILT_UI OFF)
  set(LLAMA_OPENSSL OFF)
  add_subdirectory(vendor/llama.cpp EXCLUDE_FROM_ALL)
  target_link_libraries(llama PRIVATE juno-source-pages)

  add_library(juno-runtime SHARED src/runtime.cpp)
  target_include_directories(juno-runtime PUBLIC include)
  target_link_libraries(juno-runtime PRIVATE llama-common)
  target_compile_features(juno-runtime PRIVATE cxx_std_17)
  set_target_properties(juno-runtime PROPERTIES
    INSTALL_RPATH "${JUNO_LIBRARY_INSTALL_RPATH}")

  add_executable(juno
    tools/juno.cpp
    $<TARGET_OBJECTS:juno-sme2>)
  target_link_libraries(juno PRIVATE juno-runtime)
  target_compile_features(juno PRIVATE cxx_std_17)
  set_target_properties(juno PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    INSTALL_RPATH "${JUNO_INSTALL_RPATH}")

  set_target_properties(llama-server PROPERTIES
    INSTALL_RPATH "${JUNO_INSTALL_RPATH}")

  install(TARGETS
    juno
    llama-server
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

  install(TARGETS
    juno-runtime
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

  if(BUILD_SHARED_LIBS)
    set_target_properties(
      llama-server-impl
      llama-common
      mtmd
      llama
      ggml
      ggml-cpu
      ggml-base
      PROPERTIES INSTALL_RPATH "${JUNO_LIBRARY_INSTALL_RPATH}")

    install(TARGETS
      llama-server-impl
      llama-common
      mtmd
      llama
      ggml
      ggml-cpu
      ggml-base
      LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
  endif()

  add_executable(test-model-inspection tests/test_model_inspection.cpp)
  target_link_libraries(test-model-inspection PRIVATE juno-runtime ggml)
  target_compile_features(test-model-inspection PRIVATE cxx_std_17)
  add_test(NAME model-inspection COMMAND test-model-inspection)

  add_test(NAME cli-help COMMAND juno --help)
endif()
