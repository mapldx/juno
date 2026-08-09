cmake_minimum_required(VERSION 3.20)
project(juno LANGUAGES C CXX)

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
