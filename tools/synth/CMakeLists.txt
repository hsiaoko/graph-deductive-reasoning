cmake_minimum_required(VERSION 3.20)
project(gar_synth LANGUAGES CXX)

add_library(gar_synth STATIC
    src/rmat_generator.cpp
    src/dataset_generator.cpp
)
add_library(gar::tools::synth ALIAS gar_synth)

target_include_directories(gar_synth PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(gar_synth PUBLIC gar::core::rule)
target_compile_features(gar_synth PUBLIC cxx_std_20)

add_executable(rmat_gen rmat_gen.cpp)
target_link_libraries(rmat_gen PRIVATE gar::tools::synth)
