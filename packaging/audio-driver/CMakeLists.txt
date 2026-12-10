cmake_minimum_required(VERSION 3.20)
project(AGMediaVirtualAudio LANGUAGES CXX)

if(NOT APPLE OR NOT EXISTS "${ASPL_SOURCE}/include/aspl/Driver.hpp")
    message(FATAL_ERROR "Pass the pinned libASPL checkout through -DASPL_SOURCE")
endif()

# Use the generated property tables already present in the pinned revision.
file(GLOB aspl_sources CONFIGURE_DEPENDS "${ASPL_SOURCE}/src/*.cpp")
add_library(AGMediaVirtualAudio MODULE Driver.cpp ${aspl_sources})
target_compile_features(AGMediaVirtualAudio PRIVATE cxx_std_17)
target_include_directories(AGMediaVirtualAudio SYSTEM PRIVATE "${ASPL_SOURCE}/include")
target_link_libraries(AGMediaVirtualAudio PRIVATE "-framework CoreFoundation" "-framework CoreAudio")
set_target_properties(AGMediaVirtualAudio PROPERTIES PREFIX "" SUFFIX "" CXX_VISIBILITY_PRESET hidden)
