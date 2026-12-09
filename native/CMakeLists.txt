cmake_minimum_required(VERSION 3.20)
project(sidewatch_native VERSION 0.1.0 LANGUAGES CXX)

option(BLINDSPOT_SANITIZERS "Enable address and undefined-behavior sanitizers" OFF)
include(CTest)

add_library(blindspot_core SHARED src/core.cpp src/c_api.cpp)
target_compile_features(blindspot_core PUBLIC cxx_std_17)
target_include_directories(blindspot_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_definitions(blindspot_core PRIVATE BLINDSPOT_BUILDING_LIBRARY)
set_target_properties(blindspot_core PROPERTIES CXX_EXTENSIONS OFF WINDOWS_EXPORT_ALL_SYMBOLS ON)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(blindspot_core PRIVATE -Wall -Wextra -Wpedantic)
  if(BLINDSPOT_SANITIZERS)
    target_compile_options(blindspot_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(blindspot_core PUBLIC -fsanitize=address,undefined)
  endif()
endif()

if(BUILD_TESTING)
  add_executable(blindspot_core_tests tests/core_tests.cpp)
  target_link_libraries(blindspot_core_tests PRIVATE blindspot_core)
  add_test(NAME blindspot_core_contracts COMMAND blindspot_core_tests)
endif()

install(TARGETS blindspot_core LIBRARY DESTINATION lib RUNTIME DESTINATION bin ARCHIVE DESTINATION lib)
install(DIRECTORY include/ DESTINATION include)
