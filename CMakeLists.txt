cmake_minimum_required(VERSION 3.16)
project(gpu_radix_sort LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
	set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP QUIET)

add_library(cpu_radix_sort STATIC
	src/cpu_radix_sort.cpp
)
target_include_directories(cpu_radix_sort PUBLIC
	${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_options(cpu_radix_sort PRIVATE -Wall -Wextra)

if(OpenMP_CXX_FOUND)
	target_link_libraries(cpu_radix_sort PUBLIC OpenMP::OpenMP_CXX)
endif()

add_executable(bench_cpu
	src/bench_cpu.cpp
)
target_link_libraries(bench_cpu PRIVATE cpu_radix_sort)
target_compile_options(bench_cpu PRIVATE -Wall -Wextra)

enable_testing()

add_executable(test_cpu_radix
	tests/test_cpu_radix.cpp
)
target_link_libraries(test_cpu_radix PRIVATE cpu_radix_sort)
target_compile_options(test_cpu_radix PRIVATE -Wall -Wextra)

add_test(NAME test_cpu_radix COMMAND test_cpu_radix)
