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

include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
	if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
		set(CMAKE_CUDA_ARCHITECTURES native)
	endif()
	enable_language(CUDA)
	set(CMAKE_CUDA_STANDARD 17)
	set(CMAKE_CUDA_STANDARD_REQUIRED ON)
	set(CMAKE_CUDA_EXTENSIONS OFF)

	add_library(gpu_naive_radix_sort STATIC
		src/gpu_naive_radix_sort.cu
	)
	target_include_directories(gpu_naive_radix_sort PUBLIC
		${CMAKE_CURRENT_SOURCE_DIR}/src
	)
	target_compile_options(gpu_naive_radix_sort PRIVATE
		$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
	)

	add_executable(bench_gpu_naive
		src/bench_gpu_naive.cu
	)
	target_link_libraries(bench_gpu_naive PRIVATE gpu_naive_radix_sort)
	target_compile_options(bench_gpu_naive PRIVATE
		$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
	)

	add_executable(test_gpu_naive
		tests/test_gpu_naive.cu
	)
	target_link_libraries(test_gpu_naive PRIVATE gpu_naive_radix_sort)
	target_compile_options(test_gpu_naive PRIVATE
		$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
	)
	add_test(NAME test_gpu_naive COMMAND test_gpu_naive)

	add_library(gpu_opt_radix_sort STATIC
		src/gpu_opt_radix_sort.cu
	)
	target_include_directories(gpu_opt_radix_sort PUBLIC
		${CMAKE_CURRENT_SOURCE_DIR}/src
	)
	target_compile_options(gpu_opt_radix_sort PRIVATE
		$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
	)

	add_executable(bench_gpu_opt
		src/bench_gpu_opt.cu
	)
	target_link_libraries(bench_gpu_opt PRIVATE gpu_opt_radix_sort)
	target_compile_options(bench_gpu_opt PRIVATE
		$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
	)

	add_executable(test_gpu_opt
		tests/test_gpu_opt.cu
	)
	target_link_libraries(test_gpu_opt PRIVATE gpu_opt_radix_sort)
	target_compile_options(test_gpu_opt PRIVATE
		$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
	)
	add_test(NAME test_gpu_opt COMMAND test_gpu_opt)

	add_library(gpu_onesweep_radix_sort STATIC
		src/gpu_onesweep_radix_sort.cu
	)
	target_include_directories(gpu_onesweep_radix_sort PUBLIC
		${CMAKE_CURRENT_SOURCE_DIR}/src
	)
	target_compile_options(gpu_onesweep_radix_sort PRIVATE
		$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
	)

	add_executable(bench_gpu_onesweep
		src/bench_gpu_onesweep.cu
	)
	target_link_libraries(bench_gpu_onesweep PRIVATE gpu_onesweep_radix_sort)
	target_compile_options(bench_gpu_onesweep PRIVATE
		$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
	)

	add_executable(test_gpu_onesweep
		tests/test_gpu_onesweep.cu
	)
	target_link_libraries(test_gpu_onesweep PRIVATE gpu_onesweep_radix_sort)
	target_compile_options(test_gpu_onesweep PRIVATE
		$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
	)
	add_test(NAME test_gpu_onesweep COMMAND test_gpu_onesweep)
else()
	message(STATUS "CUDA compiler not found: skipping GPU targets")
endif()
