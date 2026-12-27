cmake_minimum_required(VERSION 3.20)
project(QSimOMP VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)

add_library(qsim_core
    src/QSimRuntime.cpp
    src/StateVector.cpp
    src/Gates.cpp
    src/Measurements.cpp
    src/ParallelConfig.cpp
    src/Benchmark.cpp
)

target_include_directories(qsim_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(qsim_core PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(qsim_core
    PUBLIC
        OpenMP::OpenMP_CXX
        Threads::Threads
)

add_executable(qsim-omp
    src/main.cpp
)

target_compile_options(qsim-omp PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(qsim-omp PRIVATE qsim_core)

enable_testing()
add_executable(qsim_tests
    tests/test_simulator.cpp
)
target_compile_options(qsim_tests PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(qsim_tests PRIVATE qsim_core)

add_test(NAME qsim_unit_tests COMMAND qsim_tests)
add_test(NAME qsim_cli_help COMMAND qsim-omp --help)
add_test(NAME qsim_cli_bell COMMAND qsim-omp --mode bell --shots 1000 --seed 42 --no-timestamp)
add_test(NAME qsim_cli_ghz COMMAND qsim-omp --mode ghz --qubits 4 --shots 1000 --seed 42 --format 0b)
