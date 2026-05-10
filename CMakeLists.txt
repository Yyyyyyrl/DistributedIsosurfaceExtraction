cmake_minimum_required(VERSION 3.20)

project(distributed_dual_contouring LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(DC_ENABLE_MPI "Build the MPI dual-contouring executable when MPI is available" ON)

add_library(dc_core
    src/dc_core.cpp
)
target_include_directories(dc_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(dc_core PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>
)

add_executable(dc_unit_tests
    tests/unit_tests.cpp
)
target_link_libraries(dc_unit_tests PRIVATE dc_core)
target_compile_options(dc_unit_tests PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>
)

enable_testing()
add_test(NAME dc_unit_tests COMMAND dc_unit_tests)

if(DC_ENABLE_MPI)
    find_package(MPI QUIET COMPONENTS CXX)
    if(MPI_CXX_FOUND)
        add_executable(dc_mpi
            src/dc_mpi.cpp
        )
        target_link_libraries(dc_mpi PRIVATE dc_core MPI::MPI_CXX)
        target_compile_options(dc_mpi PRIVATE
            $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic>
        )
    else()
        message(WARNING "MPI C++ compiler/runtime not found. Install OpenMPI or MPICH to build dc_mpi; dc_core and dc_unit_tests will still build.")
        add_custom_target(dc_mpi
            COMMAND ${CMAKE_COMMAND} -E echo "MPI C++ compiler/runtime not found. Install OpenMPI or MPICH, then rerun CMake to build dc_mpi."
            COMMAND ${CMAKE_COMMAND} -E false
        )
    endif()
endif()
