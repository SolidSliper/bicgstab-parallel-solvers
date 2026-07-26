cmake_minimum_required(VERSION 3.16.0)

project(BiCGSTAB_Parallel VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if (MSVC)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
    add_compile_options(/MP)
endif()

find_package(OpenMP REQUIRED)
find_package(MPI REQUIRED)

message(STATUS "OpenMP found: ${OpenMP_CXX_FOUND}")
message(STATUS "MPI run: ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} ${MPIEXEC_MAX_NUMPROCS} EXECUTABLE")

# ---------------------------------------------------------------------------
# 1) Serial reference implementation
# ---------------------------------------------------------------------------
file(GLOB SERIAL_SOURCES serial/src/*.cpp)
add_executable(bicgstab_serial ${SERIAL_SOURCES})
source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}/serial" PREFIX "Serial" FILES ${SERIAL_SOURCES})

# ---------------------------------------------------------------------------
# 2) OpenMP shared-memory implementation
# ---------------------------------------------------------------------------
file(GLOB OPENMP_SOURCES openmp/src/*.cpp)
add_executable(bicgstab_openmp ${OPENMP_SOURCES})
target_link_libraries(bicgstab_openmp PRIVATE OpenMP::OpenMP_CXX)
source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}/openmp" PREFIX "OpenMP" FILES ${OPENMP_SOURCES})

# ---------------------------------------------------------------------------
# 3) MPI distributed implementation
# ---------------------------------------------------------------------------
file(GLOB MPI_SOURCES mpi/src/*.cpp)
add_executable(bicgstab_mpi ${MPI_SOURCES})
target_link_libraries(bicgstab_mpi PRIVATE MPI::MPI_CXX)
source_group(TREE "${CMAKE_CURRENT_SOURCE_DIR}/mpi" PREFIX "MPI" FILES ${MPI_SOURCES})

set_property(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY VS_STARTUP_PROJECT bicgstab_serial)
