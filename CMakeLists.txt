# ============================================================================
# BhavyTr Core v1.0.0 - CMake Build Configuration
# ============================================================================

cmake_minimum_required(VERSION 3.10)
project(BhavyTr VERSION 1.0.0 LANGUAGES C)

# ============================================================================
# C Standard and Compiler Options
# ============================================================================

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

# Build output directories (inside build folder during compilation)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# Compiler warnings
if(CMAKE_COMPILER_IS_GNUCC OR CMAKE_COMPILER_IS_CLANG)
    add_compile_options(-Wall -Wextra -Wpedantic)
    add_compile_options(-O2 -g)
endif()

if(MSVC)
    add_compile_options(/W4)
    add_compile_options(/O2 /Zi)
endif()

# ============================================================================
# Options
# ============================================================================

option(BUILD_SHARED_LIBS "Build shared library instead of static" ON)
option(BUILD_EXAMPLES "Build example programs" ON)
option(BUILD_TESTS "Build unit tests" OFF)

# Installation prefix (where files will be installed)
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX "${CMAKE_CURRENT_SOURCE_DIR}" CACHE PATH "Install path" FORCE)
endif()

# ============================================================================
# Directories
# ============================================================================

set(INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include)
set(SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src)
set(TEST_DIR ${CMAKE_CURRENT_SOURCE_DIR}/tests)
set(EXAMPLE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/examples)

# ============================================================================
# Source Files
# ============================================================================

set(CORE_SOURCES
    ${SRC_DIR}/core/Tensor.c
    ${SRC_DIR}/core/Ops.c
    ${SRC_DIR}/core/Gradient.c
)

set(OPS_SOURCES
    ${SRC_DIR}/core/ops/Elementwise.c
    ${SRC_DIR}/core/ops/Matmul.c
    ${SRC_DIR}/core/ops/Activation.c
    ${SRC_DIR}/core/ops/Reduction.c
    ${SRC_DIR}/core/ops/Broadcast.c
)

set(GRADIENT_SOURCES
    ${SRC_DIR}/core/gradient/Graph.c
    ${SRC_DIR}/core/gradient/Backward.c
    ${SRC_DIR}/core/gradient/GradFn.c
)

set(SOURCES
    ${CORE_SOURCES}
    ${OPS_SOURCES}
    ${GRADIENT_SOURCES}
)

# ============================================================================
# Create Library
# ============================================================================

add_library(bhavytr ${SOURCES})

target_include_directories(bhavytr
    PUBLIC
        $<BUILD_INTERFACE:${INCLUDE_DIR}>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${SRC_DIR}/core
)

set_target_properties(bhavytr PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 1
    OUTPUT_NAME bhavytr
)

# ============================================================================
# Examples
# ============================================================================

if(BUILD_EXAMPLES)
    add_executable(basic_tensor ${EXAMPLE_DIR}/basic_tensor.c)
    target_link_libraries(basic_tensor bhavytr)
    target_include_directories(basic_tensor PRIVATE ${INCLUDE_DIR})
    
    add_executable(matrix_ops ${EXAMPLE_DIR}/matrix_ops.c)
    target_link_libraries(matrix_ops bhavytr)
    target_include_directories(matrix_ops PRIVATE ${INCLUDE_DIR})
    
    add_executable(neural_net ${EXAMPLE_DIR}/neural_net.c)
    target_link_libraries(neural_net bhavytr)
    target_include_directories(neural_net PRIVATE ${INCLUDE_DIR})
    
    add_executable(autograd_demo ${EXAMPLE_DIR}/autograd_demo.c)
    target_link_libraries(autograd_demo bhavytr)
    target_include_directories(autograd_demo PRIVATE ${INCLUDE_DIR})
endif()

# ============================================================================
# INSTALLATION - Files go to root bin/, lib/, include/
# ============================================================================

# Install library to root lib/
install(TARGETS bhavytr
    EXPORT BhavyTrTargets
    RUNTIME DESTINATION bin      # DLL files go to bin/
    LIBRARY DESTINATION lib       # .so files go to lib/
    ARCHIVE DESTINATION lib       # .a/.lib files go to lib/
)

# Install headers to root include/
install(DIRECTORY ${INCLUDE_DIR}/bhavytr
    DESTINATION include
    FILES_MATCHING PATTERN "*.h"
)

# Install examples to root bin/
if(BUILD_EXAMPLES)
    install(TARGETS basic_tensor matrix_ops neural_net autograd_demo
        RUNTIME DESTINATION bin
    )
endif()

# Install CMake config
install(EXPORT BhavyTrTargets
    FILE BhavyTrTargets.cmake
    NAMESPACE BhavyTr::
    DESTINATION lib/cmake/BhavyTr
)

# ============================================================================
# Print Summary
# ============================================================================

message(STATUS "")
message(STATUS "========================================")
message(STATUS "BhavyTr v${PROJECT_VERSION} Configuration")
message(STATUS "========================================")
message(STATUS "Install Prefix: ${CMAKE_INSTALL_PREFIX}")
message(STATUS "")
message(STATUS "After running 'cmake --install .'")
message(STATUS "Files will be copied to:")
message(STATUS "  Headers: ${CMAKE_INSTALL_PREFIX}/include/")
message(STATUS "  Libraries: ${CMAKE_INSTALL_PREFIX}/lib/")
message(STATUS "  Executables: ${CMAKE_INSTALL_PREFIX}/bin/")
message(STATUS "  DLLs: ${CMAKE_INSTALL_PREFIX}/bin/")
message(STATUS "========================================")
message(STATUS "")