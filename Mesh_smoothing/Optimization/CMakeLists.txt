cmake_minimum_required(VERSION 3.19)
project(mesh_smoothing LANGUAGES CXX)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/build")

set(MESQUITE_ROOT "$ENV{HOME}/.local/mesquite/2.3.0" CACHE PATH "Mesquite installation prefix")
find_path(MESQUITE_INCLUDE_DIR Mesquite_all_headers.hpp
    HINTS "${MESQUITE_ROOT}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../../build/mesquite/include"
    REQUIRED NO_DEFAULT_PATH)
find_library(MESQUITE_LIBRARY NAMES mesquite
    HINTS "${MESQUITE_ROOT}/lib" "${MESQUITE_ROOT}/lib64" "${CMAKE_CURRENT_SOURCE_DIR}/../../build/mesquite/lib"
    REQUIRED NO_DEFAULT_PATH)

find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import torch; print(torch.utils.cmake_prefix_path, end='')"
    OUTPUT_VARIABLE _TORCH_CMAKE_DIR
    COMMAND_ERROR_IS_FATAL ANY
)
list(APPEND CMAKE_PREFIX_PATH "${_TORCH_CMAKE_DIR}")
find_package(Torch REQUIRED)
find_library(TORCH_PYTHON_LIBRARY torch_python HINTS "${TORCH_INSTALL_PREFIX}/lib" REQUIRED)

if(APPLE AND EXISTS "${TORCH_INSTALL_PREFIX}/lib/libomp.dylib")
    set(OpenMP_libomp_LIBRARY "${TORCH_INSTALL_PREFIX}/lib/libomp.dylib" CACHE FILEPATH "OpenMP library" FORCE)
endif()
find_package(OpenMP)

add_library(mesh_smoothing SHARED mesquite.cpp)
target_compile_features(mesh_smoothing PRIVATE cxx_std_11)
target_compile_options(mesh_smoothing PRIVATE -O3 -DNDEBUG)
target_include_directories(mesh_smoothing PRIVATE "${MESQUITE_INCLUDE_DIR}")
target_link_libraries(mesh_smoothing PRIVATE "${MESQUITE_LIBRARY}")
if(OpenMP_CXX_FOUND)
    target_link_libraries(mesh_smoothing PRIVATE OpenMP::OpenMP_CXX)
endif()
if(APPLE)
    set_target_properties(mesh_smoothing PROPERTIES
        BUILD_RPATH "${TORCH_INSTALL_PREFIX}/lib"
        INSTALL_RPATH "${TORCH_INSTALL_PREFIX}/lib")
    add_custom_command(TARGET mesh_smoothing POST_BUILD
        COMMAND install_name_tool -change /opt/llvm-openmp/lib/libomp.dylib @rpath/libomp.dylib $<TARGET_FILE:mesh_smoothing>
    )
elseif(UNIX)
    target_link_libraries(mesh_smoothing PRIVATE m)
endif()

Python3_add_library(torch_smoothing MODULE WITH_SOABI torch_smoothing.cpp)
target_compile_features(torch_smoothing PRIVATE cxx_std_20)
target_compile_options(torch_smoothing PRIVATE -O3 -DNDEBUG -ffp-contract=off -DTORCH_EXTENSION_NAME=torch_smoothing)
target_link_libraries(torch_smoothing PRIVATE "${TORCH_LIBRARIES}" "${TORCH_PYTHON_LIBRARY}")
set_target_properties(torch_smoothing PROPERTIES
    BUILD_RPATH "${TORCH_INSTALL_PREFIX}/lib"
    INSTALL_RPATH "${TORCH_INSTALL_PREFIX}/lib"
)
