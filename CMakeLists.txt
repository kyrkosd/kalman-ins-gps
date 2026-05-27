cmake_minimum_required(VERSION 3.16)
project(kalman_ins_gps LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(FetchContent)
FetchContent_Declare(
    eigen
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG        3.4.0
)
FetchContent_MakeAvailable(eigen)

add_executable(kalman_sim
    src/main.cpp
    src/kalman_filter.cpp
    src/sensor_models.cpp
)

target_include_directories(kalman_sim PRIVATE include)
target_link_libraries(kalman_sim PRIVATE Eigen3::Eigen)

# Run from project root so results/sim_output.csv lands in the right place
set_target_properties(kalman_sim PROPERTIES
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
)

add_executable(kalman_test
    src/test_kalman.cpp
    src/kalman_filter.cpp
    src/sensor_models.cpp
)
target_include_directories(kalman_test PRIVATE include)
target_link_libraries(kalman_test PRIVATE Eigen3::Eigen)

enable_testing()
add_test(NAME kalman_unit_tests
         COMMAND kalman_test
         WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
