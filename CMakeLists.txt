cmake_minimum_required(VERSION 3.10)
project(SubPixelMeasurement VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

add_executable(subpixel_measure
    src/main.cpp
    src/SubPixelMeasurement.cpp
    src/SubPixelMeasurement.h
)

target_include_directories(subpixel_measure PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(subpixel_measure PRIVATE ${OpenCV_LIBS})

if(MSVC)
    target_compile_options(subpixel_measure PRIVATE /W4)
else()
    target_compile_options(subpixel_measure PRIVATE -Wall -Wextra -O2)
endif()

message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV include: ${OpenCV_INCLUDE_DIRS}")
message(STATUS "OpenCV libraries: ${OpenCV_LIBS}")