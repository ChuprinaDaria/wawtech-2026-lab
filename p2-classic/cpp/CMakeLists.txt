cmake_minimum_required(VERSION 3.16)
project(track CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)  # without this the compiler does not optimise, and the timing means nothing
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio)

add_executable(track track.cpp)
target_link_libraries(track PRIVATE ${OpenCV_LIBS})
