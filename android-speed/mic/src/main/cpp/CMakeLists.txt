cmake_minimum_required(VERSION 3.22)
project(mic CXX)
add_library(mic SHARED mic.cpp)
target_link_libraries(mic aaudio log)
