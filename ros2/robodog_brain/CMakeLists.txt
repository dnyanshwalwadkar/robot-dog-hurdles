cmake_minimum_required(VERSION 3.16)
project(robodog_brain CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(Eigen3 REQUIRED)

# The brain itself knows nothing about ROS, so it can be tested alone.
add_library(policy src/policy.cpp)
target_include_directories(policy PUBLIC include)
target_link_libraries(policy PUBLIC Eigen3::Eigen)

add_executable(brain src/brain_node.cpp)
target_link_libraries(
  brain policy rclcpp::rclcpp ${geometry_msgs_TARGETS} ${nav_msgs_TARGETS} ${sensor_msgs_TARGETS})

install(TARGETS brain DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY weights DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_policy test/test_policy.cpp)
  target_link_libraries(test_policy policy)
  target_compile_definitions(test_policy PRIVATE
    WEIGHTS="${CMAKE_CURRENT_SOURCE_DIR}/weights/steer.bin"
    EXAMPLES="${CMAKE_CURRENT_SOURCE_DIR}/test/examples.bin")
endif()

ament_package()
