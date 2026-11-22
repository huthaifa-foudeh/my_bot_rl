cmake_minimum_required(VERSION 3.10)
project(my_bot_nav)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY config description launch worlds
  DESTINATION share/${PROJECT_NAME}
)

install(
  PROGRAMS
    scripts/course_manager.py
    scripts/lidar_navigator.py
    scripts/depth_viewer.py
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
