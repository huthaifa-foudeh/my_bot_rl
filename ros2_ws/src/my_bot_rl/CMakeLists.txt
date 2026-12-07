cmake_minimum_required(VERSION 3.10)
project(my_bot_rl)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)

ament_python_install_package(${PROJECT_NAME})

install(
  DIRECTORY description launch worlds maps
  DESTINATION share/${PROJECT_NAME}
)

install(
  PROGRAMS
    scripts/train.py
    scripts/worker_collector.py
    scripts/policy_node.py
    scripts/perlin_course_manager.py
    scripts/live_monitor.py
    scripts/eval_flagship_phases.py
    scripts/depth_viewer.py
    scripts/launch_parallel_training.sh
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
