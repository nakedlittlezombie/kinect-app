cmake_minimum_required(VERSION 3.12)
project(kinect-app LANGUAGES C CXX)  # C: vendored libfreenect_sync wrapper

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(SDL2 REQUIRED sdl2)
pkg_check_modules(ALSA REQUIRED alsa)

# OpenCV (core/imgproc/dnn) powers YOLO object detection (src/yolo.cpp).
find_package(OpenCV REQUIRED COMPONENTS core imgproc dnn)

# libfreenect does not ship a CMake config package; locate it manually.
find_path(FREENECT_INCLUDE_DIR NAMES libfreenect/libfreenect.h)
find_library(FREENECT_SYNC_LIBRARY NAMES freenect_sync)
find_library(FREENECT_LIBRARY NAMES freenect)

if(NOT FREENECT_INCLUDE_DIR OR NOT FREENECT_SYNC_LIBRARY OR NOT FREENECT_LIBRARY)
  message(FATAL_ERROR
    "libfreenect not found. Looked for libfreenect/libfreenect.h, "
    "libfreenect_sync and libfreenect.")
endif()

message(STATUS "libfreenect headers: ${FREENECT_INCLUDE_DIR}")
message(STATUS "libfreenect_sync:    ${FREENECT_SYNC_LIBRARY}")
message(STATUS "libfreenect:         ${FREENECT_LIBRARY}")

# Dear ImGui is vendored in third_party/imgui (v1.93.1) together with the
# SDL2 input backend and the SDL_Renderer drawing backend.
set(IMGUI_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/imgui)

add_executable(kinect-app
  src/main.cpp
  src/kinect_capture.cpp
  src/scanner.cpp
  src/mic.cpp
  src/gestures.cpp
  src/yolo.cpp
  third_party/freenect_sync/libfreenect_sync.c  # vendored sync wrapper (+ get_ctx accessor)
  ${IMGUI_DIR}/imgui.cpp
  ${IMGUI_DIR}/imgui_draw.cpp
  ${IMGUI_DIR}/imgui_tables.cpp
  ${IMGUI_DIR}/imgui_widgets.cpp
  ${IMGUI_DIR}/backends/imgui_impl_sdl2.cpp
  ${IMGUI_DIR}/backends/imgui_impl_sdlrenderer2.cpp
)

target_include_directories(kinect-app PRIVATE
  src
  ${IMGUI_DIR}
  ${IMGUI_DIR}/backends
  ${FREENECT_INCLUDE_DIR}
  ${SDL2_INCLUDE_DIRS}
  ${ALSA_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(kinect-app PRIVATE
  ${FREENECT_SYNC_LIBRARY}
  ${FREENECT_LIBRARY}
  ${SDL2_LIBRARIES}
  ${ALSA_LIBRARIES}
  ${OpenCV_LIBS}
  Threads::Threads
)

target_link_directories(kinect-app PRIVATE ${SDL2_LINK_DIRECTORIES})
