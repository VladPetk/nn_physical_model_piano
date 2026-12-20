# The real-time engine of mm4 (scratch/redesign/brief_vst2.txt): the engine, the offline renderer, the plugin (JUCE 8 from ../vst/external/JUCE).
cmake_minimum_required(VERSION 3.22)
project(PianoMM4 VERSION 0.1.0 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
if(MSVC)
  add_compile_options(/O2 /arch:AVX2 /fp:fast /MP /W3 /wd4244 /wd4267 /wd4305 /wd4996)
endif()
file(GLOB CORE_SOURCES CONFIGURE_DEPENDS core/*.cpp)
add_library(mm4core STATIC ${CORE_SOURCES})
target_include_directories(mm4core PUBLIC core)
target_compile_definitions(mm4core PUBLIC _USE_MATH_DEFINES NOMINMAX)
add_executable(pianorender2 tools/pianorender2.cpp)
target_link_libraries(pianorender2 PRIVATE mm4core)
if(MSVC)
  target_link_options(pianorender2 PRIVATE /MAP /DEBUG)
  target_compile_options(mm4core PRIVATE /Zi)
  target_compile_options(pianorender2 PRIVATE /Zi)
endif()

option(PIANO_PLUGIN "build the JUCE plugin" OFF)
if(PIANO_PLUGIN)
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../vst/external/JUCE ${CMAKE_BINARY_DIR}/JUCE)
  juce_add_plugin(PianoMM4
    COMPANY_NAME "pianonn"
    PLUGIN_MANUFACTURER_CODE Pnnn
    PLUGIN_CODE Pmm4
    FORMATS VST3 Standalone
    PRODUCT_NAME "PianoMM4"
    IS_SYNTH TRUE
    NEEDS_MIDI_INPUT TRUE
    NEEDS_MIDI_OUTPUT FALSE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS FALSE
    COPY_PLUGIN_AFTER_BUILD FALSE)
  target_sources(PianoMM4 PRIVATE plugin/PluginProcessor.cpp plugin/PluginEditor.cpp)
  target_compile_definitions(PianoMM4 PUBLIC JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0
    PIANOMM4_BUNDLE="${CMAKE_CURRENT_SOURCE_DIR}/bundle/mm4.bin")
  target_include_directories(PianoMM4 PRIVATE plugin)
  set(BUNDLE_FILE ${CMAKE_CURRENT_SOURCE_DIR}/bundle/mm4.bin)
  set(ROOM_FILE ${CMAKE_CURRENT_SOURCE_DIR}/bundle/room_even1.bin)   # the room "Even over 1 tail" (scratch/vst2/make_paths.py), beside the bundle
  add_custom_command(TARGET PianoMM4_VST3 POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:PianoMM4_VST3>/../Resources"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${BUNDLE_FILE} "$<TARGET_FILE_DIR:PianoMM4_VST3>/../Resources/mm4.bin"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ROOM_FILE} "$<TARGET_FILE_DIR:PianoMM4_VST3>/../Resources/room_even1.bin")
  add_custom_command(TARGET PianoMM4_Standalone POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${BUNDLE_FILE} "$<TARGET_FILE_DIR:PianoMM4_Standalone>/mm4.bin"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${ROOM_FILE} "$<TARGET_FILE_DIR:PianoMM4_Standalone>/room_even1.bin")
  target_link_libraries(PianoMM4 PRIVATE mm4core juce::juce_audio_utils juce::juce_audio_processors juce::juce_dsp
    PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_lto_flags)

  # the editor without a host: snapshots of its states, its controls against the parameters, the state (ui_snap OUTDIR)
  juce_add_console_app(ui_snap PRODUCT_NAME "ui_snap")
  target_sources(ui_snap PRIVATE plugin/ui_snap.cpp plugin/PluginProcessor.cpp plugin/PluginEditor.cpp)
  target_include_directories(ui_snap PRIVATE plugin)
  target_compile_definitions(ui_snap PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 PIANOMM4_BUNDLE="${BUNDLE_FILE}")
  target_link_libraries(ui_snap PRIVATE mm4core juce::juce_audio_utils juce::juce_audio_processors juce::juce_dsp
    PUBLIC juce::juce_recommended_config_flags)
endif()
