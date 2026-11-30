# The VST: a C++ port of the physics render (round 2 + the causal corrector), docs/vst.md.
cmake_minimum_required(VERSION 3.22)
project(PianoNN VERSION 0.1.0 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")  # static: the plugin needs no runtime installed
if(MSVC)
  add_compile_options(/O2 /arch:AVX2 /fp:fast /MP /W3 /wd4244 /wd4267 /wd4305)
endif()

# the engine: no framework, shared by the plugin and the command-line tools
file(GLOB CORE_SOURCES CONFIGURE_DEPENDS core/*.cpp)
add_library(pianocore STATIC ${CORE_SOURCES})
target_include_directories(pianocore PUBLIC core external/eigen)
target_compile_definitions(pianocore PUBLIC _USE_MATH_DEFINES NOMINMAX)

foreach(tool pianorender check_strike check_corrector)
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/tools/${tool}.cpp)
    add_executable(${tool} tools/${tool}.cpp)
    target_link_libraries(${tool} PRIVATE pianocore)
  endif()
endforeach()

# the likelihood model's step (docs/likelihood.md): the CPU benchmark, AVX2 only (the laptop target)
add_executable(ar_bench tools/ar_bench.cpp)
target_include_directories(ar_bench PRIVATE ar)
add_executable(ar_parity tools/ar_parity.cpp)  # the step against PyTorch, and the free-running renderer
target_include_directories(ar_parity PRIVATE ar)

option(PIANO_PLUGIN "build the JUCE plugin" ON)
if(PIANO_PLUGIN)
  add_subdirectory(external/JUCE)
  juce_add_plugin(PianoNN
    COMPANY_NAME "pianonn"
    PLUGIN_MANUFACTURER_CODE Pnnn
    PLUGIN_CODE Pnph
    FORMATS VST3 Standalone
    PRODUCT_NAME "PianoNN"
    IS_SYNTH TRUE
    NEEDS_MIDI_INPUT TRUE
    NEEDS_MIDI_OUTPUT FALSE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS FALSE
    COPY_PLUGIN_AFTER_BUILD FALSE)
  target_sources(PianoNN PRIVATE plugin/PluginProcessor.cpp plugin/PluginEditor.cpp)
  target_compile_definitions(PianoNN PUBLIC JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0
    PIANONN_BUNDLE="${CMAKE_CURRENT_SOURCE_DIR}/bundle/piano.bin")
  target_include_directories(PianoNN PRIVATE plugin)
  # the model goes with the plugin: into the VST3 bundle's Resources and next to the standalone program
  set(BUNDLE_FILE ${CMAKE_CURRENT_SOURCE_DIR}/bundle/piano.bin)
  add_custom_command(TARGET PianoNN_VST3 POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:PianoNN_VST3>/../Resources"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${BUNDLE_FILE} "$<TARGET_FILE_DIR:PianoNN_VST3>/../Resources/piano.bin")
  add_custom_command(TARGET PianoNN_Standalone POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${BUNDLE_FILE} "$<TARGET_FILE_DIR:PianoNN_Standalone>/piano.bin")
  target_link_libraries(PianoNN PRIVATE pianocore juce::juce_audio_utils juce::juce_audio_processors juce::juce_dsp
    PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_lto_flags)

  # a minimal host: loads the built VST3, plays events through it, saves the audio and the editor (the checks)
  juce_add_console_app(plugin_check PRODUCT_NAME "plugin_check")
  target_sources(plugin_check PRIVATE tools/plugin_check.cpp)
  target_compile_definitions(plugin_check PRIVATE JUCE_PLUGINHOST_VST3=1 JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0)
  target_link_libraries(plugin_check PRIVATE juce::juce_audio_processors juce::juce_audio_formats juce::juce_gui_basics
    PUBLIC juce::juce_recommended_config_flags)
endif()
