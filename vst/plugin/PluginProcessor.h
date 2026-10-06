// The plugin: the engine (vst/core) at the model's rate, resampled to the host's, MIDI sample-accurate with a fixed
// latency (docs/vst.md), the knobs as host parameters.
#pragma once
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_audio_utils/juce_audio_utils.h>

#include <atomic>
#include <memory>
#include <vector>

#include "Engine.h"
#include "Resampler.h"

class PianoProcessor : public juce::AudioProcessor {
public:
  PianoProcessor();
  ~PianoProcessor() override;

  void prepareToPlay(double sampleRate, int samplesPerBlock) override;
  void releaseResources() override {}
  bool isBusesLayoutSupported(const BusesLayout& layouts) const override;
  void processBlock(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

  juce::AudioProcessorEditor* createEditor() override;
  bool hasEditor() const override { return true; }
  const juce::String getName() const override { return "PianoNN"; }
  bool acceptsMidi() const override { return true; }
  bool producesMidi() const override { return false; }
  double getTailLengthSeconds() const override { return 3.0; }
  int getNumPrograms() override { return 1; }
  int getCurrentProgram() override { return 0; }
  void setCurrentProgram(int) override {}
  const juce::String getProgramName(int) override { return {}; }
  void changeProgramName(int, const juce::String&) override {}
  void getStateInformation(juce::MemoryBlock& destData) override;
  void setStateInformation(const void* data, int sizeInBytes) override;

  juce::AudioProcessorValueTreeState params;
  juce::MidiKeyboardState keyboard;
  juce::String status() const;  // for the editor: the bundle, the load, notes and oscillators
  bool ready() const { return engine_ != nullptr; }

private:
  static juce::AudioProcessorValueTreeState::ParameterLayout layout();
  void read_params();
  void start_engine();
  void render(float* L, float* R, int n);
  void handle(const juce::MidiMessage& m, double t);

  pn::Bundle bundle_;
  juce::String bundle_path_, error_;
  std::unique_ptr<pn::Engine> engine_;
  pn::Resampler rs_[2];
  std::vector<float> fifo_[2], eng_[2];
  size_t fifo_head_ = 0;
  double host_sr_ = 48000, ratio_ = 0.5, delay_s_ = 0.0;
  long long host_clock_ = 0;
  double hall_applied_ = -1;
  bool low_latency_ = false;
  bool held_[128] = {};
  std::atomic<float> load_{0.0f};
  std::atomic<int> notes_{0}, osc_{0};
};
