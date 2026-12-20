// The mm4 plugin: pn::Engine (vst2/core) at the bundle's rate in 64-sample blocks, resampled to the host's rate, MIDI
// sample-accurate with a fixed latency. Host parameters: volume, room level (its minimum: off), touch (a velocity curve
// applied here), the room's form, the CPU saver (pruning). The second core is a per-machine setting, not a parameter.
#pragma once
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_audio_utils/juce_audio_utils.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>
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
  const juce::String getName() const override { return "PianoMM4"; }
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
  juce::String status() const;   // a one-line summary for the test tools (not shown in the editor)

  // for the editor (message thread)
  bool is_ready() const { return ready_.load(std::memory_order_acquire); }
  bool is_failed() const { return failed_.load(); }
  juce::String error_text() const { return failed_.load() ? error_ : juce::String(); }
  bool has_even() const { return is_ready() && has_even_; }
  float cpu_load() const { return load_.load(); }
  int voices() const { return voices_.load(); }
  double latency_ms() const { return 1000.0 * lat_ui_.load() / host_sr_ui_.load(); }
  double host_rate() const { return host_sr_ui_.load(); }
  juce::String bundle_name() const { return juce::File(bundle_path_).getFileName(); }

  // the second core: a per-machine setting (PianoMM4Plugin.settings), one value for the whole process (every instance in a host
  // follows a switch at once), read from the file by the first instance; set on the message thread only
  bool second_core() const { return cores_wanted_.load() == 2; }
  void set_second_core(bool on);
  static std::unique_ptr<juce::PropertiesFile> open_settings();   // message thread only
  static bool default_second_core();

  // Touch: v_out = clamp(round(127 (v/127)^g), 1, 127), g = 2^touch; out[0] = 0
  static void touch_table(float touch, uint8_t out[128]);
  static constexpr float kRoomOffDb = -40.0f;   // the room knob's minimum: the room silent

private:
  static juce::AudioProcessorValueTreeState::ParameterLayout layout();
  void load_thread(juce::String path);
  void pull(float* L, float* R, int n);   // n host samples from the FIFO, running the engine as needed
  void queue(const juce::MidiMessage& m, int64_t e);
  void setup_rate(double sr);

  // the engine: made here, loaded and configured on loader_, published by ready_
  std::unique_ptr<pn::Engine> engine_;
  std::thread loader_;
  std::atomic<bool> ready_{false}, failed_{false};
  juce::String bundle_path_, error_;

  // timing: host sample h sounds engine sample ebase_ + (h - hbase_) * step_; an event at host h goes to
  // engine sample ebase_ + (h - hbase_ + lat_) * step_, which is never yet rendered (see prepareToPlay)
  double host_sr_ = 48000, step_ = 0.5;
  int lat_ = 0;
  int64_t host_clock_ = 0, hbase_ = 0, ebase_ = 0;
  bool started_ = false, was_playing_ = false;

  // events waiting for their engine block (a ring, in time order)
  struct Ev { int64_t e; int type, a, b; };   // type 0 on (key, vel), 1 off (key), 2 cc (cc, value), 3 all off
  static constexpr int QN = 8192;
  Ev q_[QN];
  int qh_ = 0, qt_ = 0;

  // resampled audio (a ring per channel)
  pn::Resampler rs_[2];
  std::vector<float> rsout_[2];
  static constexpr int FN = 1 << 15;
  std::vector<float> fifo_[2];
  int64_t fr_ = 0, fw_ = 0;                   // read and write counts
  alignas(32) float eng_[2][pn::BLK];

  float vol_applied_ = 1e9f, room_applied_ = 1e9f, touch_applied_ = 0.0f;
  std::array<uint8_t, 128> touch_tab_{};   // touch_applied_'s velocity table (the identity at 0)
  int saver_applied_ = -1;
  std::atomic<float> *p_vol_ = nullptr, *p_room_ = nullptr, *p_touch_ = nullptr, *p_form_ = nullptr, *p_saver_ = nullptr;           // the CPU saver as applied (-1: not yet)
  int cores_applied_ = 1;            // 1: the audio thread alone (the engine's state after loading), 2: with a worker
  static inline std::atomic<int> cores_wanted_{0};   // process-wide: 0 not read yet, 1 or 2 (message thread), applied by each audio thread
  std::atomic<double> host_sr_ui_{48000.0};
  std::atomic<int> lat_ui_{0};
  int room_form_applied_ = 0;        // 0: the pair r1 (the engine's state after loading), 1: Even over 1 tail
  bool has_even_ = false;
  int stat_tick_ = 0;
  std::atomic<float> load_{0.0f};
  std::atomic<int> voices_{0}, rows_{0}, sins_{0};
};
