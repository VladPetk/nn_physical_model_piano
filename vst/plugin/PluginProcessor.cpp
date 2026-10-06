#include "PluginProcessor.h"

#include <chrono>
#include <thread>

#include "PluginEditor.h"

#ifndef PIANONN_BUNDLE
#define PIANONN_BUNDLE ""
#endif

namespace {
juce::File find_bundle() {
  // next to the plugin (VST3: Contents/Resources), next to the executable, the user's folder, the build's own copy
  const juce::File self = juce::File::getSpecialLocation(juce::File::currentExecutableFile);
  const juce::File candidates[] = {
      self.getParentDirectory().getParentDirectory().getChildFile("Resources/piano.bin"),
      self.getParentDirectory().getChildFile("piano.bin"),
      juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory).getChildFile("PianoNN/piano.bin"),
      juce::File(juce::String(PIANONN_BUNDLE)),
  };
  for (const auto& f : candidates)
    if (f.existsAsFile()) return f;
  return {};
}

juce::NormalisableRange<float> range(float lo, float hi, float centre) {
  juce::NormalisableRange<float> r(lo, hi);
  r.setSkewForCentre(centre);
  return r;
}
}  // namespace

juce::AudioProcessorValueTreeState::ParameterLayout PianoProcessor::layout() {
  using ID = juce::ParameterID;
  std::vector<std::unique_ptr<juce::RangedAudioParameter>> p;
  // every knob shows two decimals
  struct P : juce::AudioParameterFloat {
    P(const ID& id, const juce::String& name, juce::NormalisableRange<float> r, float def)
        : juce::AudioParameterFloat(id, name, r, def,
                                    juce::AudioParameterFloatAttributes().withStringFromValueFunction(
                                        [](float v, int) { return juce::String(v, 2); })) {}
  };
  p.push_back(std::make_unique<P>(ID("volume", 1), "Volume (dB)", juce::NormalisableRange<float>(-24, 18), 0.0f));
  p.push_back(std::make_unique<P>(ID("hall", 1), "Hall", juce::NormalisableRange<float>(0, 2), 1.0f));
  p.push_back(std::make_unique<P>(ID("corrector", 1), "Corrector", juce::NormalisableRange<float>(0, 1), 1.0f));
  p.push_back(std::make_unique<P>(ID("symp", 1), "Sympathetic", range(0, 30, 1), 1.0f));
  p.push_back(std::make_unique<P>(ID("noise", 1), "Mechanism noise", juce::NormalisableRange<float>(0, 3), 1.0f));
  p.push_back(std::make_unique<P>(ID("floor", 1), "Room noise", juce::NormalisableRange<float>(0, 1), 0.0f));
  p.push_back(std::make_unique<P>(ID("variation", 1), "Strike variation", juce::NormalisableRange<float>(0, 2), 1.0f));
  p.push_back(std::make_unique<P>(ID("hardness", 1), "Hammer hardness", juce::NormalisableRange<float>(-0.7f, 0.7f), 0.0f));
  p.push_back(std::make_unique<P>(ID("decay", 1), "Decay rate", juce::NormalisableRange<float>(-1, 1), 0.0f));
  p.push_back(std::make_unique<P>(ID("tilt", 1), "Decay tilt", juce::NormalisableRange<float>(-0.5f, 0.5f), 0.0f));
  p.push_back(std::make_unique<P>(ID("damper", 1), "Damper strength", juce::NormalisableRange<float>(0, 2), 1.0f));
  p.push_back(std::make_unique<P>(ID("velcurve", 1), "Velocity curve", range(0.4f, 2.5f, 1), 1.0f));
  p.push_back(std::make_unique<P>(ID("tune", 1), "Tuning (cents)", juce::NormalisableRange<float>(-100, 100), 0.0f));
  p.push_back(std::make_unique<P>(ID("detune", 1), "Unison detune", juce::NormalisableRange<float>(0, 3), 1.0f));
  p.push_back(std::make_unique<P>(ID("coupling", 1), "Bridge coupling", range(0.25f, 4, 1), 1.0f));
  p.push_back(std::make_unique<P>(ID("inharm", 1), "Inharmonicity", range(0.25f, 4, 1), 1.0f));
  // 2.5 ms control frames instead of the model's 5 ms: 3.9 ms latency instead of 6.4 (docs/vst.md 1; the output moves
  // by -32.5 dB re the model's frames on a MAESTRO excerpt)
  p.push_back(std::make_unique<juce::AudioParameterBool>(ID("lowlat", 1), "Low latency", false));
  return {p.begin(), p.end()};
}

PianoProcessor::PianoProcessor()
    : AudioProcessor(BusesProperties().withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      params(*this, nullptr, "PianoNN", layout()) {
  const juce::File f = find_bundle();
  bundle_path_ = f.getFullPathName();
  if (!f.existsAsFile()) {
    error_ = "piano.bin not found (put it next to the plugin or in %APPDATA%/PianoNN)";
    return;
  }
  try {
    bundle_.load(f.getFullPathName().toStdString());
  } catch (const std::exception& e) {
    error_ = e.what();
  }
}

PianoProcessor::~PianoProcessor() = default;

bool PianoProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const {
  return layouts.getMainOutputChannelSet() == juce::AudioChannelSet::stereo();
}

void PianoProcessor::prepareToPlay(double sampleRate, int samplesPerBlock) {
  if (error_.isNotEmpty()) return;
  host_sr_ = sampleRate;
  start_engine();
  juce::ignoreUnused(samplesPerBlock);
}

void PianoProcessor::start_engine() {
  low_latency_ = params.getRawParameterValue("lowlat")->load() > 0.5f;
  engine_ = std::make_unique<pn::Engine>(bundle_, low_latency_ ? 60 : 0);
  engine_->seed = uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
  // the strings of dense passages are shared with up to three worker threads (bit-identical to one thread)
  engine_->set_threads(int(juce::jlimit(0u, 3u, std::thread::hardware_concurrency() / 2)));
  engine_->settings.max_notes = 320;  // a safeguard; the densest MAESTRO passages reach about 100
  engine_->settings.max_per_key = 8;
  hall_applied_ = -1;
  read_params();
  engine_->reset();
  const double sr = engine_->sample_rate();
  ratio_ = sr / host_sr_;
  const int H = engine_->hop();
  for (int c = 0; c < 2; ++c) {
    rs_[c].init(sr, host_sr_);
    eng_[c].assign(H, 0.0f);
    fifo_[c].clear();
  }
  fifo_head_ = 0;
  host_clock_ = 0;
  // events are scheduled this far ahead (docs/vst.md): a frame of controls (the engine needs a frame's events before
  // it renders it) plus the resampler's look-ahead; the output then follows its events by exactly this delay
  delay_s_ = (H + rs_[0].latency() + 1) / sr;
  setLatencySamples(int(std::ceil(delay_s_ * host_sr_)));
  std::fill(std::begin(held_), std::end(held_), false);
  keyboard.reset();
}

void PianoProcessor::read_params() {
  auto v = [&](const char* id) { return double(params.getRawParameterValue(id)->load()); };
  pn::Settings& s = engine_->settings;
  s.volume_db = v("volume");
  s.hall = v("hall");
  s.corrector = v("corrector");
  s.symp = v("symp");
  s.noise = v("noise");
  s.floor = v("floor");
  s.variation = v("variation");
  s.hardness = v("hardness");
  s.decay = v("decay");
  s.decay_tilt = v("tilt");
  s.damper = v("damper");
  s.vel_gamma = v("velcurve");
  s.tune_cents = v("tune");
  s.detune = v("detune");
  s.coupling = v("coupling");
  s.inharm = v("inharm");
  engine_->request_voicing();  // the normal modes on a background thread when these three change
  if (s.hall != hall_applied_) {  // mixes the stored partitions (cheap); the room keeps ringing
    engine_->apply_settings();
    hall_applied_ = s.hall;
  }
}

void PianoProcessor::render(float* L, float* R, int n) {
  // keep the FIFO of resampled audio filled, a frame of the engine at a time
  const int H = engine_->hop();
  while (fifo_[0].size() - fifo_head_ < size_t(n)) {
    engine_->process(eng_[0].data(), eng_[1].data(), H);
    for (int c = 0; c < 2; ++c) rs_[c].process(eng_[c].data(), H, fifo_[c]);
  }
  for (int i = 0; i < n; ++i) {
    // a soft knee above -1 dBFS, so a loud chord never wraps
    auto clip = [](float x) {
      const float a = std::abs(x), k = 0.89f;
      return a <= k ? x : std::copysign(k + (1 - k) * std::tanh((a - k) / (1 - k)), x);
    };
    L[i] = clip(fifo_[0][fifo_head_ + i]);
    R[i] = clip(fifo_[1][fifo_head_ + i]);
  }
  fifo_head_ += n;
  if (fifo_head_ > 8192) {
    for (int c = 0; c < 2; ++c) fifo_[c].erase(fifo_[c].begin(), fifo_[c].begin() + fifo_head_);
    fifo_head_ = 0;
  }
}

void PianoProcessor::handle(const juce::MidiMessage& m, double t) {
  if (m.isNoteOn()) {
    engine_->note_on(t, m.getNoteNumber(), m.getVelocity());
    held_[m.getNoteNumber()] = true;
  } else if (m.isNoteOff()) {
    if (held_[m.getNoteNumber()]) engine_->note_off(t, m.getNoteNumber());
    held_[m.getNoteNumber()] = false;
  } else if (m.isController()) {
    const int cc = m.getControllerNumber();
    if (cc == 64 || cc == 66 || cc == 67) engine_->controller(t, cc, m.getControllerValue());
    if (cc == 120 || cc == 123) {
      for (int k = 0; k < 128; ++k)
        if (held_[k]) {
          engine_->note_off(t, k);
          held_[k] = false;
        }
      engine_->controller(t, 64, 0);
    }
  }
}

void PianoProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi) {
  juce::ScopedNoDenormals noDenormals;
  const int n = buffer.getNumSamples();
  keyboard.processNextMidiBuffer(midi, 0, n, true);
  if (!engine_) {
    buffer.clear();
    return;
  }
  const auto t0 = std::chrono::steady_clock::now();
  if ((params.getRawParameterValue("lowlat")->load() > 0.5f) != low_latency_) {
    // a new engine with the other control frame (allocates: one dropout when switched), and the new latency
    start_engine();
    updateHostDisplay(juce::AudioProcessorListener::ChangeDetails().withLatencyChanged(true));
  }
  read_params();
  float* L = buffer.getWritePointer(0);
  float* R = buffer.getNumChannels() > 1 ? buffer.getWritePointer(1) : L;
  int pos = 0;
  for (const auto meta : midi) {
    const int o = juce::jlimit(0, n, meta.samplePosition);
    if (o > pos) {
      render(L + pos, R + pos, o - pos);
      pos = o;
    }
    // engine time of this event: the host's clock at the model rate, plus the fixed delay
    handle(meta.getMessage(), double(host_clock_ + o) / host_sr_ + delay_s_);
  }
  if (pos < n) render(L + pos, R + pos, n - pos);
  for (int c = 2; c < buffer.getNumChannels(); ++c) buffer.clear(c, 0, n);
  host_clock_ += n;
  midi.clear();
  const double used = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  load_ = float(0.9 * load_ + 0.1 * used / (n / host_sr_));
  notes_ = engine_->active_notes();
  osc_ = engine_->active_oscillators();
}

juce::String PianoProcessor::status() const {
  if (error_.isNotEmpty()) return error_;
  if (!engine_) return "not started";
  return juce::String::formatted("load %3.0f %%   notes %3d   oscillators %5d   latency %.1f ms", 100.0 * load_.load(),
                                 notes_.load(), osc_.load(), 1000.0 * getLatencySamples() / host_sr_);
}

juce::AudioProcessorEditor* PianoProcessor::createEditor() { return new PianoEditor(*this); }

void PianoProcessor::getStateInformation(juce::MemoryBlock& destData) {
  if (auto xml = params.copyState().createXml()) copyXmlToBinary(*xml, destData);
}

void PianoProcessor::setStateInformation(const void* data, int sizeInBytes) {
  if (auto xml = getXmlFromBinary(data, sizeInBytes))
    if (xml->hasTagName(params.state.getType())) params.replaceState(juce::ValueTree::fromXml(*xml));
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new PianoProcessor(); }
