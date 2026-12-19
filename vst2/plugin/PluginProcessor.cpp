#include <thread>
#include <algorithm>
#include "PluginProcessor.h"

#include <chrono>
#include <cmath>

#include "PluginEditor.h"

#ifndef PIANOMM4_BUNDLE
#define PIANOMM4_BUNDLE ""
#endif

namespace {
juce::File find_bundle() {
  // the VST3 bundle's Contents/Resources, next to the executable, the build's own copy
  const juce::File self = juce::File::getSpecialLocation(juce::File::currentExecutableFile);
  const juce::File candidates[] = {
      self.getParentDirectory().getParentDirectory().getChildFile("Resources/mm4.bin"),
      self.getParentDirectory().getChildFile("mm4.bin"),
      juce::File(juce::String(PIANOMM4_BUNDLE)),
  };
  for (const auto& f : candidates)
    if (f.existsAsFile()) return f;
  return {};
}
}  // namespace

juce::AudioProcessorValueTreeState::ParameterLayout PianoProcessor::layout() {
  using ID = juce::ParameterID;
  std::vector<std::unique_ptr<juce::RangedAudioParameter>> p;
  auto attr = juce::AudioParameterFloatAttributes().withStringFromValueFunction(
      [](float v, int) { return juce::String(v, 1) + " dB"; });
  p.push_back(std::make_unique<juce::AudioParameterFloat>(ID("volume", 1), "Volume",
                                                          juce::NormalisableRange<float>(-40, 12, 0.1f), 0.0f, attr));
  p.push_back(std::make_unique<juce::AudioParameterFloat>(ID("room", 1), "Room level",
                                                          juce::NormalisableRange<float>(-40, 12, 0.1f), 0.0f, attr));
  p.push_back(std::make_unique<juce::AudioParameterChoice>(ID("room_form", 1), "Room", juce::StringArray{"pair r1", "Even 1 tail"}, 0));
  p.push_back(std::make_unique<juce::AudioParameterChoice>(ID("cores", 1), "Cores", juce::StringArray{"1", "2"}, 0));   // 2: a worker thread beside the audio thread
  auto pattr = juce::AudioParameterFloatAttributes().withStringFromValueFunction(
      [](float v, int) { return v <= 0 ? juce::String("off") : juce::String(v, 0) + " dB"; });
  p.push_back(std::make_unique<juce::AudioParameterFloat>(ID("prune_thr", 1), "Prune: dB under its band (0 off)",
                                                          juce::NormalisableRange<float>(0, 80, 1.0f), 0.0f, pattr));
  p.push_back(std::make_unique<juce::AudioParameterFloat>(ID("prune_floor", 1), "Prune: floor",
                                                          juce::NormalisableRange<float>(-140, -60, 1.0f), -100.0f, attr));
  return {p.begin(), p.end()};
}

PianoProcessor::PianoProcessor()
    : AudioProcessor(BusesProperties().withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      params(*this, nullptr, "PianoMM4", layout()) {
  for (int c = 0; c < 2; ++c) {
    fifo_[c].assign(FN, 0.0f);
    rsout_[c].reserve(8192);
  }
  engine_ = std::make_unique<pn::Engine>();
  const juce::File f = find_bundle();
  if (!f.existsAsFile()) {
    error_ = "mm4.bin not found (next to the program, in the VST3's Contents/Resources, or " +
             juce::String(PIANOMM4_BUNDLE) + ")";
    failed_ = true;
    return;
  }
  bundle_path_ = f.getFullPathName();
  loader_ = std::thread([this, path = bundle_path_] { load_thread(path); });
}

PianoProcessor::~PianoProcessor() {
  if (loader_.joinable()) loader_.join();
}

void PianoProcessor::load_thread(juce::String path) {
  try {
    engine_->load(path.toStdString());
    pn::EngineConfig c;
    c.seed = uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()) | 1u;
    c.ring = true; c.ctx = true;                    // the whole model
    c.threads = 0;   // one core: the audio thread alone (workers woke too late for 64-sample blocks: excerpt 5 worst block 228 % with 3 workers against 59 % alone)
    engine_->configure(c);
    {                                                 // the room "Even over 1 tail" beside the bundle, if there: loaded, the pair in use until chosen
      const juce::File rf = juce::File(path).getSiblingFile("room_even1.bin");
      if (rf.existsAsFile()) { engine_->load_paths(rf.getFullPathName().toStdString()); engine_->use_paths(false); has_even_ = true; }
      else std::fprintf(stderr, "no %s\n", rf.getFullPathName().toRawUTF8());
    }
    ready_.store(true, std::memory_order_release);
  } catch (const std::exception& e) {
    error_ = juce::String("bundle failed to load: ") + e.what();
    failed_ = true;
  } catch (...) {
    error_ = "bundle failed to load";
    failed_ = true;
  }
}

bool PianoProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const {
  return layouts.getMainOutputChannelSet() == juce::AudioChannelSet::stereo();
}

void PianoProcessor::prepareToPlay(double sampleRate, int samplesPerBlock) {
  juce::ignoreUnused(samplesPerBlock);
  host_sr_ = sampleRate;
  const double esr = 24000.0;   // the engine's rate before the bundle is read; the bundle's is used once loaded
  const double sr = ready_.load(std::memory_order_acquire) ? engine_->sr() : esr;
  setup_rate(sr);
  if (ready_.load(std::memory_order_acquire)) engine_->reset();
  started_ = false;
  qh_ = qt_ = 0;
  fr_ = fw_ = 0;
  host_clock_ = 0;
  was_playing_ = false;
  vol_applied_ = room_applied_ = 1e9f;
}

void PianoProcessor::setup_rate(double sr) {
  step_ = sr / host_sr_;
  for (int c = 0; c < 2; ++c) {
    rs_[c].init(sr, host_sr_);
    // grow the resampler's buffer once here, then start it again: no allocation in the audio thread later
    float z[pn::BLK] = {};
    for (int i = 0; i < 16; ++i) {
      rs_[c].process(z, pn::BLK, rsout_[c]);
      rsout_[c].clear();
    }
    rs_[c].init(sr, host_sr_);
  }
  // the delay an event needs so that its engine block is never rendered before it is seen: the resampler's
  // look-ahead (32 engine samples) + one engine block (64) the FIFO may hold beyond what has been played + 1
  const double d_eng = rs_[0].latency() + pn::BLK + 1;
  lat_ = int(std::ceil(d_eng / step_));
  setLatencySamples(lat_);
}

void PianoProcessor::queue(const juce::MidiMessage& m, int64_t e) {
  Ev ev{e, -1, 0, 0};
  if (m.isNoteOn()) ev = {e, 0, m.getNoteNumber(), m.getVelocity()};
  else if (m.isNoteOff()) ev = {e, 1, m.getNoteNumber(), 0};
  else if (m.isController()) {
    const int cc = m.getControllerNumber();
    if (cc == 64 || cc == 67) ev = {e, 2, cc, m.getControllerValue()};
    else if (cc == 120 || cc == 123) ev = {e, 3, 0, 0};
  } else if (m.isAllNotesOff() || m.isAllSoundOff()) ev = {e, 3, 0, 0};
  if (ev.type < 0) return;
  const int nt = (qt_ + 1) % QN;
  if (nt == qh_) return;   // full: drop (8191 events within ~5 ms)
  q_[qt_] = ev;
  qt_ = nt;
}

void PianoProcessor::pull(float* L, float* R, int n) {
  pn::Engine& E = *engine_;
  while (fw_ - fr_ < n) {
    // the events of the next engine block
    const int64_t n0 = E.now();
    while (qh_ != qt_ && q_[qh_].e < n0 + pn::BLK) {
      const Ev& ev = q_[qh_];
      const int off = int(juce::jlimit<int64_t>(0, pn::BLK - 1, ev.e - n0));
      switch (ev.type) {
        case 0: E.note_on(ev.a, ev.b, off); break;
        case 1: E.note_off(ev.a, off); break;
        case 2: E.control(ev.a, ev.b, off); break;
        case 3: E.all_off(off); break;
      }
      qh_ = (qh_ + 1) % QN;
    }
    E.process(eng_[0], eng_[1]);
    for (int c = 0; c < 2; ++c) {
      rsout_[c].clear();
      rs_[c].process(eng_[c], pn::BLK, rsout_[c]);
    }
    const int m = int(std::min(rsout_[0].size(), rsout_[1].size()));
    for (int i = 0; i < m; ++i) {
      const int64_t w = (fw_ + i) & (FN - 1);
      fifo_[0][size_t(w)] = rsout_[0][size_t(i)];
      fifo_[1][size_t(w)] = rsout_[1][size_t(i)];
    }
    fw_ += m;
  }
  auto clip = [](float x) {   // a soft knee above -1 dBFS, so a loud chord never wraps
    const float a = std::abs(x), k = 0.89f;
    return a <= k ? x : std::copysign(k + (1 - k) * std::tanh((a - k) / (1 - k)), x);
  };
  for (int i = 0; i < n; ++i) {
    const size_t r = size_t((fr_ + i) & (FN - 1));
    L[i] = clip(fifo_[0][r]);
    R[i] = clip(fifo_[1][r]);
  }
  fr_ += n;
}

void PianoProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi) {
  juce::ScopedNoDenormals noDenormals;
  const int n = buffer.getNumSamples();
  keyboard.processNextMidiBuffer(midi, 0, n, true);
  if (!ready_.load(std::memory_order_acquire)) {
    buffer.clear();
    midi.clear();
    host_clock_ += n;
    return;
  }
  const auto t0 = std::chrono::steady_clock::now();
  pn::Engine& E = *engine_;
  if (!started_) {   // the first block with the engine: anchor the clocks (the resampler is still empty)
    if (std::abs(E.sr() / host_sr_ - step_) > 1e-9) {   // the bundle's rate is not the one assumed at prepare:
      setup_rate(E.sr());                               // once (the resampler's tables keep their size)
      updateHostDisplay(juce::AudioProcessorListener::ChangeDetails().withLatencyChanged(true));
    }
    hbase_ = host_clock_;
    ebase_ = E.now();
    started_ = true;
  }
  const float vol = params.getRawParameterValue("volume")->load();
  const float room = params.getRawParameterValue("room")->load();
  if (vol != vol_applied_) { E.set_gain_db(vol); vol_applied_ = vol; }
  if (room != room_applied_) { E.set_room_db(room); room_applied_ = room; }
  const int64_t clock_was = E.now();
  const int rform = int(params.getRawParameterValue("room_form")->load() + 0.5f);
  if (rform != room_form_applied_) { if (has_even_) E.use_paths(rform == 1); room_form_applied_ = rform; }
  const int cores = int(params.getRawParameterValue("cores")->load() + 0.5f) + 1;
  if (cores != cores_applied_) { E.set_cores(cores); cores_applied_ = cores; }
  if (const int64_t d = E.now() - clock_was) {   // the room's form and the cores reset the engine, its clock too: the host's clock
    ebase_ += d;                                  // keeps its place on the new one, and so do the events still queued (else every
    for (int i = qh_; i != qt_; i = (i + 1) % QN) q_[i].e += d;   // note sounds late by the time the engine had run)
  }
  const float pthr = params.getRawParameterValue("prune_thr")->load(), pfl = params.getRawParameterValue("prune_floor")->load();
  if (pthr != prune_thr_applied_ || pfl != prune_floor_applied_) { E.set_prune(pthr, pfl); prune_thr_applied_ = pthr; prune_floor_applied_ = pfl; }

  // transport stop: everything off
  if (auto* ph = getPlayHead()) {
    if (auto pos = ph->getPosition()) {
      const bool playing = pos->getIsPlaying();
      if (was_playing_ && !playing) {
        const int64_t e = ebase_ + int64_t(std::floor(double(host_clock_ - hbase_ + lat_) * step_));
        queue(juce::MidiMessage::allNotesOff(1), e);
      }
      was_playing_ = playing;
    }
  }
  for (const auto meta : midi) {
    const int o = juce::jlimit(0, n - 1, meta.samplePosition);
    const int64_t e = ebase_ + int64_t(std::floor(double(host_clock_ + o - hbase_ + lat_) * step_ + 0.5));
    queue(meta.getMessage(), e);
  }
  midi.clear();

  float* L = buffer.getWritePointer(0);
  float* R = buffer.getNumChannels() > 1 ? buffer.getWritePointer(1) : L;
  for (int pos = 0; pos < n;) {
    const int k = std::min(n - pos, 4096);
    pull(L + pos, R + pos, k);
    pos += k;
  }
  for (int c = 2; c < buffer.getNumChannels(); ++c) buffer.clear(c, 0, n);
  host_clock_ += n;

  const double used = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  load_ = float(0.95 * load_ + 0.05 * used / (n / host_sr_));
  stat_tick_ += n;
  if (stat_tick_ > int(host_sr_ / 4)) {   // stats() walks the rows: a few times a second
    stat_tick_ = 0;
    const auto s = E.stats();
    voices_ = s.voices;
    rows_ = s.rows;
    sins_ = s.sinusoids;
  }
}

juce::String PianoProcessor::status() const {
  if (failed_.load()) return error_;
  if (!ready_.load(std::memory_order_acquire)) return "loading " + bundle_path_ + " ...";
  return juce::String::formatted("mm4 loaded   CPU %3.0f %%   voices %3d   rows %5d   sinusoids %6d   latency %.2f ms   room ",
                                 100.0 * load_.load(), voices_.load(), rows_.load(), sins_.load(),
                                 1000.0 * lat_ / host_sr_) + juce::String(room_form_applied_ == 1 && has_even_ ? "Even 1 tail" : "pair r1") + "   cores " + juce::String(cores_applied_);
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
