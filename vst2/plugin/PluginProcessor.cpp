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
  if (juce::SystemStats::getEnvironmentVariable("PIANOMM4_NO_BUNDLE", {}).isNotEmpty()) return {};   // a test hook: the bundle not found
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
// a typed value: its number (a unicode minus read as '-'); false if it has none
bool typed_number(const juce::String& text, float& v) {
  const juce::String t = text.replace(juce::String::charToString(juce::juce_wchar(0x2212)), "-");
  const int i = t.indexOfAnyOf("+-.0123456789");
  if (i < 0 || !t.containsAnyOf("0123456789")) return false;
  v = t.substring(i).getFloatValue();
  return true;
}

juce::String db_text(float v) {
  const float r = std::round(v * 10.0f) / 10.0f;
  return (r > 0 ? "+" : "") + juce::String(r == 0 ? 0.0f : r, 1) + " dB";
}
}  // namespace

juce::AudioProcessorValueTreeState::ParameterLayout PianoProcessor::layout() {
  using ID = juce::ParameterID;
  std::vector<std::unique_ptr<juce::RangedAudioParameter>> p;
  auto attr = juce::AudioParameterFloatAttributes()
                  .withStringFromValueFunction([](float v, int) { return db_text(v); })
                  .withValueFromStringFunction([](const juce::String& t) { float v = 0; typed_number(t, v); return v; });
  p.push_back(std::make_unique<juce::AudioParameterFloat>(ID("volume", 1), "Volume",
                                                          juce::NormalisableRange<float>(-40, 12, 0.1f), 0.0f, attr));
  auto rattr = juce::AudioParameterFloatAttributes()   // the minimum: the room off
                   .withStringFromValueFunction([](float v, int) { return v <= kRoomOffDb + 0.05f ? juce::String("Off") : db_text(v); })
                   .withValueFromStringFunction([](const juce::String& t) {
                     float v = kRoomOffDb;
                     if (!t.trim().equalsIgnoreCase("off")) typed_number(t, v);
                     return v;
                   });
  p.push_back(std::make_unique<juce::AudioParameterFloat>(ID("room", 1), "Room",
                                                          juce::NormalisableRange<float>(-40, 12, 0.1f), 0.0f, rattr));
  auto tattr = juce::AudioParameterFloatAttributes()   // shown as Light n % | Normal | Heavy n %; typed as those or a signed percent
                   .withStringFromValueFunction([](float v, int) {
                     const int pc = int(std::lround(v * 100.0f));
                     return pc == 0 ? juce::String("Normal") : (pc < 0 ? "Light " : "Heavy ") + juce::String(std::abs(pc)) + " %";
                   })
                   .withValueFromStringFunction([](const juce::String& t) {
                     const juce::String l = t.toLowerCase();
                     if (l.contains("normal")) return 0.0f;
                     float v = 0;
                     typed_number(t, v);
                     if (l.contains("light")) v = -std::abs(v);
                     else if (l.contains("heavy")) v = std::abs(v);
                     return v / 100.0f;
                   });
  p.push_back(std::make_unique<juce::AudioParameterFloat>(ID("touch", 1), "Touch",
                                                          juce::NormalisableRange<float>(-1, 1, 0.01f), 0.0f, tattr));
  p.push_back(std::make_unique<juce::AudioParameterChoice>(ID("room_form", 1), "Room model", juce::StringArray{"Pair", "Even"}, 0));
  p.push_back(std::make_unique<juce::AudioParameterBool>(ID("cpu_saver", 1), "CPU saver", false));   // on: pruning by audibility (50 dB, floor -100)
  return {p.begin(), p.end()};
}

void PianoProcessor::touch_table(float touch, uint8_t out[128]) {
  out[0] = 0;
  const double g = std::pow(2.0, double(touch));
  for (int v = 1; v < 128; ++v) {
    const long r = touch == 0.0f ? long(v) : std::lround(127.0 * std::pow(v / 127.0, g));
    out[v] = uint8_t(juce::jlimit(1L, 127L, r));
  }
}

bool PianoProcessor::default_second_core() { return std::thread::hardware_concurrency() >= 4; }

std::unique_ptr<juce::PropertiesFile> PianoProcessor::open_settings() {
  juce::PropertiesFile::Options o;
  o.applicationName = "PianoMM4Plugin";   // %APPDATA%/PianoMM4/PianoMM4Plugin.settings: the standalone wrapper's own file is
  o.filenameSuffix = ".settings";          // PianoMM4.settings in the same folder (its audio setup and the plugin's state)
  o.folderName = "PianoMM4";
  o.osxLibrarySubFolder = "Application Support";
  o.storageFormat = juce::PropertiesFile::storeAsXML;
  o.millisecondsBeforeSaving = 0;   // written when a value changes
  const juce::String over = juce::SystemStats::getEnvironmentVariable("PIANOMM4_SETTINGS", {});   // a test hook: another file
  if (over.isNotEmpty()) return std::make_unique<juce::PropertiesFile>(juce::File(over), o);
  return std::make_unique<juce::PropertiesFile>(o);
}

void PianoProcessor::set_second_core(bool on) {
  if (auto s = open_settings()) {
    s->setValue("second_core", on);
    s->saveIfNeeded();
  }
  cores_wanted_.store(on ? 2 : 1);
}

PianoProcessor::PianoProcessor()
    : AudioProcessor(BusesProperties().withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      params(*this, nullptr, "PianoMM4", layout()) {
  p_vol_ = params.getRawParameterValue("volume");
  p_room_ = params.getRawParameterValue("room");
  p_touch_ = params.getRawParameterValue("touch");
  p_form_ = params.getRawParameterValue("room_form");
  p_saver_ = params.getRawParameterValue("cpu_saver");
  touch_table(0.0f, touch_tab_.data());
  if (cores_wanted_.load() == 0) {   // the first instance in this process reads the setting; later ones share it
    const auto s = open_settings();
    const bool on = s ? s->getBoolValue("second_core", default_second_core()) : default_second_core();
    cores_wanted_.store(on ? 2 : 1);
  }
  for (int c = 0; c < 2; ++c) {
    fifo_[c].assign(FN, 0.0f);
    rsout_[c].reserve(8192);
  }
  engine_ = std::make_unique<pn::Engine>();
  const juce::File f = find_bundle();
  if (!f.existsAsFile()) {
    error_ = "The piano's sound file, mm4.bin, was not found. It belongs next to PianoMM4.exe, "
             "or in the VST3's Contents/Resources folder.";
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
    error_ = juce::String("The piano's sound file could not be read: ") + e.what();
    failed_ = true;
  } catch (...) {
    error_ = "The piano's sound file could not be read.";
    failed_ = true;
  }
}

bool PianoProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const {
  return layouts.getMainOutputChannelSet() == juce::AudioChannelSet::stereo();
}

void PianoProcessor::prepareToPlay(double sampleRate, int samplesPerBlock) {
  juce::ignoreUnused(samplesPerBlock);
  host_sr_ = sampleRate;
  host_sr_ui_.store(sampleRate);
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
  lat_ui_.store(lat_);
  setLatencySamples(lat_);
}

void PianoProcessor::queue(const juce::MidiMessage& m, int64_t e) {
  Ev ev{e, -1, 0, 0};
  if (m.isNoteOn()) ev = {e, 0, m.getNoteNumber(), touch_tab_[size_t(m.getVelocity() & 127)]};   // the touch's curve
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
  const float vol = p_vol_->load();
  const float room = p_room_->load();
  const float room_db = room <= kRoomOffDb + 0.05f ? -200.0f : room;   // the knob's minimum: the room silent
  if (vol != vol_applied_) { E.set_gain_db(vol); vol_applied_ = vol; }
  if (room_db != room_applied_) { E.set_room_db(room_db); room_applied_ = room_db; }
  const int64_t clock_was = E.now();
  const int rform = int(p_form_->load() + 0.5f);
  if (rform != room_form_applied_) { if (has_even_) E.use_paths(rform == 1); room_form_applied_ = rform; }
  const int cores = cores_wanted_.load(std::memory_order_relaxed);
  if (cores != cores_applied_) { E.set_cores(cores); cores_applied_ = cores; }
  if (const int64_t d = E.now() - clock_was) {   // the room's form and the cores reset the engine, its clock too: the host's clock
    ebase_ += d;                                  // keeps its place on the new one, and so do the events still queued (else every
    for (int i = qh_; i != qt_; i = (i + 1) % QN) q_[i].e += d;   // note sounds late by the time the engine had run)
  }
  const int saver = p_saver_->load() > 0.5f ? 1 : 0;   // the CPU saver: pruning by audibility, 50 dB under its band, floor -100 dB
  if (saver != saver_applied_) { E.set_prune(saver ? 50.0f : 0.0f, -100.0f); saver_applied_ = saver; }
  const float touch = p_touch_->load();
  if (touch != touch_applied_) { touch_table(touch, touch_tab_.data()); touch_applied_ = touch; }   // 127 pow, no allocation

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
  auto xml = getXmlFromBinary(data, sizeInBytes);
  if (!xml || !xml->hasTagName(params.state.getType())) return;
  juce::ValueTree vt = juce::ValueTree::fromXml(*xml);
  // only this version's parameters: older entries (cores, prune_thr, prune_floor) dropped, a missing one at its default
  for (int i = vt.getNumChildren(); --i >= 0;)
    if (params.getParameter(vt.getChild(i).getProperty("id").toString()) == nullptr) vt.removeChild(i, nullptr);
  for (auto* ap : getParameters())
    if (auto* rp = dynamic_cast<juce::RangedAudioParameter*>(ap))
      if (!vt.getChildWithProperty("id", rp->paramID).isValid()) {
        juce::ValueTree c("PARAM");
        c.setProperty("id", rp->paramID, nullptr);
        c.setProperty("value", rp->convertFrom0to1(rp->getDefaultValue()), nullptr);
        vt.appendChild(c, nullptr);
      }
  params.replaceState(vt);
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new PianoProcessor(); }
