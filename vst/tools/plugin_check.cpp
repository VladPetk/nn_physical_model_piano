// Load the built VST3 the way a host does, play an event list through it and save the audio and a picture of the
// editor (docs/vst.md; vst/check/check_plugin.py compares the audio with pianorender's).
//   plugin_check PianoNN.vst3 events.txt out.wav editor.png [--rate 48000] [--block 512] [--param id=value ...]
#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_gui_basics/juce_gui_basics.h>

#include <cstdio>
#include <fstream>
#include <sstream>

int main(int argc, char** argv) {
  juce::ScopedJuceInitialiser_GUI gui;
  if (argc < 5) {
    std::printf("usage: plugin_check plugin.vst3 events.txt out.wav editor.png [--rate R] [--block N] [--param id=v]\n");
    return 2;
  }
  double rate = 48000;
  int block = 512;
  std::vector<std::pair<juce::String, float>> sets;
  for (int i = 5; i < argc; ++i) {
    juce::String a(argv[i]);
    if (a == "--rate") rate = std::atof(argv[++i]);
    else if (a == "--block") block = std::atoi(argv[++i]);
    else if (a == "--param") {
      juce::String kv(argv[++i]);
      sets.push_back({kv.upToFirstOccurrenceOf("=", false, false), kv.fromFirstOccurrenceOf("=", false, false).getFloatValue()});
    }
  }
  juce::AudioPluginFormatManager fm;
  fm.addFormat(std::make_unique<juce::VST3PluginFormat>());
  juce::OwnedArray<juce::PluginDescription> found;
  juce::VST3PluginFormat vst3;
  vst3.findAllTypesForFile(found, juce::String(argv[1]));
  if (found.isEmpty()) {
    std::printf("no plugin in %s\n", argv[1]);
    return 1;
  }
  juce::String err;
  auto inst = fm.createPluginInstance(*found[0], rate, block, err);
  if (!inst) {
    std::printf("cannot load: %s\n", err.toRawUTF8());
    return 1;
  }
  std::printf("loaded %s (%s), %d inputs, %d outputs\n", found[0]->name.toRawUTF8(), found[0]->pluginFormatName.toRawUTF8(),
              inst->getTotalNumInputChannels(), inst->getTotalNumOutputChannels());
  for (auto* p : inst->getParameters())
    if (auto* hp = dynamic_cast<juce::HostedAudioProcessorParameter*>(p))
      for (auto& [id, v] : sets)
        if (hp->getParameterID() == id || p->getName(64).containsIgnoreCase(id)) {
          // denormalise through the text interface: the value as the parameter shows it
          p->setValueNotifyingHost(p->getValueForText(juce::String(v)));
          std::printf("  %s = %s\n", p->getName(64).toRawUTF8(), p->getCurrentValueAsText().toRawUTF8());
        }
  inst->setPlayConfigDetails(0, 2, rate, block);
  inst->prepareToPlay(rate, block);
  std::printf("latency %d samples (%.2f ms)\n", inst->getLatencySamples(), 1000.0 * inst->getLatencySamples() / rate);
  // events
  struct Ev { double t; juce::MidiMessage m; };
  std::vector<Ev> ev;
  double last = 0;
  std::ifstream f(argv[2]);
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream is(line);
    std::string kind;
    double t;
    int a = 0, b = 0;
    if (!(is >> kind >> t)) continue;
    is >> a >> b;
    last = std::max(last, t);
    if (kind == "on") ev.push_back({t, juce::MidiMessage::noteOn(1, a, juce::uint8(b))});
    else if (kind == "off") ev.push_back({t, juce::MidiMessage::noteOff(1, a)});
    else if (kind == "cc") ev.push_back({t, juce::MidiMessage::controllerEvent(1, a, b)});
  }
  std::stable_sort(ev.begin(), ev.end(), [](const Ev& x, const Ev& y) { return x.t < y.t; });
  const long long total = (long long)((last + 3.0) * rate);
  juce::AudioBuffer<float> out(2, int(total)), buf(2, block);
  size_t k = 0;
  double worst = 0, sum = 0;
  int blocks = 0;
  for (long long s = 0; s < total; s += block) {
    const int n = int(std::min<long long>(block, total - s));
    juce::MidiBuffer mb;
    while (k < ev.size() && (long long)std::llround(ev[k].t * rate) < s + n) {
      mb.addEvent(ev[k].m, int(std::max<long long>(0, std::llround(ev[k].t * rate) - s)));
      ++k;
    }
    buf.setSize(2, n, false, false, true);
    buf.clear();
    const auto t0 = juce::Time::getHighResolutionTicks();
    inst->processBlock(buf, mb);
    const double el = juce::Time::highResolutionTicksToSeconds(juce::Time::getHighResolutionTicks() - t0);
    worst = std::max(worst, el / (n / rate));
    sum += el;
    ++blocks;
    for (int c = 0; c < 2; ++c) out.copyFrom(c, int(s), buf, c, 0, n);
  }
  std::printf("rendered %.1f s in %.2f s; the slowest block took %.0f %% of its duration\n", total / rate, sum, 100 * worst);
  {
    juce::File wf(argv[3]);
    wf.deleteFile();
    juce::WavAudioFormat wav;
    std::unique_ptr<juce::OutputStream> os(wf.createOutputStream().release());
    auto writer = wav.createWriterFor(os, juce::AudioFormatWriterOptions{}.withSampleRate(rate).withNumChannels(2).withBitsPerSample(32)
                                              .withSampleFormat(juce::AudioFormatWriterOptions::SampleFormat::floatingPoint));
    if (writer) writer->writeFromAudioSampleBuffer(out, 0, out.getNumSamples());
  }
  if (auto* ed = inst->createEditorAndMakeActive()) {
    ed->setVisible(true);
    auto img = ed->createComponentSnapshot(ed->getLocalBounds(), true, 1.0f);
    juce::File pf(argv[4]);
    pf.deleteFile();
    juce::FileOutputStream ps(pf);
    juce::PNGImageFormat().writeImageToStream(img, ps);
    std::printf("editor %d x %d -> %s\n", ed->getWidth(), ed->getHeight(), argv[4]);
    delete ed;
  }
  inst->releaseResources();
  return 0;
}
