// The editor without a host: PNG snapshots of its states and checks of the controls, the Touch table and the state.
// ui_snap OUTDIR  (OUTDIR/shots gets the PNGs; OUTDIR/ui_snap.settings stands in for the per-machine settings file)
#include <juce_audio_utils/juce_audio_utils.h>

#include <cstdio>
#include <cstdlib>

#include "PluginEditor.h"
#include "PluginProcessor.h"

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter();

namespace {
int fails = 0, passes = 0;
#define CHECK(c, ...)                                   \
  do {                                                  \
    const bool ok_ = (c);                               \
    std::printf("%s  ", ok_ ? "PASS" : "FAIL");         \
    std::printf(__VA_ARGS__);                           \
    std::printf("\n");                                  \
    (ok_ ? passes : fails)++;                           \
  } while (0)

juce::File shots;

void snap(juce::Component& c, const char* name) {
  const juce::Image img = c.createComponentSnapshot(c.getLocalBounds(), true, 1.0f);
  juce::File f = shots.getChildFile(juce::String(name) + ".png");
  f.deleteFile();
  juce::FileOutputStream os(f);
  juce::PNGImageFormat().writeImageToStream(img, os);
  std::printf("shot  %s.png  %d x %d\n", name, img.getWidth(), img.getHeight());
}

void env(const char* k, const char* v) { _putenv_s(k, v); }
juce::RangedAudioParameter& par(PianoProcessor& p, const char* id) { return *p.params.getParameter(id); }
void set_norm(PianoProcessor& p, const char* id, float n) { par(p, id).setValueNotifyingHost(n); }
void set_val(PianoProcessor& p, const char* id, float v) { auto& q = par(p, id); q.setValueNotifyingHost(q.convertTo0to1(v)); }
float val(PianoProcessor& p, const char* id) { return p.params.getRawParameterValue(id)->load(); }
bool near(float a, float b, float tol = 1e-4f) { return std::abs(a - b) <= tol; }

juce::MouseEvent mev(juce::Component& c, juce::Point<float> pos, juce::Point<float> down, bool shift = false, int clicks = 1, bool dragged = false) {
  const auto now = juce::Time::getCurrentTime();
  const juce::ModifierKeys m(juce::ModifierKeys::leftButtonModifier | (shift ? juce::ModifierKeys::shiftModifier : 0));
  return juce::MouseEvent(juce::Desktop::getInstance().getMainMouseSource(), pos, m, juce::MouseInputSource::defaultPressure, 0, 0, 0, 0,
                          &c, &c, now, down, now, clicks, dragged);
}

void click(juce::Component& c, juce::Point<float> pos) {
  c.mouseDown(mev(c, pos, pos));
  c.mouseUp(mev(c, pos, pos));
}

// a drag of (dx, dy) pixels in 10-pixel moves
void drag(pui::Dial& d, float dx, float dy, bool shift = false) {
  const juce::Point<float> p0(55, 55);
  d.mouseDown(mev(d, p0, p0, shift));
  const int n = int(std::ceil(std::max(std::abs(dx), std::abs(dy)) / 10.0f));
  for (int i = 1; i <= n; ++i) {
    const juce::Point<float> pi(p0.x + dx * float(i) / float(n), p0.y + dy * float(i) / float(n));
    d.mouseDrag(mev(d, pi, p0, shift, 1, true));
  }
  d.mouseUp(mev(d, p0 + juce::Point<float>(dx, dy), p0, shift, 1, true));
}

void wheel(pui::Dial& d, float dy, bool smooth = false) {
  juce::MouseWheelDetails w{};
  w.deltaX = 0;
  w.deltaY = dy;
  w.isReversed = false;
  w.isSmooth = smooth;
  w.isInertial = false;
  const juce::Point<float> p0(55, 55);
  d.mouseWheelMove(mev(d, p0, p0), w);
}

void type(pui::ValueField& f, const juce::String& t, bool enter = true) {
  f.begin_edit();
  f.type_text(t);
  if (enter) f.commit();
  else f.cancel();
}

struct Gestures : juce::AudioProcessorListener {
  int begins = 0, ends = 0, changes = 0;
  void audioProcessorParameterChanged(juce::AudioProcessor*, int, float) override { ++changes; }
  void audioProcessorChanged(juce::AudioProcessor*, const ChangeDetails&) override {}
  void audioProcessorParameterChangeGestureBegin(juce::AudioProcessor*, int) override { ++begins; }
  void audioProcessorParameterChangeGestureEnd(juce::AudioProcessor*, int) override { ++ends; }
  void reset() { begins = ends = changes = 0; }
};

void run_blocks(PianoProcessor& p, int n) {
  juce::AudioBuffer<float> b(2, 512);
  for (int i = 0; i < n; ++i) {
    juce::MidiBuffer m;
    p.processBlock(b, m);
  }
}

std::unique_ptr<PianoProcessor> make(bool bundle) {
  env("PIANOMM4_NO_BUNDLE", bundle ? "" : "1");
  std::unique_ptr<PianoProcessor> p(dynamic_cast<PianoProcessor*>(createPluginFilter()));
  env("PIANOMM4_NO_BUNDLE", "");
  p->setPlayConfigDetails(0, 2, 48000, 512);
  p->prepareToPlay(48000, 512);
  return p;
}
}  // namespace

int main(int argc, char** argv) {
  juce::ScopedJuceInitialiser_GUI init;
  const juce::File out(juce::File::getCurrentWorkingDirectory().getChildFile(argc > 1 ? argv[1] : "ui_snap_out"));
  shots = out.getChildFile("shots");
  shots.createDirectory();
  const juce::File sfile = out.getChildFile("ui_snap.settings");
  sfile.deleteFile();
  env("PIANOMM4_SETTINGS", sfile.getFullPathName().toRawUTF8());
  std::printf("settings file %s; hardware threads %u -> second core by default %d\n", sfile.getFullPathName().toRawUTF8(),
              std::thread::hardware_concurrency(), int(PianoProcessor::default_second_core()));

  // ---- the parameters
  auto p = make(true);
  {
    juce::StringArray ids;
    for (auto* ap : p->getParameters())
      if (auto* rp = dynamic_cast<juce::RangedAudioParameter*>(ap)) ids.add(rp->paramID);
    CHECK(ids.joinIntoString(",") == "volume,room,touch,room_form,cpu_saver", "parameters: %s", ids.joinIntoString(",").toRawUTF8());
    CHECK(p->second_core() == PianoProcessor::default_second_core(), "second core with no settings value: %d", int(p->second_core()));
  }

  // ---- the states the panel can be in
  std::unique_ptr<PianoEditor> ed(dynamic_cast<PianoEditor*>(p->createEditorIfNeeded()));
  CHECK(ed->getWidth() == 920 && ed->getHeight() == 400, "editor %d x %d at 100 %%", ed->getWidth(), ed->getHeight());
  ed->setVisible(true);   // as in a window (no peer): hit tests need it
  ed->refresh();
  if (!p->is_ready()) snap(*ed, "01_loading");
  else std::printf("note: loaded before the first shot, no loading shot\n");
  const double t0 = juce::Time::getMillisecondCounterHiRes();
  for (int i = 0; i < 1200 && !p->is_ready() && !p->is_failed(); ++i) juce::Thread::sleep(50);
  CHECK(p->is_ready(), "bundle loaded in %.1f s: %s", (juce::Time::getMillisecondCounterHiRes() - t0) / 1000.0, p->status().toRawUTF8());
  run_blocks(*p, 20);
  ed->refresh();
  snap(*ed, "02_ready");
  for (int k : {48, 55, 60, 64, 67, 70}) p->keyboard.noteOn(1, k, 0.8f);
  snap(*ed, "03_keys_pressed");
  p->keyboard.allNotesOff(1);

  const char* ids[3] = {"volume", "room", "touch"};
  for (int i = 0; i < 3; ++i) {
    for (int m = 0; m < 2; ++m) {
      set_norm(*p, ids[i], float(m));
      snap(*ed, (juce::String("04_") + ids[i] + (m ? "_max" : "_min")).toRawUTF8());
      std::printf("      %s at %s: \"%s\"\n", ids[i], m ? "max" : "min", ed->knob(i).field.text().toRawUTF8());
    }
    set_norm(*p, ids[i], par(*p, ids[i]).getDefaultValue());
  }
  set_norm(*p, "room", 0);
  CHECK(ed->knob(1).field.text() == "Off", "room at its minimum reads \"%s\"", ed->knob(1).field.text().toRawUTF8());
  set_norm(*p, "room", par(*p, "room").getDefaultValue());
  ed->knob(0).field.begin_edit();
  ed->knob(0).field.type_text("-6.5");
  snap(*ed, "05_typing");
  ed->knob(0).field.cancel();

  ed->show_settings(true);
  snap(*ed, "06_settings");
  ed->show_settings(false);
  for (int pc : {75, 125, 150, 200}) {
    ed->set_scale_percent(pc);
    CHECK(ed->getWidth() == juce::roundToInt(9.2 * pc) && ed->getHeight() == 4 * pc, "editor %d x %d at %d %%", ed->getWidth(), ed->getHeight(), pc);
    snap(*ed, (juce::String("07_ready_") + juce::String(pc)).toRawUTF8());
  }
  ed->show_settings(true);
  snap(*ed, "08_settings_200");
  ed->show_settings(false);
  ed->set_scale_percent(100);

  {
    auto pe = make(false);
    std::unique_ptr<PianoEditor> ee(dynamic_cast<PianoEditor*>(pe->createEditorIfNeeded()));
    ee->refresh();
    CHECK(pe->is_failed(), "the bundle hidden: failed, \"%s\"", pe->error_text().toRawUTF8());
    snap(*ee, "09_error");
    ee->show_settings(true);
    CHECK(!ee->settings().form.item_enabled(1), "Even unavailable without the bundle");
    snap(*ee, "10_settings_no_even");
    ee.reset();
  }

  // ---- parameter -> control
  for (int i = 0; i < 3; ++i) {
    bool ok = true;
    juce::String seen;
    for (float n : {0.0f, 0.1f, 0.5f, 0.77f, 1.0f}) {
      set_norm(*p, ids[i], n);
      const auto& k = ed->knob(i);
      ok = ok && near(k.dial.value(), val(*p, ids[i])) && k.field.text() == par(*p, ids[i]).getCurrentValueAsText();
      seen << k.field.text() << " | ";
    }
    CHECK(ok, "%s: parameter -> dial and text: %s", ids[i], seen.toRawUTF8());
    set_norm(*p, ids[i], par(*p, ids[i]).getDefaultValue());
  }

  // ---- control -> parameter
  Gestures gs;
  p->addListener(&gs);
  auto& vol = ed->knob(0);
  set_norm(*p, "volume", 0);
  gs.reset();
  drag(vol.dial, 0, -200);
  CHECK(near(val(*p, "volume"), 12.0f), "drag 200 px up from the minimum: volume %.2f dB (max 12)", val(*p, "volume"));
  CHECK(gs.begins == 1 && gs.ends == 1, "one drag: %d gesture begin, %d end, %d changes", gs.begins, gs.ends, gs.changes);
  set_norm(*p, "volume", 0);
  drag(vol.dial, 0, -100);
  CHECK(near(par(*p, "volume").getValue(), 0.5f, 0.003f), "drag 100 px up: volume %.2f dB (norm %.3f)", val(*p, "volume"), par(*p, "volume").getValue());
  set_val(*p, "volume", 0);
  drag(vol.dial, 0, -100, true);
  CHECK(near(val(*p, "volume"), 2.6f, 0.11f), "Shift-drag 100 px up from 0 dB: %.2f dB (2.6 expected)", val(*p, "volume"));
  set_val(*p, "volume", -20);
  drag(vol.dial, 50, 0);
  CHECK(near(val(*p, "volume"), -7.0f, 0.11f), "drag 50 px right from -20 dB: %.2f dB (-7 expected: 52 dB / 4 up)", val(*p, "volume"));
  set_val(*p, "volume", 0);
  drag(vol.dial, 0, 300);
  CHECK(near(val(*p, "volume"), -40.0f), "drag 300 px down: %.2f dB, held at the minimum", val(*p, "volume"));
  set_val(*p, "volume", 0);
  gs.reset();
  wheel(vol.dial, 0.234f);
  CHECK(near(val(*p, "volume"), 0.5f, 1e-3f) && gs.begins == 1 && gs.ends == 1, "wheel up a notch: %.2f dB, gestures %d/%d", val(*p, "volume"), gs.begins, gs.ends);
  wheel(vol.dial, -0.234f);
  wheel(vol.dial, -0.234f);
  CHECK(near(val(*p, "volume"), -0.5f, 1e-3f), "two notches down: %.2f dB", val(*p, "volume"));
  for (int i = 0; i < 6; ++i) wheel(vol.dial, 0.04f, true);   // a touchpad: 0.24 = two notches
  CHECK(near(val(*p, "volume"), 0.5f, 1e-3f), "touchpad 6 x 0.04: %.2f dB", val(*p, "volume"));
  wheel(ed->knob(2).dial, 0.234f);
  CHECK(near(val(*p, "touch"), 0.05f, 1e-3f), "touch: wheel up a notch: %.2f (%s)", val(*p, "touch"), ed->knob(2).field.text().toRawUTF8());
  wheel(ed->knob(1).dial, -0.234f);
  CHECK(near(val(*p, "room"), -0.5f, 1e-3f), "room: wheel down a notch: %.2f dB", val(*p, "room"));
  for (int i = 0; i < 3; ++i) {
    ed->knob(i).dial.mouseDoubleClick(mev(ed->knob(i).dial, {55, 55}, {55, 55}, false, 2));
    CHECK(near(val(*p, ids[i]), par(*p, ids[i]).convertFrom0to1(par(*p, ids[i]).getDefaultValue())), "%s: double-click -> %.2f (default)", ids[i], val(*p, ids[i]));
  }

  struct T { int k; const char* typed; bool enter; float want; const char* text; };
  const T typed[] = {
      {0, "-6", true, -6.0f, "-6.0 dB"},       {0, "+3.5 dB", true, 3.5f, "+3.5 dB"}, {0, "abc", true, 3.5f, "+3.5 dB"},
      {0, "5", false, 3.5f, "+3.5 dB"},        {0, "99", true, 12.0f, "+12.0 dB"},   {0, "-0", true, 0.0f, "0.0 dB"},
      {1, "off", true, -40.0f, "Off"},         {1, "-12", true, -12.0f, "-12.0 dB"}, {1, "-40", true, -40.0f, "Off"},
      {2, "Light 30", true, -0.3f, "Light 30 %"}, {2, "25", true, 0.25f, "Heavy 25 %"}, {2, "-100", true, -1.0f, "Light 100 %"},
      {2, "normal", true, 0.0f, "Normal"},
  };
  for (const auto& t : typed) {
    type(ed->knob(t.k).field, t.typed, t.enter);
    const float v = val(*p, ids[t.k]);
    const auto txt = ed->knob(t.k).field.text();
    CHECK(near(v, t.want, 1e-3f) && txt == t.text && !ed->knob(t.k).field.editing(), "%s: typed \"%s\" + %s -> %.2f \"%s\"", ids[t.k], t.typed,
          t.enter ? "Enter" : "Escape", v, txt.toRawUTF8());
  }

  // ---- the settings' controls
  auto& sv = ed->settings();
  ed->show_settings(true);
  const bool core0 = p->second_core();
  click(sv.core, {24, 14});
  {
    auto sf = PianoProcessor::open_settings();
    CHECK(p->second_core() == !core0 && sf->getBoolValue("second_core", core0) == !core0, "second core switch: %d -> %d, the file %d", int(core0),
          int(p->second_core()), int(sf->getBoolValue("second_core", core0)));
  }
  run_blocks(*p, 4);
  click(sv.saver, {24, 14});
  CHECK(val(*p, "cpu_saver") > 0.5f && sv.saver.on(), "CPU saver switch -> parameter %.0f", val(*p, "cpu_saver"));
  set_val(*p, "cpu_saver", 0);
  CHECK(!sv.saver.on(), "CPU saver parameter 0 -> switch off");
  click(sv.form, {84, 15});
  CHECK(near(val(*p, "room_form"), 1) && sv.form.selected() == 1, "room model: click Even -> parameter %.0f", val(*p, "room_form"));
  set_val(*p, "room_form", 0);
  CHECK(sv.form.selected() == 0, "room model parameter 0 -> Pair selected");
  gs.reset();
  click(sv.size, {28 + 56 * 3, 15});
  CHECK(ed->scale_percent() == 150 && ed->getWidth() == 1380 && PianoProcessor::open_settings()->getIntValue("window_size") == 150,
        "window size: click 150 %% -> %d %%, %d x %d, the file %d", ed->scale_percent(), ed->getWidth(), ed->getHeight(),
        PianoProcessor::open_settings()->getIntValue("window_size"));
  {
    std::unique_ptr<PianoEditor> e2(new PianoEditor(*p));
    CHECK(e2->scale_percent() == 150 && e2->getWidth() == 1380, "a new editor opens at %d %%", e2->scale_percent());
  }
  click(sv.size, {28 + 56 * 1, 15});
  ed->show_settings(false);
  CHECK(ed->scale_percent() == 100, "window size back to %d %%", ed->scale_percent());

  // the on-screen keys are not clicked here: the keyboard's hit test asks the window under the screen point (checked in the standalone)
  p->removeListener(&gs);

  // ---- the Touch table
  {
    uint8_t t[128];
    PianoProcessor::touch_table(0.0f, t);
    bool id = true;
    for (int v = 1; v < 128; ++v) id = id && t[v] == v;
    CHECK(id, "touch 0: the identity for 1..127");
    bool mono = true, range = true;
    for (float tc = -1.0f; tc <= 1.0001f; tc += 0.01f) {
      PianoProcessor::touch_table(tc, t);
      for (int v = 1; v < 128; ++v) {
        range = range && t[v] >= 1 && t[v] <= 127;
        if (v > 1) mono = mono && t[v] >= t[v - 1];
      }
      mono = mono && t[127] == 127;
    }
    CHECK(mono && range, "touch -1..1 in 0.01: monotone, within 1..127, 127 -> 127");
    for (float tc : {-1.0f, -0.5f, 0.5f, 1.0f}) {
      PianoProcessor::touch_table(tc, t);
      std::printf("      touch %+.1f: v 1 -> %d, 32 -> %d, 64 -> %d, 100 -> %d, 127 -> %d\n", tc, t[1], t[32], t[64], t[100], t[127]);
    }
    PianoProcessor::touch_table(-1.0f, t);
    const bool lo = t[32] == 64 && t[64] == 90 && t[100] == 113;
    PianoProcessor::touch_table(1.0f, t);
    const bool hi = t[32] == 8 && t[64] == 32 && t[100] == 79;
    CHECK(lo && hi, "touch -1: 32 64 100 -> 64 90 113 (127 sqrt(v/127)); +1: -> 8 32 79 (127 (v/127)^2)");
  }

  // ---- the state
  {
    set_val(*p, "volume", -6.5f);
    set_val(*p, "room", -12.0f);
    set_val(*p, "touch", 0.37f);
    set_val(*p, "room_form", 1);
    set_val(*p, "cpu_saver", 1);
    juce::MemoryBlock mb;
    p->getStateInformation(mb);
    auto q = make(false);
    q->setStateInformation(mb.getData(), int(mb.getSize()));
    bool same = true;
    for (const char* id : {"volume", "room", "touch", "room_form", "cpu_saver"}) same = same && near(val(*p, id), val(*q, id));
    CHECK(same, "state -> a new instance: volume %.1f room %.1f touch %.2f form %.0f saver %.0f", val(*q, "volume"), val(*q, "room"),
          val(*q, "touch"), val(*q, "room_form"), val(*q, "cpu_saver"));
    std::unique_ptr<PianoEditor> qe(new PianoEditor(*q));
    CHECK(qe->knob(0).field.text() == "-6.5 dB" && qe->knob(2).field.text() == "Heavy 37 %", "its editor shows %s, %s", qe->knob(0).field.text().toRawUTF8(),
          qe->knob(2).field.text().toRawUTF8());
    qe.reset();

    // an old state (the build before this one): cores, prune_thr, prune_floor, no touch or cpu_saver
    juce::XmlElement old("PianoMM4");
    auto add = [&](const char* id, double v) { auto* e = old.createNewChildElement("PARAM"); e->setAttribute("id", id); e->setAttribute("value", v); };
    add("volume", -3.0); add("room", -10.0); add("room_form", 1.0); add("cores", 1.0); add("prune_thr", 50.0); add("prune_floor", -100.0);
    juce::MemoryBlock ob;
    juce::AudioProcessor::copyXmlToBinary(old, ob);
    auto r = make(false);
    set_val(*r, "touch", 0.5f);
    set_val(*r, "cpu_saver", 1);
    r->setStateInformation(ob.getData(), int(ob.getSize()));
    juce::String kids;
    for (const auto& c : r->params.state) kids << c.getProperty("id").toString() << " ";
    CHECK(near(val(*r, "volume"), -3) && near(val(*r, "room"), -10) && near(val(*r, "room_form"), 1) && near(val(*r, "touch"), 0) &&
              near(val(*r, "cpu_saver"), 0) && !kids.contains("cores") && !kids.contains("prune"),
          "old state: volume %.1f room %.1f form %.0f, touch %.2f and saver %.0f at their defaults; the state's entries now: %s", val(*r, "volume"),
          val(*r, "room"), val(*r, "room_form"), val(*r, "touch"), val(*r, "cpu_saver"), kids.toRawUTF8());
    r->setStateInformation("junk", 4);   // not a state: ignored
    CHECK(near(val(*r, "volume"), -3), "junk state ignored");

    p->set_second_core(core0);
  }

  // ---- the second core is one value for the process: two loaded instances, each with its editor's settings open
  {
    auto p2 = make(true);
    for (int i = 0; i < 1200 && !p2->is_ready() && !p2->is_failed(); ++i) juce::Thread::sleep(50);
    std::unique_ptr<PianoEditor> e1(new PianoEditor(*p)), e2(new PianoEditor(*p2));
    e1->show_settings(true);
    e2->show_settings(true);
    run_blocks(*p, 4);
    run_blocks(*p2, 4);
    for (int round = 0; round < 2; ++round) {
      const bool was = p->second_core();
      click(e1->settings().core, {24, 14});   // the switch in the first instance's editor
      e1->refresh();
      e2->refresh();
      run_blocks(*p, 4);
      run_blocks(*p2, 4);
      const juce::String want = juce::String("cores ") + (was ? "1" : "2");
      CHECK(p->second_core() == !was && p2->second_core() == !was && e2->settings().core.on() == !was && e1->settings().core.on() == !was &&
                p->status().endsWith(want) && p2->status().endsWith(want) &&
                PianoProcessor::open_settings()->getBoolValue("second_core", was) == !was,
            "switched in instance 1 (%d -> %d): instance 2 wants %d, its editor's switch %d, applied: \"%s\" | \"%s\", the file %d", int(was), int(!was),
            int(p2->second_core()), int(e2->settings().core.on()), p->status().fromLastOccurrenceOf("   ", false, false).toRawUTF8(),
            p2->status().fromLastOccurrenceOf("   ", false, false).toRawUTF8(), int(PianoProcessor::open_settings()->getBoolValue("second_core", was)));
    }
    auto p3 = make(false);
    CHECK(p3->second_core() == p->second_core(), "a third instance opened later shares it: %d", int(p3->second_core()));
    p->set_second_core(core0);
    e1.reset();
    e2.reset();
  }

  ed.reset();
  std::printf("\n%d passed, %d failed\n", passes, fails);
  return fails ? 1 : 0;
}
