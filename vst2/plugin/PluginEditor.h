// The plugin's editor: a flat front panel (Volume, Room, Touch, the 88 keys) and a settings view behind the gear.
// Laid out at 920 x 400 and scaled as a whole (75-200 %, a per-machine setting), so text and paths stay sharp.
#pragma once
#include <juce_audio_utils/juce_audio_utils.h>

#include <functional>

#include "PluginProcessor.h"

namespace pui {
// the palette
const juce::Colour kBg{0xff1c1d20}, kLine{0xff2c2e33}, kTrack{0xff34373d}, kBody{0xff2a2c31}, kIvory{0xffe6e1d6},
    kGrey{0xff9a968c}, kAmber{0xffe0a84a}, kBlackKey{0xff26282c};
juce::Font font(float px, bool semibold = false);

// a rotary dial on one host parameter: drag (200 px the range, Shift ten times finer), wheel, double-click to default
class Dial : public juce::Component {
public:
  Dial(juce::RangedAudioParameter& p, float wheel_step, bool from_centre = false);
  float value() const { return value_; }       // denormalised, as the parameter has it
  float norm() const { return param.convertTo0to1(value_); }
  void set_value(float v);                       // as the user would (one whole gesture)
  void paint(juce::Graphics&) override;
  void mouseDown(const juce::MouseEvent&) override;
  void mouseDrag(const juce::MouseEvent&) override;
  void mouseUp(const juce::MouseEvent&) override;
  void mouseDoubleClick(const juce::MouseEvent&) override;
  void mouseWheelMove(const juce::MouseEvent&, const juce::MouseWheelDetails&) override;
  std::function<void()> on_change;               // after the parameter's value changed (any source)
  juce::RangedAudioParameter& param;

private:
  juce::ParameterAttachment att_;
  float value_ = 0, wheel_step_, drag_norm_ = 0, wheel_acc_ = 0;
  bool from_centre_;   // the value arc from 12 o'clock (a knob either side of a middle), else from the minimum
  juce::Point<float> last_;
  bool dragging_ = false;
};

// the value under a dial: its text, and a field to type a value in when clicked (Enter applies, Escape cancels)
class ValueField : public juce::Component {
public:
  explicit ValueField(Dial& d);
  void refresh();
  juce::String text() const { return text_; }
  bool editing() const { return ed_.isVisible(); }
  void begin_edit();
  void type_text(const juce::String& t) { ed_.setText(t, false); }   // for the test tool
  void commit();
  void cancel();
  void paint(juce::Graphics&) override;
  void resized() override;
  void mouseUp(const juce::MouseEvent&) override;
  void mouseEnter(const juce::MouseEvent&) override { repaint(); }
  void mouseExit(const juce::MouseEvent&) override { repaint(); }

private:
  Dial& dial_;
  juce::String text_;
  juce::TextEditor ed_;
};

// a label, a dial, its value
class KnobBox : public juce::Component {
public:
  KnobBox(const juce::String& name, juce::RangedAudioParameter& p, float wheel_step, bool from_centre = false);
  void paint(juce::Graphics&) override;
  void resized() override;
  juce::String name;
  Dial dial;
  ValueField field;
};

// an on/off switch
class Switch : public juce::Component {
public:
  bool on() const { return on_; }
  void set_on(bool b) { if (b != on_) { on_ = b; repaint(); } }
  void paint(juce::Graphics&) override;
  void mouseUp(const juce::MouseEvent&) override;
  std::function<void(bool)> on_toggle;   // the user flipped it

private:
  bool on_ = false;
};

// two or more choices in a row
class Segmented : public juce::Component {
public:
  explicit Segmented(juce::StringArray items) : items_(std::move(items)), enabled_(items_.size(), true) {}
  int selected() const { return sel_; }
  void set_selected(int i) { if (i != sel_) { sel_ = i; repaint(); } }
  void set_item_enabled(int i, bool b) { if (enabled_[size_t(i)] != b) { enabled_[size_t(i)] = b; repaint(); } }
  bool item_enabled(int i) const { return enabled_[size_t(i)]; }
  void paint(juce::Graphics&) override;
  void mouseUp(const juce::MouseEvent&) override;
  std::function<void(int)> on_select;   // the user chose an item

private:
  juce::StringArray items_;
  std::vector<bool> enabled_;
  int sel_ = 0;
};

// a flat button with text, or an icon (gear, close)
class FlatButton : public juce::Component {
public:
  enum Kind { text, gear, close };
  FlatButton(Kind k, juce::String t = {}) : kind_(k), text_(std::move(t)) { setRepaintsOnMouseActivity(true); }
  void set_active(bool b) { if (b != active_) { active_ = b; repaint(); } }
  void paint(juce::Graphics&) override;
  void mouseUp(const juce::MouseEvent&) override;
  std::function<void()> on_click;

private:
  Kind kind_;
  juce::String text_;
  bool active_ = false;
};

// the 88 keys in the panel's colours
class Keys : public juce::MidiKeyboardComponent {
public:
  explicit Keys(juce::MidiKeyboardState& s);
  void drawWhiteNote(int, juce::Graphics&, juce::Rectangle<float>, bool, bool, juce::Colour, juce::Colour) override;
  void drawBlackNote(int, juce::Graphics&, juce::Rectangle<float>, bool, bool, juce::Colour) override;
  juce::String getWhiteNoteText(int) override { return {}; }
};

// the settings view: rows of a label and a control
class SettingsView : public juce::Component {
public:
  SettingsView(PianoProcessor& p, bool standalone);
  void paint(juce::Graphics&) override;
  void resized() override;
  void refresh();                     // has_even, the info line
  Switch core, saver;
  Segmented form{{"Pair", "Even"}}, size{{"75 %", "100 %", "125 %", "150 %", "200 %"}};
  FlatButton devices{FlatButton::text, juce::String::fromUTF8("Open\xe2\x80\xa6")}, close{FlatButton::close};
  juce::String info;

private:
  PianoProcessor& proc_;
  bool standalone_;
  juce::ParameterAttachment saver_att_, form_att_;
};
}  // namespace pui

class PianoEditor : public juce::AudioProcessorEditor, private juce::Timer {
public:
  static constexpr int kW = 920, kH = 400;
  static const int kScales[5];          // the window sizes, %
  explicit PianoEditor(PianoProcessor& p);
  ~PianoEditor() override;
  void paint(juce::Graphics& g) override;
  void resized() override;

  // for the test tool, and the timer
  void refresh();                      // the loading state, the CPU reading, the settings' info
  void set_scale_percent(int pc);      // one of kScales; stored in the settings file
  int scale_percent() const { return scale_pc_; }
  void show_settings(bool on);
  bool settings_shown() const { return settings_.isVisible(); }
  pui::KnobBox& knob(int i) { return *knobs_[size_t(i)]; }
  pui::SettingsView& settings() { return settings_; }
  pui::Keys& keys() { return keys_; }

private:
  void timerCallback() override { refresh(); }
  struct Content : juce::Component {
    explicit Content(PianoEditor& e) : ed(e) {}
    void paint(juce::Graphics& g) override;
    PianoEditor& ed;
  };
  struct Message : juce::Component {   // "Loading piano..." or the reason it failed, over the knob area
    void paint(juce::Graphics& g) override;
    juce::String title, detail;
  };
  PianoProcessor& proc_;
  Content content_{*this};
  std::vector<std::unique_ptr<pui::KnobBox>> knobs_;
  pui::FlatButton gear_{pui::FlatButton::gear};
  pui::Keys keys_;
  pui::SettingsView settings_;
  Message msg_;
  juce::String cpu_;
  int scale_pc_ = 100, state_ = -1;   // state_: 0 loading, 1 ready, 2 failed
  void open_devices();
  friend struct Content;
};
