#include "PluginEditor.h"

#include <cmath>

#if JucePlugin_Build_Standalone
#include <juce_audio_plugin_client/Standalone/juce_StandaloneFilterWindow.h>
#endif

namespace pui {
namespace {
constexpr float kA0 = -0.75f * juce::MathConstants<float>::pi, kA1 = 0.75f * juce::MathConstants<float>::pi;   // the dial's 270 degrees
}

juce::Font font(float px, bool semibold) {
  return juce::Font(juce::FontOptions("Segoe UI", semibold ? "Semibold" : "Regular", 0.0f).withPointHeight(px));
}

// ---- Dial
Dial::Dial(juce::RangedAudioParameter& p, float wheel_step, bool from_centre)
    : param(p), att_(p, [this](float v) { value_ = v; repaint(); if (on_change) on_change(); }), wheel_step_(wheel_step),
      from_centre_(from_centre) {
  att_.sendInitialUpdate();
  setRepaintsOnMouseActivity(true);
}

void Dial::set_value(float v) { att_.setValueAsCompleteGesture(param.getNormalisableRange().snapToLegalValue(v)); }

void Dial::paint(juce::Graphics& g) {
  const auto b = getLocalBounds().toFloat();
  const auto c = b.getCentre();
  const float r = 0.5f * std::min(b.getWidth(), b.getHeight()) - 2.0f, sw = 4.0f, rt = r - sw * 0.5f;
  const float t = juce::jlimit(0.0f, 1.0f, norm()), a = kA0 + t * (kA1 - kA0);
  const juce::PathStrokeType st(sw, juce::PathStrokeType::curved, juce::PathStrokeType::rounded);
  juce::Path track;
  track.addCentredArc(c.x, c.y, rt, rt, 0.0f, kA0, kA1, true);
  g.setColour(kTrack);
  g.strokePath(track, st);
  const float from = from_centre_ ? 0.0f : kA0;   // 0: 12 o'clock
  if (std::abs(a - from) > 0.001f) {
    juce::Path arc;
    arc.addCentredArc(c.x, c.y, rt, rt, 0.0f, std::min(from, a), std::max(from, a), true);
    g.setColour(kAmber);
    g.strokePath(arc, st);
  }
  const float rb = r - sw - 8.0f;
  g.setColour(kBody);
  g.fillEllipse(c.x - rb, c.y - rb, 2 * rb, 2 * rb);
  g.setColour(isMouseOverOrDragging() ? kTrack.brighter(0.25f) : kTrack);
  g.drawEllipse(c.x - rb + 0.5f, c.y - rb + 0.5f, 2 * rb - 1, 2 * rb - 1, 1.0f);
  const float s = std::sin(a), co = -std::cos(a);
  g.setColour(kIvory);
  g.drawLine(juce::Line<float>(c.x + s * rb * 0.30f, c.y + co * rb * 0.30f, c.x + s * rb * 0.80f, c.y + co * rb * 0.80f), 3.0f);
  g.fillEllipse(c.x + s * rb * 0.80f - 1.5f, c.y + co * rb * 0.80f - 1.5f, 3.0f, 3.0f);   // a round tip
  g.fillEllipse(c.x + s * rb * 0.30f - 1.5f, c.y + co * rb * 0.30f - 1.5f, 3.0f, 3.0f);
}

void Dial::mouseDown(const juce::MouseEvent& e) {
  if (e.mods.isPopupMenu()) return;
  dragging_ = true;
  drag_norm_ = norm();
  last_ = e.position;
  att_.beginGesture();
}

void Dial::mouseDrag(const juce::MouseEvent& e) {
  if (!dragging_) return;
  const float d = (last_.y - e.position.y) + (e.position.x - last_.x);   // up and right increase
  last_ = e.position;
  drag_norm_ = juce::jlimit(0.0f, 1.0f, drag_norm_ + d / (e.mods.isShiftDown() ? 2000.0f : 200.0f));
  att_.setValueAsPartOfGesture(param.convertFrom0to1(drag_norm_));
}

void Dial::mouseUp(const juce::MouseEvent&) {
  if (!dragging_) return;
  dragging_ = false;
  att_.endGesture();
}

void Dial::mouseDoubleClick(const juce::MouseEvent&) { set_value(param.convertFrom0to1(param.getDefaultValue())); }

void Dial::mouseWheelMove(const juce::MouseEvent& e, const juce::MouseWheelDetails& w) {
  float d = std::abs(w.deltaY) >= std::abs(w.deltaX) ? w.deltaY : w.deltaX;
  if (w.isReversed) d = -d;
  int steps = 0;
  if (!w.isSmooth) steps = d > 0 ? 1 : (d < 0 ? -1 : 0);   // a mouse wheel: one step a notch
  else {                                                   // a touchpad: a step for each notch's worth
    wheel_acc_ += d;
    steps = int(wheel_acc_ / 0.12f);
    wheel_acc_ -= float(steps) * 0.12f;
  }
  if (steps == 0) return;
  const float step = e.mods.isShiftDown() ? wheel_step_ * 0.2f : wheel_step_;
  const auto& rg = param.getNormalisableRange();
  set_value(juce::jlimit(rg.start, rg.end, value_ + float(steps) * step));
}

// ---- ValueField
ValueField::ValueField(Dial& d) : dial_(d) {
  ed_.setJustification(juce::Justification::centred);
  ed_.setColour(juce::TextEditor::backgroundColourId, juce::Colours::transparentBlack);
  ed_.setColour(juce::TextEditor::textColourId, kIvory);
  ed_.setColour(juce::TextEditor::outlineColourId, juce::Colours::transparentBlack);
  ed_.setColour(juce::TextEditor::focusedOutlineColourId, juce::Colours::transparentBlack);
  ed_.setColour(juce::TextEditor::highlightColourId, kAmber.withAlpha(0.35f));
  ed_.setColour(juce::TextEditor::highlightedTextColourId, kIvory);
  ed_.setColour(juce::CaretComponent::caretColourId, kAmber);
  ed_.setSelectAllWhenFocused(true);
  ed_.setIndents(4, 0);
  ed_.onReturnKey = [this] { commit(); };
  ed_.onEscapeKey = [this] { cancel(); };
  ed_.onFocusLost = [this] { cancel(); };
  addChildComponent(ed_);
  refresh();
}

void ValueField::refresh() {
  text_ = dial_.param.getCurrentValueAsText();
  repaint();
}

void ValueField::begin_edit() {
  ed_.setFont(font(15.0f));
  ed_.setText(text_, false);
  ed_.applyFontToAllText(font(15.0f));
  ed_.setVisible(true);
  ed_.grabKeyboardFocus();
  ed_.selectAll();
  repaint();
}

void ValueField::commit() {
  if (!ed_.isVisible()) return;
  const juce::String t = ed_.getText().trim(), l = t.toLowerCase();
  const bool word = l == "off" || l.contains("normal");
  if (t.containsAnyOf("0123456789") || word) dial_.set_value(dial_.param.convertFrom0to1(dial_.param.getValueForText(t)));
  ed_.setVisible(false);   // nothing a number can be read from: as Escape
  refresh();
}

void ValueField::cancel() {
  if (!ed_.isVisible()) return;
  ed_.setVisible(false);
  refresh();
}

void ValueField::resized() { ed_.setBounds(getLocalBounds().reduced(12, 2)); }

void ValueField::paint(juce::Graphics& g) {
  if (editing()) {
    const auto r = getLocalBounds().toFloat().reduced(8.5f, 1.5f);
    g.setColour(kBody);
    g.fillRoundedRectangle(r, 4.0f);
    g.setColour(kAmber);
    g.drawRoundedRectangle(r, 4.0f, 1.0f);
    return;
  }
  if (isMouseOver() && isEnabled()) {   // it can be clicked
    g.setColour(kBody);
    g.fillRoundedRectangle(getLocalBounds().toFloat().reduced(8, 1), 4.0f);
  }
  g.setColour(kIvory);
  g.setFont(font(15.0f));
  g.drawText(text_, getLocalBounds(), juce::Justification::centred, false);
}

void ValueField::mouseUp(const juce::MouseEvent& e) {
  if (e.mouseWasClicked() && !editing()) begin_edit();
}

// ---- KnobBox
KnobBox::KnobBox(const juce::String& n, juce::RangedAudioParameter& p, float wheel_step, bool from_centre)
    : name(n), dial(p, wheel_step, from_centre), field(dial) {
  dial.on_change = [this] { field.refresh(); };
  addAndMakeVisible(dial);
  addAndMakeVisible(field);
}

void KnobBox::paint(juce::Graphics& g) {
  g.setColour(kGrey);
  g.setFont(font(12.5f, true));
  g.drawText(name.toUpperCase(), juce::Rectangle<int>(0, 0, getWidth(), 18), juce::Justification::centred, false);
}

void KnobBox::resized() {
  const int w = getWidth(), d = 110;
  dial.setBounds((w - d) / 2, 26, d, d);
  field.setBounds((w - 136) / 2, 26 + d + 8, 136, 28);
}

// ---- Switch
void Switch::paint(juce::Graphics& g) {
  const auto b = getLocalBounds().toFloat().withSizeKeepingCentre(40.0f, 22.0f);
  g.setColour(on_ ? kAmber : kTrack);
  g.fillRoundedRectangle(b, 11.0f);
  const float d = 16.0f, x = on_ ? b.getRight() - 3.0f - d : b.getX() + 3.0f;
  g.setColour(on_ ? kBg : kGrey);
  g.fillEllipse(x, b.getCentreY() - d / 2, d, d);
}

void Switch::mouseUp(const juce::MouseEvent& e) {
  if (!e.mouseWasClicked() || !isEnabled()) return;
  set_on(!on_);
  if (on_toggle) on_toggle(on_);
}

// ---- Segmented
void Segmented::paint(juce::Graphics& g) {
  const auto b = getLocalBounds().toFloat().reduced(0.5f);
  const int n = items_.size();
  const float w = b.getWidth() / float(n);
  g.setColour(kBody);
  g.fillRoundedRectangle(b, 5.0f);
  for (int i = 0; i < n; ++i) {
    const auto r = juce::Rectangle<float>(b.getX() + w * float(i), b.getY(), w, b.getHeight());
    if (i == sel_) {
      g.setColour(kAmber);
      g.fillRoundedRectangle(r.reduced(2.0f), 4.0f);
    } else if (i > 0 && i - 1 != sel_) {
      g.setColour(kTrack);
      g.fillRect(juce::Rectangle<float>(r.getX() - 0.5f, r.getY() + 7, 1.0f, r.getHeight() - 14));
    }
    g.setColour(i == sel_ ? kBg : (enabled_[size_t(i)] ? kIvory : kGrey.withAlpha(0.45f)));
    g.setFont(font(13.0f, i == sel_));
    g.drawText(items_[i], r, juce::Justification::centred, false);
  }
  g.setColour(kTrack);
  g.drawRoundedRectangle(b, 5.0f, 1.0f);
}

void Segmented::mouseUp(const juce::MouseEvent& e) {
  if (!e.mouseWasClicked() || !isEnabled()) return;
  const int i = juce::jlimit(0, items_.size() - 1, int(e.position.x / (float(getWidth()) / float(items_.size()))));
  if (!enabled_[size_t(i)] || i == sel_) return;
  set_selected(i);
  if (on_select) on_select(i);
}

// ---- FlatButton
void FlatButton::paint(juce::Graphics& g) {
  const bool over = isMouseOver() && isEnabled();
  const auto b = getLocalBounds().toFloat();
  if (kind_ == text) {
    g.setColour(over ? kTrack : kBody);
    g.fillRoundedRectangle(b.reduced(0.5f), 5.0f);
    g.setColour(kTrack.brighter(over ? 0.3f : 0.0f));
    g.drawRoundedRectangle(b.reduced(0.5f), 5.0f, 1.0f);
    g.setColour(kIvory);
    g.setFont(font(13.0f));
    g.drawText(text_, b, juce::Justification::centred, false);
    return;
  }
  const juce::Colour col = active_ ? kAmber : (over ? kIvory : kGrey);
  const auto c = b.getCentre();
  const float r = 0.5f * std::min(b.getWidth(), b.getHeight()) - 2.0f;
  g.setColour(col);
  if (kind_ == close) {
    const float k = r * 0.62f;
    g.drawLine(c.x - k, c.y - k, c.x + k, c.y + k, 1.8f);
    g.drawLine(c.x - k, c.y + k, c.x + k, c.y - k, 1.8f);
    return;
  }
  // the gear: eight teeth around a ring with a hole
  juce::Path p;
  const int teeth = 8;
  const float ro = r, ri = r * 0.74f, half = juce::MathConstants<float>::pi / float(teeth);
  for (int i = 0; i < teeth; ++i) {
    const float a = float(i) * 2.0f * half * 1.0f;
    const float pts[4][2] = {{ri, a - half * 0.95f}, {ro, a - half * 0.42f}, {ro, a + half * 0.42f}, {ri, a + half * 0.95f}};
    for (int k = 0; k < 4; ++k) {
      const float x = c.x + pts[k][0] * std::sin(pts[k][1]), y = c.y - pts[k][0] * std::cos(pts[k][1]);
      if (i == 0 && k == 0) p.startNewSubPath(x, y);
      else p.lineTo(x, y);
    }
  }
  p.closeSubPath();
  const float rh = r * 0.34f;
  p.addEllipse(c.x - rh, c.y - rh, 2 * rh, 2 * rh);
  p.setUsingNonZeroWinding(false);
  g.fillPath(p);
}

void FlatButton::mouseUp(const juce::MouseEvent& e) {
  if (e.mouseWasClicked() && isEnabled() && on_click) on_click();
}

// ---- Keys
Keys::Keys(juce::MidiKeyboardState& s) : juce::MidiKeyboardComponent(s, horizontalKeyboard) {
  setAvailableRange(21, 108);
  setScrollButtonsVisible(false);
  setOctaveForMiddleC(4);
  setColour(shadowColourId, juce::Colours::transparentBlack);
  setColour(keySeparatorLineColourId, juce::Colours::transparentBlack);
  setColour(whiteNoteColourId, kBg);   // the background behind the keys: the gaps between them
}

void Keys::drawWhiteNote(int, juce::Graphics& g, juce::Rectangle<float> a, bool down, bool over, juce::Colour, juce::Colour) {
  juce::Colour c = down ? kAmber : kIvory;
  if (over && !down) c = c.darker(0.12f);
  juce::Path p;
  const auto r = a.reduced(0.6f, 0.0f);
  p.addRoundedRectangle(r.getX(), r.getY(), r.getWidth(), r.getHeight(), 2.5f, 2.5f, false, false, true, true);
  g.setColour(c);
  g.fillPath(p);
}

void Keys::drawBlackNote(int, juce::Graphics& g, juce::Rectangle<float> a, bool down, bool over, juce::Colour) {
  juce::Colour c = down ? kAmber : kBlackKey;
  if (over && !down) c = c.brighter(0.35f);
  const auto r = a.reduced(0.4f, 0.0f);
  juce::Path p;
  p.addRoundedRectangle(r.getX(), r.getY() - 2.0f, r.getWidth(), r.getHeight() + 2.0f, 2.0f, 2.0f, false, false, true, true);
  g.setColour(kBg);   // a dark rim between it and the white keys
  g.strokePath(p, juce::PathStrokeType(1.2f));
  g.setColour(c);
  g.fillPath(p);
}

// ---- SettingsView
namespace {
constexpr int kTop = 52, kRowH = 52, kColW = 416, kCol1 = 24, kCol2 = 480;
struct RowText { int col, row; const char* label; const char* sub; int control_w; };
const RowText kRows[] = {
    {0, 0, "Use a second CPU core", "Smoother on most computers. Changing it stops sounding notes.", 48},
    {0, 1, "CPU saver", "Leaves out what is too quiet to hear.", 48},
    {0, 2, "Room model", "Being compared. Changing it stops sounding notes.", 112},
    {1, 0, "Window size", "", 280},
    {1, 1, "Audio and MIDI devices", "Sound card, buffer size, MIDI inputs.", 110},
};
juce::Rectangle<int> row_area(int col, int row) { return {col == 0 ? kCol1 : kCol2, kTop + row * kRowH, kColW, kRowH}; }
}  // namespace

SettingsView::SettingsView(PianoProcessor& p, bool standalone)
    : proc_(p), standalone_(standalone),
      saver_att_(*p.params.getParameter("cpu_saver"), [this](float v) { saver.set_on(v > 0.5f); }),
      form_att_(*p.params.getParameter("room_form"), [this](float v) { form.set_selected(int(v + 0.5f)); }) {
  core.set_on(p.second_core());
  core.on_toggle = [this](bool on) { proc_.set_second_core(on); };
  saver.on_toggle = [this](bool on) { saver_att_.setValueAsCompleteGesture(on ? 1.0f : 0.0f); };
  form.on_select = [this](int i) { form_att_.setValueAsCompleteGesture(float(i)); };
  saver_att_.sendInitialUpdate();
  form_att_.sendInitialUpdate();
  for (auto* c : std::initializer_list<juce::Component*>{&core, &saver, &form, &size, &close}) addAndMakeVisible(c);
  addChildComponent(devices);
  devices.setVisible(standalone_);
  refresh();
}

void SettingsView::refresh() {
  form.set_item_enabled(1, proc_.has_even());
  core.set_on(proc_.second_core());
  static const juce::String dot = juce::String::fromUTF8("   \xc2\xb7   ");
  juce::String s;
  if (proc_.is_ready()) {
    s << "Latency " << juce::String(proc_.latency_ms(), 1) << " ms" << dot << juce::String(proc_.host_rate() / 1000.0, 1) << " kHz" << dot
      << proc_.voices() << (proc_.voices() == 1 ? " voice" : " voices") << " sounding" << dot << proc_.bundle_name();
    if (!proc_.has_even()) s << dot << "Even: room_even1.bin not found";
  } else if (proc_.is_failed()) s = "The piano is not loaded.";
  else s = juce::String::fromUTF8("Loading the piano\xe2\x80\xa6");
  if (s != info) { info = s; repaint(); }
}

void SettingsView::paint(juce::Graphics& g) {
  g.setColour(kIvory);
  g.setFont(font(16.0f, true));
  g.drawText("Settings", kCol1, 12, 300, 26, juce::Justification::centredLeft, false);
  for (const auto& rt : kRows) {
    if (rt.col == 1 && rt.row == 1 && !standalone_) continue;
    const auto a = row_area(rt.col, rt.row);
    g.setColour(kLine);
    g.fillRect(a.getX(), a.getY(), a.getWidth(), 1);
    const bool sub = rt.sub[0] != 0;
    g.setColour(kIvory);
    g.setFont(font(14.0f));
    g.drawText(rt.label, a.getX(), a.getY() + (sub ? 8 : 15), 250, 20, juce::Justification::centredLeft, false);
    if (sub) {
      g.setColour(kGrey);
      g.setFont(font(12.0f));
      g.drawText(rt.sub, a.getX(), a.getY() + 28, a.getWidth() - rt.control_w - 16, 16, juce::Justification::centredLeft, true);
    }
  }
  g.setColour(kLine);
  g.fillRect(kCol1, kTop + 3 * kRowH, kColW, 1);
  g.fillRect(kCol2, kTop + (standalone_ ? 2 : 1) * kRowH, kColW, 1);
  g.setColour(kGrey);
  g.setFont(font(12.0f));
  g.drawText(info, kCol1, getHeight() - 30, kCol2 + kColW - kCol1, 18, juce::Justification::centredLeft, true);
}

void SettingsView::resized() {
  auto right = [](juce::Rectangle<int> a, int w, int h) { return juce::Rectangle<int>(a.getRight() - w, a.getY() + (a.getHeight() - h) / 2, w, h); };
  core.setBounds(right(row_area(0, 0), 48, 28));
  saver.setBounds(right(row_area(0, 1), 48, 28));
  form.setBounds(right(row_area(0, 2), 112, 30));
  size.setBounds(right(row_area(1, 0), 280, 30));
  devices.setBounds(right(row_area(1, 1), 110, 30));
  close.setBounds(getWidth() - 24 - 26, 12, 26, 26);
}
}  // namespace pui

// ---- the editor
const int PianoEditor::kScales[5] = {75, 100, 125, 150, 200};

PianoEditor::PianoEditor(PianoProcessor& p)
    : AudioProcessorEditor(&p), proc_(p), keys_(p.keyboard),
      settings_(p, p.wrapperType == juce::AudioProcessor::wrapperType_Standalone) {
  auto* vol = p.params.getParameter("volume");
  auto* room = p.params.getParameter("room");
  auto* touch = p.params.getParameter("touch");
  knobs_.push_back(std::make_unique<pui::KnobBox>("Volume", *vol, 0.5f));
  knobs_.push_back(std::make_unique<pui::KnobBox>("Room", *room, 0.5f));
  knobs_.push_back(std::make_unique<pui::KnobBox>("Touch", *touch, 0.05f, true));
  addAndMakeVisible(content_);
  for (auto& k : knobs_) content_.addAndMakeVisible(*k);
  content_.addAndMakeVisible(gear_);
  content_.addAndMakeVisible(keys_);
  content_.addChildComponent(settings_);
  content_.addAndMakeVisible(msg_);
  msg_.setInterceptsMouseClicks(false, false);
  gear_.on_click = [this] { show_settings(!settings_.isVisible()); };
  settings_.close.on_click = [this] { show_settings(false); };
  settings_.devices.on_click = [this] { open_devices(); };
  settings_.size.on_select = [this](int i) { set_scale_percent(kScales[i]); };

  content_.setBounds(0, 0, kW, kH);
  const int cx[3] = {230, 460, 690};
  for (int i = 0; i < 3; ++i) knobs_[size_t(i)]->setBounds(cx[i] - 90, 82, 180, 176);
  gear_.setBounds(kW - 24 - 26, 9, 26, 26);
  msg_.setBounds(0, 45, kW, 247);
  settings_.setBounds(0, 45, kW, 247);
  keys_.setBounds(12, 292, kW - 24, 96);
  keys_.setKeyWidth(float(kW - 24) / 52.0f);   // all 88 keys (52 white) in view

  int pc = 100;
  if (auto s = PianoProcessor::open_settings()) pc = s->getIntValue("window_size", 100);
  scale_pc_ = 100;
  for (int v : kScales)
    if (v == pc) scale_pc_ = pc;
  for (int i = 0; i < 5; ++i)
    if (kScales[i] == scale_pc_) settings_.size.set_selected(i);
  setResizable(false, false);
  const float s = float(scale_pc_) / 100.0f;
  content_.setTransform(juce::AffineTransform::scale(s));
  setSize(juce::roundToInt(kW * s), juce::roundToInt(kH * s));
  refresh();
  startTimerHz(5);
}

PianoEditor::~PianoEditor() { stopTimer(); }

void PianoEditor::paint(juce::Graphics& g) { g.fillAll(pui::kBg); }

void PianoEditor::resized() {}

void PianoEditor::set_scale_percent(int pc) {
  bool ok = false;
  for (int i = 0; i < 5; ++i)
    if (kScales[i] == pc) { ok = true; settings_.size.set_selected(i); }
  if (!ok) return;
  if (pc != scale_pc_) {
    scale_pc_ = pc;
    if (auto st = PianoProcessor::open_settings()) {
      st->setValue("window_size", pc);
      st->saveIfNeeded();
    }
  }
  const float s = float(scale_pc_) / 100.0f;
  content_.setTransform(juce::AffineTransform::scale(s));
  setSize(juce::roundToInt(kW * s), juce::roundToInt(kH * s));
}

void PianoEditor::show_settings(bool on) {
  settings_.setVisible(on);
  gear_.set_active(on);
  if (on) settings_.refresh();
  refresh();
}

void PianoEditor::refresh() {
  const int st = proc_.is_failed() ? 2 : (proc_.is_ready() ? 1 : 0);
  if (st != state_) {
    state_ = st;
    msg_.title = st == 0 ? juce::String::fromUTF8("Loading piano\xe2\x80\xa6") : juce::String(st == 2 ? "The piano could not be loaded" : "");
    msg_.detail = st == 2 ? proc_.error_text() : juce::String();
    msg_.repaint();
  }
  const bool knobs_on = state_ == 1, show_knobs = !settings_.isVisible() && state_ != 2;
  for (auto& k : knobs_) {
    k->setVisible(show_knobs);
    k->setEnabled(knobs_on);
    k->setAlpha(knobs_on ? 1.0f : 0.2f);
  }
  msg_.setVisible(!settings_.isVisible() && state_ != 1);
  const juce::String cpu = state_ == 1 ? "CPU " + juce::String(juce::roundToInt(100.0f * proc_.cpu_load())) + " %"
                                       : juce::String::fromUTF8("CPU \xe2\x80\x93");
  if (cpu != cpu_) { cpu_ = cpu; content_.repaint(0, 0, kW, 44); }
  if (settings_.isVisible()) settings_.refresh();
}

void PianoEditor::open_devices() {
#if JucePlugin_Build_Standalone
  if (auto* h = juce::StandalonePluginHolder::getInstance()) h->showAudioSettingsDialog();
#endif
}

void PianoEditor::Content::paint(juce::Graphics& g) {
  g.fillAll(pui::kBg);
  g.setColour(pui::kIvory);
  g.setFont(pui::font(17.0f, true));
  g.drawText("Piano MM4", 24, 0, 300, 44, juce::Justification::centredLeft, false);
  g.setColour(pui::kGrey);
  g.setFont(pui::font(12.5f));
  g.drawText(ed.cpu_, kW - 24 - 26 - 12 - 120, 0, 120, 44, juce::Justification::centredRight, false);
  g.setColour(pui::kLine);
  g.fillRect(0, 44, kW, 1);
}

void PianoEditor::Message::paint(juce::Graphics& g) {
  if (title.isEmpty()) return;
  auto b = getLocalBounds().reduced(60, 0);
  if (detail.isEmpty()) {   // a plate over the dimmed knobs
    const auto pl = getLocalBounds().toFloat().withSizeKeepingCentre(210.0f, 44.0f);
    g.setColour(pui::kBg);
    g.fillRoundedRectangle(pl, 8.0f);
    g.setColour(pui::kTrack);
    g.drawRoundedRectangle(pl.reduced(0.5f), 8.0f, 1.0f);
    g.setColour(pui::kIvory);
    g.setFont(pui::font(15.0f));
    g.drawText(title, pl, juce::Justification::centred, false);
    return;
  }
  g.setColour(pui::kIvory);
  g.setFont(pui::font(16.0f, true));
  g.drawText(title, b.getX(), b.getCentreY() - 34, b.getWidth(), 24, juce::Justification::centred, false);
  g.setColour(pui::kGrey);
  g.setFont(pui::font(13.5f));
  g.drawFittedText(detail, b.getX(), b.getCentreY() - 4, b.getWidth(), 44, juce::Justification::centredTop, 3, 1.0f);
}
