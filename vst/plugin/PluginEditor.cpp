#include "PluginEditor.h"

namespace {
const char* kIds[] = {"volume", "hall", "corrector", "symp", "noise", "floor", "variation",
                      "hardness", "decay", "tilt", "damper", "velcurve", "tune", "detune", "coupling", "inharm"};
constexpr int kCols = 8, kKnob = 92, kRowH = 120;
}  // namespace

PianoEditor::PianoEditor(PianoProcessor& p)
    : AudioProcessorEditor(&p), proc_(p), keys_(p.keyboard, juce::MidiKeyboardComponent::horizontalKeyboard) {
  for (const char* id : kIds) {
    Knob k;
    k.slider = std::make_unique<juce::Slider>(juce::Slider::RotaryHorizontalVerticalDrag, juce::Slider::TextBoxBelow);
    k.slider->setTextBoxStyle(juce::Slider::TextBoxBelow, false, 70, 18);
    k.slider->setNumDecimalPlacesToDisplay(2);
    k.label = std::make_unique<juce::Label>();
    k.label->setText(p.params.getParameter(id)->getName(40), juce::dontSendNotification);
    k.label->setJustificationType(juce::Justification::centred);
    k.label->setFont(juce::FontOptions(13.0f));
    addAndMakeVisible(*k.slider);
    addAndMakeVisible(*k.label);
    k.attach = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(p.params, id, *k.slider);
    k.slider->setNumDecimalPlacesToDisplay(2);  // the attachment sets the parameter's own text; keep it short
    knobs_.push_back(std::move(k));
  }
  keys_.setAvailableRange(21, 108);
  keys_.setKeyWidth((kCols * (kKnob + 8) + 16 - 16) / 52.0f);  // all 88 keys (52 white) in view
  keys_.setScrollButtonsVisible(false);
  keys_.setOctaveForMiddleC(4);
  addAndMakeVisible(keys_);
  status_.setFont(juce::FontOptions(13.0f));
  addAndMakeVisible(status_);
  addAndMakeVisible(lowlat_);
  lowlat_attach_ = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(p.params, "lowlat", lowlat_);
  setSize(kCols * (kKnob + 8) + 16, 2 * kRowH + 150);
  startTimerHz(4);
  // the standalone program with "--snapshot file.png": save a picture of this window and quit (docs/vst.md, checks)
  const auto args = juce::JUCEApplicationBase::getCommandLineParameterArray();
  const int i = args.indexOf("--snapshot");
  if (juce::JUCEApplicationBase::isStandaloneApp() && i >= 0 && i + 1 < args.size()) snapshot_ = args[i + 1];
}

PianoEditor::~PianoEditor() { stopTimer(); }

void PianoEditor::paint(juce::Graphics& g) {
  g.fillAll(juce::Colour(0xff1d1f22));
  g.setColour(juce::Colour(0xffd8d4cc));
  g.setFont(juce::FontOptions(18.0f, juce::Font::bold));
  g.drawText("PianoNN  physical model + causal corrector", 12, 6, getWidth() - 24, 24, juce::Justification::left);
}

void PianoEditor::resized() {
  for (size_t i = 0; i < knobs_.size(); ++i) {
    const int r = int(i) / kCols, c = int(i) % kCols;
    const int x = 8 + c * (kKnob + 8), y = 36 + r * kRowH;
    knobs_[i].label->setBounds(x, y, kKnob, 18);
    knobs_[i].slider->setBounds(x, y + 18, kKnob, kRowH - 22);
  }
  status_.setBounds(10, 36 + 2 * kRowH, getWidth() - 230, 20);
  lowlat_.setBounds(getWidth() - 215, 36 + 2 * kRowH, 205, 20);
  keys_.setBounds(8, 36 + 2 * kRowH + 24, getWidth() - 16, getHeight() - (36 + 2 * kRowH + 24) - 8);
}

void PianoEditor::timerCallback() {
  status_.setText(proc_.status(), juce::dontSendNotification);
  if (snapshot_.isNotEmpty() && ++ticks_ >= 4) {
    const auto img = createComponentSnapshot(getLocalBounds(), true, 1.0f);
    juce::File f(snapshot_.unquoted());
    f.deleteFile();
    juce::FileOutputStream os(f);
    juce::PNGImageFormat().writeImageToStream(img, os);
    os.flush();
    snapshot_.clear();
    juce::JUCEApplicationBase::quit();
  }
}
