#include "PluginEditor.h"

namespace {
const char* kIds[] = {"volume", "room", "room_form", "prune_thr", "prune_floor", "cores"};
constexpr int kW = 1000, kKnob = 110, kRowH = 130;
}  // namespace

PianoEditor::PianoEditor(PianoProcessor& p)
    : AudioProcessorEditor(&p), proc_(p), keys_(p.keyboard, juce::MidiKeyboardComponent::horizontalKeyboard) {
  for (const char* id : kIds) {
    Knob k;
    k.slider = std::make_unique<juce::Slider>(juce::Slider::RotaryHorizontalVerticalDrag, juce::Slider::TextBoxBelow);
    k.slider->setTextBoxStyle(juce::Slider::TextBoxBelow, false, 80, 18);
    k.label = std::make_unique<juce::Label>();
    k.label->setText(p.params.getParameter(id)->getName(40), juce::dontSendNotification);
    k.label->setJustificationType(juce::Justification::centred);
    k.label->setFont(juce::FontOptions(13.0f));
    addAndMakeVisible(*k.slider);
    addAndMakeVisible(*k.label);
    k.attach = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(p.params, id, *k.slider);
    k.slider->setDoubleClickReturnValue(true, std::string(id) == "prune_floor" ? -100.0 : 0.0);
    knobs_.push_back(std::move(k));
  }
  keys_.setAvailableRange(21, 108);
  keys_.setKeyWidth((kW - 16) / 52.0f);   // all 88 keys (52 white) in view
  keys_.setScrollButtonsVisible(false);
  keys_.setOctaveForMiddleC(4);
  addAndMakeVisible(keys_);
  status_.setFont(juce::FontOptions(13.0f));
  addAndMakeVisible(status_);
  setSize(kW, 36 + kRowH + 24 + 130);
  startTimerHz(4);
}

PianoEditor::~PianoEditor() { stopTimer(); }

void PianoEditor::paint(juce::Graphics& g) {
  g.fillAll(juce::Colour(0xff1d1f22));
  g.setColour(juce::Colour(0xffd8d4cc));
  g.setFont(juce::FontOptions(18.0f, juce::Font::bold));
  g.drawText("PianoMM4", 12, 6, getWidth() - 24, 24, juce::Justification::left);
}

void PianoEditor::resized() {
  for (size_t i = 0; i < knobs_.size(); ++i) {
    const int x = 8 + int(i) * (kKnob + 8), y = 36;
    knobs_[i].label->setBounds(x, y, kKnob, 18);
    knobs_[i].slider->setBounds(x, y + 18, kKnob, kRowH - 22);
  }
  status_.setBounds(10, 36 + kRowH, getWidth() - 20, 20);
  keys_.setBounds(8, 36 + kRowH + 24, getWidth() - 16, getHeight() - (36 + kRowH + 24) - 8);
}

void PianoEditor::timerCallback() { status_.setText(proc_.status(), juce::dontSendNotification); }
