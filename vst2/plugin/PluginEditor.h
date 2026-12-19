#pragma once
#include <juce_audio_utils/juce_audio_utils.h>

#include "PluginProcessor.h"

class PianoEditor : public juce::AudioProcessorEditor, private juce::Timer {
public:
  explicit PianoEditor(PianoProcessor& p);
  ~PianoEditor() override;
  void paint(juce::Graphics& g) override;
  void resized() override;

private:
  void timerCallback() override;
  struct Knob {
    std::unique_ptr<juce::Slider> slider;
    std::unique_ptr<juce::Label> label;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> attach;
  };
  PianoProcessor& proc_;
  std::vector<Knob> knobs_;
  juce::MidiKeyboardComponent keys_;
  juce::Label status_;
};
