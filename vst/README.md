# vst/: the physics as a VST3 plugin and a standalone program

The model (round 2's physics + the causal corrector) ported to C++, checked stage by stage against the Python model.
Everything is in [`docs/vst.md`](../docs/vst.md): use, knobs, design, deviations, checks, findings.

- `export_model.py`: the model -> `bundle/piano.bin` (format: `bundle_io.py`)
- `core/`: the engine (no framework): `Physics` (per strike), `Voicing` (the normal modes, live), `Engine` (the render),
  `Corrector`, `Convolver`, `Resampler`, `FramePool`
- `plugin/`: JUCE 8 (VST3 + standalone)
- `render_midi.py`: a MIDI file -> 48 kHz WAV through `pianorender`, as the plugin plays it
- `tools/`: `pianorender` (events -> WAV through the engine), `check_strike`, `check_corrector`, `plugin_check` (a host);
  `ar_bench` (the CPU budget of the per-sample likelihood model) and `ar_parity` (its C++ step against PyTorch), both
  from `docs/likelihood.md` E0
- `ar/`: the per-sample likelihood model's step in C++ (`ArModel.h`, `ArKernels.h`; `docs/likelihood.md` E0)
- `check/`: the checks against Python (`run_all.sh` -> `runs/vst/checks/`) and the listening files (`listen.py`)
- `external/` (not in git): JUCE and Eigen (`git clone --depth 1` each, see docs/vst.md 1)
- `install_vst3.ps1`: copies the built plugin to the per-user VST3 folder (or `-System` for Program Files)

Quick start after a build: run `build/PianoNN_artefacts/Release/Standalone/PianoNN.exe`, pick the audio device and
the MIDI keyboard under Options, play.
