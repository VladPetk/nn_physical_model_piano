# The VST: the physics as a playable instrument (2026-10-05, branch `vst`)

A C++ port of the render of round 2's physics (`runs/physics_revamp/round2/train/best.pt`, physics mode: no
residual) plus the causal corrector (`runs/physics_revamp/slap/predictor.pt` through `GraphicEQ`, docs/physics_revamp.md
15.12-15.13), as a VST3 plugin and a standalone program. Every stage is checked against the Python model (section 4).
Built overnight on 2026-10-05; nobody has played it yet, so how it sounds and feels is still to be heard (section 7).

## 1. Use

Files (built; `vst/build/` is local):
- `vst/build/PianoNN_artefacts/Release/Standalone/PianoNN.exe`: the standalone program, with `piano.bin` beside it.
  Options > Audio/MIDI settings picks the output device and a MIDI keyboard; the on-screen keyboard plays too.
- `vst/build/PianoNN_artefacts/Release/VST3/PianoNN.vst3`: the plugin (the model is inside it, at
  `Contents/Resources/piano.bin`). `powershell -ExecutionPolicy Bypass -File vst\install_vst3.ps1` copies it to the
  per-user VST3 folder (`%LOCALAPPDATA%\Programs\Common\VST3`); with `-System`, to `C:\Program Files\Common
  Files\VST3` (as administrator). Then rescan in the DAW.

Rebuild (Visual Studio 2022 Build Tools, CMake from them; JUCE 8 and Eigen 3.4 are cloned into `vst/external/`,
ignored by git: `git clone --depth 1 https://github.com/juce-framework/JUCE.git vst/external/JUCE`,
`git clone --depth 1 --branch 3.4.0 https://gitlab.com/libeigen/eigen.git vst/external/eigen`):

```bash
.venv/Scripts/python.exe vst/export_model.py   # the model -> vst/bundle/piano.bin (43 MB)
cmake -S vst -B vst/build -G "Visual Studio 17 2022" -A x64
cmake --build vst/build --config Release --parallel
sh vst/check/run_all.sh                          # every check, logs in runs/vst/checks/
```

`cmake` is `C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe` on this machine (not on the PATH).

Command-line render through the same engine (24 kHz WAV), e.g. for listening without a DAW:

```bash
vst/build/Release/pianorender.exe vst/bundle/piano.bin events.txt out.wav [--live 0.005] [--variation 1] [--corrector 1] [--set hardness=0.3]
```

`events.txt` holds `on t pitch velocity`, `off t pitch`, `cc t number value` lines (`vst/check/check_render.py`
writes them from a MIDI excerpt). For a whole MIDI file, `vst/render_midi.py` does both steps and resamples to 48 kHz:

```bash
.venv/Scripts/python.exe vst/render_midi.py samples/demo.mid samples/vst/demo.wav --set hardness=0.2
```

### The knobs

| knob | what it does | range (default) |
|---|---|---|
| Volume | output gain; 0 dB plays at the recordings' level (music peaks -4 to -20 dBFS); a soft knee above -1 dBFS | -24..+18 dB (0) |
| Hall | the hall's level re as trained; 0 = the board's direct sound only | 0..2 (1) |
| Corrector | the predicted correction's size (dB scaled); 0 = the physics alone | 0..1 (1) |
| Sympathetic | the sympathetic strings' level re as trained (inaudible as trained, physics_revamp 16) | 0..30 (1) |
| Mechanism noise | knock noise, thump, precursor, damper and pedal noise, amplitude | 0..3 (1) |
| Room noise | the recordings' noise floor and hum | 0..1 (0) |
| Strike variation | the per-strike variation's spread re as trained (level, brightness, decay, unison evenness, onset) | 0..2 (1) |
| Hammer hardness | log contact time offset per strike: + shorter contact, brighter (energy over 0.3 s kept, as the variation) | -0.7..0.7 (0) |
| Decay rate | log decay-rate offset per strike: + faster (energy over 0.3 s kept) | -1..1 (0) |
| Decay tilt | log decay-rate change per octave re 1 kHz: + highs die faster | -0.5..0.5 (0) |
| Damper strength | the dampers' extra decay, scaled | 0..2 (1) |
| Velocity curve | velocity / 127 raised to this power before the physics (> 1 softer) | 0.4..2.5 (1) |
| Tuning | cents on every string frequency (not the knock's resonances) | -100..100 (0) |
| Unison detune | every unison's string pitch offsets x this: 0 = perfectly tuned unisons (no beats), 3 = honky-tonk | 0..3 (1) |
| Bridge coupling | one string's coupling to the bridge x this (its loss and frequency pull): more = faster prompt sound, earlier and stronger aftersound | 0.25..4 (1) |

| Inharmonicity | every key's B x this (the sounding fundamental stays tuned; the partials above it stretch) | 0.25..4 (1) |

The per-strike knobs act on the next strikes. The last three redo the coupled strings' normal-mode decomposition
(`core/Voicing.cpp`, 88 keys x 96 partials, about 30 ms on a background thread); the strikes after it use the new modes.
Inharmonicity also moves every partial, so every table read at the partials' frequencies is evaluated anew from its
knots: bridge conductance, admittance with the board's modes, colouration, ring-up and the decay law. The sympathetic
strings keep their trained frequencies.
MIDI: notes, CC 64 (continuous: half pedal works), 66 sostenuto, 67 una corda (continuous), 120/123 all notes off.

**Low latency** (a switch, off by default): control frames of 2.5 ms instead of the model's 5 ms, so 3.9 ms of
latency instead of 6.4. The dampers, pedals and onsets then sit on a finer grid than the model was trained on: on the
MAESTRO excerpt of check 2 the output moves by -32.5 dB, about as much as playing live does (check 4). Switching it
makes a new engine (one dropout).

## 2. What runs where

**Export** (`vst/export_model.py`, format `vst/bundle_io.py`): everything that does not depend on a strike, at
condition 2018:
- the coupled strings' normal modes per key and partial (frequencies and bridge decays, from `_coupled_core`);
- each string's unit blow projected onto the modes and the two radiation buses (`AVj`, `AHj`). The per-strike
  excitation (hammer, level, evenness, una corda) only scales and sums these, so no eigen-decomposition runs live;
- the resolved per-key parameters, the interaction tables, the strike spreads, the pedal law;
- the noise bank's spectra, envelopes per part and register, and per band a 5.5 s noise loop through the band split's
  masks;
- the sympathetic strings (39 keys x 16 partials, their filters);
- the room's impulse responses per bus and microphone, direct part and full;
- the noise floor (a 5 s loop);
- the corrector's weights and the graphic EQ's design.

**Engine** (`vst/core/`, C++17, no framework), at the model's 24 kHz, control frames of 120 samples as in Python:
- `Physics.cpp`: `PianoPhysics.modes` / `_coupled` per strike, and the forward's post-processing (ring-up, pruning
  at -50 dB, the image per microphone). 52 us per strike.
- `Engine.cpp`, per frame:
  - the pedals (step-hold per frame, as `pedal_frames`), the per-key damper rolls (`key_rolls`), the sostenuto latch,
    the engagement and its integral C;
  - the strings as recursive oscillators. Each is re-anchored every frame from double-precision time: E and the phase
    are computed exactly, then rotated sample by sample with that frame's decay (dampers included);
  - the contact ramp and the re-strikes per note, the longitudinal path (DC blocker + 4 resonators), the knock
    resonances, the knock impulse;
  - the noise bank (power per band and sample times the band's loop);
  - the sympathetic strings (decimated by 4, as Python);
  - the room (zero-latency partitioned convolution, `Convolver.cpp`), the floor, the corrector, the volume.
- `Corrector.cpp`: the corrector's own MIDI view (`error_predict.context`), the streaming causal net (warmed up on
  2.5 s of silence, as inside a piece) every 20 ms, `GraphicEQ` (21 RBJ peaking filters, gains solved with one
  refinement, updated every 5 ms from the predictions read one frame late).

**Plugin** (`vst/plugin/`, JUCE 8): the engine resampled to the host's rate (`core/Resampler.h`, 64-tap polyphase
Kaiser sinc, cutoff 11.3 kHz), MIDI sample-accurate.
- Events are scheduled 6.4 ms ahead: one control frame, which the engine needs before it renders the frame, plus the
  resampler's 32-sample look-ahead. The plugin reports that as its latency. The output follows each event by exactly
  that delay.
- No allocation per frame on the audio thread; a note-on allocates its note.

## 3. Deviations from the Python render (all from playing live, without look-ahead)

1. **Early sounds.** A strike's variation is drawn when its note-on arrives, and the note starts in the frame of its
   earliest sound: a negative onset jitter (sd 3.3-6.1 ms, clipped at 2.5 sd), or at *f*-*ff* the key-bottom thump up
   to 5 ms before the strings (`_key_bottom_delay`).
   - Offline, with every event known, both come out as in Python. A note started a frame early reads the pedals at the
     next frame's start instead of interpolating to its own onset.
   - Live, a note-on arrives 6.4 ms early, so a sound due earlier than that, counted from the frame being rendered, is
     clamped to that frame: rare, only for the largest negative jitter draws.
2. **Dampers.** The trained damper delay is -5 ms: the dampers land before the MIDI note-off, a Disklavier recording
   effect. Live, a note-off arrives 6.4 ms ahead, so the dampers land up to one frame (5 ms) late when the note-off
   falls near a frame's end.
3. **Corrector features.** Python reads the pedals with `np.interp`, linearly between controller events, so it sees
   the next event. Live they are held. The onset roll rounds to the nearest 20 ms frame, up to 10 ms ahead; live, an
   onset that arrives too late for its frame counts in the next.
4. **Sympathetic strings.** The dampers' engagement is held per frame, where Python interpolates it to the next frame.
5. **Activity.** Modes 90 dB under their note's peak are dropped one by one per frame. Python drops a chunk of 4096
   samples at a time, from the last active mode on.
6. **Noise.** The same spectra and envelopes, other random numbers.
7. **Note-offs and the voice cap.** A note-off releases every instance of its key still held. A key struck again
   without a note-off in between is one key; Python pairs each note-off with one note. The plugin also caps the sounding
   notes at 320, silencing the quietest beyond that, and 8 instances of one key, silencing the oldest. Neither cap was
   reached in any music here: the dense pedalled test peaks at 232 notes, and its output is bit-identical with the caps
   on. `pianorender` runs without them.
8. **Rate.** 24 kHz resampled to the host; nothing above 12 kHz, as the model and its training data (owner, 2026-10-05:
   24 and 48 kHz versions of a recording sound alike).

Deviations 2-3 are what the plugin check calls "live" (check 4).

## 4. Checks (all in `runs/vst/checks/`, `sh vst/check/run_all.sh`)

1. **Per strike** (`check_strike.py` + `check_strike.exe`). 64 random strikes: every string count, velocity 5-127, una
   corda, the pedal's lift, and the strike variation on in half of them. C++ against `physics.modes` + the forward's
   post-processing:
   - bus coefficients within 4.0e-6 of each strike's largest;
   - frequencies 5.9e-8 relative, decays 2.6e-7;
   - no oscillator pruned differently.
2. **Render** (`check_render.py`). The same MIDI through Python (physics, variation off, no floor) and `pianorender`,
   error energy re the reference:

   | | synthetic (15 notes: re-strike, half pedal, una corda, sostenuto) | MAESTRO 2018 test, 12 s, 177 notes |
   |---|---|---|
   | strings, vertical bus | -72.9 dB | -60.4 dB |
   | strings, in-plane bus | -59.4 dB | -54.3 dB |
   | sympathetic strings | -49.6 dB | -43.2 dB |
   | knock impulse | -62.6 dB | -63.5 dB |
   | whole output, noise off | -60.4 dB | -59.7 dB |
   | noise: level per band and 100 ms frame | median -0.36 dB, IQR 4.6 dB | median -0.22 dB, IQR 4.4 dB |
   | whole output with noise, level | +0.018 dB | -0.005 dB |

   The in-plane bus carries the whole longitudinal force (float32 recurrences in Python). The sympathetic strings
   carry deviation 4. The noise's scatter is that of two noise draws:
   - two Python renders with other seeds differ by up to 5.7 dB per band long-term and IQR 4.7 dB per frame on the
     synthetic passage;
   - C++ against Python: 6.4 dB and 4.5 dB there, 1.7 dB long-term on the music;
   - the *ff* thump starts in the same 5 ms as Python's (after deviation 1's fix; before it, one 100 ms frame was 38 dB
     short).
3. **Corrector** (`check_corrector.py`), on the MAESTRO render:
   - the C++ prediction against `Net` on `context`'s features with the pedals held: within 1e-6 dB on all 732 frames;
   - against the trained reading (pedals interpolated, deviation 3): median 0.07 dB, at most 1.46 dB;
   - the equaliser against `GraphicEQ.apply` on the same prediction: -123 dB re the correction. The correction itself
     is -12.3 dB re the render.
4. **Plugin** (`check_plugin.py`, `plugin_check.exe`: a JUCE host loading the built VST3). Against `pianorender`
   delivering the events as live (6.4 ms early), noise off:
   - 48 kHz, 512-sample blocks: -51.9 dB (the two resamplers); with low latency (3.9 ms) -53.9 dB;
   - 44.1 kHz, 128-sample blocks, events off the host grid: -31.3 dB (onsets on the host's sample grid);
   - level within 0.03 dB, lag 0.

   Against the engine knowing every event in advance: -27.8 dB. That is deviations 2-3, the price of playing live.
5. **Voicing** (`check_strike.py --detune d --coupling c` + `check_strike.exe ... --voiced d c`). The model's own
   parameters changed to the knob's setting, against the C++ decomposition (Eigen's complex eigen-solver). The modes
   may come in another order or another basis for degenerate pairs, so the check compares each partial's summed bus
   signal at 0, 2, 10 and 30 ms. Error re each strike's largest partial, 64 strikes each:
   - (1, 1): 2.5e-5
   - (1, 2.5): 2.2e-5
   - (0.3, 0.4): 2.0e-5
   - (0, 1): 2.1e-5

   The 2e-5 is the reference's float32 frequencies. Evaluated at 1.5 s it grows to 2e-4 through the phase; it is the
   same with pruning off. Detune above about 1.4 has no reference: the model bounds each string's offset to ±5 cents,
   the knob does not.

   Inharmonicity (the model's `prior_log_B` + log k), every frequency table recomputed:
   - (1, 1, 1) with the recompute forced (the tables' port): 5.5e-5
   - (1, 1, 2): 5.2e-5
   - (1, 1, 0.4): 9.0e-5
   - (0.5, 1.5, 2.5): 5.2e-5
6. **Robustness** (`check_fuzz.py`): 3,637 random MIDI events in 12 s through the VST3 at 44.1, 48 and 96 kHz.
   - Contents: pitches 0-127, note-offs for random keys, eight-strike bursts of one key without note-offs, random
     pedals, all-notes-off.
   - Result: finite output and the soft knee holds the peak at 1.0; the slowest 256-sample block took 61/60/85 % of its
     duration (last run; they scatter by about ±15 points between runs).
   - Before the note-off rule and the voice cap (deviation 7) the same input held 1,500 notes and 100,000 oscillators,
     and blocks overran (170-270 %).
7. **Knobs** (`check_knobs.py`). Each moves its measure the way its name says, e.g.:
   - hammer hardness -0.5/0/+0.5: centroid 422/487/568 Hz;
   - tuning ±50 cents: A4 at 428.4/441.0/453.9 Hz;
   - mechanism noise 0.3/1/3: the pedal's noise -74/-64/-54 dB;
   - sympathetic 0/1/10: -27.44/-27.39/-26.83 dB. It barely moves: section 16 of physics_revamp;
   - unison detune 0/1/2.5: the 1-4 kHz band's level fluctuation of a held C4 0.70/1.00/1.58 dB rms (beats);
   - bridge coupling 0.4/1/2.5: its drop from 0.05 to 0.6 s 2.8/6.3/10.3 dB;
   - inharmonicity 0.5/1/2: A1's partial 12 at -0.4/+2.9/+9.4 cents re 12 x 55 Hz.

**Speed** (this machine, 24 kHz render, all parts on):
- MAESTRO excerpt (up to 49 notes, 3,100 oscillators), one core: 11.7x real time;
- dense *ff* passage with the pedal down throughout (232 notes, 18,400 oscillators): 3.4x on one core, 7.1x with three
  worker threads (`core/FramePool.h`; each note renders into its own buffers, so the output is bit-identical);
- idle: 27x;
- in the plugin (three workers) on the MAESTRO excerpt, the slowest block took 12-17 % of its duration with 512-sample
  blocks at 48 kHz and 34 % with 128-sample blocks at 44.1 kHz (`runs/vst/checks/plugin.log`). The timings scatter
  from run to run (the fuzz check's 44.1/48 kHz: 57/76 % in one run, 61/60 % in the next).

## 5. A finding: the checkpoint's partial numbers have drifted

`physics.harmonic` (the partial numbers n = 1..96, a buffer) holds float32 values off by up to 1.1e-4 in the trained
checkpoint, 61 of 96. The model tests them with `n.remainder(2) == 0` / `== 1`, so:
- the parity of the bridge end's comb (`bridge_end_comb`) is +1 instead of -1 for 24 of the 48 even partials;
- the longitudinal split puts 37 of the 48 odd partials into the even sum.

The model was trained with this, so the export keeps the drifted values and the engine reproduces them exactly.

Where it comes from (read): `runs/physics_revamp/start/model.pt` and phase 6 are exact; `stereo/train/last.pt` and
`eq.pt` are off at 61 partials by up to 9.2e-5; `round1` and `round2` by up to 1.1e-4. So something writes into the
buffer during training and the error grows run by run. No Python code changes `harmonic` in place (grep); a CUDA
kernel writing past its output, or an optimiser step reaching buffers, are candidates (not checked). It matters for the physics:
the parity flips the sign of half the even partials re the odd ones at the bridge, and the longitudinal pairs mix.
Proposed, separately: restore the buffer and test parity on the integer index, then see what a fine-tune does.

## 6. Listening

`samples/vst/` (local), four excerpts of `samples/physics_revamp/eq/manifest.json` (0, 2, 3, 6). Each `<i>_ab.wav`
plays, 0.5 s apart and each scaled to the recording's energy:
1. the recording;
2. Python physics;
3. VST physics (should sound the same as 2);
4. VST + corrector;
5. VST + corrector + strike variation (the plugin's defaults).

Python against VST physics differ there by -18 to -23 dB: the noise's other random numbers, relatively loud in quiet
passages, and deviations 2-4. With the noise off, check 2 gives -60 dB.

## 7. Open

- **To hear.** How it plays: the latency (6.4 ms + the audio device's), the feel of velocity and pedal, and whether
  the defaults are right: variation 1 and corrector 1 are what the model was trained and checked with, not something
  anyone has listened to as an instrument.
- **Load spikes:** the room's FFT partitions all run every 128 samples (about 0.1 ms); a two-size partitioning would
  smooth it.
- **Other years:** the bundle exports one condition (2018). `--year` exports another, but only 2018 is trained.
