# nn_physical_model_piano

A piano synthesizer meant to play MIDI in real time on a laptop's CPU and sound like a real piano, interactions
between the strings included. The current form is a modal synth: each key a bank of damped modes taken from single
notes, set at the strike, with what music adds in context (open strings, re-strikes, the pedals, dampers) to be
learned from music by the synth's own per-sample likelihood.

**Start here: [`docs/state.md`](docs/state.md)**, the only place the project's status lives: the aim, the direction,
what holds, what is open, and what code and data exist. What is known about context and interactions:
[`docs/interactions.md`](docs/interactions.md).

## Setup

Windows, Python in `.venv`. Install a CUDA build of PyTorch first (the default `pip install torch` gives the CPU
wheel), then the package:

```bash
python -m venv .venv && .venv/Scripts/activate      # or: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e .[dev]
pytest

# MAESTRO v3 from the zip to stereo FLAC at 24 kHz plus cached MIDI (one year about a minute, all ten ~26 GB)
python scripts/prepare_maestro.py data/maestro-v3.0.0.zip data/maestro24k --years 2018
```

The grown synth's filter (`pianonn/csrc/grown.c`) is plain C, built by MSVC on first use. The engine's string bank and
resonators run as fused CUDA kernels built on first use into `pianonn/csrc/build/` (needs `nvcc` and the Visual
Studio Build Tools); `PIANONN_FUSED=0` renders with the PyTorch reference. Everything is at 24 kHz.

## Where things are

- [`docs/state.md`](docs/state.md): status. [`docs/interactions.md`](docs/interactions.md): context and interactions.
- Records (what was built and measured, not plans):
  - [`docs/grown_synth.md`](docs/grown_synth.md): the modal synth (2026-11-30 to 12-02).
  - [`docs/likelihood.md`](docs/likelihood.md): the per-sample likelihood route (2026-11-28 to 11-30).
  - [`docs/pianoteq.md`](docs/pianoteq.md): Pianoteq as a reference piano, its data set (2026-11-11).
  - [`docs/engine.md`](docs/engine.md): the physical engine fitted to MAESTRO (2026-09-29 to 10-06), with
    [`docs/tone_measures.md`](docs/tone_measures.md), [`docs/physics_revamp.md`](docs/physics_revamp.md),
    [`docs/physical_parameters.md`](docs/physical_parameters.md) and [`docs/calibration_iowa.md`](docs/calibration_iowa.md).
  - [`docs/vst.md`](docs/vst.md): the engine as a C++ VST3 / standalone (`vst/`).
  - [`humanize/README.md`](humanize/README.md): quantized MIDI to a played performance (Pianist Transformer in C++).
- Literature: [`docs/literature/`](docs/literature/) (piano physics), [`docs/literature_ar.md`](docs/literature_ar.md)
  (sample-level autoregressive synthesis), [`docs/literature_losses.md`](docs/literature_losses.md) (losses of
  neural MIDI-to-audio papers).
- Code: `pianonn/grown*.py` and `scripts/grown_*.py` (the modal synth), `pianonn/armodel.py` and `pianonn/lpcvoc*.py`
  (the likelihood route), the rest of `pianonn/` (the engine).
- Removed docs are in git: at commit `8dffca3` (2026-12-02: `from_music.md`, the training spec drafts,
  `composite_score.md`, `speed.md`, review 6) and `7568049` (2026-10-03: earlier plans, trials, reviews 1-5).

## Runs and files

Outputs go under `runs/` (not in git except its index, [`runs/README.md`](runs/README.md)): one folder per
experiment, one subfolder per run, each with its log. Measurements from recordings go in `runs/measurements/`.
Anything temporary goes in `scratch/` at the root, which git ignores. `samples/` (listening sets) is local apart from
`samples/demo.mid`.
