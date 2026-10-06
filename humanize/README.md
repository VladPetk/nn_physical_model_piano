# Humanizer

Quantized MIDI (the AR_enc_dec composer's output) to a played performance, with
[Pianist Transformer](https://github.com/yhj137/PianistTransformer) (You et al., ICML 2026, Apache 2.0; 135M
parameters, pre-trained on ~10B MIDI tokens, fine-tuned on ASAP score-performance pairs), then through our piano.
Chosen over DExter by ear and by measure (2026-10-06): against 11 human performances of two ASAP test scores,
human tempo spread 3-7 % and beat-to-beat change 2-6 %; Pianist Transformer 4-17 % / 2-11 %; DExter 14-64 % /
7-29 %, louder and with a free tempo choice (mine; `scratch/humanize/compare2.py`, not kept).

## Setup

The model and its environment stay out of git (`.gitignore`):

```bash
git clone --depth 1 https://github.com/yhj137/PianistTransformer.git humanize/PianistTransformer
python -m venv humanize/.venv      # Python 3.11
humanize/.venv/Scripts/python.exe -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
humanize/.venv/Scripts/python.exe -m pip install transformers==4.54.0 accelerate==1.10.1 miditoolkit==1.0.1 huggingface_hub==0.35.3 ninja soundfile
cd humanize/PianistTransformer && ../.venv/Scripts/python.exe -m src.utils.download_model --source huggingface
```

The C++ decoder step (`fastdec/fastdec.cpp`) builds on first use into `fastdec/build/` with MSVC (vcvars64 is
found as in `pianonn/cuda_ext.py`).

## Files

- `fast_pt.py`: the model's decoding without Hugging Face `generate`. The encoder once, the decoder step in C++
  (`fastdec/`: bf16 weights as the checkpoint ships, fp32 activations, AVX2, sampling inside), logits only over
  the token type's range, the forced pitch token fed with the next call. `--backend torch` is the PyTorch
  reference of the same loop. `python humanize/fast_pt.py in.mid out.mid [--seed 0] [--daw]`.
- `check_fast.py`: either backend against the Hugging Face fp32 forward on the same tokens, and its speed.
- `perform.py`: humanize with the grid as the clock (modes `grid`, `bar`, `bars4`: which anchors land exactly
  on the grid; between them the performance's own timing), cut a passage out, render through the C++ engine.

## What was checked (mine, 2026-10-06, i7-14700K, 8 threads)

- Logits against the Hugging Face fp32 forward, teacher-forced on the same tokens (Nocturne, 287 notes, 2009
  sampled steps): C++ max |difference| 5e-5, argmax agreement 2009/2009.
- Sampling: the C++ top-p and Python's (Hugging Face's rule) on one context, 20,000 draws each: the same 115
  candidates, total variation 0.03 (sampling noise at that n). Five takes per path on the Nocturne: tempo 78-129
  BPM (stock) and 65-131 (fast), spread 9-14 % and 9-15 %: takes vary a lot either way.
- Speed: 2.2-2.5 s for 264-287 notes (about 8 ms per note; the encoder 0.1-0.17 s of it), against 27 s for the
  stock `generate` on the CPU and 17 s on the GPU. Loading the model: 1.4 s.
- Two departures from the stock code, both deliberate. The stock model runs PyTorch's sdpa attention, which
  ignores the config's attention softcap; matching it means no softcap (with the softcap the logits differ by
  up to 7). Above 512 notes the stock code stitches windows with the previous window's tokens shifted by one
  (its output includes the start token); here without the shift.
