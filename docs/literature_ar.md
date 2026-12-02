# Sample-level autoregressive audio synthesis: what the literature does (2026-11-29)

*Sections 1-2 hold. Sections 3-4 compare and question the E0 design of 2026-11-28, since dropped; the status lives in
`docs/state.md`.*

Read in full text by four literature agents (Sonnet), notes with quotes and section numbers in `scratch/lit_ar/`
(`wavernn.md`, `lpcnet.md`, `wavenet_mol.md`, `midi_conditioned.md`; texts in `scratch/lit_ar/pdf/`,
`scratch/e1fix/pdf/` - there `fftnet.txt` is a different paper, arXiv 1904.04472; FFTNet is `fft.txt`). The quotes
below were checked against the texts by me. **Read** = in the paper; **mine** = my reading.

## 1. The designs

| | output | previous samples fed as | predictor | conditioning | size, training |
|---|---|---|---|---|---|
| WaveNet (1609.03499) | 256-way mu-law softmax | not stated | none | local features, learned upsampling | not stated |
| SampleRNN (1612.07837) | 256-level *linear* softmax | 256-d embedding of the quantised value (removing it: NLL 1.392 -> 1.566) | none | none (music: 10 h Beethoven) | tBPTT 512 samples best |
| PixelCNN++ (1701.05517) | discretised logistic mixture (~5 comp.) | - | - | - | (images) |
| Parallel WaveNet teacher (1711.10433) | 16-bit MoL, 10 comp., 24 kHz | not stated | none | linguistic | **1M steps**, batch 32 x 7 680 samples, Adam 2e-4 |
| WaveRNN (1802.08435) | 16 bit as two 256-way softmaxes (coarse, fine) | coarse, fine as scalars scaled to [-1, 1] | none | linguistic + pitch | 500k steps; 896 dense / sparse 1024-2048 |
| FFTNet (Jin 2018) | 256-way mu-law softmax | the previous 2 048 samples | none | MCC + F0 at sample rate | 100k steps |
| LPCNet (1810.11846, 1903.12087, 2202.11169) | 256-way mu-law softmax **of the excitation** | mu-law + learned embedding of s_{t-1}, p_t, e_{t-1} | LPC order 16 **from the features** (cepstrum -> PSD -> Levinson), constant per frame, never from the output | 18 Bark cepstrum + pitch, 100 Hz, 20-25 ms lookahead | GRU_A 384 at 10 %, GRU_B 16; 71.6 k MAC/sample; 230k-767k updates |
| Wave2Midi2Wave (1810.12247) | 16-bit MoL | not stated | none | onset-velocity piano roll, 250 Hz (no frames, no pedals) | WaveNet 6x10 + context 2x6; **1M steps** |
| SynthNet (IJCAI 2019) | mu-law softmax | - | none | binary note on/off at sample rate | synthetic data, 9 min per timbre |
| Hantrakul et al. (ISMIR 2019) | WaveRNN, log-likelihood | - | none | **loudness** (A-weighted, 250 Hz) + pitch | GRU 1280, a causal variant |
| Kim et al. (1811.00223) | mu-law WaveNet | - | none | 80-bin **mel**, itself predicted from the piano roll (non-causal) | |

## 2. What they agree on (read, unless marked)

- **Discrete outputs.** Every small or fast model outputs a softmax over 8-bit values (mu-law, linear, or WaveRNN's
  two 8-bit halves of a 16-bit sample); 16-bit mixtures of logistics appear only in WaveNets trained for 1M steps
  (Parallel WaveNet, Wave2Midi2Wave). Continuous outputs were reported to fail: SampleRNN's real-valued head gave
  samples "almost indistinguishable from random noise" (2.2.1); Kim et al.: "Our earlier experiments on continuous
  emission failed to stably perform autoregressive sampling due to teacher forcing". SampleRNN: going from 16 to 8
  bits "can ease the optimization". No paper says how a MoL head was made to start learning, or how long it took to
  leave the marginal (the agent's search and mine).
- **The fed-back samples are quantised and embedded** (LPCNet, SampleRNN), or given as coarse scalars (WaveRNN).
- **The linear predictor, where there is one, is forward**: LPCNet computes it from the conditioning features; no
  paper found fits a predictor to the model's own output (one search: absence, not proof). LPCNet's stated reason
  for it: the network spends its capacity on a spectrally flat excitation.
- **Level comes from dense conditioning** in every system that controls it: spectral features (LPCNet, FFTNet,
  WaveRNN), a mel (Kim), loudness (Hantrakul, DDSP, NEWT), a learned envelope (NSynth). Models conditioned only on
  note events: Wave2Midi2Wave (large, 1M steps; timbral shifts on long outputs, fixed by a year one-hot; a "sonic
  crash" at the start, trimmed), SynthNet and Manzelli (synthetic audio of fixed level: says nothing on level), NSynth
  whose models first "had learned to ignore the conditioning variable" (pitch). No paper measures level drift under
  sparse conditioning.
- **The likelihood does not show whether the conditioning is used**: Blaauw & Bonada: the log likelihood "is often not
  very indicative of the final synthesis quality" (3.3); Wave2Midi2Wave's unconditioned and MIDI-conditioned losses
  differ by 0.02 (3.72 vs 3.70).
- **Remedies for free running**: noise on the autoregressive inputs (LPCNet: on the past feeding the prediction,
  target clean; FFTNet; Blaauw), sharpened sampling (LPCNet's pitch-dependent power and threshold on low
  probabilities "to prevent impulse noise", FFTNet's logits x 2 when voiced, Blaauw's temperature), dithering before
  mu-law (SynthNet), starting the RNN from a random previous state (LPCNet, 2202.11169 Sec. 5).
- **Training lengths**: 100k-1M updates.

## 3. Where our design departed (mine, from docs/likelihood.md)

| | ours | the literature |
|---|---|---|
| output | 16-bit MoL, 10 comp., from a 512-unit sparse GRU | 8-bit softmaxes at this size; MoL only with large WaveNets and 1M steps |
| fed-back samples | raw float x 16 and a mu-law scalar | quantised + embedded, or coarse scalars |
| predictor | backward: least squares on the model's own output, refitted every frame | forward from the conditioning, or none |
| conditioning | MIDI only (per-key state, traces, pedals) | dense spectral / loudness features (except Wave2Midi2Wave, large) |
| "the network cannot learn" | concluded from 25 min (~2 600 steps) on 30 s | 100k-1M updates |
| sampling | plain | sharpened, low probabilities removed |

The free-running failure of section 13 (docs/likelihood.md) comes from the backward predictor, the one element no
published design has. It was introduced to fix a learning failure (12.65 bits) whose cause I diagnosed as the means'
precision - the problem the discrete outputs and embeddings of the literature avoid - after one short run.

## 4. What this leaves open (mine)

- Whether 8-bit mu-law (with LPCNet's pre-emphasis and excitation-domain noise shaping) is clean enough for piano
  at MAESTRO's dynamic range (Kim et al. call mu-law's degradation "apparent"), or the 16 bits need WaveRNN's split.
- Whether MIDI alone can hold level at our size, or a dense intermediate (a causal per-frame loudness / envelope
  predicted from the MIDI, as Hantrakul's loudness or Kim's mel) is needed; no paper tests the former at small size.
- What a forward predictor from MIDI-driven frame features would capture of piano partials (LPCNet's order 16 serves
  speech's formants; end-to-end LPCNet, 2202.11301, learns stable reflection coefficients from the features).
