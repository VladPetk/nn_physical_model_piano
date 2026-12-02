# Pianoteq as a reference piano (2026-11-11)

*A record of the route of 2026-11-11, not a plan: the status lives in `docs/state.md`. Still used: 2 (the note set
and how it was rendered), 3 (frequencies), 10 (critics), 11 (Piano-SSM), 12 (the oscillator ceiling), 15 (the
bench), 16 (music coverage). The three-step route of section 1 was dropped.*

## 1. Why

The goal is now a proper real-time player: causal, a few ms of latency, on a CPU, good by ear over the whole playing
range. Until now MAESTRO was used to tune a few thousand parameters against single takes, with a residual added later;
where the data are thin (2018: 392 of 873k notes at velocity >= 110, 0.04 %) the fitted parts sound odd. The route
agreed with the owner (the literature pass: `scratch/reports/Real time piano synthesis approaches.md`):

1. fit the engine's existing parameters to Pianoteq's isolated notes (this document): every key, velocity and pedal
   state, clean and noise-free, so the fit is well posed and nothing has to be attributed in a polyphonic mix;
2. engine plus a causal network that transforms its render, trained to reproduce Pianoteq on music (a check of the
   network against a known piano; phase-blind, since Pianoteq's strikes vary);
3. the slow parameters moved to the MAESTRO pianos, then the network trained against recordings with a critic (the
   GAN-vocoder recipe).

Missing structure is not hunted by hand: what the engine cannot follow is left to the network. The measures below only
decide how the network is built: errors that are fast and local (attack, noise, colour within tens of ms) suit short
convolutional or recurrent layers; slow narrowband ones (beats, decays over seconds) need layers of learned damped
oscillators (diagonal linear recurrences), which a generic recurrent net learns badly.

## 2. The note set

`scripts/pianoteq_notes.py` hosts the Pianoteq 6.7 VST2 in DawDreamer (the program's command line does not render),
preset Steinway D Prelude with reverb, effects, output EQ and limiter off (the preset's two microphones), rendered at
48 kHz, stored at 24 kHz, 24-bit, -6 dB. `data/pianoteq/steinway_d_dry/` (899 MB, 5 min on 12 workers):

| set | content | strikes |
|---|---|---|
| main | every key x velocities 10, 20, ..., 100, 112, 127 x 3 takes, held 6 s, 2 s after release | 3,168 |
| long | MIDI 21-72 x 30/70/112, held 25 s | 156 |
| pedal | sustain down, key up after 1 s, 10 s recorded | 528 |
| soft | una corda, held 4 s | 528 |
| release | holds 0.1 / 0.3 / 1 s at 40 / 90 | 528 |

Between strikes silence is rendered until the output is below -120 dBFS (above the last damper, G6, a released string
rings on). Pianoteq varies every strike: across the three takes of a condition the peak differs by 0.64 dB (median;
95 %: 1.74 dB), the onset by up to ~0.2 ms, and the unisons' beat phase differs, so a fit compares distributions.
Single notes peak at -2.5 dBFS at most before the -6 dB (limiter off); MIDI note-on to sound is 0.3 ms.

## 3. Frequencies (measured, frozen)

`scripts/pianoteq_measure.py` tracks the partials of the main set's strikes at velocities 50-90 (0.05-4 s) with the
MAESTRO miner's code (`calibration.track_partials`): 1,281 strikes, a reliable B on 893 (62 keys, up to ~MIDI 82; the
ratio to the prior is held beyond). B varies under 0.5 % between strikes; the tuning runs from -14 cents at A0 to +33
at C8 (`runs/pianoteq/measure/mined.json`). `pianonn/pianoteq.py` sets every key's B and sounding-fundamental cents from
it (to within 0.001 cents) and freezes them.

## 4. The fit

`python -m pianonn.train --pianoteq data/pianoteq/steinway_d_dry --pianoteq-mined runs/pianoteq/measure/mined.json
--init-from runs/physics_revamp/round2/train/best.pt --score composite --energy --strike-train --no-residual
--stage2-at 0 --stage2-physics-lr 1.0 --reg 0.1 --cfg strike_onset_ms=0.2/0.2/0.2/0.2/0.2 ...` (`runs/pianoteq/fit1/`).
Pianoteq gets the spare recording condition 15, a copy of 2018's, with its hall and noise floor off and frozen.
Items are one strike seen through a 1 + 2 s window (`data.PianoteqSegments`; a third start at the attack; sets weighted
main 0.6, pedal 0.12, long 0.1, release 0.1, soft 0.08); the main set's velocities 50 and 90 are held out. The score
is the composite as an energy score (two draws of the model against each take; over the takes, the energy distance
to their distribution). Every parameter is free except the frequencies, the hall and the floor; the per-key partial
gains and colouration from the start; smoothness regulariser at 0.1 (36 strikes per key, not MAESTRO's sparse notes).
40 min, 4,288 steps of 8: held-out composite 1.416 -> 0.375, still falling slowly at the end.

## 5. What the fit closed and what is left (held-out velocities 50 and 90)

`scripts/pianoteq_eval.py` reads both sides the same way at the measured partial frequencies (every third key, 3
takes against 3 model draws): `runs/pianoteq/eval_start/` (the VST's model with Pianoteq's frequencies, nothing else
changed) and `runs/pianoteq/fit1/eval/`. Model - Pianoteq, start -> fit:

- **spectrum shape** (partial level at 0.05-0.15 s re the note): A0-B4 within +-1.7 dB on partials 1-10 and up to
  +3.3 on 11-16 (start: -7.3 to +9.3); C5 and up, partials 4-10, -5 to -7 dB (darker; start +6 to -4).
- **early decay** (0.2-1 s): A0-B4 within +-2 dB/s on partials 1-6 except C4-B4 partials 4-6 (+3.7; start up to +8.4);
  the treble's upper partials decay too slowly: C5-B5 partials 4-16 +4 to +19 dB/s, C6 up partials 2-6 +9 to +31.
- **late decay** (1.5-5 s): within +-2.5 dB/s up to B5; C6 up +5 to +6.
- **beats** (RMS fluctuation of each partial's level, 0.3-4 s): shallower than Pianoteq's from C2 to B5 on partials
  2-16, by 0.2-1.8 dB (C4-B4 1.4-1.6 on every group); the fit barely moved them. On partials 4-8 Pianoteq 1.5 / 3.3 / 3.7 dB (C2 / C3 / C4 octaves),
  the model 0.15 / 1.8 / 2.2. The rates agree where the readout resolves them (>= ~0.3 Hz).
- **attack** (bands at 0-40 ms re 60-200 ms): C6 up +15 dB at 2-8 kHz (the knock), A0-B1 +3 dB at 250 Hz-1 kHz, else
  within +-4 dB.
- **noise between the partials** (0.05-0.4 s): within +-1.5 dB except A0-B1 +2.6 and C5-B5 +4 dB at 4-8 kHz.
- **loudness** (0.05-0.4 s): within +-2.5 dB everywhere. Its spread across strikes: Pianoteq 0.1-0.4 dB, the model
  0.8-2.1 dB (the per-strike variation is still set from MAESTRO's Disklavier).

Fast against slow: the fast, local errors left are the treble's knock and some colour (the treble's upper partials
dark); the slow, narrowband ones are the beats (half as deep in the middle registers) and the treble's upper partials'
early decay. Both kinds are there, so the network needs both kinds of layer (section 1). Whether the engine could
reach the slow ones with its own parameters (the unisons' detunings and evenness exist and were free) was not tested:
the score barely moves beats, and measuring the detunings directly (as the frequencies) was in the plan and not done.

Listening (`samples/pianoteq_ab/`, loudness matched): `notes_*` (C1-C7 at 30 / 70 / 112) and `demo_*` through Pianoteq,
the VST as it was (`engine`, hall 0) and the fitted model (`fit1`, Python render, variation on);
`heldout_ab_start.wav` / `heldout_ab_fit1.wav`: Pianoteq's take then the model, C1-C8 at the held-out velocities.

## 6. Before step 2: the unison on the long notes

`scripts/pianoteq_unison.py` (`runs/pianoteq/unison/`): over 1-21 s of the `long` set (MIDI 21-72) each partial's
spectrum resolves ~0.05 Hz, so the unison's components show as separate peaks. The spacing of the two strongest (the
main beat rate) agrees within ~30 %, either sign (e.g. MIDI 48-59 partials 1-2: Pianoteq 0.28 Hz, fit1 0.20; 36-47:
0.16 / 0.14). Their level difference does not: MIDI 60-72 partials 1-2 Pianoteq 2.1 dB, fit1 9.4; 48-59 6.3 / 12.8.
The model's shallower beats come from the balance of the unison's modes, not its detuning, so there was no detuning to
set; the balance is something the score does not see (fit1 did not move it).

## 7. Step 2, first check: networks on Pianoteq's music

Music set: `scripts/pianoteq_music.py` plays all of 2018's MIDI (93 pieces, 27.5 h, every split, pedals as recorded)
through Pianoteq with the note set's settings: `data/pianoteq/steinway_d_dry_music/` (6 GB, 18 min; onsets 2 ms
from the MIDI; the loudest peak -1.7 dBFS).

The networks (`runs/pianoteq/net1/`): the engine (fit1) frozen; the aware residual from scratch, inside the oscillator
bank (per note, per partial gain curves every 20 ms, per-note noise, onset corrections, 8 random inputs per note: the
slow part); and a new causal sample-rate network after the room, `pianonn/postnet.py` (config `postnet_channels`): 9
dilated causal convolutions, 32 channels, FiLM from the MIDI state one 5-ms frame late, input scaled by its causal
running level, zero-initialised output added to the engine's (37k multiply-adds per sample, 43 ms receptive field; the
neural source-filter idea with a Steinmetz & Reiss 2022 TCN as the filter; the fast part). The model's per-strike
spreads were cut to Pianoteq's size (its loudness varied 0.8-2.1 dB between draws, Pianoteq's 0.1-0.4; nearly all of
it was the unison's evenness draw, `strike_evenness` 0.3 -> 0.06). Composite energy score against Pianoteq, batch 4
(batch 8 ran out of memory on dense windows), 40 min, 3,329 steps; validation on 2018's validation pieces.

Held out, the score fell 0.686 (physics) -> 0.419 (with the networks), training pieces 0.798 -> 0.497. **Most of it
is spread, not closeness**: of the -0.268, -0.185 comes from the model's two draws moving apart (band self-distance
0.178 -> 0.320, partials 0.188 -> 0.331; the residual's random inputs) and -0.083 from the distances to Pianoteq
(level 0.133 -> 0.067, pooled partials 0.086 -> 0.069, pooled between 0.149 -> 0.124; read by read band 0.358 ->
0.347, partials 0.352 -> 0.363, onset 0.119 -> 0.131). Against a model whose centre is off, an energy score pays for
spread (it subtracts half the self-distance), and the networks took that.

On isolated notes (`runs/pianoteq/net1/eval/`, every 6th key, net vs fit1): loudness within +-2 dB (fit1 up to
-2.5); the C5 octave's upper partials less dark (-5.0 / -5.5 -> -2.8 / -1.5 dB) but C6 up now too bright (+3 to +5);
worse: the treble's knock (2-8 kHz at 0-40 ms, C6 up +15 -> +21 dB, C5 +3.6 -> +7.3), early decays in the middle
registers (by 2-4 dB/s), the noise between partials at 4-8 kHz in C5 (+4 -> +8 dB); beats no deeper.

So in this check the networks did not learn what the engine misses: the score on music barely sees it (the treble's
knock is rare and quiet in music), and what the energy score rewarded first was randomness. Listening:
`samples/pianoteq_net1/` (`excerpts_{pianoteq,physics,residual}.wav`: four 15-s validation excerpts in turn;
`notes_net.wav`, `demo_net.wav` against `samples/pianoteq_ab/*_pianoteq.wav`).

## 8. A learned critic instead of the hand-built score

The owner's decision after section 7: no more training on the hand-built score. The same networks (the aware residual
from scratch, `postnet`, the engine fit1 frozen) are trained against a critic, as the GAN vocoders are.

**The critic** (`pianonn/critic.py`): UnivNet's multi-resolution spectrogram critic (2-d convolutions over the
spectrogram; STFT 256 / 1024 / 4096, hops a quarter) on mid and side, magnitudes to the power 0.3, the whole band to
12 kHz (the October critic stopped at 8 kHz). It is **conditional on the MIDI** (Miyato & Koyama's projection: per
frame, the critic's features against an embedding of the MIDI state, i.e. per key the velocity while down, the strike
(velocity x exp(-age / 30 ms)) and the pedals); every resolution also has an unconditional per-cell output, as GAN-TTS
has both kinds. Conditional, it can judge a knock or a decay against what this key at this velocity should do, not
only against piano sound in general. 2.6 M parameters.

**The objective** (`pianonn/train_critic.py`): HiFi-GAN's least squares and feature matching (weight 2), without its
mel term. That term is a hand-built distance whose job in HiFi-GAN is a fast start from nothing; this generator
starts from the engine. As in GAN-TTS, the only judge is learned. The critic is primed on the engine's renders first
(500 steps, the networks at the identity). Each batch is two windows of Pianoteq's music and two of its isolated
notes (the training velocities): the music for what is played, the notes for every key, velocity and pedal state.
Windows of 1 s warm-up plus 2 s judged, as before.

**Can it see the engine?** Before training, the critic alone on the engine's renders (`scratch`, 2,257 steps, 32
held-out windows): held-out AUC 1.000 on music from 250 steps, 0.93-0.96 on single notes (some of whose windows are
late tails near silence).

**Judging the result without a hand-built score** (`scripts/critic_test.py`): a classifier two-sample test. For each
model a fresh critic (the same family, other resolutions: STFT 512 / 2048, another seed) is trained to tell the
model's windows from Pianoteq's on the same MIDI (256 music windows of training pieces, 256 notes of training
velocities) and judged on windows it never saw (96 music windows of validation pieces, 96 notes at the held-out
velocities 50 and 90): held-out AUC and loss at fixed steps. Every model meets the same windows, the same critic
initialisation and the same minibatch order. The isolated-note readings of section 5 are kept as diagnostics.

**The run** (`runs/pianoteq/gan1/`, 40 min, 3,777 steps of 4 windows, 0.55 s per step). The generator's loss sat near
its no-tell value right after priming (1.71; 1.5 when the critic cannot tell) and then rose steadily to 3.16, while
the training critic's held-out AUC stayed at 1.000 on music: the critic re-learned faster than the networks followed.

**Results.** The fresh-critic test said gan1 is far harder to catch than the engine (AUC at 100 / 300 / 700 / 1,500
steps, music: engine 1.000 / 1.000 / 1.000 / 1.000, net1 the same, gan1 0.611 / 0.803 / 1.000 / 1.000; notes: engine
0.975 / 0.979 / 0.981 / 0.985, net1 0.981 / 0.997 / 0.999 / 1.000, gan1 0.522 / 0.614 / 0.885 / 0.974). Everything
else says it got worse: on music the mid is 5-8 dB too quiet below 2 kHz (the engine within -2 to +3 dB); on the
held-out notes (`gan1/eval/`) loudness -4 to -7 dB from C3 up, the spectrum's shape scrambled (C2 octave fundamental
-11 dB, the treble's partials 7-10 +15 dB), early decays slower, the attack ratio (2-8 kHz at 0-40 ms re 60-200 ms) up
everywhere (C6 up +27 dB); beats unchanged. Listening: `samples/pianoteq_gan1/` (as net1's; holds the level loss).

### 8.1 Why training against the critic degraded the signal (measured, `scratch/pianoteq/critic_probe*.py`)

On held-out windows (32 music, 32-64 notes), with the critic at the end of priming (`primed`, the scratch run's,
2,257 steps on the engine) and gan1's final critic:

- **The first push was right.** The primed critic's main tell was the stereo side: Pianoteq's music scores 0.889, with
  its side cut 12 dB 0.105; the engine's side is 10-16 dB below Pianoteq's under 1 kHz. Its push on the engine in band
  coordinates (gains of mid and side per octave) points along the actual gap: cosine +0.48 music, +0.35 notes, the
  sign right in 89 % / 78 % of the 18 bands. gan1 took that tell away (side -3 to -7 dB) and scores as Pianoteq under
  the primed critic (0.887 vs 0.889; notes G loss 1.05 vs Pianoteq's own 0.93).
- **The postnet did it, and the mid fell with it**: gan1 with the postnet switched off has the engine's side and a
  mid within -2 to +3 dB (+6 at 4-8 kHz from the residual); with it, side +10 dB and mid -5 to -8 dB.
- **Nothing resisted the fall: the critics are nearly blind to level.** Over -12 to +6 dB of overall gain every
  critic's score moves by 0.02-0.09, against separations of 0.3-0.75 between Pianoteq and a model; a fresh critic
  needed ~700 steps to tell Pianoteq from Pianoteq at -6 dB at AUC 0.9 on music (0.64 on notes; at 100 steps 0.67 /
  0.56, about gan1's). And quieter is rewarded: for vanishing input the critics output 0.46 (digital silence) to 0.58
  (Pianoteq at -60 dB), above every model's score (0.14-0.43), so turning a window the critic calls fake down raises its
  score (gan1 under the final critic: music 0.285 -> 0.312 at -12 dB, notes 0.338 -> 0.381; one exception, the engine
  under the final critic on music).
- **The critics do not see the attack's 2-8 kHz either**: +-10 to +20 dB on 2-8 kHz in the 40 ms after the onset moves
  every critic's score by <= 0.004. (Its absolute energy is within -3 to +4 dB of Pianoteq's in gan1, so the eval's
  attack ratio of +27 dB comes from the 60-200 ms part, not an added knock; not reconciled further.)
- **By the end the push is unrelated to the gap**: the final critic's push on gan1 has cosine -0.09 (music) / +0.06
  (notes) with the band gap, the sign right in 44 % of bands; it pushes the mid at 125-500 Hz further down where gan1
  is 5-8 dB low. Feature matching pushes the same way (-0.10): it anchors only what the critic's features encode.
- **What the losses should read**: a second Pianoteq take of the same strike gives the floor (final critic, notes):
  G loss 1.19 (Pianoteq itself 1.18), feature matching 0.07. gan1 2.89 and 0.65; the engine 2.33 and 0.69.

So: the critic constrains only what it currently uses to tell the two apart. It had one strong tell (the side), the
networks removed it, and the level fell 5-8 dB on the way with no force against it, since the critic barely sees
level and scores quieter fakes higher. After that the critic kept finding new tells faster than the networks
followed, and its push no longer related to the gap. The fresh-critic test shares the family's blind spots (its early
AUC measures how fast the easiest tell is found), so it is no judge on its own. I had not checked the critic against
known changes before using it (the rule for every measure here); the checks above are that check, late. Untested:
what else it is blind to (decays, beats).

## 9. The spectral term without averaging, next to the critic (2026-11-12)

The literature (a Sonnet agent, 18 papers read in full: `scratch/reports/critic_realism.md`): no system trusts the
critic alone. A spectral reconstruction term is kept throughout (HiFi-GAN without its mel term: MOS 3.25 against
4.10), several critics with different views are used, the critic is held back (delayed, pretrained generator, slower
updates, gradient balancing), and success is judged by listening and targeted probes, not by the critic's loss. A
vocoder's target is fixed; ours varies from take to take, which is where a plain spectral term goes wrong.

**What a paired term does to take variation.** E d(X, Y) against a random take Y is lowest with every draw at the
takes' per-cell centre (the median for L1), whether or not the model is random: it removes whatever varies between
takes. How much that is (`scratch/pianoteq/take_floor.py`; main set, every 4th key, velocities 30 / 70 / 112, 3 takes;
mean |a - b| dB, mid, 0-4 s):

| view | take vs take | engine vs take | engine draw vs draw |
|---|---|---|---|
| 1/3-octave bands, 11 ms frames | 0.5-1.9 | 2.1-4.2 | 0.5-1.1 |
| 1/3-octave bands, 0.5-s blocks | 0.4-1.6 | 3.2-4.1 | 0.5-1.0 |
| partials (STFT 4096) | 0.07-0.54 | 0.6-2.1 | 0.2-0.4 |
| fluctuation spectrum per band | 3.4-5.9 | 10-12 | 2.0-4.7 |

(ranges over registers A0-B2, C3-B4, C5-C8). Pianoteq varies broadly, not only in beat phase: in the middle register
two takes differ by half as much as the engine differs from them, even over 0.5 s.

**The energy score, checked on Pianoteq's own takes before training** (`scratch/pianoteq/score_check.py`; one take the
target, the other two the draws, known changes applied in the 1/3-octave view): the true takes score best, collapsed
draws +0.568 worse in 66 of 66 strikes (SE 0.044); a level shift of 0.5 / 1 / 2 dB costs +0.29 / +0.64 / +1.43 (strike
sd 0.35). Off by s dB, the score's optimum adds about s dB of random per-band spread, which buys back about a third
of the penalty (2 dB off: 1.43 -> 0.92 at 2 dB spread), while fixing the shift wins everything back. So spread grows
only where the networks cannot fix an error; watched during training by the model's draw spread against Pianoteq's
take spread on held-out notes.

**Built** (`pianonn/spectral_es.py`, `train_critic.py --es-weight --balance`): the energy score on band levels (dB) of
mid and side at STFT 256 / 1024 (1/3 octave) and 4096 (1/12 octave), floored 80 dB below the reference window's
maximum; the second draw rendered without gradient, so the gradient is d(X, Y) - d(X, X') (coefficient 1, since
E d(X, X') is symmetric; `tests/test_spectral_es.py`: with 1 the gradient on spread is zero at the reference's spread,
widening below it and narrowing above; with 1/2 it would narrow the spread everywhere (composite.py's energy score
already uses 1 in its gradient, 1/2 only in its value): on a toy, -0.024 / -0.001 / +0.052 at 1 / 2 / 4 dB against a true 2, vs +0.037 / +0.117 / +0.168). The
three terms (energy score, adversarial, feature matching) are balanced as in EnCodec: each one's gradient on the
output scaled by its running norm, shares 2 : 1 : 1 (unbalanced, the energy score's gradient is ~5,000x the
critic's). Each validation logs the music's level per octave against Pianoteq and the spread monitor
(`train_critic.SpreadMonitor`).

**First runs.** `runs/pianoteq/es1/` (shares 2 : 1 : 1, 40 min, 3,644 steps): the music's mid fell to -5 to -11 dB
re Pianoteq below 2 kHz by step 1,500, the held-out notes' distance to the takes rose (bass / middle / treble 4.1 /
3.3 / 1.6 -> 6.1 / 5.4 / 2.5 dB), the draw spread above the takes' in the middle register at the end (2.6 vs 1.9).
The control `runs/pianoteq/es_only/` (the energy score alone, the critic training beside it with weight 0, 15 min):
the score fell on the training windows (8.4 -> 6.6), the gradients of the score and of the critic were orthogonal
(cosine +0.01 to +0.03 throughout), and still the held-out notes' distance rose (-> 5.1 / 4.8 / 2.1) and the music's
mid fell 3-6 dB at 1-4 kHz. Split (`scratch/pianoteq/es_where.py`, every 6th key, 3 takes against 2 draws, 0-4 s;
energy score start -> end): held-out and training velocities moved alike (no generalisation gap); the side improved
(-2.0 to -2.6 in A0-B4, -0.5 above), the mid got worse (+0.5 to +0.9), the total fell (-1.06 / -0.53 / -0.02). The
score traded mid for side: it weighs a dB of side like a dB of mid (my choice of the view), though the side is 10-20 dB
quieter. Why the networks could not raise the side without lowering the mid is not known.

## 10. The audit, acted on (2026-11-12)

After section 9 the owner asked for every part to be checked against published practice (the audit table is in the
session; the literature is `scratch/reports/critic_realism.md` and `scratch/reports/encodec_hifigan_details.md`).
Also corrected: composite.py's energy score already had the right gradient (coefficient 1; section 9 now says so).

**The spectral term's battery** (`scripts/judge_check.py`, `runs/judges/es*`): known changes to Pianoteq's takes
(66 strikes): every view sees every change in 98-100 % of strikes, with like weighting in every view (decay 3 dB/s ~3-4
strike-sd, side -3 dB 0.6-1.0, level -1 dB ~0.3, shelf / attack / beat 0.05-0.26); only faint noise separates them
(dB with an 80 dB floor and power 0.3: 6-7 sd; a 50 dB floor or linear amplitude: none). The first push on the engine:
mid/side gives the side 79 % of it on music (the trade of section 9, visible at step 0); left/right 15 %. Kept:
left/right, dB, 80 dB floor (closest to the published log-mel L1). Nothing in it sees attacks.

**Phase A** (the spectral term alone, validation every 150 steps, stop rules: two validations in a row with the
held-out notes 0.1 dB further from the takes or the music's mid 1 dB further off): `runs/pianoteq/phaseA/` (both
networks) stopped at step 300: the music better, the notes worse (2.99 -> 4.10 dB). `scratch/pianoteq/phaseA_diag.py`:
the residual raised the notes' loud cells by 5-7 dB and the postnet pulled them back (the two networks fight over
level; their cancellation misses in the treble, -7 to -10 dB), and the postnet adds +15 dB in the quietest cells of
every attack (its causal level normalisation, my addition, lags the onset by a frame: suspected, not checked).
`runs/pianoteq/phaseA_res/` (the residual alone) stopped at step 600: music mid 1.62 -> 0.89 dB off; the held-out
notes by the term's own view moved by -0.08 to +0.10, by the monitor's view (mid, 1/3 octave) +0.2 to +0.35 in the
bass and middle: the stop rule fired on a judge that disagrees with the term. The residual cannot reach the stereo,
the unisons' balance or most of the treble's decay (its outputs, bounded, act on the engine's partials before the
room), so this model cannot close several measured gaps whatever the objective.

**The published critics** (`pianonn/critics_pub.py`: EnCodec's multi-scale STFT critic and HiFi-GAN's period critic, as
their code defines them; `scripts/critic_battery.py`: a fresh critic per known change, 500 steps, trained on velocities
30 / 70 / 112, held-out AUC on 50 / 90; `runs/judges/critics*`): at audible sizes both fail every change tried
(STFT: level -1 dB 0.54, shelf 0.52, side 0.60, attack 0.54, decay 0.57, beat 0.52, noise -50 dB 0.50; period: level
0.54, shelf 0.52, side 0.54; the rest not run). Sanity sizes: STFT -10 dB 0.80, noise -20 dB 0.90; period -10 dB 0.83,
noise -20 dB 0.52 (loss at chance). They learn, slowly and weakly; within 500 steps they see 10-20 dB changes, not
audible-size ones. (The battery's "null" condition was empty by construction: both pools held the same takes.)

**Architecture.** The networks trained so far were carried over from step 2 without asking whether they meet the
owner's condition (learning beyond the engine's parameters); they do not. A literature pass on architectures (5
Sonnet note sets, `scratch/reports/Learned instrument synthesis architectures.md`): no published learned piano is
causal, CPU-real-time and good by ear; offline models are heard, Piano-SSM is causal and fast but unheard (its samples
page is gone). Owner (2026-11-12): the player need not be a hybrid; good and real time on a CPU is enough.

## 11. Feasibility: a causal per-sample recurrence on Pianoteq's notes (2026-11-12)

`pianonn/ssm.py`: Piano-SSM as its paper describes it (diagonal complex state-space layers 88 -> 88 -> 64 -> 40 -> 20,
a linear layer to stereo, state size 128, 137k parameters; zero-order hold of a piano roll of velocity while down;
the paper's SMML loss), plus two changes, each for a measured fault: (1) the paper's initialisation leaves every
state with a decay time under 83 ms (median 8 ms; after 5 min of training 0.8 % of states ring past 0.5 s), so the
notes died after the attack (loud cells -27 to -43 dB after 0.1 s); `init="piano"` parametrises decay and frequency
separately (S4D / LRU) with the LRU's input normalisation, initialised over the piano's ranges (decay times 10 ms - 20
s, frequencies 20 Hz - 11 kHz); (2) each layer starts at its equilibrium for its first input (long silence), which
removed a start-up transient (+36 to +41 dB before the onset). Causal to float32 rounding (-111 dB).
`scripts/ssm_notes.py`: main-set strikes, 50 ms before the note-on, 3 s; judged by the energy score's view (left /
right band levels, dB) against Pianoteq's takes to each other.

- Overfit, 4 strikes (`runs/ssm/overfit4_15min/`, lr 1e-3, 15 min, 3,808 steps): 18.0 -> 3.6 dB; the loudest cells
  after 0.1 s within +-0.3 dB, quieter partials -2 to -6 dB, the attack -3 to -7 dB, still improving. The architecture
  can fit notes.
- The octave C4-B4 (`runs/ssm/octave1/`, 360 training strikes, velocities 50 and 90 held out, 20 min, 2,698 steps of
  8): 19.4 -> 6.6 dB on the held-out velocities (takes to each other 1.73); held-out and training velocities read
  alike (no generalisation gap); the body of every note 8.5-12.5 dB too quiet, quieter partials 11-13 dB, and one
  gain per note closes little (6.63 -> 6.37 dB): underfit in shape, not level, and still improving.
Listening: `runs/ssm/overfit4_15min/model_then_pianoteq.wav`, `runs/ssm/octave1/model_then_pianoteq.wav` (each held-out
note: the model, then Pianoteq).
- Owner by ear: the octave model sounds detuned, "like an old prepared piano". Measured (`scratch/ssm/tuning.py`,
  velocity 90, 0.35-2.35 s): of Pianoteq's 10 strongest peaks per note, the model's nearest strongest peak within
  +-60 cents sits a median 35 cents off (per note 27-45; the maximum hits the search's 60, i.e. often nothing near),
  11-29 dB too quiet; 1-96 % (median 21 %) of the model's energy lies more than 30 cents from every Pianoteq partial
  (another Pianoteq take: 0 %). The loss (the paper's SMML: a 1-s STFT L1 and a 46-ms mel term) gives a partial's
  frequency almost no gradient unless model and target peaks already overlap, and its mel bands (tens of Hz wide) do
  not see 30 cents; the learned eigenvalues and the tanh between layers put energy in the right mel bands at the
  wrong frequencies. The working systems in the literature fix frequencies from physics (docs 10, the architecture
  report).

## 12. The oscillator-bank language's ceiling on single notes (2026-11-12)

Question: can "a damped oscillator at every measured partial, its envelope changing no faster than 4 Hz, plus
band-shaped noise" make Pianoteq's single notes, at its best (before any network has to learn it)?
`scripts/ceiling_trials.py`: per note (A0, C2, C4, C6, C8; velocity 70, take 0, 4 s) the take's least-squares
projection onto the language: per partial, demodulate at the measured frequency (B and tuning from
`runs/pianoteq/measure/mined.json`; every partial to 11.5 kHz, 98-110 in the bass), remove the fitted decay, low-pass
after the note-on (mirrored there, nothing before it), restore; partials fitted jointly by backfitting (4 passes).
V1 tonal; V2 V1 + white noise given the residual's 1/3-octave band levels per frame (1024 / 256) from the note-on;
V3 V2 with the take itself for the first 50 ms (the best case of a transient generator). Blind A/B trials against the
take, with a take-vs-take calibration per note; 20 trials, the order and the A/B side shuffled (key in
`samples/ceiling/key.json`, local).

Tonal part re the take (mine): A0 -0.1 dB, C2 -0.2, C4 -0.5, C6 -0.9, C8 -11.2; residual after 50 ms -21.3, -20.0,
-18.9, -15.5, -8.6 dB. At C8, 86 % of the left-over lies between the predicted partials: the C8 partial list (B
extrapolated along the Rigaud curve, unmeasured) is the likely fault, to be looked into.

The first round (seed 1) was invalid, and the owner heard it: "weird high-pitched noise (like old tape) throughout,
very wrong attack". Two build errors, measured afterwards: the band index skipped bins, so the noise above 6 kHz was
~80 dB off; and the per-partial low-pass smeared each onset both ways (tonal energy -8 to -15 dB before the note-on,
the first 100 ms 4-7 dB weak). Fixed (every bin in a band; the onset-respecting low-pass and joint fitting; noise and V3
gated at the note-on) and checked before listening: on a note made in the language the tonal error is -47 dB (C4) and
-39 dB (A0), nothing before the onset, the high band at the take's level; on the trial files nothing before the onset
beyond the take's own lead-in, above 6 kHz within -0.3 to +1.7 dB of the take (V1 at C8 +3.5). Rebuilt with a new
order (seed 29).

Owner by ear (round 2, no per-trial answers): "they actually sound pretty good, easier to tell apart in the higher
notes but in general nice". So the language, at its best, makes low and middle single notes that sound close to
Pianoteq; the top is weaker, matching the numbers above. Not shown: that a network can learn these envelopes from MIDI,
how much of it the noise and the first 50 ms carry (the V1/V2/V3 split needs per-trial answers), music, pedal,
sympathetic resonance, or the CPU cost of ~100 oscillators per bass note.

## 13. Route 2's second half: a causal learned vocoder over the bank (2026-11-12)

Why (owner, read in the literature: `docs/literature_losses.md`, `scratch/reports/causal_vocoder_cpu_cost.md`): the
working MIDI-to-audio systems do not design a loss on raw audio: either a likelihood over samples (WaveNet) or a
representation plus a learned vocoder (NII: mel + HiFi-GAN / NSF, MOS 3.58-3.80 vs 3.98 natural), where the vocoder,
given the take's own representation, is nearly one-to-one. Section 12's fixed bank cannot make what its language
leaves out (C8, the attack); a learned vocoder fed the bank's sines can. The owner's latency limit: 2-3 ms, so no
lookahead (speech vocoders use 10-12.5 ms; MS-Wavehax's zero-lookahead gap appeared in analysis-synthesis, not when the
frames were predicted; ours are predicted from MIDI).

Known-answer test: can the vocoder reproduce each take from that take's own coordinates?
- `pianonn/analysis.py`: the projection of section 12 on the GPU (float32, 4 Jacobi passes; vs the numpy version
  -64 to -89 dB of the residual at A0, C4, C8) and ERB-band levels (36 bands 20 Hz - 11.5 kHz, power-complementary
  filters, analytic envelopes, 2.5 ms frames). `scripts/vocoder_cache.py`: every main-set take, 4.05 s
  (`data/pianoteq/vocoder_cache`, 5.7 GB, 9 min).
- `pianonn/vocoder.py`: inputs the bank's render V1 and white noise (stereo, sample rate), conditioning per 2.5 ms frame
  (the leftover's band levels, key embedding, velocity, time since the note-on); 10 gated causal dilated conv layers,
  32 channels, receptive field 2047 samples; output V1 + a learned part, all scaled by 1 / V1's peak frame RMS.
  197k parameters, 85k MAC per sample (2.0 GMAC/s at 24 kHz); one CPU thread in PyTorch on whole clips (not
  streaming) RTF 0.07. Latency one block, 60 samples (2.5 ms). Causal (test).
- Loss: the energy score with two draws, d = multi-resolution STFT distance (64-2048 points; L1 magnitudes + L1 log10
  magnitudes). Proper (test: the true spread scores best).
- `scripts/vocoder_train.py`: velocities 50 and 90 held out; 0.5 s crops (half holding the note-on) after a
  receptive-field warm-up; validation on onset and body crops against V1 alone and V1 + white noise given the band
  levels (the non-learned version); stop rules (worse than V1 twice, a plateau of 5 validations); the best model kept;
  blind A/B trials vs the take, with take-vs-take calibration.

Runs (25 min, ~10.6k steps of 16 x 2 draws, 0.14 s/step):
- `runs/vocoder/v1`: held-out score 0.117 (V1) -> 0.049; onset 0.138 -> 0.068 (band-noise version 0.082), body
  0.097 -> 0.030 (0.051). Its trials (not heard) had hiss: -42 to -53 dB before the onset (the take -61 to -91). Cause:
  the log term's floor sat 70 dB below the loudest *bin*; hiss spreads over every bin, so audible hiss (-50 dB) lands
  ~75 dB below a partial's bin and cost nothing (measured: hiss at -50 dB added about the takes' own distance, at -60
  dB a twentieth of it). Fix: the floor is the per-bin level of white noise 70 dB below the strike's reference level;
  then hiss at -50 / -60 / -70 / -80 dB costs 10-100x / 5-40x / ~1x / ~0 the takes' distance.
- `runs/vocoder/v2` (the fixed floor): 0.171 (V1) -> 0.082 (best, at the end; still improving slowly).
- Two faults in my trial rendering, found before listening: 16-bit PCM files (a quiet note's peak ~0.03, so its floor
  only ~60 dB down; the model's pre-onset "hiss" at C8 was +-1 LSB) and no warm-up (the network started cold at the
  file's first sample, i.e. in the 50 ms before the note-on). Fixed: float files, a receptive field of silence first.
  The ceiling trials (section 12) were 16-bit too.
- v2 trials re-rendered (seed 7), measured on the floats (dB re the loudest 50 ms; model vs take): before the onset
  -60 to -75 vs -106 to -260 (a faint hiss; in the player it would sound in silence: needs scored silence in training);
  C8 tails -79 to -86 vs -116 to -125; level within 1 dB at A0-C6, C8 -2 to -4 dB; first 50 ms -0.4 to -4 dB; in the
  first second C6 below 500 Hz (the knock) -7 to -8 dB, C2 v50 above 2 kHz -7 to -8 dB, A0 -3 to -5 dB.
- Owner by ear (v2 trials 1-5, blind): C2 v50 "pretty good", C6 v90 "thin", C4 v50 "lacks attack as if cut off",
  take vs take "both Pianoteq" (right), A0 v90 "less realistic": the same notes the measures above flagged.
- Capacity check `runs/vocoder/overfit6` (train = validate = take 0 of A0:90, C2:50, C4:50, C6:90, C8:50, C4:90; lr 5e-4,
  20 min, 9,956 steps; score 0.184 -> 0.071). Gaps of the best model re the take (bank alone -> trained): first 50 ms
  unchanged at A0-C6 (-0.3 to -3.1 dB), C8 -13.2 -> -4.9; C6 below 500 Hz -24.5 -> -4.7; A0 2-6 kHz -6.6 -> -2.6, but
  C2 v50 2-6 / > 6 kHz -7.5 / -8.0 -> -8.0 / -8.7. Not undertraining, then; capacity or the loss.
- Does the loss see those gaps (`scratch/gap_seen.py`: the gap applied to the take itself, the loss's distance on a 0.5 s
  onset crop, against two takes' own distance)? -2 dB on the first 50 ms costs 0.4-0.9x the takes' distance, -6 dB
  0.8-1.5x; -8 dB above 2 kHz over 0.05-1 s 1.2-2.1x (at C2 v50 only 10 % of those bins are above the log floor). So
  changes of the size the owner heard cost about as much as the difference between two takes, which the owner could not
  hear. The overfit run cannot separate capacity from the loss until the loss sees these changes.

## 14. A loss calibrated on what the owner hears (2026-11-12)

The question (owner): what is a good loss here, is there precedent? Literature (Sonnet agent, neutral brief:
`scratch/reports/perceptual_losses.md`): spectral losses are justified by system-level MOS gains, never by a measured
match to audibility; GAN-trained codecs show loss and listeners disagreeing (EnCodec: ViSQOL 4.22-4.35 while MUSHRA
60.7-79.0); the only threshold-calibrated losses are DPAM / CDPAM (55k listener pairs, speech only); an auditory
filterbank of >= 10 channels matched deep-feature losses (Saddler et al.); nothing checks struck-note onsets; nothing
calibrates against two recordings of the same thing.

The battery (`scratch/loss_anchors.py`, `norm_battery.py`, `l2_battery.py`): per note, each distance in units of two
Pianoteq takes' own distance (inaudible: the owner heard take vs take as "both Pianoteq"), for the v2 renders the
owner told apart (A0 v90, C4 v50, C6 v90), C2 v50 ("pretty good") and known changes applied to the take.
- The training loss so far (multi-resolution STFT): the heard renders 0.4-1.25x the takes' distance, i.e. *below*
  inaudible differences; -2 to -3 dB on the attack 0.04-0.2x. ERB-band dB, loudness and onset-emphasis variants: the
  same (heard 0.2-0.5x at A0 and C4 v50).
- Why (`scratch/where_dist.py`): per frame, the model's error is 2-10x the takes' in the first 300 ms (8-9 dB per band
  in the first 10 ms) and before the onset, but at or below it after 0.3 s, where the takes differ by beating; a mean over
  a note lets the long, inaudibly-varying part outweigh the short audible one.
- Mine (no precedent found): each band-frame difference divided by the takes' own spread there (three takes, smoothed
  over 5 frames, floor 0.5 dB; `scripts/vocoder_sigma.py`), i.e. difference over "internal noise" in detection terms.
  Pooled with an L4 mean over frames: heard renders 6-10x, take pairs ~1x, attack -3 dB 1.6-4.5x. But L4 pooling is not
  of negative type: in training the energy score rewarded random draws (spread 5.4 vs distance 4.7 at step 2,000; hiss
  -46 to -59 dB and +10 dB treble noise grew) - my properness test (noise at different gains) was too narrow to see it.
  Replaced by the Euclidean norm over all band-frame differences (proper; added zero-mean hiss now costs monotonically
  more, `scratch/aud_proper2.py`): heard renders 2.4 / 3.1 / 10.7x, "pretty good" 1.6x, takes 1x; small attack changes
  0.5-1.0x, the knock -6 dB 1.4-2.6x, hiss -60 dB 1.8-9x.
- Six-take run with it (`runs/vocoder/overfit6_aud`, 12 min, 4,592 steps; the same takes as overfit6). Gaps re the take,
  bank alone -> MR-STFT loss (overfit6) -> this loss: C6 below 500 Hz -24.5 -> -4.7 -> -2.2 dB; A0 2-6 kHz -6.6 ->
  -2.6 -> -2.9; C2 v50 2-6 / > 6 kHz -7.5 / -8.0 -> -8.0 / -8.7 -> -3.3 / -6.7; C8 first 50 ms -13.2 -> -4.9 -> -7.5;
  the first 50 ms at A0-C6 unchanged under both (-0.3 to -2.7). But hiss before the onset -22 to -60 dB (MR-STFT
  -49 to -78), and the two draws differ from each other almost as much as from the take (spread 5.6 vs distance 6.3).
- Why (`scratch/pre_diag.py`): the model's error is ~5 spread-units per band-frame before the onset and ~5 after it.
  Pianoteq's takes agree almost exactly in many band-frames, noise included (its noise looks repeatable), so the spread
  there is ~0 and the loss asks for that exact noise realisation, which no model can make from band levels; with every
  band-frame "wrong" by the same amount, silence is not charged more than anything else, and the energy score leans on
  spread. The battery lacked the anchor that exposes this: the same band levels with a fresh noise realisation (very
  likely inaudible). Next: add that anchor and set the scale so it costs about one takes' distance (a floor on the spread
  per band from the noise's own frame-to-frame fluctuation, or longer integration in noise-like bands as auditory
  models do), keep the Euclidean form, re-check properness on a crop with silence, then the six-take run again.
- Rating test (`samples/rating1`, key with each loss's score in `key.json`; built by `scratch/rating_pool.py`,
  `rating_write.py`): 12 pairs, A = take 0, B rated 0 (can't tell) to 3 (very different), picked where the losses
  disagree. Owner (who calls it "a very rough guide"): both hidden take pairs 1; 0 for C2 v50 above 2 kHz -8 dB, C4 v50
  hiss -60 dB, A0 v90 onset 2 ms late, C2 v50 bank alone; 0.5 C4 v50 attack 0-10 ms -3 dB; 1 for C4 v90 bank alone, C4
  v90 overfit-aud render, C2 v50 bank + band noise, C6 v90 knock -6 dB; 2 only for the C6 v90 v2 render. Spearman with
  the ratings (n = 12): MR-STFT (v1 floor) +0.40 (p 0.20), MR-STFT (v2 floor) -0.02 (p 0.96), band dB mean +0.48
  (p 0.12), take-normalised +0.35 (p 0.26). So my "roughly backwards" claim is not borne out: no loss agrees or
  disagrees measurably with this listening; most changes were rated at or below a second take; the bank alone at C2
  v50 and C4 v90 was rated as close as a second take, and the one clear miss is the vocoder's C6.

## 15. The evaluation instrument, on music (2026-11-13)

After a strategy review (owner: decisions kept resting on single tests with flawed instruments): one instrument, built
once, on music, separate from any training loss (`pianonn/bench.py`, `scripts/bench_build.py`, `scripts/bench_score.py`).
- Excerpts: 12 x 8 s from the music set's 10 test pieces, picked by farthest-point sampling on pedal share, mean pitch,
  onsets/s, velocity, repeated notes and polyphony (pedal 0-1.0, pitch 35-76, 0.5-28 onsets/s, velocity 12-88); each with
  4 s of MIDI context before it. The test pieces rendered a second time (`data/pianoteq/steinway_d_dry_music_take2`,
  141 s): Pianoteq varies every strike (waveform difference -7 to -31 dB, level within 0.2 dB).
- Frames labelled from the MIDI: onset (0-50 ms after a note-on), sustain (pedal down / up), release (0-300 ms after a
  note stops sounding, pedal included), silence. Per facet and range (< 0.5, 0.5-2, 2-6, > 6 kHz): mean |difference| of
  ERB-band levels (36 bands, 2.5 ms frames; only where either signal is 3 dB above a floor 70 dB under the loudest frame),
  plus a fine onset view (64-point STFT). `--smooth 40`: levels power-averaged over 100 ms first (the coarse view:
  balance and envelopes, without beating and texture).
- Reading it: Pianoteq against itself is 0.2-0.6 dB fine, 0.1-0.8 dB coarse - a floor of sameness, not a threshold of
  hearing (a -1 dB level change reads ~1 dB, i.e. 3x that floor). Known changes for scale: -1 dB level ~1 dB; -3 dB above
  2 kHz 2-2.6 dB in those ranges; onsets -3 dB 2.9 dB in the onset facet; hiss at -60 dB 2.5-3.5 dB above 6 kHz only.
- The bank family's current model on music: the physical engine fitted to Pianoteq's notes (`runs/pianoteq/fit1`,
  `scripts/bench_render_engine.py`): overall level -0.7 to +2.9 dB; fine 3.9-6.4 dB in every facet; coarse 3.1-6.0 dB
  (onset 3.1-3.7, sustain pedal down 3.6-4.9, pedal up 2.7-6.0, release 3.4-4.0), level-matching changes nothing. On
  music it is off in balance and envelopes by more than a -3 dB shelf, everywhere.

## 16. Music analysed into the bank's language: coverage on Pianoteq and on MAESTRO (2026-11-13)

Step 1 of the bank route agreed with the owner (fit the bank's parameters to music; targets for a MIDI -> parameters
predictor; a fine instrument), built so that it transfers to MAESTRO: run on Pianoteq's render and on MAESTRO's
recording of the same passages (the music set is MAESTRO 2018's MIDI), from the start.
- `pianonn/music_analysis.py`: the section 12 projection extended to every sounding note: per note (MIDI onset to the
  end of its sound, pedal included, + 1 s) and partial (measured tuning and B: Pianoteq's `runs/pianoteq/measure/mined.json`,
  MAESTRO 2018's `runs/measurements/mined_2018.json`, missing keys interpolated / Rigaud), an oscillator times a 4 Hz
  envelope, its decay undone while within 40 dB of its peak, a 2 ms rise at the note-on, a 30 ms fade at the span's end;
  notes refitted one after another, 3 passes.
- Known answer (`scratch/ma_known.py`): six isolated Pianoteq notes summed with overlaps (C4 against C5: 14 % of partials
  coincide): leftover -12.2 dB jointly vs -11.8 dB fitting each note alone; tonal energy within 0.15 dB.
- Faults found and fixed before reading the music numbers: a partial switched on in one sample clicks across the spectrum
  (the fit's loudest > 6 kHz moments fell exactly on note-ons; fixed by the 2 ms rise); undoing a decay past a partial's
  own floor (capped at each partial's 40 dB point). Not fixed: in dense music the fit still adds energy above 6 kHz
  where Pianoteq has almost none (55-70 dB below its low range; on the known mix and on a lone partial it does not);
  the tapers' spread is my guess, unverified. So partials are fitted up to 6 kHz and the > 6 kHz rows are not readable.
- `scripts/music_coverage.py` (`runs/music_analysis/v1`: per excerpt the signal and leftover as float WAVs): leftover
  re signal, median over the 12 excerpts (n), Pianoteq | MAESTRO, dB:

  | facet | < 0.5 kHz | 0.5-2 kHz | 2-6 kHz |
  |---|---|---|---|
  | onset (12) | -6.9 / -6.6 | -8.2 / -7.6 | -8.3 / -5.7 |
  | sustain, pedal down (10) | -11.9 / -9.9 | -13.3 / -9.9 | -9.3 / -5.5 |
  | sustain, pedal up (3) | -26.8 / -2.2 | -26.4 / -13.3 | -0.7 / -1.1 |
  | release (11) | -12.0 / -8.9 | -11.6 / -9.2 | -9.9 / -5.9 |
  | silence (1) | -1.9 / 0.0 | -3.5 / -0.4 | -11.6 / 0.2 |

  Whole excerpts: Pianoteq -5.8 to -17.5 dB (median -10.3), MAESTRO -1.7 to -11.1 (median -7.1); the four quietest,
  sparsest excerpts are where MAESTRO's leftover is largest (-1.7 to -4.8 against Pianoteq's -5.8 to -17.5).
- Coincidence: 77-99 % of the partials in the dense excerpts (23-50 % in the sparse ones) lie within 3 Hz of a partial of
  another sounding note. In music, per-note partial envelopes mostly cannot be told apart: the analysis gives sums per
  frequency, not per note.
- Not yet known: what MAESTRO's extra leftover is (the room's reverberation, the hall's noise floor in quiet passages, its
  tuning or B differing from the mined values, MIDI-to-audio timing), and whether the leftover is audible.
