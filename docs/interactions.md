# Context and interactions: what is known (2026-12-02)

Why this file: the direction (`docs/state.md`) takes each key's own content from single notes and leaves music for
context: everything that makes a note in music differ from the same note struck alone. That is the open problem, and
what the project knows about it was spread over seven files. This collects it. Labels: **run** (measured in this
project, with where), **read** (literature, with the confidence its source file gives), **mine** (reasoning, untested).
Docs removed from the tree are cited at the commit that still holds them: `git show 8dffca3:docs/from_music.md`.

## 1. What context covers

| effect | mechanism | linear? | what the MIDI fixes |
|---|---|---|---|
| open strings ring (sustain pedal, held keys, keys still sounding, the undamped top) | every string couples to the others through the bridge and soundboard | yes | which strings are open, at every moment |
| the struck note's own partials change when other strings are open | energy flows into a near-coincident open partial and back; sign and size set by the detuning and the coupling | yes | which strings are open; not the detunings (per key content) |
| re-strike of a ringing string | the blow adds to the ringing vibration at whatever phase it is in; plus the hammer-string contact | the superposition yes, the contact no | the strike time to ~4-6 ms, so the phase only in distribution |
| graded sustain (half pedal) | dampers touch the strings partly: damper-string interaction | no (amplitude limiting, read) | the pedal position (CC64, a sensor value, not damper height) |
| dampers landing, key release | felt meets a moving string; timing and rate per key | partly | note-off and pedal times |
| strike with the pedal down | the hammer's broadband knock sets every open string ringing at its own partials (the halo) | yes | pedal and strike |
| soft pedal (graded) | the action shifts: fewer strings struck, another felt region; the unstruck string is fed through the bridge | yes, given the blow | CC67 |
| sostenuto | latches the dampers of keys held when it goes down | - | CC66 and key states |
| noises: pedal, damper, release | mechanical | - | event times |
| shared body and hall | one linear path for every note | yes, additive | nothing to learn per context (not an interaction in a linear system, mine) |

The coupling is not a constant: it is the bridge's admittance at each string's frequency and attachment point, which
is modal below about 1.1-1.4 kHz and swings by +-10-15 dB (section 4). So "how much a strike on one key puts into
another" is a function of frequency and position, not a few numbers.

## 2. Measured on Pianoteq (run)

- **One open key, held silent, after another is struck** (`docs/grown_synth.md` 15.10; no pedal; 3 random states):
  the pair over the two notes alone summed, 0.7-2.7 s after the struck key's release: +33.6 dB (45 held, 57 struck),
  +35.9 (45, 64), +5.3 (46, 57, no simple relation), +27.3 (57, 69); with Pianoteq's Sympathetic Resonance
  (parameter 45) at 0, within 2 dB of nothing. The ring is 30-37 dB under the struck note and is made of the open
  key's own modes (projected on them it leaves -15 to -19 dB; on a neighbouring key's, nothing). A lone staccato
  note's own tail is 12 dB higher with the resonance on. n 3 pairs, no pedal.
- **The pedal changes a struck note's own partials, both ways** (`from_music.md` 2.2 fact 4 at 8dffca3; velocity
  80, pedal down against key held, 5 keys, 3 paired states): key 40 partial 1 +0.4, +1.5, +5.5, +9.1 dB at 0.1-0.5,
  0.5-1, 1-2, 2-4 s; key 48 partial 5 -1.2, -5.1, -5.6, +5.3. With the resonance at 0 the pedal changes nothing
  (within 0.3 dB over 2 s). An open string answers its driver with a fixed phase: one coupled system, not a sound on
  top.
- **Music shows the pedal's signature, at a fraction of its size** (`from_music.md` 2.2 fact 5 and 9.4 at 8dffca3):
  energy tables fitted from 93 pieces, pedal down minus up, against the lab's pedal minus plain: slope 0.46, r 0.55,
  sign right in 88 % of the cells where the lab reads 2 dB or more; with the resonance at 0, slope 0.01. From lag
  tables: r 0.53 (resonance off 0.14), slope 0.25. Both fits used crude pedal classes (a value of 64 a quarter second
  after the strike), not the pedal's position and the held keys.
- **Strikes meet at random phase** (`from_music.md` 2.1 fact 1 at 8dffca3; MIDI of 93 pieces): keys sharing a partial
  and struck within 50 ms are 16-21 ms apart (sd); their cross term's coherence is 0.00-0.07 above 80 Hz. On average a
  band's energy is the sum of the notes'; a single chord differs from that by up to 14 dB in a shared band.
- **Partials coincide densely**: in dense music 77-99 % of partials lie within 3 Hz of another note's
  (`docs/pianoteq.md` 16).
- **A passage over the sum of its notes**: 0.6 dB in level in the median, 1.9 and 2.9 dB on two excerpts
  (`docs/grown_synth.md` 14). Level readings cannot see the ring: 30 dB under the struck notes adds 0.004 dB (15.10).
- **What music leaves over single-note content**: with every key's modes given and every strike's amplitudes solved
  freely from the piece, the modal model leaves -15.4 to -20.6 dB of each piece outside the attacks; on single notes
  -28.5 dB (`docs/grown_synth.md` 15.8). Not broken down: context plus fit error (four of six fits stopped at their
  iteration cap).
- **Pianoteq's music has something a sum of its takes lacks, and it is not the sympathetic resonance**
  (`from_music.md` 9.3 at 8dffca3): fits on the render with the resonance at 0 fail the same way. Candidates, none
  tested: strike-to-strike variation, velocities between the recorded ones, a hammer on a ringing string, the dampers.
- **The soft pedal is graded**: it lowers Pianoteq's notes by 2.5-3.9 dB fully down, 0.7-1.6 dB half way; passages
  rendered without its messages are 0.8-4.2 dB louder where it is used (`docs/grown_synth.md` 14.3).

## 3. Measured on MAESTRO's recordings (run, October; the engine's note bench)

The owner's rule holds: MAESTRO notes that look isolated are not, so these are readings of events in music, not
sources of single-note content.
- **Re-strike against the phase of the ringing string** (`docs/physics_revamp.md` 13, 340 re-strikes, MIDI 36-84):
  the fundamental's change follows the phase, as superposition says, by up to +-5 dB (5.0 dB [4.1, 5.8]; null 1.2);
  the highs' change does not (0.27 dB). About 2 % of re-strikes are thin, bright blows (own fundamental low, highs
  +1 sd).
- **Soft pedal darkens**: partials 7-16 at 15-50 ms, re what velocity and pitch predict, -1.6 dB at CC 64-99 and
  -2.3 dB at 100-127 (n 40, 245; `docs/physics_revamp.md` 13).
- **A released note under a part-pressed pedal** (`docs/tone_measures.md` 16, E6; 2018): level drop 0.4-0.6 s after
  the note-off, by pedal CC: -18.2 dB (< 40), -17.0 (40-64), -5.3 (64-80), -5.1 (80-96), -4.6 (96-112), -5.1 (112+).
  The dampers are on up to CC ~64 and off from there; no partial dependence readable at these n.
- **The dampers' fall** (`docs/tone_measures.md` 6, the audit table, F1-F2): a -4.5 to -4.7 dB step, then the slope goes from -9...-15 to
  -31 dB/s (the room's).
- **The pedal halo between the partials** (E1; `docs/physics_revamp.md` 16): pedal down minus up, 100-400 ms:
  R2 +1.9, R3 0.0, R4 -2.1, R5 -1.4 dB (R2 from 7 pedal-up notes).
- **Beating**: the recordings' partial envelopes fluctuate 1.8-3.6 dB by register; every model so far half that
  (`docs/physics_revamp.md` 12.2). Per-key content, but it sets what coupling acts on.
- **The two channels differ more than any model's**: coherence 0.55-0.59 at 0.5-4 kHz, models +0.1 to +0.19 higher
  (`docs/physics_revamp.md` 13).
- **Timing and hall** (for any fit on MAESTRO): a strike's sound scatters against its MIDI time by 5.7-6.1 ms
  (lower, middle registers) and 3.3-4.3 ms (top), on a delay of about 7 ms at middle C and 15 ms in the bass
  (`docs/tone_measures.md` 16; `docs/likelihood.md` 8); hall T60 2.3 s at 250 Hz, 1.75 s at 1 kHz, 1.5 s at 4 kHz,
  direct-to-reverberant ratio not measured (`docs/tone_measures.md` 6 and 10, `docs/grown_synth.md` 11).

## 4. The literature (read)

From `docs/literature/` (the round-2 and follow-up files are sourced; the round-1 files are mostly from memory and
say so row by row).
- **Bridge coupling** (`body_dampers_pedals.md` 1b, standard): a string's bridge loss is
  alpha_bridge,n = 2 Z_s Re Y_b(f_n) f_1; only Re Y dissipates, Im Y shifts frequencies. Measured bridge mobility
  swings +-10-15 dB between resonances (`round2_sourced.md` 1d). Grand soundboard: first mode 60-62 Hz; a 2.9 m grand
  has 8 modes below 330 Hz (62, 90, 105, 127, 187, 222, 245, 325; Wogram); modal below about 1.1-1.4 kHz, diffuse
  above; loss factor about 2 %. A board mode near a partial shifts it (a C1 fundamental 8 cents off; Conklin) and a
  nodal line near a bass string gives a very long prompt decay.
- **The unison** (Weinreich 1977; `physics_revamp.md` 0-1, `round2_sourced.md` 2): one coupled system per key; below
  about 0.3 Hz of mistuning the strings lock (no beats; the aftersound level is set by the mistuning: -41 dB at
  0.06 Hz, -22 dB at 0.22 Hz); above, beats at the single-string decay. Damping one of two struck strings raises the
  level about 20 dB.
- **Sympathetic response** (`body_dampers_pedals.md` 5): a string mode's bandwidth is alpha/pi, 0.15-1 Hz, so only
  partials within about 1 Hz respond; coupled-mode theory gives a peak transfer g / (e alpha); typical coincidences
  land 25-40 dB under the struck partial (derived; the range also from memory: low confidence). The responding
  string rings at its prompt rate.
- **The sustain pedal on one grand** (Lehtonen et al. 2007; `tone_constituents_followup.md` 8, read): initial partial
  levels change by under 1 dB; the fundamental's T60 rises 40-65 % at C2-C4 (9.3 -> 14.8, 10.0 -> 14.3,
  10.3 -> 17.0 s); the non-partial signal is about 10 dB higher at C4 over 1-5 s, 5-30 dB higher in Bark bands 1-14
  (under 2.5 kHz); damping the played strings with the pedal held drops the energy 30-45 dB (the halo's level).
- **Part-pedalling** (Lehtonen et al. 2009; same file 8.7): three phases: free vibration, damper-string interaction
  (rapid decay, timbre changed by nonlinear amplitude limiting), free vibration at a lower rate.
- **Dampers** (Askenfelt; `round2_sourced.md` 1e): C4 forte staccato, the damper first touches about 18 ms after the
  finger leaves the key, bouncing for 40 ms; the decay then about 290-500 dB/s broadband. Which top keys are
  undamped (about E6-G6) is from memory.
- **Una corda** (`body_dampers_pedals.md` 6): on a trichord the struck pattern (1, 1, 0) gives the prompt sound
  -3.5 dB and an aftersound 0.71 of the prompt (derived); the unstruck string rises as power flows back from the
  board (read, qualitative).
- **Re-strike**: sampled pianos cannot reproduce it and simulation tools list it as missing (read); no measurement
  of what a new blow does to a ringing string was found (`tone_constituents_followup.md` 7).
- **Linearity**: the soundboard's linear response is at least 50 dB over its nonlinear part at normal levels; decay
  does not depend on blow force (`round2_sourced.md` 2, item 7). Only the hammer, the dampers and tension modulation
  are nonlinear.
- **Not found**: pedal, damper and release noise levels; duplex and aliquot levels (memory only).

## 5. Not known

- How much of the -15 to -21 dB that music leaves over single-note content (Pianoteq, 15.8) is context and how much
  is fit error.
- What Pianoteq's music has that a sum of its takes lacks, given it is not the resonance.
- The coupling as a function of frequency and bridge position, on any piano; on MAESTRO's Disklaviers, nothing.
- What half pedal does to a struck note's partials over time (only release drops are measured).
- Re-strike beyond the fundamental's phase dependence; a hammer meeting a moving string.
- Which share of context the MIDI predicts, and which only in distribution (re-strike phase, the halo's phases).
- The struck-note partial changes of section 2 on a real piano.
- Whether any of this is audible at its measured size: the ear's question, on a finished player.
