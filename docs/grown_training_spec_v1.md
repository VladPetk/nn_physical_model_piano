# Spec, version 1: what has to exist before training the grown synth from music

*2026-12-02. The first version, kept as it was written in the conversation. Superseded by
`docs/grown_training_spec_v2.md`, which says what changed and why. Proposed, not agreed; nothing here was built.*

---

**Aim (yours):** seed the synth with rough structure, train it on music by its own loss, offer many kinds of
component, and keep what the training rewards. Everything is tested on Pianoteq first, where the answer is known,
then on MAESTRO.

## 0. Fixed before anything runs

- **Training score:** how well the synth predicts held-out music. It is always quoted next to a plain short-memory
  predictor on the same audio, because that baseline alone takes most of the easy gain.
- **Known-answer check, Pianoteq only:** what the trained components leave of held-out isolated notes in their late
  part, at a low noise floor. Last night this tracked the music score (rank correlation 0.85). Reference points at
  key 57: bank 0.06, best of 23 random guesses 0.26, one frequency per partial about 2.
- **Alarm:** the free-running level over 6 s. A lower score has meant worse sound three times in this project.
- **Ear:** finished players only.
- **Runs:** every criterion is written down before its run. Check runs last about 30 minutes.

## 1. Which training form (everything else depends on this)

Two candidates:
- **A, the tracking predictor as built,** with the gradient taken through the gains instead of holding them fixed.
- **B, solve-then-score:** for given frequencies, solve every strike's amplitudes over a passage and score what is
  left. The solve exists for fixed frequencies (90 s for 141 s of music).

Test, same for both:
1. Synthetic notes with clusters of 4-6 close components. The old synthetic test only had pairs.
2. Pianoteq music at keys 45, 57, 64, starting from a random unison.

Pass: training from a random start ends below the best random guess on the known-answer check, so the gradient does
more than selection. Report how close it gets to the bank.

Known risks:
- A forgives small frequency errors.
- B lets close components cover for each other, so it needs the strike-pattern constraint from item 4.

## 2. Stability (form A only)

- Reproduce the blow-up: the error grew 420-fold at a 10 Hz reach on a sparse excerpt.
- Measure whether the summed corrections overshoot. That is my guess at the cause.
- Try shared bookkeeping where reach overlaps, or a normalised total correction.

Pass: no cap, stable at 10 Hz on the dense excerpt, and within 0.05 of the exact version's score (1.44).

## 3. Speed

- Profile first.
- Then spread excerpts over the 28 cores.
- Then a batched GPU version of whichever form won.

Target: a 30-minute check run sees enough music to move one key's components. The number is to be set from item 1's
runs. Today a gradient pass over 48 s of music takes about 2 minutes.

## 4. Warm start

- Carried over from Pianoteq's isolated notes, per key: frequencies, strike pattern, attack profile, damper rate.
- All of it stays trainable.

Test: start from the Steinway bank and train on music from a differently set Pianoteq piano (unisons detuned, hammer
changed). Judge against that piano's own isolated notes.

Pass: the result ends nearer the new piano than the warm start was, on every carried-over part. This also covers
getting the strike pattern and attack from music.

## 5. Components, wide

One mechanism: a component enters at near-zero strength, trains with the rest, and stays only if the held-out score
falls and the alarm stays quiet.

Candidates:
- Free extra components per partial
- Unison-structured components
- Lines at sums of partials
- Pitch glide
- Broad soundboard components
- A non-tonal attack
- Continuous pedal damping
- Soft pedal
- A re-strike rule
- Strike-to-strike spread
- Key-release noise
- A hall after everything

The first check is that the mechanism rejects planted fakes. The old growth test kept 2 of 36.

## 6. Interactions

- Open strings stay live.
- Transfer paths go from struck keys to open ones, entered through item 5's mechanism.

Test: the same music with Pianoteq's resonance on and off.

Pass: the paths earn their keep with the resonance on and are pruned with it off. As a second check, they reproduce
the held-key lab reading (+27 to +36 dB).

## 7. MAESTRO

Not specified until items 1-6 pass. It adds the hall, timing scatter of about 4 ms, and a real noise floor. The first
check there is that numbers agree between two halves of the pieces.

## 8. Player and page

- The player is a modal sum from the trained strike pattern, plus whatever survived item 5.
- The page: reference, bank-built player, trained player, under letters.

## Order

Item 1 comes first: 2 and 3 depend on which form wins, and nothing else is worth building if neither trains. After
that, 3, 4, 5, 6 run in that order.

## Decisions for you

1. **Is item 4's test acceptable?** You earlier called a second-piano rehearsal "a goal in itself", not a test.
2. **Is the hall one more component among the others in item 5, or its own step before MAESTRO?**
