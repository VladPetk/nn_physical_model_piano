# Spec, version 2: what has to exist before training the grown synth from music

*2026-12-02. Proposed, not agreed; nothing here is built unless a source says so. The first version is kept in
`docs/grown_training_spec_v1.md`. Claims are labelled: read (a doc or the code), run (a result on file), mine (my
reasoning, not tested), owner (the owner's words).*

## What changed from version 1, and why

1. **The training score is the synth's own likelihood, which is not what the build trains on today.** Looking into
   my own scoring showed that the three scores in the code measure the error against its own local average and
   ignore how large an error the model said to expect (section 2). Version 1 took "the likelihood" as given.
2. **The tracking predictor is the main line; solve-then-score is a fallback.** The first is the owner's idea (the
   synth is the predictor). Version 1 put the two on equal footing without saying that was a choice.
3. **Components come from what the synth fails to predict, not from a list of named physics.** Version 1's list was
   this project's history, which is designing the paths in advance again (owner: "go wide and then see what the
   gradient rewards, instead of trying to design one right path a priori").
4. **Keys and starts are chosen for coverage, not convenience.** Version 1 used three neighbouring keys and a start
   that fixed the number of components at the string count.
5. **Speed work is no longer "CPU first, GPU later".** The order depends on the kind of computation.
6. **The decisions listed for the owner are the ones that are the owner's.** Version 1 listed one I could settle
   myself and one the owner's own principle settles, and made four direction calls silently.

## 1. Aim

Owner: "get good scaffolding to then train the grown synth"; "we're just building a foundation, not making it a
perfect representation"; "go wide and then see what the gradient rewards"; "we can also always employ Pianoteq for a
warm start."

So: seed the synth with rough structure, train it on music by its own likelihood, let many kinds of component
compete, keep what the training rewards. Tested on Pianoteq first, where the answer is known, then MAESTRO.

Ruled out (owner, on record): notes cut out of music or favoured by weight; isolated MAESTRO notes as a source;
the ear used as a diagnostic (it ranks finished players); match to the known answer as a goal in itself.

## 2. What this rests on

| | fact | source |
|---|---|---|
| a | The synth's score on music carries information about the structure inside a partial: 23 random candidate sets at key 57, scored on Pianoteq's music between strikes, rank like their score on held-out isolated notes (rank correlation 0.85). One key. | run, `docs/from_music.md` 9.9 |
| b | One component per partial is too few: 8-15 dB behind the bank between strikes, five keys, mostly partials 1-2. | run, same |
| c | The build does not train on the model's own likelihood. Its scores measure the error against its own average per short frame, or per frame and frequency band; the model's stated expected error is not used. The gradient code takes only the error, with the correction gains held fixed. | read, `pianonn/grown.py` (`bits_over_floor`, `band_loss`, `grad`) |
| d | So the parts that speak through the expected error (strike pattern, attack profile, tracking allowance) are fitted by separate procedures on isolated notes, not by the training. | read, `pianonn/grown_fit.py` |
| e | On candidates whose expected error is honest, the three scores rank alike (rank correlation 0.86-0.99 over 23 random sets at key 57; five named candidates fall in nearly the same order). The band score is the bluntest: in a note's late part it separates the bank from a music-fitted set by 0.05, the model's own likelihood by 0.28. | run, `runs/grown/stats/lab/score_forms.txt` |
| f | Without the attack profile the error in the first 100 ms runs 18.5 dB over what the model claims and its own likelihood collapses (5.3 to 1133 bits); the frame and band scores read better there (5.17 to 4.45, 1.44 to 1.14). One key, six strikes. | run, same |
| g | With the gains held fixed the gradient misplaces close components: a loss fell from 0.209 to 0.090 and was 0.206 once the gains were recomputed. On synthetic notes with pairs it worked (69 of 72 real companions kept, 2 of 36 fakes). | read, `docs/grown_synth.md` 8, 9 |
| h | The predictor goes unstable in music when components may track widely (error grew 420-fold at a 10 Hz reach); the exact version, with all components in one bookkeeping, reads 1.44 against 1.47 with the cap and is 70 times slower. | read, `docs/grown_synth.md` 10 |
| i | Seeds on file: banks for all 88 keys from Pianoteq's isolated notes (components, strike pattern, attack profile, damper rate); and from the music itself, each partial's energy over time by key, velocity and pedal (0.3-0.6 dB from the isolated notes where 300 strikes inform a cell). | read / run, `docs/grown_synth.md` 10, `docs/from_music.md` 2.2 |
| j | Speed today: 10 ns per component and sample; one gradient evaluation over four 12 s excerpts about 2 min on the CPU. The amplitudes of every strike for fixed frequencies: 90 s for 141 s of music. | read, `docs/grown_synth.md` 7, 10, 15.8 |
| k | All audio and code in this project are at 24 kHz. A probe that assumed 48 kHz cost an hour of false diagnosis. | run, `docs/from_music.md` 9.9 |

## 3. The score, and what else is read

- **Trains:** the synth's own likelihood on music. At every sample the model gives a prediction and the size of
  error it expects; the score is the actual error against that expectation, in bits per sample, on music the
  training never saw. Always quoted next to a short-memory predictor on the same audio, which alone takes most of
  the easy gain (read, `docs/grown_synth.md` 11).
- **Read, never trained on:**
  - the frame and band scores of today's build;
  - the error against the model's own expectation (0 dB when honest);
  - the free-running level by time segment out to 6 s. This is the alarm: a lower score has come with worse sound
    in this project (read, `docs/grown_synth.md` 13).
- **Known-answer check, Pianoteq only:** the trained components of a key, run over that key's held-out isolated
  notes (two velocities never used for anything) with a -74 dBFS noise floor, read from 0.5 to 3 s after the
  strike. By then the attack is over and only the ringing strings are left, so it tests the inner structure. At
  -54 dBFS the tail is under the noise and every candidate reads alike (run). References, frame score: key 57 bank
  0.06, best of 23 random 0.26, one per partial 2.1; key 45 0.12 / 0.52 (3 draws) / 2.4; key 64 0.03 / 0.22 / 1.8.
  This measures match to isolated notes: a sanity check, not the goal.
- **Ear:** finished players, under letters.
- **Every run:** its criterion written to a file before it starts; about 30 minutes for a check run; a control never
  shares the treatment.

## 4. The work

### A. A loss that is the likelihood, and a gradient that is right (first; all else waits on it)

- **A1. Did band scoring have to exist?** It was added because a fit stalled 15 Hz off at weak high partials
  (read). My reading: the stall came from measuring the error against its own average, and the model's own
  likelihood would not stall (mine). Test, with today's code: refit the synthetic notes of `docs/grown_synth.md` 8
  with the error weighted by the stated expectation. Pass: the same recovery as the band fit had (median 0.006
  cents from starts up to 10 cents off; from 30 cents the same fit). Fail: the reason for band scoring is real and
  A2 has to keep a band-wise form inside a proper likelihood. Cost: not on file; the set is 16 strikes to fit and 8
  held out.
- **A2. The gradient through the gains and the expected error.** One rebuild serves both: the adjoint of the whole
  recursion, not of the error alone. After it, frequencies, decays, strike pattern, attack profile and tracking
  allowance all train under one number. Checks: against finite differences (a test); the recorded failure (fact g)
  no longer happens.
- **A3. The fallback form.** If A2 cannot place close components (A4), solve-then-score: for given frequencies,
  every strike's amplitudes solved over a passage. It counts as a likelihood only with a prior on the amplitudes
  that is averaged over, not fitted freely; built any other way it is one more custom loss. Known weakness: free
  amplitudes let close components cover for each other.
- **A4. The gate: does training place the inner structure from music?** This is the hard part, and it is in the
  test.
  - Synthetic: clusters of 4-6 close components per partial (the old set had pairs only).
  - Pianoteq's music at keys across the keyboard: 33, 45, 57, 64, 72, 84 (72 is where the unison form failed on
    the isolated notes alone). References at -74 dBFS exist for 45, 57, 64; the rest are to be computed first.
  - Two starts, neither tied to the string count: one component per partial with growth (section E); a loose
    cluster of free components per partial.
  - Pass (set now): at 4 of 6 keys the trained set reads below the best of 23 random sets on the known-answer
    check, and the alarm stays quiet. How close to the bank it gets is reported, not judged (decision 3).
  - Left out: Pianoteq's music has no hall and exact timing. Not the hard part for this question.
  - If it fails with A2: A3. If both fail: the idea as stated does not train, and that is the result.

### B. Stability: the cause, not a cap

- Reproduce the blow-up (fact h). Measure the summed correction per sample against its stable limit; my guess is
  that groups kept separate each correct the same error (mine).
- Candidates: shared bookkeeping wherever reach overlaps; a properly normalised total correction; the exact version
  on the GPU.
- Pass: no cap, stable at a 10 Hz reach on the dense excerpt, within 0.05 bits of the exact version (1.44).
- When: as soon as A4's music runs need a reach wider than the cap allows; otherwise after A4.

### C. Speed

- Profile first: where the 2 minutes per gradient go is not on file.
- By kind of computation: anything that is linear algebra over a passage (A3; the exact version in B) is written
  for the GPU from the start. The sample-by-sample predictor gains nothing on a GPU for one excerpt; it gains from
  many excerpts at once, so first across the 28 cores (cheap), then a batched kernel as the string bank has.
- Target: a 30-minute check run moves one key's components measurably on the known-answer check. The amount of
  music that takes is to be read from A4's first runs, and the target set then.

### D. Seeds and warm start

- From Pianoteq's banks, per key: components, strike pattern, attack profile, damper rate. From the music itself:
  each partial's level and decay by velocity and pedal (fact i). Everything stays trainable.
- Which seed feeds what is decision 1.
- Test: start from the Steinway bank, train on music from a differently set Pianoteq piano (unisons detuned,
  hammer changed), judge against that piano's own isolated notes. Pass: every carried-over part ends nearer the new
  piano than the warm start was. This is also the test that strike pattern and attack can come from music.
- On the owner's earlier "not a test, a goal in itself: it depends on how we move it": the how is now defined (warm
  start, then train), so this tests that method (mine; decision 5 if the owner reads it otherwise).

### E. Going wide

- **One mechanism.** A component enters at near-zero strength, trains with the rest under the same likelihood, and
  stays only if the held-out score falls and the alarm stays quiet.
- **The proposer looks at what the synth fails to predict**, not at a list:
  - peaks in the error's spectrum, near a partial or far from any: a resonator there, any frequency and decay;
  - error whose size depends on context the MIDI gives (time since the strike, velocity, pedal position, which
    other keys sound and how loudly near this frequency): a gain or an expected-error term keyed on that context;
  - error that repeats from strike to strike of a key and velocity: a fixed short waveform for it.
- **Named physics enters only as seeds for the proposer**, where the project has met it: lines at sums of partials,
  pitch glide, broad soundboard resonances, the soft pedal, a re-strike on a ringing string, key release, a hall.
- **The attack is one competitor among the rest.** "Unpredictable noise with a time profile" is one explanation;
  a component that predicts part of it is another; the likelihood decides. On Pianoteq 63-99 % of a strike's
  leftover is fixed by key and velocity (read, `docs/grown_synth.md` 13), so there is something to win.
- Checks: planted real components found and planted fakes rejected on synthetic notes (the old growth test is the
  reference: fact g); on Pianoteq, what grows from one component per partial against the bank, by the known-answer
  check.

### F. Interactions between keys

- Through E, not a designed path: every string whose damper is up stays live in the model; the proposer may offer
  paths by which a strike on one key drives components of another, keyed on how near their frequencies are.
- Test: the same music with Pianoteq's sympathetic resonance on and off. Pass: the paths are kept with it on and
  pruned with it off; and the trained synth reproduces the held-key lab reading (+27 to +36 dB over the two notes
  alone; read, `docs/grown_synth.md` 15.10).

### G. MAESTRO

- New there: a hall (one more component in E), note-ons scattered by about 4 ms, a real noise floor, two channels.
- First check: every trained number agrees between two halves of the pieces.
- When: decision 4.

### H. The player and the page

- The player: the trained components with each strike's amplitudes set at the note-on from the trained strike
  pattern, plus what survived E and F.
- The page: the reference, the player built from the isolated-note bank, the trained player, under letters. The
  owner ranks it. This is the first time the route is heard.

## 5. Order

A1, then A2, then A4. B and C when A4's runs call for them. Then D and E together (E's proposer is what D's
training uses), F, then G and H. Nothing after A4 is worth building if A4 fails in both forms.

## 6. Decisions that are the owner's

1. **Do the music's own energy curves seed the scaffold?** They are the one thing from the statistics route that
   held, and they come from the piano being fitted. Version 1 dropped them without saying so.
2. **Is solve-then-score a fallback (as written here) or an equal candidate from the start?** It departs from "the
   synth is the predictor".
3. **What counts as "trained well enough" before the ear?** "Beats a random set" is a low bar; "close to the bank"
   is the match criterion the owner warned against. A4 uses the low bar and reports the rest.
4. **Does MAESTRO wait for A-F on Pianoteq, or get touched early with whatever exists?**
5. **Is the second-piano test (D) acceptable as a test of the warm start?**

## 7. Not known

- Whether the model's own likelihood trains frequencies where the first scoring stalled (A1 tests it).
- Whether a correct gradient places close components (A4); the old one did not (fact g).
- Whether the scores still rank alike on music, or for models whose expected error is off (fact e is isolated
  notes, one key).
- Why the predictor goes unstable (B).
- Whether teacher-forced likelihood, which forgives small errors, is sharp enough for the inner structure (fact a
  says it carries the information at one key; fact b's read could not resolve the unison's exact numbers).
- What any of these differences mean to the ear.
- Everything on a real piano.
