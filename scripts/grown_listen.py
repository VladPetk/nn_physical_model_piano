"""A blind listening page for the grown synth's step 2 renders (docs/grown_synth.md).

    python scripts/grown_listen.py --noise -54
    python scripts/grown_listen.py --passages          # passages from the MIDI alone (sections 12, 14)

Per key and velocity: the take as the reference, and under shuffled letters (a new order each time) another take of
the same velocity (a hidden anchor) and the free runs written by ``scripts/grown_step2.py render``. The key goes to
``runs/grown/step2/blind_key_n<noise>.json`` and ``.html``. Nothing is normalised.
"""
import argparse
import json
import os
import random
import shutil
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blind_page import render  # noqa: E402
import grown_step2 as s2  # noqa: E402

NAMES = {"take1": "another take of the same velocity",
         "modal": "the bank as a modal sum, amplitudes set at the strike (from the neighbouring velocities at 50 and 90; take 1's at 20 and 112)",
         "grown_floor1_burst0_model": "grown bank, floor 1 Hz, no own innovation (a draw from the prior)",
         "grown_floor1_burst20_model": "grown bank, floor 1 Hz, own innovation 20 ms",
         "grown_floor1_burst100_model": "grown bank, floor 1 Hz, own innovation 100 ms",
         "grown_floor10_burst20_model": "grown bank, floor 10 Hz, own innovation 20 ms",
         "grown_floor1_burst20_true": "grown bank, floor 1 Hz, own innovation 20 ms, white at the innovation's own level",
         "one_floor1_burst20_model": "one mode per partial, floor 1 Hz, own innovation 20 ms",
         "one_floor10_burst20_model": "one mode per partial, floor 10 Hz, own innovation 20 ms"}


SHORT = ["take1", "modal", "grown_floor1_burst100_model", "grown_floor1_burst0_model", "one_floor1_burst20_model"]     # the default page


PASSAGES = [("samples/grown_from_midi", "excerpt{:02d}_grown_from_midi.wav", "the bank driven by each key's mean strike innovation (section 12)"),
            ("samples/grown_modal", "excerpt{:02d}_modal.wav", "the bank as a modal sum, amplitudes set at the strike (section 14)"),
            ("samples/grown_net/{run}", "excerpt{:02d}_network.wav", "the bank driven by the network's sampled innovation (section 14)")]


def passages(a):
    """Passages from the MIDI alone: Pianoteq's render as the reference, the versions that exist under shuffled letters."""
    out = "samples/grown_passages"
    os.makedirs(out, exist_ok=True)
    rng = random.Random(a.seed)
    letters = "ABCDEF"
    blind, named, key = [], [], {}
    for i in a.excerpts:
        ref = os.path.join("samples/grown_from_midi", f"excerpt{i:02d}_pianoteq.wav")
        srcs = [(os.path.join(d.format(run=a.run), f.format(i)), n) for d, f, n in PASSAGES]
        srcs = [(p, n) for p, n in srcs if os.path.exists(p)]
        if not os.path.exists(ref) or not srcs:
            continue
        rng.shuffle(srcs)
        head, sub = f"excerpt {i}", "8 s; the reference is Pianoteq's render of the same MIDI (with the same noise floor)"
        rname = f"e{i:02d}_reference.wav"
        shutil.copyfile(ref, os.path.join(out, rname))
        pb, pn = [("Pianoteq (reference)", rname)], [("Pianoteq (reference)", rname)]
        key[str(i)] = {}
        for j, (p, n) in enumerate(srcs):
            name = f"e{i:02d}_{letters[j]}.wav"
            shutil.copyfile(p, os.path.join(out, name))
            pb.append((letters[j], name))
            pn.append((f"{letters[j]} = {n}", name))
            key[str(i)][letters[j]] = n
        blind.append((head, sub, pb))
        named.append((head, sub, pn))
    note = ("Passages rendered from the MIDI alone, every note on its own and the notes summed (no sympathetic strings, no "
            "re-strike interaction), against Pianoteq's render. The modal version follows the soft pedal; the other two do "
            "not. The letters are shuffled anew for every excerpt.")
    with open(os.path.join(out, "index.html"), "w", encoding="utf-8") as f:
        f.write(render("Grown synth: passages from the MIDI alone", note, blind, ""))
    os.makedirs("runs/grown/passages", exist_ok=True)
    kp = os.path.join("runs/grown/passages", "key")
    json.dump({"seed": a.seed, "key": key}, open(kp + ".json", "w"), indent=1)
    rel = os.path.relpath(out, os.path.dirname(os.path.abspath(kp))).replace(os.sep, "/") + "/"
    with open(kp + ".html", "w", encoding="utf-8") as f:
        f.write(render("Grown synth, passages: the key", "The same letters as the blind page.", named, rel))
    print(f"{len(blind)} excerpts; page {out}/index.html, key {kp}.json")


def passages_clean(a):
    """The passages without the noise floor (the renderers' --clean output), each excerpt's files brought up by one
    gain (the loudest of them peaks at -1 dBFS), so levels still compare within an excerpt. Every version keeps its
    letter whether or not the others exist yet."""
    out = "samples/grown_passages_clean"
    os.makedirs(out, exist_ok=True)
    os.makedirs("runs/grown/passages", exist_ok=True)
    rng = random.Random(a.seed + 1)
    letters = "ABC"
    blind, named, key = [], [], {}
    for i in a.excerpts:
        order = list(range(len(PASSAGES)))
        rng.shuffle(order)                                                 # the version PASSAGES[order[j]] gets letter j
        ref = os.path.join("samples/grown_modal_clean", f"excerpt{i:02d}_pianoteq.wav")
        if not os.path.exists(ref):
            continue
        files = [("Pianoteq (reference)", "reference", ref)]
        for j, k in enumerate(order):
            d, f, n = PASSAGES[k]
            d = d.format(run=a.run)
            src = os.path.join(d.replace("samples/grown_net", "samples/grown_net_clean") if "grown_net" in d else d + "_clean", f.format(i))
            alt = os.path.join(d + "_cleantakes_clean", f.format(i))        # the table built from takes without the added floor
            src = alt if os.path.exists(alt) else src
            if os.path.exists(src):
                files.append((n, letters[j], src))
        audio = [sf.read(src, dtype="float64")[0] for _, _, src in files]
        g = 10 ** (-1 / 20) / max(float(np.max(np.abs(x))) for x in audio)
        pb, pn = [], []
        key[str(i)] = {"gain_db": round(20 * np.log10(g), 1)}
        for (n, tag, _), x in zip(files, audio):
            name = f"e{i:02d}_{tag}.wav"
            sf.write(os.path.join(out, name), g * x, s2.SR, subtype="PCM_16")
            pb.append((n if tag == "reference" else tag, name))
            pn.append((n if tag == "reference" else f"{tag} = {n}", name))
            if tag != "reference":
                key[str(i)][tag] = n
        head, sub = f"excerpt {i}", f"8 s; no noise floor; all files of this excerpt raised by {20 * np.log10(g):.0f} dB"
        blind.append((head, sub, pb))
        named.append((head, sub, pn))
    note = ("Passages rendered from the MIDI alone, every note on its own and the notes summed (no sympathetic strings, no "
            "re-strike interaction), against Pianoteq's render. No noise floor is added here. Within an excerpt every file has the "
            "same gain, so loudness differences between the versions are real. The modal version follows the soft pedal; the other "
            "two do not. The innovation table is the one built from takes without the tests' noise floor, with nothing random added; "
            "the network was trained on takes that carried the floor. The letters are shuffled anew for every excerpt.")
    with open(os.path.join(out, "index.html"), "w", encoding="utf-8") as f:
        f.write(render("Grown synth: passages from the MIDI alone (no noise floor)", note, blind, ""))
    kp = os.path.join("runs/grown/passages", "key_clean")
    json.dump({"seed": a.seed + 1, "key": key}, open(kp + ".json", "w"), indent=1)
    rel = os.path.relpath(out, os.path.dirname(os.path.abspath(kp))).replace(os.sep, "/") + "/"
    with open(kp + ".html", "w", encoding="utf-8") as f:
        f.write(render("Grown synth, passages (no noise floor): the key", "The same letters as the blind page.", named, rel))
    print(f"{len(blind)} excerpts; page {out}/index.html, key {kp}.html")


NOTES_CLEAN = {"take1": "another take of the same velocity",
               "modal": "the modal note: the bank's modes with amplitudes set at the strike (held-out velocities 50 and 90 from the neighbouring velocities' strikes; the others from take 1's)",
               "layer": "the next lower recorded velocity's take, brought to the reference's level (a sampler's neighbouring layer)"}


def notes_clean(a):
    """Single notes without the noise floor, 5.9 s: Pianoteq's take 0 as the reference; under shuffled letters another
    take, the modal note and a sampler's neighbouring layer. One gain per note (the loudest file peaks at -1 dBFS)."""
    import argparse as ap_
    import grown_modal as gm
    import grown_step3 as s3
    out = "samples/grown_notes_clean"
    os.makedirs(out, exist_ok=True)
    am = ap_.Namespace(out="runs/grown/modal", tag="", noise=a.noise)
    ab = ap_.Namespace(out="runs/grown/step3", tag="", noise=a.noise)
    SR = s2.SR
    rng = random.Random(a.seed + 2)
    letters = "ABC"
    blind, named, key = [], [], {}
    for k in a.keys:
        models, _ = s3.load_bank(ab, [k])
        tab_held, tab_all = gm.load_table(am, k, drop=s2.HELD), gm.load_table(am, k)
        train, held, clean = s2.load_key(k, -200.0, 5.9)
        cl = train + held
        on, T = cl[0].on, len(cl[0].y)
        vs = sorted({c.vel for c in train})
        lev = lambda x: float(np.mean(x[on:on + SR] ** 2))
        for vel in a.vels:
            takes = sorted([c for c in cl if c.vel == vel], key=lambda c: c.take)
            if len(takes) < 2:
                continue
            ref = takes[0].y
            vn = max([v for v in vs if v < vel] or [min(v for v in vs if v > vel)])
            lay = clean[(vn, 0)][:T]
            files = {"take1": takes[1].y, "layer": lay * np.sqrt(lev(ref) / lev(lay)),
                     "modal": gm.render_note(models[k], tab_held if vel in s2.HELD else tab_all, float(vel), T, on, take=1)}
            order = list(files)
            rng.shuffle(order)
            g = 10 ** (-1 / 20) / max(float(np.max(np.abs(x))) for x in [ref] + list(files.values()))
            stem = f"k{k:03d}_v{vel:03d}"
            sf.write(os.path.join(out, stem + "_reference.wav"), g * ref, SR, subtype="PCM_16")
            pb, pn = [("Pianoteq, take 0 (reference)", stem + "_reference.wav")], [("Pianoteq, take 0 (reference)", stem + "_reference.wav")]
            key[stem] = {"gain_db": round(20 * np.log10(g), 1)}
            for j, name in enumerate(order):
                fn = f"{stem}_{letters[j]}.wav"
                sf.write(os.path.join(out, fn), np.clip(g * files[name], -1, 1), SR, subtype="PCM_16")
                pb.append((letters[j], fn))
                pn.append((f"{letters[j]} = {NOTES_CLEAN[name]}", fn))
                key[stem][letters[j]] = name
            head, sub = f"key {k}, velocity {vel}", f"5.9 s, key held; no noise floor; raised by {20 * np.log10(g):.0f} dB"
            blind.append((head, sub, pb))
            named.append((head, sub, pn))
    note = ("Single notes of Pianoteq (dry) without any added noise. The reference is one take; under the letters are another take of "
            "the same velocity, the modal note from the grown bank, and a sampler's neighbouring velocity layer, shuffled anew for "
            "every note. The bank and its tables were fitted on the first 3 s, so the last 3 s of a modal note are an extrapolation.")
    with open(os.path.join(out, "index.html"), "w", encoding="utf-8") as f:
        f.write(render("Grown synth: single notes (no noise floor)", note, blind, ""))
    kp = os.path.join("runs/grown/modal/table_n54", "notes_clean_key")
    json.dump({"seed": a.seed + 2, "key": key, "names": NOTES_CLEAN}, open(kp + ".json", "w"), indent=1)
    rel = os.path.relpath(out, os.path.dirname(os.path.abspath(kp))).replace(os.sep, "/") + "/"
    with open(kp + ".html", "w", encoding="utf-8") as f:
        f.write(render("Grown synth, single notes (no noise floor): the key", "The same letters as the blind page.", named, rel))
    print(f"{len(blind)} notes; page {out}/index.html, key {kp}.html")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passages", action="store_true", help="the page of passages from the MIDI instead of step 2's notes")
    ap.add_argument("--clean", action="store_true", help="with --passages: the page without the noise floor, level-matched per excerpt")
    ap.add_argument("--notes_clean", action="store_true", help="single notes without the noise floor: another take, the modal note, a sampler layer")
    ap.add_argument("--full", action="store_true", help="every free-run variant on the notes' page (9 letters) instead of five")
    ap.add_argument("--excerpts", type=int, nargs="*", default=list(range(12)))
    ap.add_argument("--run", default="gru384")
    ap.add_argument("--noise", type=float, default=-54.0)
    ap.add_argument("--keys", type=int, nargs="*", default=[21, 36, 60, 84])
    ap.add_argument("--vels", type=int, nargs="*", default=[20, 50, 90, 112])
    ap.add_argument("--samples", default="samples/grown_step2")
    ap.add_argument("--runs", default="runs/grown/step2")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.passages and a.clean:
        return passages_clean(a)
    if a.notes_clean:
        return notes_clean(a)
    if a.passages:
        return passages(a)
    tag_n = f"n{int(-a.noise)}"
    out = os.path.join(a.samples, f"blind_{tag_n}")
    os.makedirs(out, exist_ok=True)
    rng = random.Random(a.seed)
    letters = "ABCDEFGHIJ"
    blind, named, key = [], [], {}
    for k in a.keys:
        src = os.path.join(a.samples, f"key{k}_{tag_n}_table")
        if not os.path.isdir(src):
            continue
        train, held, _ = s2.load_key(k, a.noise, 3.0)
        for v in a.vels:
            tag = f"v{v:03d}"
            ref = os.path.join(src, f"{tag}_take.wav")
            if not os.path.exists(ref):
                continue
            c1 = [c for c in train + held if c.vel == v and c.take == 1][0]
            sf.write(os.path.join(src, f"{tag}_take1.wav"), c1.y, s2.SR, subtype="PCM_16")
            srcs = [n for n in (NAMES if a.full else SHORT) if os.path.exists(os.path.join(src, f"{tag}_{n}.wav"))]
            order = srcs[:]
            rng.shuffle(order)
            head, sub = f"MIDI {k}, velocity {v}", "the first 3 s of a held note; the reference is one take"
            rname = f"k{k}_{tag}_reference.wav"
            shutil.copyfile(ref, os.path.join(out, rname))
            pb, pn = [("take (reference)", rname)], [("take (reference)", rname)]
            key[f"{k}_{v}"] = {}
            for j, n in enumerate(order):
                name = f"k{k}_{tag}_{letters[j]}.wav"
                shutil.copyfile(os.path.join(src, f"{tag}_{n}.wav"), os.path.join(out, name))
                pb.append((letters[j], name))
                pn.append((f"{letters[j]} = {NAMES[n]}", name))
                key[f"{k}_{v}"][letters[j]] = n
            blind.append((head, sub, pb))
            named.append((head, sub, pn))
    note = ("Pianoteq single notes with white noise at %g dBFS. The letters are shuffled anew for every note; one of them is "
            "another real take. Note your ranking per note before opening the key." % a.noise)
    with open(os.path.join(out, "index.html"), "w", encoding="utf-8") as f:
        f.write(render("Grown synth, step 2: blind listening", note, blind, ""))
    kp = os.path.join(a.runs, f"blind_key_{tag_n}")
    json.dump({"noise": a.noise, "seed": a.seed, "key": key, "names": NAMES}, open(kp + ".json", "w"), indent=1)
    rel = os.path.relpath(out, os.path.dirname(os.path.abspath(kp))).replace(os.sep, "/") + "/"
    with open(kp + ".html", "w", encoding="utf-8") as f:
        f.write(render("Grown synth, step 2: the key", "The same letters as the blind page.", named, rel))
    print(f"{len(blind)} notes; page {out}/index.html, key {kp}.json")


if __name__ == "__main__":
    main()
