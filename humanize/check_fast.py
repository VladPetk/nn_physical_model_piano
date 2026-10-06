"""python humanize/check_fast.py [threads] [piece.mid] [cpp,torch:bf16,...]

FastPT vs the HF fp32 forward: teacher-forced logits on each variant's own sampled sequence, and speed."""
import sys, time, torch
from miditoolkit import MidiFile
from fast_pt import FastPT
from src.utils.midi import midi_to_ids
torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
piece = sys.argv[2] if len(sys.argv) > 2 else "samples/demo.mid"
variants = sys.argv[3].split(",") if len(sys.argv) > 3 else ["cpp", "torch:bf16"]
for v in variants:
    backend, _, w = v.partition(":")
    fp = FastPT(weights=w or "bf16", backend=backend)
    ids = midi_to_ids(fp.config, MidiFile(piece))[: 8 * 500]  # one window: the reference is one forward pass
    rec = []
    with torch.inference_mode():
        fp.render_ids(ids[:64])
        t = time.time(); out = fp.render_ids(ids, seed=0, record=rec); dt = time.time() - t
        lg = fp.model(input_ids=torch.tensor([ids]), decoder_input_ids=torch.tensor([[fp.config.bos_token_id] + out[:-1]])).logits[0]
        worst, agree, kl = 0.0, 0, 0.0
        for s, kind, l in rec:
            a, b = fp.ranges[kind]
            ref = lg[s, a:b]
            worst = max(worst, (ref - l).abs().max().item())
            agree += int(ref.argmax() == l.argmax())
            pr = ref.log_softmax(-1); pf = l.log_softmax(-1)
            kl += (pr.exp() * (pr - pf)).sum().item()
    notes = len(ids) // 8
    print(f"{v:10s}: {dt:.2f} s for {notes} notes ({1000*dt/len(rec):.2f} ms/step) | max|dlogit| {worst:.2e}, "
          f"mean KL {kl/len(rec):.1e} nats, argmax {agree}/{len(rec)}", flush=True)
