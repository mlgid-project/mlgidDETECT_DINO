"""Pilot: can a vision agent rescore uncertain heatmap detections by looking at them? (BLIND protocol)

  prep   builds contact sheets of the uncertain post-NMS detections (heatmap score in [lo, hi]) of a few organic frames: crop of the contrast-corrected polar image + the detection box, numbered in RANDOM order.
         The sheets show neither the heatmap score nor any ground truth; manifest.json (scores, boxes) is written for the scoring step and is not meant to be read by the agent.
  score  reads the agent's verdicts (verdicts.json: {"<frame>": {"<number>": 0..3}}) and reports, among the shown detections, the AUC of the verdict alone, of the heatmap score alone and of the pre-specified combination,
         and the AP of the frames with baseline scores vs adjusted scores. Verdict: 0 no peak / artefact / duplicate, 1 doubtful or very weak, 2 likely a real peak, 3 clear real peak.
         Combination (fixed in advance, not tuned): final = heatmap score x {0: 0.25, 1: 0.75, 2: 1.15, 3: 1.5}.

  PYTHONPATH=.:<pylib> python heatmap/agent_pilot.py prep  --cand <stem_cand_nb.pkl> --out <dir> [--frames 1,4,6] [--lo 0.1 --hi 0.5] [--max 80]
  PYTHONPATH=.:<pylib> python heatmap/agent_pilot.py score --cand <stem_cand_nb.pkl> --out <dir>"""
import os, sys, json, pickle, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
MULT = {0: 0.25, 1: 0.75, 2: 1.15, 3: 1.5}
HALF = 56                       # half window (pixels) of a crop
PER_SHEET = 20


def frame_image(path, idx):
    from heatmap import evaluation as E
    import numpy as np
    for i, (cfg, ic) in enumerate(E.iter_frames(path)):
        if i == idx:
            return np.asarray(ic.converted_polar_image, np.float32).reshape(512, 1024)
    raise IndexError(idx)


def prep(a):
    from heatmap import compare_models as C
    C.setup(); np = C.np
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    res = pickle.load(open(a.cand, 'rb'))['organic']
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    manifest = {}
    for fi in [int(v) for v in a.frames.split(',')]:
        img = frame_image(res['path'], fi)
        b, s = res['dets'][fi]
        idx = np.where((s >= a.lo) & (s <= a.hi))[0]
        if len(idx) > a.max:
            idx = np.sort(rng.choice(idx, a.max, replace=False))
        idx = rng.permutation(idx)                                  # random order: no ordering by score
        manifest[str(fi)] = [dict(num=k + 1, det_index=int(j), box=[float(v) for v in b[j]], score=float(s[j])) for k, j in enumerate(idx)]
        print(f'frame {fi}: {len(b)} post-NMS detections, {len(idx)} shown (score {a.lo}-{a.hi})', flush=True)
        # overview of the frame (no boxes) for context
        fig, ax = plt.subplots(figsize=(14, 7), dpi=80)
        ax.imshow(img, cmap='magma', vmin=0, vmax=1, aspect='auto', origin='upper'); ax.set_xlabel('q (pixel)'); ax.set_ylabel('chi (pixel)'); ax.set_title(f'frame {fi}: overview, no boxes')
        fig.tight_layout(); fig.savefig(os.path.join(a.out, f'frame{fi}_overview.png')); plt.close(fig)
        pad = np.pad(img, ((HALF, HALF), (HALF, HALF)))
        for sh in range(0, len(idx), PER_SHEET):
            chunk = manifest[str(fi)][sh:sh + PER_SHEET]
            fig, axs = plt.subplots(4, 5, figsize=(11, 9.5), dpi=90)
            for ax in axs.ravel():
                ax.axis('off')
            for ax, m in zip(axs.ravel(), chunk):
                x0, y0, x1, y1 = m['box']
                cx, cy = int(round((x0 + x1) / 2)), int(round((y0 + y1) / 2))
                ring = (y1 - y0) >= 0.7 * 512
                if ring:
                    crop = pad[HALF:HALF + 512, cx:cx + 2 * HALF]; ox, oy = cx - HALF, 0       # full chi extent, +-56 px in q
                    ax.imshow(crop, cmap='magma', vmin=0, vmax=1, aspect='auto', origin='upper', extent=(ox, ox + 2 * HALF, 512, 0))
                    ax.axvline(x0, color='cyan', lw=0.8); ax.axvline(x1, color='cyan', lw=0.8)
                else:
                    crop = pad[cy:cy + 2 * HALF, cx:cx + 2 * HALF]; ox, oy = cx - HALF, cy - HALF
                    ax.imshow(crop, cmap='magma', vmin=0, vmax=1, aspect='equal', origin='upper', extent=(ox, ox + 2 * HALF, oy + 2 * HALF, oy))
                    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec='cyan', lw=0.8))
                ax.set_title(f"#{m['num']}" + (' (ring box)' if ring else ''), fontsize=9)
            fig.suptitle(f'frame {fi}, sheet {sh // PER_SHEET + 1}: boxes (cyan) on the contrast-corrected polar image; crops +-{HALF} px (rings: full chi height)', fontsize=9)
            fig.tight_layout(); fig.savefig(os.path.join(a.out, f'frame{fi}_sheet{sh // PER_SHEET + 1:02d}.png')); plt.close(fig)
    json.dump(manifest, open(os.path.join(a.out, 'manifest.json'), 'w'))
    print('written', a.out, flush=True)


def auc(pos, neg):
    import numpy as np
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float('nan')
    gt = (pos[:, None] > neg[None]).mean(); eq = (pos[:, None] == neg[None]).mean()
    return float(gt + 0.5 * eq)


def score(a):
    from heatmap import compare_models as C
    C.setup(); np, torch = C.np, C.torch
    res = pickle.load(open(a.cand, 'rb'))['organic']
    man = json.load(open(os.path.join(a.out, 'manifest.json')))
    ver = json.load(open(os.path.join(a.out, 'verdicts.json')))
    box = (3.0, 3.0)
    frames = sorted(int(f) for f in man)
    G_all = C.gts_scaled(res, box)
    hl = C.MATCHERS[0][1]()
    ys, vs, ss = [], [], []
    base, adj = [], []
    for fi in frames:
        b, s = res['dets'][fi]; gt = G_all[fi]['gt']
        y = np.zeros(len(b), bool)
        if len(b) and len(gt):
            _, _, ci = hl(torch.tensor(gt).float(), torch.tensor(b).float()); y[np.asarray(ci, int)] = True
        s2 = s.copy()
        missing = 0
        for m in man[str(fi)]:
            v = ver.get(str(fi), {}).get(str(m['num']))
            if v is None:
                missing += 1; continue
            j = m['det_index']; s2[j] = s[j] * MULT[int(v)]
            ys.append(bool(y[j])); vs.append(int(v)); ss.append(float(s[j]))
        if missing:
            print(f'frame {fi}: {missing} shown detections without a verdict (left unchanged)')
        base.append((b, s)); adj.append((b, s2))
    ys, vs, ss = np.array(ys), np.array(vs), np.array(ss)
    comb = ss * np.array([MULT[v] for v in vs])
    print(f'shown detections with verdicts: {len(ys)}, of which matched to a GT peak: {int(ys.sum())} ({ys.mean():.2f})')
    print('verdict counts:', {k: int((vs == k).sum()) for k in range(4)}, ' matched share by verdict:', {k: round(float(ys[vs == k].mean()), 2) if (vs == k).any() else None for k in range(4)})
    print(f'AUC (matched vs not) among the shown: agent verdict alone {auc(vs[ys], vs[~ys]):.3f} | heatmap score alone {auc(ss[ys], ss[~ys]):.3f} | combination {auc(comb[ys], comb[~ys]):.3f}')
    G = [G_all[f] for f in frames]
    for mname, mk in (C.MATCHERS[0], C.MATCHERS[1]):
        for vn, d in (('baseline', base), ('agent-adjusted', adj)):
            ap = C.ap_of(d, G, mk())
            print(f"AP on these {len(frames)} frames, {mname:9s} {vn:15s} total {ap['total']:5.1f}  high {ap['high']:5.1f}  med {ap['med']:5.1f}  low {ap['low']:5.1f}")


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['prep', 'score'])
    p.add_argument('--cand', required=True); p.add_argument('--out', required=True)
    p.add_argument('--frames', default='1,4,6'); p.add_argument('--lo', type=float, default=0.1); p.add_argument('--hi', type=float, default=0.5); p.add_argument('--max', type=int, default=80)
    a = p.parse_args()
    prep(a) if a.cmd == 'prep' else score(a)
