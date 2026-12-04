"""Second headroom check for a learned rescorer: how much of the ideal-rescorer gain (heatmap/headroom.py) can a small model capture from CONTEXT FEATURES ALONE, with cross-validation on the real validation sets?

Candidates = the raw top-225 peaks per frame (heatmap/hm_candidates.py dump). Label of a candidate = 1 if the headline matcher assigns it to a GT peak (one-to-one over all candidates of the frame), else 0 (so duplicates are negatives).
Features (no GT, nothing from the image): heatmap score, its rank and ratio to the frame maximum, predicted class, centre (q, chi), log width / height, max IoU with any higher-scoring candidate (duplicate cue), number / score sum / max score of
neighbours (|dq| < 20 px and |dchi| < 40 px), distance to and score ratio of the nearest higher-scoring candidate (distance in units of the candidate's own size), score of the best ring candidate whose radial extent contains the peak, and two frame-level numbers
(candidates with score > 0.3, mean of the top 20 scores). Model: MLP (2 x 64, 3 seeds averaged, class-balanced BCE).
Schemes: within  organic = leave-one-frame-out (8 folds), 41 = 5 contiguous-block folds;   cross  train on one set, test on the other.
Variants: baseline (the heatmap's own scores, post-NMS) | learned_nms (class-aware NMS 0.1 ring / 0.4 segment on the new scores) | learned_raw (all candidates, new scores, no NMS).
OPTIMISTIC in one respect (trained on real labelled frames of the same kind, frames of one sample are correlated), and a boosting model might do better than the MLP: read it as a rough guide to what context features can give.

  PYTHONPATH=.:<pylib> python heatmap/rescore_cv.py <name>=<stem_cand_nb.pkl> [--csv out.csv]"""
import os, sys, argparse, pickle
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from heatmap import compare_models as C


def feats(b, s, cls):
    np, torch = C.np, C.torch
    n = len(b); b = b.astype(np.float64); s = s.astype(np.float64)
    q = (b[:, 0] + b[:, 2]) / 2; chi = (b[:, 1] + b[:, 3]) / 2; w = b[:, 2] - b[:, 0]; h = b[:, 3] - b[:, 1]
    order = np.argsort(-s, kind='stable'); rank = np.empty(n); rank[order] = np.arange(n)
    iou = C.box_iou(torch.tensor(b), torch.tensor(b)).numpy(); np.fill_diagonal(iou, 0)
    higher = rank[None, :] < rank[:, None]                       # [i, j]: j scores higher than i
    max_iou_h = np.where(higher, iou, 0).max(1)
    dq = np.abs(q[:, None] - q[None]); dc = np.abs(chi[:, None] - chi[None])
    near = (dq < 20) & (dc < 40) & ~np.eye(n, dtype=bool)
    n_near = near.sum(1); sum_near = (near * s[None]).sum(1); max_near = np.where(near, s[None], 0).max(1)
    d = np.sqrt((dq / np.maximum(w, 1)[:, None]) ** 2 + (dc / np.maximum(h, 1)[:, None]) ** 2)
    d_h = np.where(higher, d, np.inf); jn = d_h.argmin(1); has = np.isfinite(d_h.min(1))
    nh_dist = np.where(has, np.minimum(d_h.min(1), 10.0), 10.0); nh_ratio = np.where(has, s[jn] / np.maximum(s, 1e-6), 0)
    ring = cls == 1; ri = np.where(ring)[0]; cover = np.zeros(n)
    for i in range(n):
        if ring[i] or not len(ri):
            continue
        m = (b[ri, 0] <= q[i]) & (q[i] <= b[ri, 2])
        if m.any():
            cover[i] = s[ri[m]].max()
    top = np.sort(s)[::-1]
    return np.stack([s, rank / n, s / max(s.max(), 1e-6), cls.astype(float), q / 1024, chi / 512, np.log1p(w), np.log1p(h), np.log1p(w) - np.log1p(h), max_iou_h,
                     np.log1p(n_near), sum_near, max_near, nh_dist, nh_ratio, cover, np.full(n, np.log1p((s > 0.3).sum())), np.full(n, top[:20].mean())], 1).astype(np.float32)


def label(b, gt, matcher):
    np = C.np
    y = np.zeros(len(b), np.float32)
    if len(b) and len(gt):
        _, _, ci = matcher(C.torch.tensor(gt).float(), C.torch.tensor(b).float())
        y[np.asarray(ci, int)] = 1.0
    return y


def fit_predict(Xtr, ytr, Xte, seeds=3, epochs=200):
    torch = C.torch
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A = torch.tensor((Xtr - mu) / sd); y = torch.tensor(ytr); B = torch.tensor((Xte - mu) / sd)
    pw = torch.tensor((1 - ytr.mean()) / max(ytr.mean(), 1e-6))
    out = 0
    for sd_ in range(seeds):
        torch.manual_seed(sd_)
        net = torch.nn.Sequential(torch.nn.Linear(A.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
        lf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
        for _ in range(epochs):
            opt.zero_grad(); lf(net(A)[:, 0], y).backward(); opt.step()
        with torch.no_grad():
            out = out + torch.sigmoid(net(B)[:, 0]).numpy() / seeds
    return out


def nms_dets(b, s, cls, ring_iou=0.1, seg_iou=0.4):
    np, torch = C.np, C.torch
    keep = []
    for flag, thr in ((1, ring_iou), (0, seg_iou)):
        idx = np.where(cls == flag)[0]
        if len(idx):
            keep.append(idx[C.nms(torch.tensor(b[idx]).float(), torch.tensor(s[idx]).float(), thr).numpy()])
    keep = np.concatenate(keep) if keep else np.zeros(0, int)
    return b[keep], s[keep]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('specs', nargs='+'); ap.add_argument('--csv', default=None); ap.add_argument('--box', default='3.0,3.0')
    a = ap.parse_args()
    C.setup(); np, torch = C.np, C.torch
    torch.set_num_threads(2)
    box = tuple(float(v) for v in a.box.split(','))
    rows = []
    for spec in a.specs:
        name, path = spec.split('=', 1)
        res = pickle.load(open(path, 'rb'))
        D = {}
        hl = C.MATCHERS[0][1]()
        for ds, r in res.items():
            G = C.gts_scaled(r, box)
            X = [feats(b, s, c) for b, s, c in r['cand']]
            Y = [label(b, g['gt'], hl) for (b, s, c), g in zip(r['cand'], G)]
            D[ds] = dict(G=G, X=X, Y=Y, cand=r['cand'], dets=r['dets'], n=len(G))
            print(f"{name} {ds}: {len(G)} frames, {sum(int(y.sum()) for y in Y)} positive candidates of {sum(len(y) for y in Y)}", flush=True)

        def run(scheme, test_ds, folds):
            """folds: list of (train [(ds, i)], test [i]); fills new scores per frame of test_ds"""
            new = [None] * D[test_ds]['n']
            for tr, te in folds:
                Xtr = np.concatenate([D[d]['X'][i] for d, i in tr]); ytr = np.concatenate([D[d]['Y'][i] for d, i in tr])
                Xte = np.concatenate([D[test_ds]['X'][i] for i in te])
                p = fit_predict(Xtr, ytr, Xte)
                o = 0
                for i in te:
                    k = len(D[test_ds]['X'][i]); new[i] = p[o:o + k]; o += k
            report(scheme, test_ds, new)

        def report(scheme, ds, new):
            d = D[ds]
            fl = lambda b, s, c, s2: (b[s > 0.1], s2[s > 0.1], c[s > 0.1])        # the baseline's own score floor (0.1 on the ORIGINAL score): the evaluator matches without regard to score, so extra low-score boxes can steal matches
            var = {'baseline': d['dets'],
                   'learned_floor_nms': [nms_dets(*fl(b, s, c, s2)) for (b, s, c), s2 in zip(d['cand'], new)],
                   'learned_nms': [nms_dets(b, s2, c) for (b, s, c), s2 in zip(d['cand'], new)],
                   'learned_raw': [(b, s2) for (b, s, c), s2 in zip(d['cand'], new)]}
            for vn, dets in var.items():
                for mname, mk in (C.MATCHERS[0], C.MATCHERS[1]):
                    apv = C.ap_of(dets, d['G'], mk())
                    rows.append(dict(model=name, scheme=scheme, set=ds, variant=vn, matcher=mname, **apv))
                    print(f"{scheme:7s} {ds:8s} {vn:12s} {mname:9s} total {apv['total']:5.1f}  high {apv['high']:5.1f}  med {apv['med']:5.1f}  low {apv['low']:5.1f}", flush=True)

        # within-set CV
        n = D['organic']['n']
        run('within', 'organic', [([('organic', j) for j in range(n) if j != i], [i]) for i in range(n)])
        n = D['41']['n']; fold = [i * 5 // n for i in range(n)]
        run('within', '41', [([('41', j) for j in range(n) if fold[j] != f], [j for j in range(n) if fold[j] == f]) for f in range(5)])
        # cross-set
        run('cross', 'organic', [([('41', j) for j in range(D['41']['n'])], list(range(D['organic']['n'])))])
        run('cross', '41', [([('organic', j) for j in range(D['organic']['n'])], list(range(D['41']['n'])))])
    C.write_csv(a.csv, rows)


if __name__ == '__main__':
    main()
