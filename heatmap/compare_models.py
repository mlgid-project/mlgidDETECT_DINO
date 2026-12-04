"""Compare heatmap and DINO detectors from cached detections (pickles of heatmap/hm_dump.py and heatmap/boxconv_compare.py dump; new-box files, stored GT = 2,2 convention, both model types trained at 3,3).
No model is built; light CPU work.

  strict  name=<stem_nb.pkl> ...   AP of every model under stricter matching (the evaluator's q-matcher = 2D IoU gate, then radial centre distance < thresh):
                                    headline (IoU gate 0.1, 10 px), gates 0.3 / 0.5 / 0.7, distance 5 / 3 px, and a plain IoU matcher at 0.3 / 0.5
  fusion  A=<pkl> B=<pkl> [...]    detection-level fusion of every pair: pool + class-aware NMS (ring 0.1 / segment 0.4, ring = box spans >= 70 % of the image height) and weighted box fusion (IoU 0.55)
GT is scaled about its centre to the model box (--box a,w; default 3.0,3.0; x radial, y angular, rings radial only), exactly as the headline tables do.
Run: PYTHONPATH=.:<pylib> python heatmap/compare_models.py strict hm=...pkl dino=...pkl --csv out.csv"""
import os, sys, types, argparse, pickle, csv, itertools
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
STORED = (2.0, 2.0)           # (a, w) of the stored GT of the new-box files


def setup():
    for _n, _s in (('models', 'models'), ('models.dino', 'models/dino')):      # no model is built here
        _m = types.ModuleType(_n); _m.__path__ = [os.path.join(ROOT, _s)]; sys.modules[_n] = _m
    global np, torch, E, Evaluator, get_full_conf_results, QMatcher, get_matcher, nms, box_iou
    import numpy as np, torch
    from heatmap import evaluation as E
    from util.evaluation import Evaluator, get_full_conf_results
    from util.matchers import QMatcher, get_matcher
    from torchvision.ops import nms, box_iou


def scaled(boxes, mask, a, w):
    """GT of the stored convention scaled to a model box (a, w)."""
    E.GT_SCALE = (w / STORED[1], a / STORED[0])
    out = E._scale_gt(boxes, mask) if len(boxes) else boxes
    E.GT_SCALE = (1.0, 1.0)
    return out


def ap_of(dets, gts, matcher=None):
    ev = Evaluator()
    if matcher is not None:
        ev.matcher = matcher
    for (b, s), g in zip(dets, gts):
        ev.get_exp_metrics(torch.tensor(b), torch.tensor(s), torch.tensor(g['gt']), g['gtconf'])
    _, df = get_full_conf_results(ev.metrics)
    return {k: 100 * float(df[f'ap_{k}'].values[0]) for k in ('total', 'high', 'med', 'low')}


MATCHERS = [('headline', lambda: QMatcher(thresh=10., min_iou=0.1)),
            ('gate0.3', lambda: QMatcher(thresh=10., min_iou=0.3)),
            ('gate0.5', lambda: QMatcher(thresh=10., min_iou=0.5)),
            ('gate0.7', lambda: QMatcher(thresh=10., min_iou=0.7)),
            ('dist5px', lambda: QMatcher(thresh=5., min_iou=0.1)),
            ('dist3px', lambda: QMatcher(thresh=3., min_iou=0.1)),
            ('iou0.3', lambda: get_matcher('iou', iou=0.3)),
            ('iou0.5', lambda: get_matcher('iou', iou=0.5))]


def load(spec):
    name, path = spec.split('=', 1)
    return name, pickle.load(open(path, 'rb'))


def gts_scaled(r, box):
    return [dict(g, gt=scaled(g['gt_raw'], g['mask'], *box)) for g in r['gts']]


def cmd_strict(specs, box, csv_out):
    rows = []
    for spec in specs:
        name, res = load(spec)
        for ds, r in res.items():
            G = gts_scaled(r, box)
            for mname, mk in MATCHERS:
                ap = ap_of(r['dets'], G, mk())
                rows.append(dict(model=name, set=ds, matcher=mname, **ap))
                print(f"{name:22s} {ds:9s} {mname:9s} total {ap['total']:5.1f}  high {ap['high']:5.1f}  med {ap['med']:5.1f}  low {ap['low']:5.1f}", flush=True)
    write_csv(csv_out, rows)


def ring_flags(boxes, mask):
    return E.is_ring_geom(boxes, mask) if len(boxes) else np.zeros(0, bool)


def pool_nms(parts, mask, ring_iou=0.1, seg_iou=0.4):
    b = np.concatenate([p[0] for p in parts]) if parts else np.zeros((0, 4), np.float32)
    s = np.concatenate([p[1] for p in parts]) if parts else np.zeros(0, np.float32)
    if not len(b):
        return b, s
    ring = ring_flags(b, mask)
    keep = []
    for flag, thr in ((True, ring_iou), (False, seg_iou)):
        idx = np.where(ring == flag)[0]
        if len(idx):
            k = nms(torch.tensor(b[idx]).float(), torch.tensor(s[idx]).float(), thr).numpy()
            keep.append(idx[k])
    keep = np.concatenate(keep) if keep else np.zeros(0, int)
    return b[keep], s[keep]


def wbf(parts, mask, iou_thr=0.55):
    """Weighted box fusion per class group (ring / segment): boxes of different models that overlap are averaged (score weighted); score = mean score * min(n_boxes, n_models) / n_models."""
    n_models = len(parts)
    out_b, out_s = [], []
    allb = np.concatenate([p[0] for p in parts]); alls = np.concatenate([p[1] for p in parts])
    if not len(allb):
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    ring = ring_flags(allb, mask)
    for flag in (True, False):
        idx = np.where(ring == flag)[0]
        idx = idx[np.argsort(-alls[idx])]
        clusters = []                                           # each: dict(b=list of boxes, s=list of scores, fused=box)
        for i in idx:
            bi = allb[i]
            best, bj = -1.0, None
            if clusters:
                fused = torch.tensor(np.stack([c['fused'] for c in clusters])).float()
                ious = box_iou(torch.tensor(bi)[None].float(), fused)[0].numpy()
                j = int(np.argmax(ious))
                if ious[j] >= iou_thr:
                    bj = j
            if bj is None:
                clusters.append(dict(b=[bi], s=[alls[i]], fused=bi.copy()))
            else:
                c = clusters[bj]; c['b'].append(bi); c['s'].append(alls[i])
                w = np.array(c['s'], np.float64)
                c['fused'] = (np.stack(c['b']) * w[:, None]).sum(0) / w.sum()
        for c in clusters:
            out_b.append(c['fused']); out_s.append(float(np.mean(c['s'])) * min(len(c['s']), n_models) / n_models)
    return np.array(out_b, np.float32).reshape(-1, 4), np.array(out_s, np.float32)


def cmd_fusion(specs, box, csv_out, methods):
    models = [load(s) for s in specs]
    rows = []
    for (na, ra), (nb_, rb) in itertools.combinations(models, 2):
        for ds in ra:
            G = gts_scaled(ra[ds], box)
            masks = [g['mask'] for g in ra[ds]['gts']]
            variants = {na: ra[ds]['dets'], nb_: rb[ds]['dets']}
            for m in methods:
                fn = {'pool_nms': pool_nms, 'wbf': wbf}[m]
                variants[f'{m}'] = [fn([da, db], mk) for da, db, mk in zip(ra[ds]['dets'], rb[ds]['dets'], masks)]
            for vname, dets in variants.items():
                for mname, mk in (MATCHERS[0], MATCHERS[2]):
                    ap = ap_of(dets, G, mk())
                    rows.append(dict(pair=f'{na}+{nb_}', set=ds, variant=vname, matcher=mname, **ap))
                    print(f"{na}+{nb_:18s} {ds:9s} {vname:14s} {mname:9s} total {ap['total']:5.1f}  high {ap['high']:5.1f}  med {ap['med']:5.1f}  low {ap['low']:5.1f}", flush=True)
    write_csv(csv_out, rows)


def write_csv(path, rows):
    if path and rows:
        with open(path, 'w', newline='') as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
        print('written', path)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['strict', 'fusion']); p.add_argument('specs', nargs='+')
    p.add_argument('--box', default='3.0,3.0'); p.add_argument('--csv', default=None); p.add_argument('--methods', default='pool_nms,wbf')
    a = p.parse_args()
    setup()
    box = tuple(float(v) for v in a.box.split(','))
    cmd_strict(a.specs, box, a.csv) if a.cmd == 'strict' else cmd_fusion(a.specs, box, a.csv, a.methods.split(','))
