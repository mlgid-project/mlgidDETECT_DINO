"""Compare DINO models with different training box conventions against old-convention GT (published Voelter et al. 2026 sets): one inference per model, cached, then scored three ways.

  1) dump  (heavy, one model per process, through run_capped.sh):
       HM_DATASETS="organic=<h5>,perovskite=<h5>" PYTHONPATH=.:<pylib> heatmap/run_capped.sh <python> -u heatmap/boxconv_compare.py dump --ckpt <checkpoint.pth> --out <cache.pkl>
  2) score (light):  <python> heatmap/boxconv_compare.py score name=<cache.pkl>:<a>,<w> [...]   (a,w = training box of the model, 'old' = old-convention model)

Variants:  stored        GT and predictions as they are
           gt_resized    GT scaled about its centre to the model's box (radial x w/1.3, angular x a/2.8, rings radial only); predictions untouched
           pred_resized  predictions scaled to the old convention (radial x 1.3/w, angular x 2.8/a, rings radial only; after NMS); GT untouched = the paper's GT
'2.8 / 1.3' is the old convention as documented in hm_runs/README.md. score also prints the measured size ratio prediction / GT of matched segment boxes, which tests those factors."""
import os, sys, argparse, pickle
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OLD_A, OLD_W = 2.8, 1.3


def dump(ckpt, out):
    argv, sys.argv = sys.argv, [sys.argv[0], 'x=dino:x']      # heatmap/evaluate.py reads sys.argv at import: a dino: spec = load the real DINO package, not the heatmap-only stubs
    import heatmap.evaluate_dino_cpu            # noqa: F401  (CPU, pure-PyTorch deformable attention, memory-mapped torch.load, thread limit)
    sys.argv = argv
    import torch
    from heatmap import evaluate as EV, evaluation as E
    EV.DEV = 'cpu'
    model, _ = EV.load_dino(ckpt)
    res = {}
    for ds, path in E.DATASETS.items():
        gts, dets = [], []
        for cfg, ic in E.iter_frames(path):
            with torch.no_grad():
                o = model(E.frame_inputs(ic, 'cpu', 1))
            g = E.gt_of(ic)
            gts.append(dict(gt_raw=g['gt_raw'], gtconf=g['gtconf'], mask=g['mask']))
            dets.append(E.dino_dets(cfg, o))
        res[ds] = dict(path=path, gts=gts, dets=dets)
        print(f'{ds}: {len(gts)} frames', flush=True)
    pickle.dump(res, open(out + '.tmp', 'wb')); os.replace(out + '.tmp', out)
    print('written', out, flush=True)


def score(specs, csv_out=None):
    import types
    for _n, _s in (('models', 'models'), ('models.dino', 'models/dino')):      # no model is built here
        _m = types.ModuleType(_n); _m.__path__ = [os.path.join(ROOT, _s)]; sys.modules[_n] = _m
    import numpy as np
    from heatmap import evaluation as E

    def scaled(boxes, mask, sx, sy):
        E.GT_SCALE = (sx, sy)
        out = E._scale_gt(boxes, mask) if len(boxes) else boxes
        E.GT_SCALE = (1.0, 1.0)
        return out

    rows = []
    for spec in specs:
        name, rest = spec.split('=', 1)
        path, box = rest.rsplit(':', 1)
        res = pickle.load(open(path, 'rb'))
        a_w = None if box == 'old' else tuple(float(v) for v in box.split(','))
        for ds, r in res.items():
            gts, dets = r['gts'], r['dets']
            cfg = E.make_config(r['path'])
            # measured size ratio prediction / GT on segments: confident predictions whose centre sits on a GT centre
            rw, rh = [], []
            for g, (b, s) in zip(gts, dets):
                gt = g['gt_raw']
                if not len(gt) or not len(b):
                    continue
                b = b[s > 0.3]
                if not len(b):
                    continue
                seg_gt = ~E.is_ring_geom(gt, g['mask']); gt = gt[seg_gt]
                for p in b[~E.is_ring_geom(b, g['mask'])]:
                    dx = np.abs((gt[:, 0] + gt[:, 2]) / 2 - (p[0] + p[2]) / 2); dy = np.abs((gt[:, 1] + gt[:, 3]) / 2 - (p[1] + p[3]) / 2)
                    ok = np.where((dx <= 3) & (dy <= 8))[0]
                    if len(ok):
                        k = ok[np.argmin(dx[ok] / 3 + dy[ok] / 8)]
                        rw.append((p[2] - p[0]) / max(gt[k, 2] - gt[k, 0], 1e-3)); rh.append((p[3] - p[1]) / max(gt[k, 3] - gt[k, 1], 1e-3))
            ratio = (float(np.median(rw)), float(np.median(rh)), len(rw)) if rw else (np.nan, np.nan, 0)
            variants = [('stored', [dict(g, gt=g['gt_raw']) for g in gts], dets)]
            if a_w:
                a, w = a_w
                variants.append(('gt_resized', [dict(g, gt=scaled(g['gt_raw'], g['mask'], w / OLD_W, a / OLD_A)) for g in gts], dets))
                variants.append(('pred_resized', [dict(g, gt=g['gt_raw']) for g in gts], [(scaled(b, g['mask'], OLD_W / w, OLD_A / a), s) for g, (b, s) in zip(gts, dets)]))
            for vname, G, D in variants:
                m = E.evaluate_dets(D, G, cfg); st = m['ap_strata']
                rows.append(dict(model=name, box=box, set=ds, variant=vname, total=100 * m['ap'], high=100 * st['high'], med=100 * st['med'], low=100 * st['low'],
                                 expected_ratio_radial=(a_w[1] / OLD_W) if a_w else 1.0, measured_ratio_radial=ratio[0],
                                 expected_ratio_angular=(a_w[0] / OLD_A) if a_w else 1.0, measured_ratio_angular=ratio[1], n_matched=ratio[2]))
                print(f"{name:22s} {ds:10s} {vname:12s} total {rows[-1]['total']:5.1f}  high {rows[-1]['high']:5.1f}  med {rows[-1]['med']:5.1f}  low {rows[-1]['low']:5.1f}", flush=True)
            exp = (a_w[1] / OLD_W, a_w[0] / OLD_A) if a_w else (1.0, 1.0)
            print(f'{name:22s} {ds:10s} size ratio prediction / GT (median, {ratio[2]} segments): radial {ratio[0]:.2f} (assumed {exp[0]:.2f}), angular {ratio[1]:.2f} (assumed {exp[1]:.2f})', flush=True)
    if csv_out:
        import csv
        with open(csv_out, 'w', newline='') as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
        print('written', csv_out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('dump'); d.add_argument('--ckpt', required=True); d.add_argument('--out', required=True)
    s = sub.add_parser('score'); s.add_argument('specs', nargs='+'); s.add_argument('--csv', default=None)
    a = p.parse_args()
    dump(a.ckpt, a.out) if a.cmd == 'dump' else score(a.specs, a.csv)
