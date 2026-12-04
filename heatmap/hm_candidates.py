"""Dump the RAW candidates of a heatmap checkpoint (top-225 peaks per frame BEFORE class-aware NMS and the score floor) together with the usual post-NMS detections, for the headroom analysis of a learned rescorer (heatmap/headroom.py).

  PYTHONPATH=.:<pylib> CAPPED_GPU=0 LANE=b MEM=10G THREADS=2 CPU=200% MIN_FREE_GB=10 HM_DUMP_GPU_FRACTION=0.4 heatmap/run_capped.sh <python> -u heatmap/hm_candidates.py --ckpt <final_checkpoint.pth> --out <stem>

Writes <stem>_cand_nb.pkl: {set: dict(path, gts=[gt_raw, gtconf, mask], dets=[(boxes, scores)] post-NMS, cand=[(boxes, scores, cls)] raw top-225)}; sets as in heatmap/hm_dump.py (group nb by default)."""
import os, sys, argparse, pickle
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from heatmap.hm_dump import GROUPS


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--groups', default='nb'); ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    argv, sys.argv = sys.argv, [sys.argv[0], 'x=heatmap:x']      # heatmap-only stubs, as in hm_dump.py
    from heatmap import evaluate as EV, evaluation as E
    sys.argv = argv
    import numpy as np, torch
    from models.heatmap_head import decode
    dev = a.device if (a.device != 'cuda' or torch.cuda.is_available()) else 'cpu'
    if dev == 'cuda':
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get('HM_DUMP_GPU_FRACTION', 0.4)))
    EV.DEV = dev
    model, _ = EV.load_heatmap(a.ckpt)
    for grp in a.groups.split(','):
        res = {}
        for ds, path in GROUPS[grp].items():
            gts, dets, cands = [], [], []
            for cfg, ic in E.iter_frames(path):
                img = E.frame_inputs(ic, dev, 1, chan_mode=getattr(model, 'chan_mode', 'he'))
                with torch.no_grad():
                    o = model(img, E.frame_mask(ic, dev))
                    pi = decode(o, model.out_stride, num_select=225)[0]
                gt = E.gt_of(ic)
                gts.append(dict(gt_raw=gt['gt_raw'], gtconf=gt['gtconf'], mask=gt['mask']))
                dets.append(E.heatmap_dets(cfg, pi, use_nms=True))
                b, s, c = pi
                cands.append((b.cpu().numpy().astype(np.float32), s.cpu().numpy().astype(np.float32), c.cpu().numpy().astype(np.int64)))
            res[ds] = dict(path=path, gts=gts, dets=dets, cand=cands)
            print(f'{grp}/{ds}: {len(gts)} frames, mean candidates {np.mean([len(c[0]) for c in cands]):.0f}, mean post-NMS detections {np.mean([len(d[0]) for d in dets]):.0f}', flush=True)
        out = f'{a.out}_cand_{grp}.pkl'
        pickle.dump(res, open(out + '.tmp', 'wb')); os.replace(out + '.tmp', out)
        print('written', out, flush=True)


if __name__ == '__main__':
    main()
