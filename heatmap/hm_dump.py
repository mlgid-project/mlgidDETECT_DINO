"""Dump the detections of a HEATMAP checkpoint (+nms, the headline protocol) on several validation groups, in the pickle format of heatmap/boxconv_compare.py dump, so that boxconv_compare score and
heatmap/compare_models.py read heatmap and DINO caches alike.

  PYTHONPATH=.:<pylib> CAPPED_GPU=0 heatmap/run_capped.sh <python> -u heatmap/hm_dump.py --ckpt <final_checkpoint.pth> --out <stem>      # writes <stem>_nb.pkl and <stem>_pub.pkl

Groups: nb  = the new-box validation files (organic 8 frames, 41 set 41 frames; stored GT = 2,2 convention),
        pub = the published Voelter et al. 2026 sets (organic8.h5, perovskite45.h5; stored GT = old 2.8 / 1.3 convention).
Detections are stored UNSCALED, GT as stored (gt_raw); scaling of either side happens at scoring time. GPU use is capped (HM_DUMP_GPU_FRACTION, default 0.7 of the memory)."""
import os, sys, argparse, pickle
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
NB = os.path.expanduser('~/Documents/datasets/validationsSets/newbox_visfix')
PUB = '/mnt/DATA/mlgidDETECT_DINO_HEATMAP/external/voelter_mlst26_split'
GROUPS = {'nb': {'organic': f'{NB}/organic_labeled.h5', '41': f'{NB}/41.h5'},
          'pub': {'organic': f'{PUB}/organic8.h5', 'perovskite': f'{PUB}/perovskite45.h5'}}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--groups', default='nb,pub'); ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    argv, sys.argv = sys.argv, [sys.argv[0], 'x=heatmap:x']      # heatmap/evaluate.py reads sys.argv at import: no dino: spec = the heatmap-only stubs
    from heatmap import evaluate as EV, evaluation as E
    sys.argv = argv
    import torch
    from models.heatmap_head import decode
    dev = a.device if (a.device != 'cuda' or torch.cuda.is_available()) else 'cpu'
    if dev == 'cuda':
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get('HM_DUMP_GPU_FRACTION', 0.7)))
    EV.DEV = dev
    model, hm_args = EV.load_heatmap(a.ckpt)
    nch = 1
    for g in a.groups.split(','):
        res = {}
        for ds, path in GROUPS[g].items():
            gts, dets = [], []
            for cfg, ic in E.iter_frames(path):
                img = E.frame_inputs(ic, dev, nch, chan_mode=getattr(model, 'chan_mode', 'he'))
                with torch.no_grad():
                    o = model(img, E.frame_mask(ic, dev))
                    pi = decode(o, model.out_stride, num_select=225)[0]
                gt = E.gt_of(ic)
                gts.append(dict(gt_raw=gt['gt_raw'], gtconf=gt['gtconf'], mask=gt['mask']))
                dets.append(E.heatmap_dets(cfg, pi, use_nms=True))
            res[ds] = dict(path=path, gts=gts, dets=dets)
            print(f'{g}/{ds}: {len(gts)} frames', flush=True)
        out = f'{a.out}_{g}.pkl'
        pickle.dump(res, open(out + '.tmp', 'wb')); os.replace(out + '.tmp', out)
        print('written', out, flush=True)
    if dev == 'cuda':
        print('GPU peak MiB', torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == '__main__':
    main()
