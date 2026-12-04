"""Dump the detections of a DINO checkpoint on the GPU, in fp32 or under bf16 autocast, in the pickle format of heatmap/boxconv_compare.py dump (groups as in heatmap/hm_dump.py: nb = new-box files, pub = published Voelter sets).
Purpose: does bf16 change the AP? (fp32 GPU vs the CPU dump is the control.)  Pure-PyTorch deformable attention (the compiled op is not built locally).

  PYTHONPATH=.:<pylib> CAPPED_GPU=0 heatmap/run_capped.sh <python> -u heatmap/dump_dino_gpu.py --ckpt <checkpoint.pth> --out <stem> --dtype fp32|bf16      # writes <stem>_nb.pkl and <stem>_pub.pkl"""
import os, sys, argparse, pickle
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from heatmap.hm_dump import GROUPS


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--dtype', default='fp32', choices=['fp32', 'bf16']); ap.add_argument('--groups', default='nb,pub')
    a = ap.parse_args()
    argv, sys.argv = sys.argv, [sys.argv[0], 'x=dino:x']
    import heatmap.evaluate_dino_cpu          # noqa: F401  (pure-PyTorch deformable attention, memory-mapped torch.load; sets CPU, overridden below)
    sys.argv = argv
    import torch
    from heatmap import evaluate as EV, evaluation as E
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get('HM_DUMP_GPU_FRACTION', 0.7)))
    EV.DEV = 'cuda'
    model, _ = EV.load_dino(a.ckpt)
    model = model.cuda().eval()
    for grp in a.groups.split(','):
        res = {}
        for ds, path in GROUPS[grp].items():
            gts, dets = [], []
            for cfg, ic in E.iter_frames(path):
                x = E.frame_inputs(ic, 'cuda', 1)
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=(a.dtype == 'bf16')):
                    o = model(x)
                o = {'pred_logits': o['pred_logits'].float(), 'pred_boxes': o['pred_boxes'].float()}
                gt = E.gt_of(ic)
                gts.append(dict(gt_raw=gt['gt_raw'], gtconf=gt['gtconf'], mask=gt['mask']))
                dets.append(E.dino_dets(cfg, o))
            res[ds] = dict(path=path, gts=gts, dets=dets)
            print(f'{grp}/{ds} ({a.dtype}): {len(gts)} frames', flush=True)
        out = f'{a.out}_{grp}.pkl'
        pickle.dump(res, open(out + '.tmp', 'wb')); os.replace(out + '.tmp', out)
        print('written', out, flush=True)
    print('GPU peak MiB', torch.cuda.max_memory_allocated() // 2 ** 20, flush=True)


if __name__ == '__main__':
    main()
