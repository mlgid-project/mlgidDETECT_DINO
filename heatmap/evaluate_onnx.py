"""Score the deployed old DINO ONNX models, each alone and as the production ensemble, on the old validation files (CPU, no GPU needed).

  HM_DATA_DIR=<dir with 41.h5 + organic_labeled.h5> python heatmap/evaluate_onnx.py ssl1=<dino_ssl1.onnx> baseline=<dino_baseline.onnx> [--ensemble]

Same frames, GT and matching as heatmap/evaluate.py (stored GT, HM_GT_BOX_COEF unset = the old convention), same deployed postprocessing as mlgidDETECT
(top-225, class-aware NMS, score floor 0.1; util.postprocessing.onnx_to_xyxy / filter_boxes). The ensemble pools the top-k boxes of all models and runs filter_boxes once,
exactly as ekaterina_eval/run_eval.py did. Prints AP total and AP by GT confidence (high / med / low) per set."""
import os, sys, argparse, types
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
for _n, _s in (('models', 'models'), ('models.dino', 'models/dino')):          # no compiled DINO ops needed: skip the models package inits (as evaluate.py does for heatmap-only runs)
    _m = types.ModuleType(_n); _m.__path__ = [os.path.join(ROOT, _s)]; sys.modules[_n] = _m
import numpy as np
import torch
import onnxruntime as rt
from heatmap import evaluation as E
from util.postprocessing import onnx_to_xyxy, filter_boxes

p = argparse.ArgumentParser(); p.add_argument('models', nargs='+', help='name=path.onnx'); p.add_argument('--ensemble', action='store_true'); p.add_argument('--threads', type=int, default=8)
a = p.parse_args()
so = rt.SessionOptions(); so.log_severity_level = 3; so.intra_op_num_threads = a.threads
sess = {}
for spec in a.models:
    n, path = spec.split('=', 1); sess[n] = rt.InferenceSession(path, providers=['CPUExecutionProvider'], sess_options=so)
    print(f'loaded {n}: {path}', flush=True)
names = list(sess) + (['ensemble'] if a.ensemble and len(sess) > 1 else [])
for ds, path in E.DATASETS.items():
    gts, dets = [], {n: [] for n in names}
    for cfg, ic in E.iter_frames(path):
        x = E.frame_inputs(ic, 'cpu', 1).numpy().astype(np.float32)
        conts = {}
        for n, s in sess.items():
            raw = s.run(None, {s.get_inputs()[0].name: x})
            c = onnx_to_xyxy(cfg, E._P(), raw)
            conts[n] = (c.boxes.clone(), c.scores.clone(), c.pred_labels.clone())
            f = filter_boxes(cfg, c)
            dets[n].append((np.asarray(f.boxes, np.float32).reshape(-1, 4), np.asarray(f.scores, np.float32)))
        if 'ensemble' in dets:
            c = E._P(); c.boxes = torch.cat([v[0] for v in conts.values()]); c.scores = torch.cat([v[1] for v in conts.values()]); c.pred_labels = torch.cat([v[2] for v in conts.values()])
            f = filter_boxes(cfg, c)
            dets['ensemble'].append((np.asarray(f.boxes, np.float32).reshape(-1, 4), np.asarray(f.scores, np.float32)))
        gts.append(E.gt_of(ic))
    for n in names:
        print(E.format_result(n, ds, E.evaluate_dets(dets[n], gts, cfg)), flush=True)
