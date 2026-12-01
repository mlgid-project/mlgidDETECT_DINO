"""heatmap/evaluate.py for DINO checkpoints on CPU: no GPU, no compiled deformable-attention op. Run it through the capped launcher, one at a time:

  HM_DATASETS="organic=<h5>,perovskite=<h5>" PYTHONPATH=.:/mnt/DATA/mlgidDETECT_DINO_HEATMAP/pylib_inference \
  heatmap/run_capped.sh <python> -u heatmap/evaluate_dino_cpu.py ssl1=dino:<checkpoint.pth>

Same code path and numbers as evaluate.py on a GPU (checked 2026-11-30: PyTorch CPU = ONNX to the digit); the deformable attention runs through its pure-PyTorch core.
The checkpoint is memory-mapped, so its optimizer state (most of a 10 GB ViT-H+ checkpoint) never has to be held in RAM. Needs config_args_all.json next to the checkpoint, with local backbone paths."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch
torch.set_num_threads(int(os.environ.get('N_THREADS', 4)))
_load = torch.load
torch.load = lambda *a, **k: _load(*a, **{'weights_only': False, 'mmap': True, **k})      # own checkpoints (argparse.Namespace inside), memory-mapped
from heatmap.dump_dets_dino import patch_msdeform
patch_msdeform()
from heatmap import evaluate as EV
EV.DEV = 'cpu'

if __name__ == '__main__':
    for spec in sys.argv[1:]:
        name, rest = spec.split('=', 1)
        kind, ckpt = rest.split(':', 1)
        print(f'\n===== {name} ({kind}) {ckpt}', flush=True)
        EV.run(name, kind, ckpt)
