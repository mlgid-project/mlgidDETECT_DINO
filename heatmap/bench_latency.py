"""Inference latency of one model on the local GPU (batch 1, 512 x 1024 input, CUDA-synchronised), full forward and backbone separately, fp32 and bf16 autocast.

  PYTHONPATH=.:<pylib> CAPPED_GPU=0 heatmap/run_capped.sh <python> -u heatmap/bench_latency.py --kind dino|hm --ckpt <checkpoint.pth> --name <label>

Model forward only (no pre- or post-processing; the NMS / peak decoding is a few ms). DINO uses the pure-PyTorch deformable attention (the compiled CUDA op is not built locally): it is slower than the compiled op, so the DINO numbers are an upper bound;
the backbone time is unaffected. Compare MODELS WITH EACH OTHER on this GPU; to relate to the 191 ms of Voelter et al. 2026 (RTX 2080 Ti) use ratios, not absolute values. GPU memory use is capped (HM_BENCH_GPU_FRACTION, default 0.7)."""
import os, sys, time, argparse, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--kind', required=True, choices=['dino', 'hm']); ap.add_argument('--ckpt', required=True); ap.add_argument('--name', required=True)
    ap.add_argument('--runs', type=int, default=30); ap.add_argument('--warmup', type=int, default=6)
    a = ap.parse_args()
    argv, sys.argv = sys.argv, [sys.argv[0], 'x=dino:x' if a.kind == 'dino' else 'x=heatmap:x']
    import heatmap.evaluate_dino_cpu          # noqa: F401  (pure-PyTorch deformable attention + memory-mapped torch.load; sets CPU, overridden below)
    sys.argv = argv
    import numpy as np, torch
    from heatmap import evaluate as EV
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get('HM_BENCH_GPU_FRACTION', 0.7)))
    EV.DEV = 'cuda'
    model, _ = EV.load_dino(a.ckpt) if a.kind == 'dino' else EV.load_heatmap(a.ckpt)
    model = model.cuda().eval()
    n_par = sum(p.numel() for p in model.parameters())
    x = torch.rand(1, 1, 512, 1024, device='cuda'); mask = torch.ones(1, 512, 1024, dtype=torch.bool, device='cuda')
    bb = model.backbone; orig = bb.forward; acc = []

    def timed(*args, **kw):
        torch.cuda.synchronize(); t = time.perf_counter(); out = orig(*args, **kw); torch.cuda.synchronize(); acc.append(time.perf_counter() - t); return out
    bb.forward = timed

    def fwd():
        return model(x) if a.kind == 'dino' else model(x, mask)

    out = {'name': a.name, 'kind': a.kind, 'params_M': round(n_par / 1e6, 1)}
    for mode in ('fp32', 'bf16'):
        try:
            tot = []; acc.clear()
            for i in range(a.warmup + a.runs):
                torch.cuda.synchronize(); t = time.perf_counter()
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=(mode == 'bf16')):
                    fwd()
                torch.cuda.synchronize(); dt = time.perf_counter() - t
                if i >= a.warmup:
                    tot.append(dt)
            bbt = acc[a.warmup:]
            out[mode] = dict(total_ms_median=round(1000 * float(np.median(tot)), 1), total_ms_p90=round(1000 * float(np.percentile(tot, 90)), 1),
                             backbone_ms_median=round(1000 * float(np.median(bbt)), 1), rest_ms_median=round(1000 * float(np.median(tot) - np.median(bbt)), 1))
        except Exception as e:
            out[mode] = dict(error=f'{type(e).__name__}: {str(e)[:120]}')
    out['gpu_peak_MiB'] = int(torch.cuda.max_memory_allocated() // 2 ** 20)
    out['gpu'] = torch.cuda.get_device_name(0)
    print('RESULT ' + json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
