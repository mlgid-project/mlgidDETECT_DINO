"""Headroom of a learned rescorer for the heatmap detector, from a candidate dump (heatmap/hm_candidates.py), new-box sets, GT scaled to the 3,3 model box, the evaluator's own matchers.

For every set and matcher it reports AP (total / high / med / low GT confidence) of
  baseline        the heatmap's own scores on its post-NMS detections (= the headline table)
  oracle_nms      an ideal rescorer applied to the SAME post-NMS detections (score 1 for a detection the matcher assigns to a GT peak, ~0 otherwise)
  oracle_cand     an ideal rescorer applied to ALL raw top-225 candidates, replacing NMS (duplicates of a matched peak get ~0)
and the candidate recall: share of GT peaks that the matcher can assign to any raw candidate / to any post-NMS detection.
oracle_cand - baseline is the most a rescorer could win; oracle_nms - baseline is what it can win without touching NMS. Both are upper bounds.

  PYTHONPATH=.:<pylib> python heatmap/headroom.py <name>=<stem_cand_nb.pkl> [...] [--csv out.csv]"""
import os, sys, argparse, pickle
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from heatmap import compare_models as C


def oracle(boxes, scores, gt, matcher):
    """Oracle scores: 1.0 for boxes the matcher assigns to a GT box, 0.05 * original score otherwise (keeps the order among negatives)."""
    s = 0.05 * np.asarray(scores, np.float32)
    hit = np.zeros(len(gt), bool)
    if len(boxes) and len(gt):
        _, ri, ci = matcher(C.torch.tensor(gt).float(), C.torch.tensor(boxes).float())
        s[np.asarray(ci, int)] = 1.0
        hit[np.asarray(ri, int)] = True
    return s, hit


def main():
    global np
    ap = argparse.ArgumentParser(); ap.add_argument('specs', nargs='+'); ap.add_argument('--csv', default=None); ap.add_argument('--box', default='3.0,3.0')
    a = ap.parse_args()
    C.setup(); np = C.np
    box = tuple(float(v) for v in a.box.split(','))
    rows = []
    for spec in a.specs:
        name, path = spec.split('=', 1)
        res = pickle.load(open(path, 'rb'))
        for ds, r in res.items():
            G = C.gts_scaled(r, box)
            n_frames = len(G)
            for mname, mk in (C.MATCHERS[0], C.MATCHERS[1], C.MATCHERS[2]):
                matcher = mk()
                base = r['dets']
                o_nms, o_cand = [], []
                hit_c, hit_n, n_gt = 0, 0, 0
                hit_strata = {1.0: [0, 0], 0.5: [0, 0], 0.1: [0, 0]}
                for g, (bd, sd), (bc, sc, cc) in zip(G, r['dets'], r['cand']):
                    gt = g['gt']
                    s1, h1 = oracle(bd, sd, gt, matcher); o_nms.append((bd, s1)); hit_n += int(h1.sum())
                    s2, h2 = oracle(bc, sc, gt, matcher); o_cand.append((bc, s2)); hit_c += int(h2.sum())
                    n_gt += len(gt)
                    for conf in hit_strata:
                        m = np.isclose(g['gtconf'], conf)
                        hit_strata[conf][0] += int(m.sum()); hit_strata[conf][1] += int(h2[m].sum())
                ap_base = C.ap_of(base, G, matcher)
                ap_nms = C.ap_of(o_nms, G, matcher)
                ap_cand = C.ap_of(o_cand, G, matcher)
                rec_c = hit_c / max(n_gt, 1); rec_n = hit_n / max(n_gt, 1)
                strata = ' '.join(f"{k}:{v[1] / max(v[0], 1):.2f}" for k, v in hit_strata.items())
                n_cand = np.mean([len(c[0]) for c in r['cand']]); n_det = np.mean([len(d[0]) for d in r['dets']])
                print(f"{name:20s} {ds:8s} {mname:9s} AP baseline {ap_base['total']:5.1f} | oracle on post-NMS {ap_nms['total']:5.1f} | oracle on raw candidates {ap_cand['total']:5.1f} "
                      f"|| recall: candidates {rec_c:.3f} (by GT confidence 1/0.5/0.1: {strata}), post-NMS {rec_n:.3f} | per frame: {n_cand:.0f} candidates, {n_det:.0f} detections, {n_gt / n_frames:.0f} GT", flush=True)
                for k in ('high', 'med', 'low'):
                    print(f"{'':20s} {'':8s} {'':9s}   {k:5s} baseline {ap_base[k]:5.1f} | oracle post-NMS {ap_nms[k]:5.1f} | oracle candidates {ap_cand[k]:5.1f}", flush=True)
                rows.append(dict(model=name, set=ds, matcher=mname, base=ap_base['total'], oracle_nms=ap_nms['total'], oracle_cand=ap_cand['total'], recall_cand=rec_c, recall_nms=rec_n,
                                 base_high=ap_base['high'], base_med=ap_base['med'], base_low=ap_base['low'], orc_cand_high=ap_cand['high'], orc_cand_med=ap_cand['med'], orc_cand_low=ap_cand['low'],
                                 cand_per_frame=float(n_cand), det_per_frame=float(n_det), gt_per_frame=n_gt / n_frames))
    C.write_csv(a.csv, rows)


if __name__ == '__main__':
    main()
