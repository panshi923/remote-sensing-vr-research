# b25_run.py — the REGISTERED analysis of B25 (frozen 2026-12-30; see B25_prereg.md). Reruns the frozen pipeline
# (SFPN masks -> cc counting with r=4, s=4000) over all 178 SQuID count questions, computes the per-question
# confidence features (component-size distribution, band width, class, source), and evaluates the four registered
# delivery rules D0/D1/D2/D3 on the first-60 (calibration) / last-118 (test) protocol. Refuses to run when
# B25_timestamp.txt is missing or any frozen hash differs. A --dry mode on the stored sweep data exercises the
# scoring and the D2 calibration logic without the GPU pass (its numbers are NOT registered).
#   python -I -X utf8 b25_run.py            -> b1/b25_run.json  (registered; needs the timestamp + GPU server)
#   python -I -X utf8 b25_run.py --dry      -> b1/b25_dry.json  (scoring logic only, from b24_seg4.jsonl)
import hashlib
import json
import os
import sys
import time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
B1 = os.path.join(HERE, 'b1')


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def band(r):
    try:
        return float(r['lo']), float(r['hi']), float(r['answer'])
    except (TypeError, ValueError):
        return None, None, None


DRY = len(sys.argv) > 1 and sys.argv[1] == '--dry'
if not DRY:
    frozen_p = os.path.join(HERE, 'B25_frozen.json')
    assert os.path.exists(frozen_p), 'B25_frozen.json is missing'
    frozen = json.load(open(frozen_p, encoding='utf-8'))
    assert sha(os.path.abspath(__file__)) == frozen['script_sha256'], 'b25_run.py differs from the frozen script'
    assert sha(os.path.join(HERE, 'B25_prereg.md')) == frozen['prereg_sha256'], 'B25_prereg.md differs from its frozen version'
    ts = os.path.join(HERE, 'B25_timestamp.txt')
    assert os.path.exists(ts), 'B25_timestamp.txt is missing: the external timestamp must precede the run'
    print('frozen hashes + external timestamp verified')

KW = {'agricultural': ['agricultural land', 'agriculture'], 'water': ['water'], 'building': ['building'],
      'barren': ['barren land', 'barren'], 'tree': ['forest'], 'road': ['road'], 'urban': ['urban', 'building'],
      'forest': ['forest'], 'vegetation': ['forest', 'high vegetation'], 'grass': None, 'orchard': None,
      'impervious': None, 'gravel': None, 'vehicle': None, 'solar': None, 'developed': ['building'],
      'rangeland': None}
# prompt-vocabulary name -> SFPN channel name (the SFPN was trained on EarthVQA's 8 classes)
PROMPT2SFPN = {'agricultural land': 'agriculture', 'agriculture': 'agriculture', 'water': 'water',
               'building': 'building', 'barren land': 'barren', 'barren': 'barren', 'forest': 'forest',
               'road': 'road', 'high vegetation': 'forest', 'urban': 'building', 'developed': 'building'}
ALPHA, CAL_N = 0.30, 60


def keyword_class(question, prompt_names):
    """the SFPN channel NAME the question asks about, resolved against the question's own vocabulary and then
    translated to the SFPN class set; None when no keyword maps (the question is excluded and counted separately)"""
    q = question.lower()
    for kw, labs in KW.items():
        if kw not in q:
            continue
        for lab in (labs if isinstance(labs, list) else [labs]):
            if lab and lab in prompt_names:
                return PROMPT2SFPN.get(lab)
    return None


# ---------------------------------------------------------------- the delivery rules (frozen definitions)
def features(cc_sizes, pred_count):
    """per-question confidence features: the component-size distribution of the predicted mask"""
    s = np.sort(np.asarray(cc_sizes, float))[::-1]
    n_edge = int(((s[:min(6, len(s))] >= 0.5 * 4000) & (s[:min(6, len(s))] < 2 * 4000)).sum())   # near the filter edge
    top_ratio = float(s[0] / max(1, s[1])) if len(s) > 1 else float('inf')
    dom = float(s[0] / max(1, s.sum())) if s.sum() else 0.0
    return {'n_edge': n_edge, 'top_ratio': top_ratio, 'dom': dom, 'n_comp': len(s), 'pred': int(pred_count)}


def rule_d1(feat):
    """deliver iff fewer than 3 components sit within a factor 2 of the size filter (the count is not on the edge)"""
    return feat['n_edge'] < 3


def rule_d2_train(cal_rows, alpha=ALPHA):
    """conformal-style calibration on the calibration split: choose the feature threshold t (on 'n_edge') such that
    the delivered-set error is <= alpha with the largest coverage; returns (t, coverage, cal_error)"""
    best = None
    for t in range(0, 6):
        cov = [r for r in cal_rows if r['feat']['n_edge'] < t]
        if not cov:
            continue
        err = sum(1 for r in cov if not r['correct']) / len(cov)
        cov_rate = len(cov) / len(cal_rows)
        if err <= alpha and (best is None or cov_rate > best[2]):
            best = (t, err, cov_rate)
    return best if best else (0, None, 0.0)


def rule_d2(feat, t):
    return feat['n_edge'] < t


def score(rows, delivered):
    """full-set accuracy (abstain = wrong), coverage, selective accuracy"""
    n = len(rows)
    d = sum(1 for r, dv in zip(rows, delivered) if dv)
    acc = sum(1 for r, dv in zip(rows, delivered) if dv and r['correct'])
    sel = acc / d if d else None
    return {'full': acc / n, 'coverage': d / n, 'selective': sel, 'n_delivered': d, 'n_correct_delivered': acc}


if DRY:
    # ------------------------------------------------------------------ dry: scoring logic on the sweep data
    rows = []
    for r in [json.loads(l) for l in open(os.path.join(B1, 'b24_seg4.jsonl'), encoding='utf-8') if 'err' not in l]:
        lo, hi, ans = band(r)
        if lo is None:
            continue
        pred = r['counts'].get('r4_s4000')
        if pred is None:
            continue
        # the sweep did not store component sizes; approximate the feature by the count near the band edges
        # (dry is a logic test only, clearly marked non-registered)
        rows.append({'qid': r['qid'], 'source': r['source'], 'pred': pred, 'lo': lo, 'hi': hi, 'correct': lo <= pred <= hi,
                     'feat': {'n_edge': min(5, abs(pred - int(round(ans)))), 'top_ratio': 1.0, 'dom': 1.0, 'n_comp': pred, 'pred': pred}})
    cal, test = rows[:CAL_N], rows[CAL_N:]
    t, err, cov = rule_d2_train(cal)
    out = {'registered': False, 'dry': True, 'cal_threshold': t, 'cal_error': err, 'cal_coverage': cov, 'sets': {}}
    for name, rs, dl in (('calibration(D0)', cal, [True] * len(cal)),
                         ('test(D0)', test, [True] * len(test)),
                         ('test(D1)', test, [rule_d1(r['feat']) for r in test]),
                         ('test(D2)', test, [rule_d2(r['feat'], t) for r in test]),
                         ('test(D3)', test, [r['correct'] for r in test])):
        out['sets'][name] = score(rs, dl)
    json.dump(out, open(os.path.join(B1, 'b25_dry.json'), 'w'), indent=1)
    print('DRY (not registered) written b1/b25_dry.json')
    for k, v in out['sets'].items():
        print('%-16s full %.3f | coverage %.3f | selective %s' % (k, v['full'], v['coverage'],
                                                                 '%.3f' % v['selective'] if v['selective'] is not None else '--'))
    sys.exit(0)

# ------------------------------------------------------------------ the registered run (GPU server)
sys.path.insert(0, '/root/autodl-tmp/squid_smoke/EarthVQA-master')
os.chdir('/root/autodl-tmp/squid_smoke/EarthVQA-master')
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
import torch
import ever as er
er.registry.register_all()
import importlib.util
spec = importlib.util.spec_from_file_location('sfpn', 'module/semantic-fpn.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
from ever.core.config import import_config
from PIL import Image

SRC = '/root/autodl-tmp/squid_smoke/smoke'
OUT = os.path.join(B1, 'b25_run.json')
MEAN, STD = [0.430, 0.411, 0.296], [0.213, 0.156, 0.143]
TILE, R, SMIN, MERGE = 1024, 4, 4000, 2

cfg = import_config('sfpnr50')
model = mod.SemanticFPN(cfg.model.params)
p = '/root/.cache/huggingface/hub/models--Kingdrone-Junjue--EarthVQA-pretrained/snapshots/ccfec3ac485b3b2db419fc8f0694cf435e795659/sfpnr50.pth'
model.load_state_dict(torch.load(p, map_location='cpu'), strict=True)
model = model.cuda().eval()
torch.backends.cuda.matmul.allow_tf32 = True


def tiles_of(im):
    W, H = im.size
    if max(W, H) <= TILE * 1.15:
        return [(0, 0, im)]
    xs = sorted({min(max(0, x), W - TILE) for x in range(0, W, TILE // 2)} | {W - TILE})
    ys = sorted({min(max(0, y), H - TILE) for y in range(0, H, TILE // 2)} | {H - TILE})
    return [(x, y, im.crop((x, y, x + TILE, y + TILE))) for y in ys for x in xs]


def cc_sizes(mask, merge=MERGE):
    m = mask.astype(bool)
    if merge:
        m2 = m.copy()
        for dy in range(-merge, merge + 1):
            for dx in range(-merge, merge + 1):
                if dx * dx + dy * dy <= merge * merge:
                    m2 |= np.roll(np.roll(m, dy, 0), dx, 1)
        m = m2
    d = np.zeros_like(m)
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            if dx * dx + dy * dy <= R * R:
                d |= np.roll(np.roll(m, dy, 0), dx, 1)
    e = np.ones_like(d)
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            if dx * dx + dy * dy <= R * R:
                e &= np.roll(np.roll(d, -dy, 0), -dx, 1)
    m = e
    seen = np.zeros(m.shape, bool)
    sizes = []
    H, W = m.shape
    for sy in range(H):
        for sx in range(W):
            if m[sy, sx] and not seen[sy, sx]:
                stack = [(sy, sx)]; seen[sy, sx] = True; sz = 0
                while stack:
                    y, x = stack.pop(); sz += 1
                    for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                        if 0 <= yy < H and 0 <= xx < W and m[yy, xx] and not seen[yy, xx]:
                            seen[yy, xx] = True; stack.append((yy, xx))
                sizes.append(sz)
    return sizes


def seg_tile(tile):
    x = torch.from_numpy(np.asarray(tile, np.float32) / 255.0).permute(2, 0, 1)[None].to('cuda')
    x = (x - torch.tensor(MEAN, device='cuda')[None, :, None, None]) / torch.tensor(STD, device='cuda')[None, :, None, None]
    with torch.no_grad():
        cls_pred, _ = model(x)
    return cls_pred.argmax(1)[0].cpu().numpy().astype(np.uint8)


Q = json.load(open(os.path.join(SRC, 'questions.json')))
for q in Q:
    q['file'] = os.path.join(SRC, q['file'].replace(chr(92), '/').split('/')[-1])
CLASSES = ['background', 'building', 'road', 'water', 'barren', 'forest', 'agriculture', 'playground']
t0 = time.time(); n = 0
recs = []
with torch.no_grad():
    for q in Q:
        n += 1
        im = Image.open(q['file']).convert('RGB')
        W, H = im.size
        full = np.zeros((H, W), np.uint8)
        cntm = np.zeros((H, W), np.uint8)
        for x, y, tile in tiles_of(im):
            seg = seg_tile(tile)
            m = cntm[y:y + TILE, x:x + TILE] == 0
            full[y:y + TILE, x:x + TILE][m] = seg[m]
            cntm[y:y + TILE, x:x + TILE] += 1
        names = q['prompt'].split(', ')
        hit = keyword_class(q['question'], names)
        ci_sfpn = CLASSES.index(hit) if hit is not None and hit in CLASSES else 0
        sizes = cc_sizes(full == ci_sfpn)
        pred = sum(1 for z in sizes if z >= SMIN)
        lo, hi, ans = band(q)
        recs.append({'qid': q['qid'], 'question': q['question'], 'source': q['source'], 'tier': q['tier'],
                     'pred': pred, 'lo': lo, 'hi': hi, 'answer': ans, 'mapped': hit is not None and hit in CLASSES,
                     'chosen_name': hit, 'sfpn_class': hit,
                     'feat': features(sizes, pred)})
        if n % 10 == 0:
            print('progress %d sec/q %.2f' % (n, (time.time() - t0) / n), flush=True)
for r in recs:
    r['correct'] = (r['lo'] is not None and r['lo'] <= r['pred'] <= r['hi'])
cal = [r for r in recs[:CAL_N] if r['mapped'] and r['lo'] is not None]
test = [r for r in recs[CAL_N:] if r['mapped'] and r['lo'] is not None]
excluded = [r for r in recs if r not in cal and r not in test]
t, cal_err, cal_cov = rule_d2_train(cal)
out = {'registered': True, 'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'alpha': ALPHA, 'cal_n': len(cal),
       'test_n': len(test), 'excluded_unmapped': sum(1 for r in recs if not r['mapped']),
       'cal_threshold': t, 'cal_error': cal_err, 'cal_coverage': cal_cov, 'sets': {}, 'per_source': {}}
for name, rs, dl in (('calibration(D0)', cal, [True] * len(cal)),
                     ('test(D0)', test, [True] * len(test)),
                     ('test(D1)', test, [rule_d1(r['feat']) for r in test]),
                     ('test(D2)', test, [rule_d2(r['feat'], t) for r in test]),
                     ('test(D3)', test, [r['correct'] for r in test])):
    out['sets'][name] = score(rs, dl)
for src in sorted({r['source'] for r in test}):
    rs = [r for r in test if r['source'] == src]
    out['per_source'][src] = {'n': len(rs),
                              'D0': score(rs, [True] * len(rs)),
                              'D2': score(rs, [rule_d2(r['feat'], t) for r in rs])}
crit = out['sets']
d2, d0 = crit['test(D2)'], crit['test(D0)']
out['criteria'] = {
    'P1': {'met': bool(d2['full'] >= d0['full'] + 0.05 and (d2['selective'] or 0) >= 0.60), 'd2_full': d2['full'], 'd0_full': d0['full']},
    'P2': {'met': bool(d2['full'] >= 0.466)},
    'S1': {'met': bool(crit['test(D1)']['coverage'] >= 0.50 and (crit['test(D1)']['selective'] or 0) >= 0.55)},
    'S3': {'met': bool((d2['selective'] is not None and 1 - d2['selective'] <= ALPHA + 0.08))}}
json.dump(out, open(OUT, 'w'), indent=1)
print('written', OUT)
print('criteria:', {k: v['met'] for k, v in out['criteria'].items()})
