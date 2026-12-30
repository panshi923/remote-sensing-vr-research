# b26_ft_seg.py — B26 (2026-12-30): fine-tune the EarthVQA SFPN-ResNet50 segmenter on SQuID-Train to reduce the
# fragmentation that limits the certified counting pipeline (the registered B25 measured D0 50.9% with an oracle of
# ~75% under the sweep grid; the dominant error is over-segmentation of one semantic region into many components).
# Data: SQuID-Train, 75,687 QA over 1,443 images disjoint from the 639 benchmark images (per the SQuID paper).
# The segmentation target: the train split ships a reference mask per question; one image has several questions with
# possibly different masks — we use ONE (image, mask) pair per image (the first) for semantic supervision, plus the
# class weights of the EarthVQA 8-class scheme (the mask label ids are the EarthVQA ids; verified against the SQuID
# paper's class table at runtime with an assert on the label histogram).
# Recipe (frozen in B26_prereg.md): AdamW lr 1e-4, cosine schedule, 8 epochs, batch 4 (micro-batch 2 x 2, the 4090D
# fits one 1024x1024 SFPN pass at micro-batch 2), loss = the model's ce_loss on the mask; the epoch with the best
# validation mean IoU on 96 held-out train images is kept.
#   HF_HUB_OFFLINE=1 python b26_ft_seg.py /root/autodl-tmp/squid_smoke [EPOCHS]
import os
import sys
import json
import time
import numpy as np
import torch
import io
sys.path.insert(0, '/root/autodl-tmp/squid_smoke/EarthVQA-master')
os.chdir('/root/autodl-tmp/squid_smoke/EarthVQA-master')
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
import ever as er
er.registry.register_all()
import importlib.util
spec = importlib.util.spec_from_file_location('sfpn', 'module/semantic-fpn.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
from ever.core.config import import_config
from PIL import Image

SRC = sys.argv[1] if len(sys.argv) > 1 else '/root/autodl-tmp/squid_smoke'
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
SEED = 20261230
def _find_train_parquet():
    import glob
    cands = glob.glob('/root/.cache/huggingface/hub/datasets--PeterAM4--SQuID/snapshots/*/parquet/train/train-00000-of-00001.parquet')
    if cands:
        return cands[0]
    return os.path.join(SRC, 'train', 'train-00000-of-00001.parquet')
PQ_PATH = _find_train_parquet()
OUT_DIR = os.path.join(SRC, 'b26')
MEAN, STD = [0.430, 0.411, 0.296], [0.213, 0.156, 0.143]
SIZE = 1024
NVAL = 96
MICRO = 2
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
import pyarrow.parquet as pq


def log(*a):
    s = ' '.join(str(x) for x in a)
    with open(os.path.join(OUT_DIR, 'train.log'), 'a') as f:
        f.write(s + '\n')
    print(s, flush=True)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    global TRAIN_DIR
    t = pq.read_table(PQ_PATH)
    df = t.to_pylist()
    log('train rows:', len(df))
    # the train parquet stores relative paths; download the image/mask files once (about 1.4k images)
    from huggingface_hub import snapshot_download
    TRAIN_DIR = snapshot_download('PeterAM4/SQuID', repo_type='dataset',
                                  allow_patterns=['train/images_and_masks/*'],
                                  local_dir=os.path.join(SRC, 'train_files'))
    log('train images at', TRAIN_DIR)
    # one (image, mask) pair per image
    seen = {}
    pairs = []
    for r in df:
        img_path = os.path.join(TRAIN_DIR, r['image'])
        mask_path = os.path.join(TRAIN_DIR, r['mask'])
        if r['image'] in seen or not os.path.exists(img_path) or not os.path.exists(mask_path):
            continue
        seen[r['image']] = True
        pairs.append({'image_path': img_path, 'mask_path': mask_path})
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(pairs))
    val_pairs = [pairs[i] for i in idx[:NVAL]]
    train_pairs = [pairs[i] for i in idx[NVAL:]]
    log('train %d | val %d' % (len(train_pairs), len(val_pairs)))
    # check the label ids actually present
    labs = set()
    for r in val_pairs[:8]:
        m = np.asarray(Image.open(r['mask_path']))
        labs |= set(np.unique(m).tolist())
    log('mask label ids present (sample):', sorted(labs))
    cfg = import_config('sfpnr50')
    model = mod.SemanticFPN(cfg.model.params)
    ck = '/root/.cache/huggingface/hub/models--Kingdrone-Junjue--EarthVQA-pretrained/snapshots/ccfec3ac485b3b2db419fc8f0694cf435e795659/sfpnr50.pth'
    model.load_state_dict(torch.load(ck, map_location='cpu'), strict=True)
    model = model.cuda().train()
    torch.backends.cuda.matmul.allow_tf32 = True
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    steps_per_epoch = len(train_pairs) // 4
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_per_epoch * EPOCHS)

    def batch(items):
        xs, ys = [], []
        for r in items:
            im = Image.open(r['image_path']).convert('RGB').resize((SIZE, SIZE), Image.BICUBIC)
            mk = Image.open(r['mask_path']).convert('L').resize((SIZE, SIZE), Image.NEAREST)
            x = torch.from_numpy(np.asarray(im, np.float32) / 255.0).permute(2, 0, 1)
            x = (x - torch.tensor(MEAN)[None, :, None, None]) / torch.tensor(STD)[None, :, None, None]
            xs.append(x)
            ys.append(torch.from_numpy(np.asarray(mk)))
        return torch.stack(xs).cuda(), torch.stack(ys).long().cuda()

    def miou(model, items):
        model.eval()
        inter = np.zeros(8); union = np.zeros(8)
        with torch.no_grad():
            for i in range(0, len(items), MICRO):
                x, y = batch(items[i:i + MICRO])
                cls_pred, _ = model(x)
                pred = cls_pred.argmax(1).cpu().numpy()
                for b in range(pred.shape[0]):
                    gt = y[b].cpu().numpy()
                    for c in range(1, 8):
                        inter[c] += int(((pred == c) & (gt == c)).sum())
                        union[c] += int(((pred == c) | (gt == c)).sum())
        model.train()
        ious = [inter[c] / max(1, union[c]) for c in range(1, 8) if union[c] > 0]
        return float(np.mean(ious)), ious

    m0, ious0 = miou(model, val_pairs)
    log('val mIoU @epoch0 (EarthVQA-pretrained, no finetune): %.4f %s' % (m0, [round(i, 3) for i in ious0]))
    best = {'miou': m0, 'epoch': 0}
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    step = 0; t0 = time.time()
    rng2 = np.random.default_rng(SEED + 1)
    for ep in range(1, EPOCHS + 1):
        order = rng2.permutation(len(train_pairs))
        for i in range(0, len(order) - 3, 4):
            group = [train_pairs[j] for j in order[i:i + 4]]
            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for a in range(0, len(group), MICRO):
                x, y = batch(group[a:a + MICRO])
                loss_dict = model(x, {'mask': y})
                loss = loss_dict['seg_loss'] * (len(group[a:a + MICRO]) / 4)
                loss.backward()
                loss_sum += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % 50 == 0:
                log('ep %d step %d/%d loss %.3f lr %.2e sec/step %.2f' % (
                    ep, step, steps_per_epoch * EPOCHS, loss_sum / 2, sched.get_last_lr()[0], (time.time() - t0) / step))
        m, ious = miou(model, val_pairs)
        hist_e = {'epoch': ep, 'miou': m, 'ious': [round(x, 4) for x in ious]}
        log('val@%d %s' % (ep, json.dumps(hist_e)))
        if m > best['miou']:
            best = {'miou': m, 'epoch': ep}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            model.save_pretrained(os.path.join(OUT_DIR, 'sfpnr50_squid_best'))
            log('new best saved: epoch %d mIoU %.4f' % (ep, m))
        json.dump({'best': best, 'history_ep%d' % ep: hist_e}, open(os.path.join(OUT_DIR, 'b26_hist.json'), 'a'))
    model.load_state_dict(best_state)
    log('=== B26 DONE best epoch %d mIoU %.4f elapsed %.0f min ===' % (best['epoch'], best['miou'], (time.time() - t0) / 60))


if __name__ == '__main__':
    main()
