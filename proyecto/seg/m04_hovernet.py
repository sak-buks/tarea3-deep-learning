"""Modelo 2 del preregistro: Hover-Net ligero, implementación propia en PyTorch (Graham et al., 2019).

- Encoder ResNet-34 preentrenado en ImageNet (torchvision); dos decodificadores tipo U-Net con skips:
  NP (fondo/célula, CE + Dice) y HV (mapas horizontal/vertical, MSE + MSGE).
- Post-proceso: gradientes Sobel de los mapas HV -> energía -> marcadores -> watershed (parámetros ajustados en val).
- Sin HPO (configuración fija, ver run.json): desviación declarada del preregistro por presupuesto.

Uso: python m04_hovernet.py [--seeds 0 1 2] [--epochs 120] [--prueba]
"""
from __future__ import annotations
import argparse, itertools, time
import numpy as np
import common as C
import post

MODEL = "hovernet"
CFG = dict(lr=5e-4, crop=256, bs=8, encoder="resnet34", w_hv=2.0)
PESOS = C.RAIZ / "salidas" / "seg_pesos"


# ----------------------------------------------------------------------------- objetivos
def hv_map(lbl: np.ndarray) -> np.ndarray:
    """(2, H, W) float32: distancia horizontal y vertical al centro de masa de cada instancia, normalizada a [-1, 1]."""
    lbl = C.relabel_sequential(lbl); n = int(lbl.max())
    out = np.zeros((2,) + lbl.shape, np.float32)
    if n == 0:
        return out
    m = lbl > 0; L = lbl[m]
    yy, xx = np.nonzero(m)
    cnt = np.maximum(np.bincount(L, minlength=n + 1), 1)
    for k, coord in enumerate((xx, yy)):
        c = coord.astype(np.float32)
        d = c - (np.bincount(L, c, n + 1) / cnt)[L]
        lo = np.zeros(n + 1, np.float32); hi = np.zeros(n + 1, np.float32)
        np.minimum.at(lo, L, d); np.maximum.at(hi, L, d)
        out[k][m] = np.where(d < 0, d / np.maximum(-lo[L], 1e-6), d / np.maximum(hi[L], 1e-6))
    return out


# ----------------------------------------------------------------------------- red
def build(pretrained=True):
    import torch, torch.nn as nn, torchvision

    def cbr(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class Decoder(nn.Module):
        def __init__(self, ch_enc, out_ch):
            super().__init__()
            c5, c4, c3, c2, c1 = ch_enc            # strides 32, 16, 8, 4, 2
            self.d4 = nn.Sequential(cbr(c5 + c4, 256), cbr(256, 256))
            self.d3 = nn.Sequential(cbr(256 + c3, 128), cbr(128, 128))
            self.d2 = nn.Sequential(cbr(128 + c2, 64), cbr(64, 64))
            self.d1 = nn.Sequential(cbr(64 + c1, 32), cbr(32, 32))
            self.d0 = nn.Sequential(cbr(32 + 3, 32), nn.Conv2d(32, out_ch, 1))

        def forward(self, feats, x):
            f1, f2, f3, f4, f5 = feats
            up = lambda a, b: torch.nn.functional.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False)
            y = self.d4(torch.cat([up(f5, f4), f4], 1))
            y = self.d3(torch.cat([up(y, f3), f3], 1))
            y = self.d2(torch.cat([up(y, f2), f2], 1))
            y = self.d1(torch.cat([up(y, f1), f1], 1))
            return self.d0(torch.cat([up(y, x), x], 1))

    class HoverLite(nn.Module):
        def __init__(self):
            super().__init__()
            w = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            r = torchvision.models.resnet34(weights=w)
            self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)        # /2, 64
            self.pool = r.maxpool
            self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4   # /4 64, /8 128, /16 256, /32 512
            ch = (512, 256, 128, 64, 64)
            self.np_dec, self.hv_dec = Decoder(ch, 2), Decoder(ch, 2)

        def forward(self, x):
            f1 = self.stem(x); f2 = self.l1(self.pool(f1)); f3 = self.l2(f2); f4 = self.l3(f3); f5 = self.l4(f4)
            feats = (f1, f2, f3, f4, f5)
            return self.np_dec(feats, x), torch.tanh(self.hv_dec(feats, x))

    return HoverLite()


def sobel_torch(x):
    import torch
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=x.device, dtype=x.dtype)
    gh = torch.nn.functional.conv2d(x[:, :1], kx.view(1, 1, 3, 3), padding=1)
    gv = torch.nn.functional.conv2d(x[:, 1:], kx.t().reshape(1, 1, 3, 3), padding=1)
    return gh, gv


def loss_fn(np_logit, hv, np_t, hv_t):
    import torch, torch.nn.functional as F
    ce = F.cross_entropy(np_logit, np_t)
    p = torch.softmax(np_logit, 1)[:, 1]; t = (np_t == 1).float()
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    mse = F.mse_loss(hv, hv_t)
    gh, gv = sobel_torch(hv); th, tv = sobel_torch(hv_t)
    m = t[:, None]
    msge = (((gh - th) ** 2 + (gv - tv) ** 2) * m).sum() / (2 * m.sum() + 1e-6)
    return ce + dice + CFG["w_hv"] * (mse + msge)


# ----------------------------------------------------------------------------- post-proceso (Graham et al., 2019)
def to_instances(prob, t_fg=0.5, thr=0.5, ksize=5, min_area=10):
    """prob: (H, W, 3) = (p_célula, hv_h, hv_v)."""
    import cv2
    from scipy import ndimage as ndi
    from skimage.segmentation import watershed
    blb = (prob[..., 0] > t_fg).astype(np.uint8)
    blb = ndi.label(blb)[0]
    blb = (C.remove_small(blb, min_area) > 0).astype(np.uint8)
    hd = cv2.normalize(prob[..., 1], None, 0, 1, cv2.NORM_MINMAX, cv2.CV_32F)
    vd = cv2.normalize(prob[..., 2], None, 0, 1, cv2.NORM_MINMAX, cv2.CV_32F)
    sh = cv2.Sobel(hd, cv2.CV_64F, 1, 0, ksize=ksize); sv = cv2.Sobel(vd, cv2.CV_64F, 0, 1, ksize=ksize)
    sh = 1 - cv2.normalize(sh, None, 0, 1, cv2.NORM_MINMAX, cv2.CV_32F)
    sv = 1 - cv2.normalize(sv, None, 0, 1, cv2.NORM_MINMAX, cv2.CV_32F)
    overall = np.maximum(sh, sv) - (1 - blb); overall[overall < 0] = 0
    dist = -cv2.GaussianBlur((1.0 - overall) * blb, (3, 3), 0)
    marker = blb - (overall >= thr); marker[marker < 0] = 0
    marker = ndi.binary_fill_holes(marker).astype(np.uint8)
    marker = cv2.morphologyEx(marker, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    marker = C.remove_small(ndi.label(marker)[0], max(min_area // 2, 1))
    lbl = watershed(dist, marker, mask=blb).astype(np.int32)
    return C.remove_small(lbl, min_area)


GRID = [dict(t_fg=t, thr=th, ksize=k, min_area=10) for t, th, k in itertools.product([0.4, 0.5, 0.6], [0.4, 0.5, 0.6], [3, 5])]


# ----------------------------------------------------------------------------- datos / entrenamiento
def norm(x):
    x = x.astype(np.float32)
    return (x - x.mean()) / (x.std() + 1e-6)


def batch(X, Y, rng, crop, bs):
    xb = np.empty((bs, 3, crop, crop), np.float32); nb = np.empty((bs, crop, crop), np.int64); hb = np.empty((bs, 2, crop, crop), np.float32)
    for b in range(bs):
        k = rng.integers(len(X)); H, W = X[k].shape
        r0, c0 = rng.integers(0, H - crop + 1), rng.integers(0, W - crop + 1)
        x = norm(X[k, r0:r0 + crop, c0:c0 + crop]); y = Y[k, r0:r0 + crop, c0:c0 + crop]
        rot = rng.integers(4); x, y = np.rot90(x, rot), np.rot90(y, rot)
        if rng.random() < 0.5:
            x, y = x[:, ::-1], y[:, ::-1]
        x = x * rng.uniform(0.8, 1.2) + rng.uniform(-0.2, 0.2)
        xb[b] = x[None]; nb[b] = (y > 0); hb[b] = hv_map(np.ascontiguousarray(y))
    return xb, nb, hb


def predict(net, X, dev):
    import torch
    net.eval(); out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x in X:
            H, W = x.shape; ph, pw = (-H) % 32, (-W) % 32
            xi = np.pad(norm(x), ((0, ph), (0, pw)), mode="reflect")
            t = torch.from_numpy(np.repeat(xi[None, None], 3, 1)).to(dev)
            npl, hv = net(t)
            p = torch.softmax(npl.float(), 1)[0, 1, :H, :W].cpu().numpy(); hv = hv.float()[0, :, :H, :W].cpu().numpy()
            out.append(np.stack([p, hv[0], hv[1]], -1).astype(np.float16))
    return np.stack(out)


def val_loss(net, Xva, Yva, dev):
    import torch
    net.eval(); tot = 0.0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, y in zip(Xva, Yva):
            x, y = x[:512, :512], y[:512, :512]
            t = torch.from_numpy(np.repeat(norm(x)[None, None], 3, 1)).to(dev)
            npl, hv = net(t)
            tot += float(loss_fn(npl.float(), hv.float(), torch.from_numpy((y > 0)[None].astype(np.int64)).to(dev),
                                 torch.from_numpy(hv_map(y)[None]).to(dev)))
    return tot / len(Xva)


def train(seed, Xtr, Ytr, Xva, Yva, max_min, max_epochs, steps, log):
    import torch
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    dev = torch.device("cuda")
    net = build().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=CFG["lr"], weight_decay=1e-4)
    C.reset_vram(); t0 = time.time(); curvas = {"loss": [], "val_loss": []}
    best, best_state, pac = np.inf, None, 0
    for ep in range(max_epochs):
        net.train(); rng = np.random.default_rng([seed, ep]); tot = 0.0
        for _ in range(steps):
            xb, nb, hb = batch(Xtr, Ytr, rng, CFG["crop"], CFG["bs"])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                npl, hv = net(torch.from_numpy(xb).to(dev))
            loss = loss_fn(npl.float(), hv.float(), torch.from_numpy(nb).to(dev), torch.from_numpy(hb).to(dev))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tot += float(loss)
        vl = val_loss(net, Xva, Yva, dev)
        curvas["loss"].append(tot / steps); curvas["val_loss"].append(vl)
        log(f"    época {ep + 1}: loss={tot / steps:.4f} val_loss={vl:.4f} ({(time.time() - t0) / 60:.1f} min)")
        if vl < best:
            best, pac = vl, 0; best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            pac += 1
        if pac >= 5:
            log("    early stopping (paciencia 5)"); break
        if time.time() - t0 > max_min * 60:
            log(f"    tope de tiempo ({max_min} min)"); break
    net.load_state_dict(best_state)
    info = {"seg_entreno": time.time() - t0, "epocas": len(curvas["loss"]), "curvas": curvas, "vram_pico_gb": C.vram_peak_gb(),
            "n_parametros": int(sum(p.numel() for p in net.parameters()))}
    return net, info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    # Presupuesto en épocas (~22 s/época sin competencia): hasta 120 épocas con paciencia 5; minutos solo como seguridad.
    p.add_argument("--max-min", type=float, default=90.0)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--prueba", action="store_true")
    a = p.parse_args()
    n = None
    name = MODEL
    if a.prueba:
        n, a.epochs, a.steps, a.seeds, name = 2, 1, 3, [0], "_prueba_" + MODEL
    log = C.Log(C.OUT / MODEL / f"log{'_prueba' if a.prueba else ''}.txt")
    log(f"Inicio {vars(a)} cfg={CFG}")
    C.build_cache()
    _, Xtr, Ytr = C.load_split("train", n)
    _, Xva, Yva = C.load_split("val", n)
    I_te, Xte, _ = C.load_split("test", n)
    import torch
    for seed in a.seeds:
        if not a.prueba and C.is_done(name, seed):
            log(f"{name} s{seed} ya está hecho; se salta"); continue
        log(f"=== {name} semilla {seed}")
        net, info = train(seed, Xtr, Ytr, Xva, Yva, a.max_min, a.epochs, a.steps, log)
        PESOS.mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), PESOS / f"{name}_s{seed}.pth")
        dev = torch.device("cuda")
        pv = predict(net, Xva, dev)
        t0 = time.time(); pt = predict(net, Xte, dev); t_pred = time.time() - t0
        best_pp, ap_val, res = post.tune(list(pv), list(Yva), GRID, fn=to_instances)
        log(f"  post-proceso {best_pp} AP_val={ap_val:.4f}")
        d = C.run_dir(name, seed); t0 = time.time()
        for i, pr in zip(I_te, pt):
            C.save_pred(d, i, to_instances(pr.astype(np.float32), **best_pp))
        t_pp = time.time() - t0
        if a.prueba:
            log(f"  prueba OK: {len(I_te)} predicciones en {d}"); continue
        df = C.evaluate_run(d, {i: pr[..., 0].astype(np.float32) for i, pr in zip(I_te, pt)})
        C.write_run(d, {"modelo": name, "semilla": seed, "hiperparametros": CFG, "post_proceso": best_pp, "ap_val": ap_val,
                        "rejilla_post": [{"cfg": c, "ap_val": v} for c, v in res], **info,
                        "seg_inferencia_por_imagen": (t_pred + t_pp) / len(I_te), "pesos": str(PESOS / f"{name}_s{seed}.pth")})
        log(f"  {name} s{seed}: AP_test={df.ap.mean():.4f}")
        del net; torch.cuda.empty_cache()
    if not a.prueba:
        C.summarize()


if __name__ == "__main__":
    main()
