"""Modelo 1 del preregistro: Mask R-CNN con backbone Swin-T + FPN (MMDetection 3.3). Corre en el entorno `wdsd_mmdet`.

- Inicializado desde el checkpoint COCO de mmdet (mask-rcnn_swin-t-p4-w7_fpn_1x_coco); una sola clase («célula»).
- Imagen reescalada x1.5 (1056x780; x2 pide ~7.6 GB) y anclas pequeñas (escala 4 -> 16 px = ~11 px en la original),
  porque el 61 % de las instancias mide menos de 16² px. max_per_img = 1000 (hay hasta ~800 células por imagen).
- AdamW lr 5e-5, wd 0.05, AMP, lote 1 (lote 2 a escala x2 pide ~10 GB), número fijo de épocas (sin HPO: desviación declarada por presupuesto).
- Umbral de score ajustado en val (AP); en test se pinta el mapa de etiquetas por score descendente.
- La evaluación (sklearn) se hace aparte en t3_seg: `python evaluar.py --modelo maskrcnn_swint`.

Uso: python m05_maskrcnn.py [--seeds 0 1 2] [--epocas 12] [--prueba]
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import common as C

MODEL = "maskrcnn_swint"
CKPT_URL = ("https://download.openmmlab.com/mmdetection/v2.0/swin/mask_rcnn_swin-t-p4-w7_fpn_1x_coco/"
            "mask_rcnn_swin-t-p4-w7_fpn_1x_coco_20210902_120937-9d6b7cfa.pth")
SCALE = (1408, 1040)          # se sobrescribe con --escala
THRS = [0.3, 0.4, 0.5, 0.6, 0.7]
WORK = C.RAIZ / "salidas" / "mmdet"
COCO = Path(C.os.environ["TAREA3_DATA"]) / "coco"


def build_coco(split: str, n=None) -> Path:
    from pycocotools import mask as mu
    COCO.mkdir(parents=True, exist_ok=True)
    f = COCO / f"{split}{'_n' + str(n) if n else ''}_poly.json"
    if f.exists():
        return f
    images, anns, aid = [], [], 1
    for k, i in enumerate(C.ids(split, n), start=1):
        _, lbl = C.load(i)
        images.append(dict(id=k, file_name=f"{i}.png", height=lbl.shape[0], width=lbl.shape[1]))
        for v in np.unique(lbl):
            if v == 0:
                continue
            m = np.asfortranarray((lbl == v).astype(np.uint8))
            rle = mu.encode(m); area = float(mu.area(rle)); x, y, w, h = mu.toBbox(rle).tolist()
            anns.append(dict(id=aid, image_id=k, category_id=1, segmentation=polygons(m, (x, y, w, h)), area=area,
                             bbox=[x, y, w, h], iscrowd=0)); aid += 1
    f.write_text(json.dumps(dict(images=images, annotations=anns, categories=[dict(id=1, name="cell")])))
    return f


def polygons(m, box):
    """Máscara -> polígonos COCO (contornos externos). Los polígonos se reescalan mucho más rápido que las máscaras
    bitmap en la carga de datos de mmdet (cientos de células por imagen)."""
    import cv2
    cs, _ = cv2.findContours(np.ascontiguousarray(m), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = [c.reshape(-1).astype(float).tolist() for c in cs if len(c) >= 3]
    if not out:
        x, y, w, h = box
        out = [[x, y, x + w, y, x + w, y + h, x, y + h]]
    return out


def make_cfg(seed, epocas, ann_file, work_dir, bs=1, lr=5e-5):
    import mmdet
    from mmengine.config import Config
    base = Path(mmdet.__file__).parent / ".mim" / "configs" / "swin" / "mask-rcnn_swin-t-p4-w7_fpn_1x_coco.py"
    cfg = Config.fromfile(str(base))
    cfg.model.backbone.init_cfg = None
    cfg.model.roi_head.bbox_head.num_classes = 1
    cfg.model.roi_head.mask_head.num_classes = 1
    cfg.model.rpn_head.anchor_generator.scales = [4]
    cfg.model.train_cfg.rpn_proposal.update(nms_pre=4000, max_per_img=2000)
    cfg.model.train_cfg.rcnn.sampler.num = 512
    cfg.model.test_cfg.rpn.update(nms_pre=4000, max_per_img=2000)
    cfg.model.test_cfg.rcnn.update(score_thr=0.05, max_per_img=1000, mask_thr_binary=0.5)
    img_dir = str(data_root()) + "/"
    train_pipeline = [dict(type="LoadImageFromFile"), dict(type="LoadAnnotations", with_bbox=True, with_mask=True, poly2mask=False),
                      dict(type="Resize", scale=SCALE, keep_ratio=True),
                      dict(type="RandomFlip", prob=0.5, direction=["horizontal", "vertical"]), dict(type="PackDetInputs")]
    cfg.test_pipeline = [dict(type="LoadImageFromFile"), dict(type="Resize", scale=SCALE, keep_ratio=True),
                         dict(type="PackDetInputs", meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "scale_factor"))]
    cfg.train_dataloader = dict(batch_size=bs, num_workers=4, persistent_workers=True, sampler=dict(type="DefaultSampler", shuffle=True),
                                batch_sampler=dict(type="AspectRatioBatchSampler"),
                                dataset=dict(type="CocoDataset", data_root="", ann_file=str(ann_file), metainfo=dict(classes=("cell",)),
                                             data_prefix=dict(img=img_dir), filter_cfg=dict(filter_empty_gt=True, min_size=1),
                                             pipeline=train_pipeline))
    cfg.val_dataloader = cfg.test_dataloader = None
    cfg.val_evaluator = cfg.test_evaluator = None
    cfg.val_cfg = cfg.test_cfg = None
    cfg.train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=epocas, val_interval=10 ** 6)
    cfg.param_scheduler = [dict(type="LinearLR", start_factor=0.001, by_epoch=False, begin=0, end=200),
                           dict(type="MultiStepLR", begin=0, end=epocas, by_epoch=True, milestones=[int(epocas * 0.75)], gamma=0.1)]
    cfg.optim_wrapper.type = "AmpOptimWrapper"
    cfg.optim_wrapper.optimizer.lr = lr
    cfg.default_hooks.checkpoint = dict(type="CheckpointHook", interval=1, max_keep_ckpts=1)
    cfg.default_hooks.logger = dict(type="LoggerHook", interval=50)
    cfg.load_from = CKPT_URL
    cfg.work_dir = str(work_dir)
    cfg.randomness = dict(seed=seed, deterministic=False)
    cfg.auto_scale_lr = dict(enable=False, base_batch_size=16)
    return cfg


def patch_nms_amp():
    """mmcv 2.1 + AMP: batched_nms falla al mezclar float16/float32 («Index put requires the source and destination
    dtypes match»). Se envuelve para pasar cajas y scores en float32, en todos los módulos que lo importaron por nombre."""
    import sys
    import mmcv.ops  # noqa: F401
    orig = sys.modules["mmcv.ops.nms"].batched_nms

    def batched_nms_fp32(boxes, scores, idxs, nms_cfg, class_agnostic=False):
        return orig(boxes.float(), scores.float(), idxs, nms_cfg, class_agnostic)

    for mod in list(sys.modules.values()):
        if mod is not None and getattr(mod, "batched_nms", None) is orig:
            mod.batched_nms = batched_nms_fp32


def data_root() -> Path:
    return Path(C.os.environ["TAREA3_DATA"]) / "sartorius" / "train"


def predict_masks(model, img):
    from mmdet.apis import inference_detector
    x = np.repeat(img[..., None], 3, axis=2)
    r = inference_detector(model, x).pred_instances
    return r.masks.cpu().numpy().astype(bool), r.scores.cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epocas", type=int, default=12)
    p.add_argument("--bs", type=int, default=1)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--escala", type=float, default=1.5)
    p.add_argument("--prueba", action="store_true")
    a = p.parse_args()
    global SCALE
    SCALE = (int(round(704 * a.escala)), int(round(520 * a.escala)))
    n, name = None, MODEL
    if a.prueba:
        n, a.seeds, a.epocas, name = 12, [0], 1, "_prueba_" + MODEL
    log = C.Log(C.OUT / MODEL / f"log{'_prueba' if a.prueba else ''}.txt")
    log(f"Inicio {vars(a)}")
    C.build_cache()
    ann_tr = build_coco("train", n)
    import torch
    from mmengine.runner import Runner
    from mmdet.apis import init_detector
    from mmdet.utils import register_all_modules
    register_all_modules()
    import mmdet.models  # noqa: F401  (carga todos los módulos antes de parchear)
    patch_nms_amp()
    from tarea3.metrics_seg import sartorius_score
    _, Xva, Yva = C.load_split("val", n)
    I_te, Xte, _ = C.load_split("test", n)
    for seed in a.seeds:
        d = C.run_dir(name, seed)
        if not a.prueba and (d / "run.json").exists() and len(list((d / "pred_test").glob("*.npz"))) == len(I_te):
            log(f"{name} s{seed} ya está hecho; se salta"); continue
        wd = WORK / f"{name}_s{seed}"
        cfg = make_cfg(seed, a.epocas, ann_tr, wd, a.bs, a.lr)
        ckpt = wd / f"epoch_{a.epocas}.pth"
        if a.prueba:
            cfg.default_hooks.logger.interval = 1
        C.reset_vram(); t0 = time.time()
        if not ckpt.exists():
            log(f"=== {name} semilla {seed}: {a.epocas} épocas")
            if (wd / "last_checkpoint").exists():
                cfg.resume = True; cfg.load_from = None
            runner = Runner.from_cfg(cfg); runner.train()
            del runner; torch.cuda.empty_cache()
        t_train = time.time() - t0
        vram_train = C.vram_peak_gb()
        icfg = cfg.copy()
        icfg.test_dataloader = dict(dataset=dict(type="CocoDataset", data_root="", ann_file="", metainfo=dict(classes=("cell",)),
                                                 pipeline=cfg.test_pipeline))
        model = init_detector(icfg, str(ckpt), device="cuda:0")
        # umbral de score en val
        per = {t: [] for t in THRS}
        for x, g in zip(Xva, Yva):
            ms, sc = predict_masks(model, x)
            for t in THRS:
                keep = sc >= t
                per[t].append(sartorius_score(g.astype(np.int32), C.masks_to_label(ms[keep], sc[keep])[0]))
        res = sorted(((t, float(np.mean(v))) for t, v in per.items()), key=lambda r: -r[1])
        thr, ap_val = res[0]
        log(f"  umbral de score {thr} AP_val={ap_val:.4f}  ({res})")
        t0 = time.time()
        for i, x in zip(I_te, Xte):
            ms, sc = predict_masks(model, x); keep = sc >= thr
            lbl, s = C.masks_to_label(ms[keep], sc[keep])
            C.save_pred(d, i, lbl, s)
        t_inf = (time.time() - t0) / len(I_te)
        curva = []
        logs = sorted(wd.glob("*/vis_data/scalars.json"))
        if logs:
            curva = [json.loads(l) for l in logs[-1].read_text().splitlines() if l.strip()]
        C.write_run(d, {"modelo": name, "semilla": seed, "hiperparametros": {"config_base": "mask-rcnn_swin-t-p4-w7_fpn_1x_coco",
                        "pesos_iniciales": CKPT_URL, "escala": SCALE, "anchor_scales": [4], "max_per_img": 1000, "epocas": a.epocas,
                        "lr": a.lr, "optimizador": "AdamW wd 0.05 (AMP)", "batch": a.bs, "escala": a.escala}, "post_proceso": {"score_thr": thr},
                        "ap_val": ap_val, "rejilla_post": [{"cfg": {"score_thr": t}, "ap_val": v} for t, v in res],
                        "seg_entreno": t_train, "epocas": a.epocas, "curvas": {"mmdet_scalars": curva},
                        "seg_inferencia_por_imagen": t_inf, "vram_pico_gb": vram_train,
                        "n_parametros": int(sum(p.numel() for p in model.parameters())), "pesos": str(ckpt)})
        log(f"  {name} s{seed}: predicciones de test guardadas ({t_inf:.2f} s/imagen); falta evaluar en t3_seg")
        del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
