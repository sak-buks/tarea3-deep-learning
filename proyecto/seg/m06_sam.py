"""Modelo 5 del preregistro: SAM ViT-B, solo inferencia (sin fine-tuning, declarado fuera del presupuesto).

  --modo auto       generador automático (rejilla 48x48 puntos: más densa que la de defecto, 32, por las células pequeñas; 64 tarda ~70 s/imagen); se descartan máscaras > 5 %
                    de la imagen (fondo). Parámetros fijos a priori (cero-shot puro).
  --modo box_gt     prompts de caja con las cajas de la referencia (cota superior «oráculo», no comparable con el resto).
  --modo box_det    prompts de caja con las cajas de las instancias predichas por el detector (Mask R-CNN s0 por
                    defecto, `--fuente`), con el orden de pintado según el score del detector.
Todas son deterministas: una sola corrida (s0).
"""
from __future__ import annotations
import argparse, time, urllib.request
import numpy as np
import common as C

CKPT = C.RAIZ / "salidas" / "seg_pesos" / "sam_vit_b_01ec64.pth"
URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
AUTO = dict(points_per_side=48, points_per_batch=128, pred_iou_thresh=0.80, stability_score_thresh=0.85,
            box_nms_thresh=0.7, min_mask_region_area=0)   # el filtro interno falla con torchvision reciente (CPU/CUDA);
MIN_AREA = 10                                        # se aplica remove_small(10) al mapa final


def load_sam():
    import torch
    from segment_anything import sam_model_registry
    if not CKPT.exists():
        CKPT.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, CKPT)
    return sam_model_registry["vit_b"](checkpoint=str(CKPT)).to("cuda").eval()


def patch_amg_nms():
    """Con muchas cajas (rejilla 64x64) torchvision usa la ruta «vanilla» de batched_nms, que falla si SAM pasa cajas en
    CUDA y scores en CPU. Se alinean los dispositivos."""
    import segment_anything.automatic_mask_generator as amg
    orig = amg.batched_nms
    amg.batched_nms = lambda boxes, scores, idxs, iou_threshold: orig(boxes, scores.to(boxes.device), idxs.to(boxes.device), iou_threshold)


def rgb(img):
    return np.repeat(img[..., None], 3, axis=2)


def boxes_from_label(lbl, scores=None):
    from scipy import ndimage as ndi
    sl = ndi.find_objects(lbl.astype(np.int32))
    bx, sc = [], []
    for k, s in enumerate(sl):
        if s is None:
            continue
        bx.append([s[1].start, s[0].start, s[1].stop, s[0].stop]); sc.append(1.0 if scores is None else float(scores[k]))
    return np.asarray(bx, np.float32).reshape(-1, 4), np.asarray(sc, np.float32)


def segment_boxes(pred, img, boxes, det_scores=None, chunk=128):
    import torch
    pred.set_image(rgb(img))
    masks, scores = [], []
    for k in range(0, len(boxes), chunk):
        b = torch.as_tensor(boxes[k:k + chunk], device="cuda")
        tb = pred.transform.apply_boxes_torch(b, img.shape[:2])
        m, iou, _ = pred.predict_torch(point_coords=None, point_labels=None, boxes=tb, multimask_output=False)
        masks.append(m[:, 0].cpu().numpy()); scores.append(iou[:, 0].float().cpu().numpy())
    if not masks:
        return np.zeros(img.shape, np.int32), np.zeros(0, np.float32)
    masks = np.concatenate(masks); scores = np.concatenate(scores)
    order_scores = scores if det_scores is None else det_scores
    lbl, s = C.masks_to_label(masks, order_scores)
    return lbl, s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modo", choices=["auto", "box_gt", "box_det"], required=True)
    p.add_argument("--fuente", default="maskrcnn_swint/s0")
    p.add_argument("--prueba", action="store_true")
    a = p.parse_args()
    name = {"auto": "sam_vitb_auto", "box_gt": "sam_vitb_box_gt_oraculo", "box_det": "sam_vitb_box_" + a.fuente.split("/")[0]}[a.modo]
    if a.prueba:
        name = "_prueba_" + name
    log = C.Log(C.OUT / name / "log.txt")
    log(f"Inicio {vars(a)}")
    if not a.prueba and C.is_done(name, 0):
        log("ya está hecho"); return
    C.build_cache()
    I, X, Y = C.load_split("test", 2 if a.prueba else None)
    C.reset_vram()
    sam = load_sam()
    from segment_anything import SamAutomaticMaskGenerator, SamPredictor
    d = C.run_dir(name, 0); t0 = time.time()
    import torch
    with torch.inference_mode():
        if a.modo == "auto":
            patch_amg_nms()
            gen = SamAutomaticMaskGenerator(sam, **AUTO)
            for i, x in zip(I, X):
                anns = [m for m in gen.generate(rgb(x)) if m["area"] <= 0.05 * x.size]
                lbl, s = C.masks_to_label([m["segmentation"] for m in anns], [m["predicted_iou"] for m in anns], min_area=MIN_AREA)
                C.save_pred(d, i, lbl, s)
        else:
            pred = SamPredictor(sam)
            for i, x, y in zip(I, X, Y):
                if a.modo == "box_gt":
                    bx, ds = boxes_from_label(y); ds = None
                else:
                    f = np.load(C.OUT / a.fuente / "pred_test" / f"{i}.npz")
                    bx, ds = boxes_from_label(f["lbl"], f["scores"] if "scores" in f else None)
                lbl, s = segment_boxes(pred, x, bx, ds)
                C.save_pred(d, i, lbl, s)
    t_inf = (time.time() - t0) / len(I)
    log(f"{name}: {t_inf:.2f} s/imagen")
    if a.prueba:
        log(f"prueba OK: {len(I)} predicciones en {d}"); return
    df = C.evaluate_run(d)
    C.write_run(d, {"modelo": name, "semilla": 0, "hiperparametros": {"checkpoint": "sam_vit_b_01ec64", "modo": a.modo,
                    **(AUTO if a.modo == "auto" else {"fuente_cajas": a.fuente if a.modo == "box_det" else "referencia (oráculo)"})},
                    "seg_entreno": 0.0, "seg_inferencia_por_imagen": t_inf, "vram_pico_gb": C.vram_peak_gb(),
                    "n_parametros": int(sum(p.numel() for p in sam.parameters()))})
    log(f"{name}: AP_test={df.ap.mean():.4f}")
    C.summarize()


if __name__ == "__main__":
    main()
