# tiling_inference.py - Tiled inference helpers for high-resolution images
# AI-Based Hygiene & Safety Monitoring System
import numpy as np
from ultralytics import YOLO
import cv2
import torch

# Detect device once at module level
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def tile_image(img, tile_size=640, overlap=0.2):
    h,w = img.shape[:2]
    step = int(tile_size * (1-overlap))
    tiles = []
    coords = []
    for y in range(0, max(1, h-tile_size+1), step):
        for x in range(0, max(1, w-tile_size+1), step):
            tile = img[y:y+tile_size, x:x+tile_size]
            tiles.append(tile)
            coords.append((x,y))
    # ensure last row/col included
    if h % step != 0:
        y = max(0, h-tile_size)
        for x in range(0, max(1, w-tile_size+1), step):
            tiles.append(img[y:y+tile_size, x:x+tile_size])
            coords.append((x,y))
    if w % step != 0:
        x = max(0, w-tile_size)
        for y in range(0, max(1, h-tile_size+1), step):
            tiles.append(img[y:y+tile_size, x:x+tile_size])
            coords.append((x,y))
    if w % step !=0 and h % step !=0:
        tiles.append(img[max(0,h-tile_size):h, max(0,w-tile_size):w])
        coords.append((max(0,w-tile_size), max(0,h-tile_size)))
    return tiles, coords

def merge_tile_results(results, coords, img_shape, conf_thres=0.25):
    # results: list of model output arrays in xyxy format with conf and cls
    all_boxes = []
    for res, (x_off,y_off) in zip(results, coords):
        # res expected shape Nx6 => [x1,y1,x2,y2,conf,class]
        for det in res:
            x1,y1,x2,y2,conf,cls = det
            if conf < conf_thres: continue
            all_boxes.append([x1 + x_off, y1 + y_off, x2 + x_off, y2 + y_off, conf, int(cls)])
    if not all_boxes:
        return []
    arr = np.array(all_boxes)
    # apply NMS per class
    keep_boxes = []
    import torchvision
    for cls in np.unique(arr[:,5]):
        mask = arr[:,5] == cls
        boxes = arr[mask][:,:4]
        scores = arr[mask][:,4]
        if len(boxes)==0: continue
        boxes_t = torch.tensor(boxes, dtype=torch.float32)
        scores_t = torch.tensor(scores, dtype=torch.float32)
        ids = torchvision.ops.nms(boxes_t, scores_t, iou_threshold=0.45)
        for i in ids:
            bx = boxes_t[i].tolist()
            sc = float(scores_t[i])
            keep_boxes.append([bx[0],bx[1],bx[2],bx[3], sc, int(cls)])
    return keep_boxes

def run_tiled_inference(model, image_bgr, tile_size=640, overlap=0.2, conf=0.25):
    tiles, coords = tile_image(image_bgr, tile_size=tile_size, overlap=overlap)
    results = []
    for tile in tiles:
        # ultralytics expects RGB arrays
        tile_rgb = tile[:, :, ::-1]
        out = model.predict(source=tile_rgb, conf=conf, imgsz=tile_size, device=DEVICE, verbose=False)
        # get xyxy numpy detections; ultralytics returns list of Results per image
        dets = []
        for r in out:
            # use r.boxes.xyxy and r.boxes.conf and r.boxes.cls
            if hasattr(r, 'boxes') and len(r.boxes) > 0:
                xyxy = r.boxes.xyxy.cpu().numpy()
                confs = r.boxes.conf.cpu().numpy()
                cls = r.boxes.cls.cpu().numpy()
                for (x1,y1,x2,y2),c,cc in zip(xyxy, confs, cls):
                    dets.append([float(x1),float(y1),float(x2),float(y2), float(c), int(cc)])
        results.append(dets)
    merged = merge_tile_results(results, coords, image_bgr.shape, conf_thres=conf)
    return merged
