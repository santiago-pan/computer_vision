"""Deep-learning lane detection with Ultra-Fast Lane Detection v2 (UFLDv2).

Self-contained inference for the CULane ResNet-18 model from
"Ultra Fast Deep Lane Detection with Hybrid Anchor Driven Ordinal
Classification" (Qin et al., TPAMI 2022). The network definition follows the
official MIT-licensed code: https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2

Usage:
    python ufld.py assets/tonkin/             # interactive
    python ufld.py assets/tonkin/ --save out/ # write annotated frames
"""
import argparse
import glob
import os

import cv2
import numpy as np
import torch
import torchvision

# CULane ResNet-18 configuration (configs/culane_res18.py)
TRAIN_WIDTH, TRAIN_HEIGHT = 1600, 320
CROP_RATIO = 0.6
NUM_ROW, NUM_COL = 72, 81            # row and column anchors
NUM_CELL_ROW, NUM_CELL_COL = 200, 100  # grid cells per anchor
NUM_LANES = 4
ROW_ANCHOR = np.linspace(0.42, 1, NUM_ROW)
COL_ANCHOR = np.linspace(0, 1, NUM_COL)
CULANE_ASPECT = 1640 / 590            # width / height of CULane images

LANE_COLORS = [(255, 128, 0), (0, 255, 0), (0, 255, 0), (255, 128, 0)]  # BGR


class ParsingNet(torch.nn.Module):
    """ResNet backbone + 1x1 conv + MLP that classifies lane positions on anchors."""

    def __init__(self):
        super().__init__()
        self.dim1 = NUM_CELL_ROW * NUM_ROW * NUM_LANES
        self.dim2 = NUM_CELL_COL * NUM_COL * NUM_LANES
        self.dim3 = 2 * NUM_ROW * NUM_LANES
        self.dim4 = 2 * NUM_COL * NUM_LANES
        self.input_dim = TRAIN_HEIGHT // 32 * TRAIN_WIDTH // 32 * 8

        resnet = torchvision.models.resnet18(weights=None)
        self.model = torch.nn.Sequential()  # named like the original for weight loading
        for name in ['conv1', 'bn1', 'relu', 'maxpool', 'layer1', 'layer2', 'layer3', 'layer4']:
            self.model.add_module(name, getattr(resnet, name))

        self.pool = torch.nn.Conv2d(512, 8, 1)
        self.cls = torch.nn.Sequential(
            torch.nn.LayerNorm(self.input_dim),
            torch.nn.Linear(self.input_dim, 2048),
            torch.nn.ReLU(),
            torch.nn.Linear(2048, self.dim1 + self.dim2 + self.dim3 + self.dim4),
        )

    def forward(self, x):
        fea = self.pool(self.model(x)).view(-1, self.input_dim)
        out = self.cls(fea)
        d1, d2, d3 = self.dim1, self.dim1 + self.dim2, self.dim1 + self.dim2 + self.dim3
        return {
            'loc_row': out[:, :d1].view(-1, NUM_CELL_ROW, NUM_ROW, NUM_LANES),
            'loc_col': out[:, d1:d2].view(-1, NUM_CELL_COL, NUM_COL, NUM_LANES),
            'exist_row': out[:, d2:d3].view(-1, 2, NUM_ROW, NUM_LANES),
            'exist_col': out[:, d3:].view(-1, 2, NUM_COL, NUM_LANES),
        }


def pred2coords(pred, width, height, local_width=1):
    """Decode anchor classifications into lanes of (x, y) image points."""
    loc_row, loc_col = pred['loc_row'].cpu(), pred['loc_col'].cpu()
    max_row, valid_row = loc_row.argmax(1), pred['exist_row'].argmax(1).cpu()
    max_col, valid_col = loc_col.argmax(1), pred['exist_col'].argmax(1).cpu()

    lanes = []
    # The two ego lanes (1, 2) are read on row anchors, the side lanes (0, 3) on column anchors
    for i in [0, 1, 2, 3]:
        rows = i in (1, 2)
        valid, max_idx, loc = (valid_row, max_row, loc_row) if rows else (valid_col, max_col, loc_col)
        num_grid, num_cls = loc.shape[1], loc.shape[2]
        points = []
        if valid[0, :, i].sum() > (num_cls / 2 if rows else num_cls / 4):
            for k in range(num_cls):
                if not valid[0, k, i]:
                    continue
                idx = torch.arange(max(0, max_idx[0, k, i] - local_width),
                                   min(num_grid - 1, max_idx[0, k, i] + local_width) + 1)
                pos = (loc[0, idx, k, i].softmax(0) * idx.float()).sum() + 0.5
                if rows:
                    points.append((int(pos / (num_grid - 1) * width), int(ROW_ANCHOR[k] * height)))
                else:
                    points.append((int(COL_ANCHOR[k] * width), int(pos / (num_grid - 1) * height)))
        lanes.append(points)
    return lanes


class UFLDv2Detector:
    def __init__(self, weights='weights/culane_res18.pth', device=None):
        if device is None:
            device = 'mps' if torch.backends.mps.is_available() else \
                     'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)

        state = torch.load(weights, map_location='cpu', weights_only=True)['model']
        state = {k.removeprefix('module.'): v for k, v in state.items()}
        self.net = ParsingNet()
        self.net.load_state_dict(state)
        self.net.to(self.device).eval()

        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    @torch.no_grad()
    def detect(self, img):
        """Return 4 lanes (left-left, left, right, right-right) as lists of points."""
        h, w = img.shape[:2]
        # Crop the bottom of the frame to CULane's aspect ratio so the road
        # geometry matches what the network was trained on
        crop_h = min(h, int(round(w / CULANE_ASPECT)))
        top = h - crop_h
        roi = cv2.cvtColor(img[top:], cv2.COLOR_BGR2RGB)

        resized = cv2.resize(roi, (TRAIN_WIDTH, int(TRAIN_HEIGHT / CROP_RATIO)))
        x = torch.from_numpy(resized).permute(2, 0, 1).float() / 255
        x = ((x - self.mean) / self.std)[:, -TRAIN_HEIGHT:]
        pred = self.net(x.unsqueeze(0).to(self.device))

        lanes = pred2coords(pred, w, crop_h)
        return [[(x, y + top) for x, y in lane] for lane in lanes]


def draw_lanes(img, lanes):
    img = img.copy()
    for lane, color in zip(lanes, LANE_COLORS):
        for x, y in lane:
            cv2.circle(img, (x, y), 4, color, -1)
    return img


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('frames', help='folder with the frames (*.png)')
    parser.add_argument('--weights', default='weights/culane_res18.pth')
    parser.add_argument('--save', metavar='DIR', help='write annotated frames to DIR')
    args = parser.parse_args()

    detector = UFLDv2Detector(args.weights)
    for path in sorted(glob.glob(os.path.join(args.frames, '*.png'))):
        out = draw_lanes(cv2.imread(path), detector.detect(cv2.imread(path)))
        if args.save:
            os.makedirs(args.save, exist_ok=True)
            cv2.imwrite(os.path.join(args.save, os.path.basename(path)), out)
            continue
        cv2.imshow('UFLDv2', out)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
