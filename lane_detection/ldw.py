"""Classic lane detection: edge filtering, bird's-eye warp and histogram peaks.

Usage:
    python ldw.py assets/tonkin/ specs/tonkin.json          # interactive
    python ldw.py assets/tonkin/ specs/tonkin.json --save out/  # save stages
"""
import argparse
import glob
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import argrelextrema

from open_set import open_set

# Bird's-eye view size
BV_WIDTH = 800
BV_HEIGHT = 1200


# Find peaks and returns positions
def find_peaks(img, ndivisions, index, show=False):
    height = img.shape[0]

    window = int(height/ndivisions)
    start = window * (index-1)
    end = start + window

    summ = np.sum(img[start:end, :], axis=0)
    peaks_x = argrelextrema(summ, np.greater, axis=0, order=20)[0]
    peaks_y = summ[peaks_x]
    sort_index = np.argsort(peaks_y, axis=0)

    peaks_x = peaks_x[sort_index][::-1]
    peaks_y = peaks_y[sort_index][::-1]

    mid_peak_y = int((start+end)/2)
    points = []
    for p in peaks_x:
        points.append([p, mid_peak_y])

    points = np.float32(points).reshape(-1, 1, 2)

    if (show):
        print('peaks_x: ', peaks_x)
        print('peaks_y: ', peaks_y)
        print('points: ', points)
        plt.plot(summ)
        plt.plot(peaks_x, peaks_y, 'ro')
        plt.show()

    return points


class ClassicLaneDetector:
    """Hand-tuned pipeline driven by the camera geometry in a specs file."""

    def __init__(self, specs):
        tilt = specs['tilt']
        far_point = specs['far_point']
        near_point = specs['near_point']
        center_point = specs['center_point']
        far_aperture = specs['far_aperture']
        near_aperture = specs['near_aperture']

        # Region of interest: trapezoid on the road, mapped to a rectangle
        self.PA = [center_point-far_aperture+tilt, far_point]
        self.PB = [center_point+far_aperture+tilt, far_point]
        self.PC = [center_point+near_aperture, near_point]
        self.PD = [center_point-near_aperture, near_point]

        src = np.array([self.PA, self.PB, self.PC, self.PD], dtype="float32")
        self.dst = np.array([[0., 0.], [BV_WIDTH, 0.],
                             [BV_WIDTH, BV_HEIGHT], [0., BV_HEIGHT]],
                            dtype="float32")

        self.M = cv2.getPerspectiveTransform(src, self.dst)
        self.M_inverse = cv2.getPerspectiveTransform(self.dst, src)

    def process_frame(self, img):
        """Return (annotated image, filtering panel, bird's-eye view)."""
        img = img.copy()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_filtered = cv2.bilateralFilter(gray, 7, 50, 50)
        edges_filtered = cv2.Canny(gray_filtered, 10, 150)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 5))
        opening = cv2.morphologyEx(edges_filtered, cv2.MORPH_CLOSE, kernel)

        _, hls_binary = cv2.threshold(edges_filtered, 70, 255, cv2.THRESH_BINARY)

        bird_img = cv2.warpPerspective(hls_binary, self.M, (BV_WIDTH, BV_HEIGHT))

        filtering = cv2.hconcat((gray, opening, hls_binary))

        # Fix maximun values in vertical projection
        ndivisions = 10
        points = [[[0., 0.]]]
        for index in range(0, ndivisions+4):
            cpoints = find_peaks(bird_img, ndivisions, index, show=False)
            points = np.concatenate((points, cpoints))

        transformed = cv2.perspectiveTransform(points, self.M_inverse, self.dst)

        for point in transformed[1:]:
            cv2.circle(img, (int(point[0][0]), int(point[0][1])), 2, (255, 0, 0), 3)

        corners = [self.PA, self.PB, self.PC, self.PD]
        for p, q in zip(corners, corners[1:] + corners[:1]):
            cv2.line(img, tuple(np.array(p, dtype=int)),
                     tuple(np.array(q, dtype=int)), (0, 0, 255), 3)

        return img, filtering, bird_img


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('frames', help='folder with the frames (*.png)')
    parser.add_argument('specs', nargs='?', help='camera specs (default: <frames>/specs.json)')
    parser.add_argument('--save', metavar='DIR',
                        help='write the first frame\'s stages to DIR and exit')
    args = parser.parse_args()

    specs = open_set(args.specs or os.path.join(args.frames, 'specs.json'))
    detector = ClassicLaneDetector(specs)
    frames = sorted(glob.glob(os.path.join(args.frames, '*' + specs['ext'])))

    for path in frames:
        img, filtering, bird_img = detector.process_frame(cv2.imread(path))

        if args.save:
            os.makedirs(args.save, exist_ok=True)
            cv2.imwrite(os.path.join(args.save, 'frame000.png'), bird_img)
            cv2.imwrite(os.path.join(args.save, 'intermediate.png'), filtering)
            cv2.imwrite(os.path.join(args.save, 'image.png'), img)
            return

        cv2.imshow('gray,opening,hls_binary', filtering)
        cv2.imshow('bird view', bird_img)
        cv2.imshow('image', img)
        cv2.moveWindow('image', 0, 0)
        if cv2.waitKey(int(1000 / specs['fps'])) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
