import os
import sys
import cv2
import numpy as np

from PIL import Image


def mser(cv_image, color_image):
    vis = cv_image.copy()
    mser = cv2.MSER_create()
    mser.setMinArea(1000)
    # mser.setMaxArea(10000)
    mser.setDelta(2)
    # print(dir(mser))
    mser.setPass2Only(False)
    regions, _ = mser.detectRegions(cv_image)
    for p in regions:
        xmax, ymax = np.amax(p, axis=0)
        xmin, ymin = np.amin(p, axis=0)
        if xmax - xmin > 25 and ymax - ymin > 25:
            cv2.rectangle(color_image, (xmin, ymax),
                          (xmax, ymin), (0, 0, 255), 2)
    return color_image


def blob_detector(gray, image):
    edges = cv2.Canny(gray, 20, 100)
    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        # Get the bounding rectangle
        x, y, w, h = cv2.boundingRect(cnt)

        # Calculate the aspect ratio of the rectangle
        aspect_ratio = float(w) / h

        # Check if the contour is approximately square
        if 0.8 <= aspect_ratio <= 1.2 and w > 25 and h > 25:
            # Draw the rectangle around the contour
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 255), 1)

    cv2.imshow('Detected Icons', image)


def main(argv):
    file_path = argv[1]
    save_path = argv[2]

    color_image = cv2.imread(file_path)
    cv_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)

    # cv2.imwrite(save_path, mser(cv_image, color_image))
    blob_detector(cv_image, color_image)
    cv2.waitKey(0)


if __name__ == '__main__':
    main(sys.argv)
