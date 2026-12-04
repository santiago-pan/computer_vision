# Converts a folder with frames into a video
import cv2
import numpy as np

green = (0, 255, 0)


def convert():
    # fourcc = cv2.VideoWriter_fourcc('m', 'p', '4', 'v')
    # video = cv2.VideoWriter('output2.avi', fourcc, 20.0, (1920, 886))
    frameCnt = 101
    while (True):
        # for i in range(101,258):
        img = cv2.imread('./frames/' + str(frameCnt) + '.png')
        cv2.circle(img, (100, 200+frameCnt), 2, green, 1)
        # video.write(img)
        cv2.imshow('detection', img)
        if frameCnt >= 258:
            frameCnt = 101
        else:
            frameCnt += 1

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # video.release()


convert()
