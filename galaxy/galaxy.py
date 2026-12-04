import copy
import math
import random

import cv2
import numpy as np

NUM_STARS = 20000
XDIMENSION = 500000
YDIMENSION = 200000
ZDIMENSION = 20000
MIN_STAR_SIZE = 20
MAX_STAR_SIZE = 100
FOCAL_LENGTH = 10
ANGULAR_SPEED = 0.0002
SPEED = 2

COLOURS = [
    "#ffffe0",
    "#e0ffff",
    "#f8f8ff",
    "#ffffff",
    "#ffd700",
    "ffff00",
]

green = (255, 255, 255)


class Star:
    def __init__(self):
        self.x = random.uniform(-0.5, 0.5) * XDIMENSION
        self.y = random.uniform(-0.5, 0.5) * YDIMENSION
        self.z = random.uniform(0, 1) * ZDIMENSION
        self.size = random.uniform(
            0, 1) * (MAX_STAR_SIZE - MIN_STAR_SIZE) + MIN_STAR_SIZE

        self.x2d = FOCAL_LENGTH * (self.x / self.z)
        self.y2d = FOCAL_LENGTH * (self.y / self.z)
        self.size2d = FOCAL_LENGTH * (self.size / self.z)
        self.colour = COLOURS[math.floor(
            random.uniform(0, 0.99) * len(COLOURS))]


def createGalaxyVector():
    galaxy = []
    for i in range(0, NUM_STARS):
        x = random.uniform(-0.5, 0.5) * XDIMENSION
        y = random.uniform(-0.5, 0.5) * YDIMENSION
        z = random.uniform(0, 1) * ZDIMENSION
        size = random.uniform(
            0, 1) * (MAX_STAR_SIZE - MIN_STAR_SIZE) + MIN_STAR_SIZE

        x2d = FOCAL_LENGTH * (x / z)
        y2d = FOCAL_LENGTH * (y / z)
        size2d = FOCAL_LENGTH * (size / z)

        galaxy.append([x, y, z, size, x2d, y2d, size2d])

    return galaxy


def updateGalaxyVector(galaxy, time):
    nGalaxy = []
    for star in galaxy:
        x = star[0]
        y = star[1]
        z = star[2]
        size = star[3]
        tmpZ = z - SPEED * time
        newZ = ZDIMENSION if tmpZ <= 0 else tmpZ
        x2d = FOCAL_LENGTH * (x / newZ)
        y2d = FOCAL_LENGTH * (y / newZ)
        size2d = FOCAL_LENGTH * (size / newZ)
        z = newZ

        nGalaxy.append([x, y, z, size, x2d, y2d, size2d])

    return nGalaxy


# def createGalaxy():
#     galaxy = []
#     for i in range(0, NUM_STARS):
#         star = Star()
#         galaxy.append(star)

#     return galaxy


# def updateGalaxy(galaxy, speed, time):
#     for star in galaxy:
#         tmpZ = star.z - speed * time
#         newZ = ZDIMENSION if tmpZ <= 0 else tmpZ
#         star.x2d = FOCAL_LENGTH * (star.x / newZ)
#         star.y2d = FOCAL_LENGTH * (star.y / newZ)
#         star.size2d = FOCAL_LENGTH * (star.size / newZ)
#         star.z = newZ

#     return galaxy


def drawCanvasKeyPoint(galaxy, frame, screenWidth, screenHeight):

    keypoints = []

    for star in galaxy:
        x = star[4]
        y = star[5]
        rad = star[6]
        xScreen = x + screenWidth / 2
        yScreen = screenHeight - (y + screenHeight / 2)

        if (rad < 1):
            keypoints.append(cv2.KeyPoint(xScreen, yScreen, rad))
        else:
            cv2.circle(frame, (round(xScreen), round(yScreen)),
                       round(rad), (255, 255, 255), cv2.FILLED,
                       lineType=cv2.LINE_AA)

    return cv2.drawKeypoints(frame, keypoints, np.array(
        []), (255, 255, 255), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)


def drawCanvasVector(galaxy, img, screenWidth, screenHeight):
    for star in galaxy:
        x = star[4]
        y = star[5]
        rad = star[6]
        xScreen = x + screenWidth / 2
        yScreen = screenHeight - (y + screenHeight / 2)
        # print(xScreen)
        # print(yScreen)
        # print(rad)

        cv2.circle(img, (round(xScreen), round(yScreen)),
                   round(rad), (255, 255, 255), cv2.FILLED,
                   lineType=cv2.LINE_AA)


def drawCanvas(galaxy, img, screenWidth, screenHeight):
    for star in galaxy:
        x = star.x2d
        y = star.y2d
        rad = star.size2d
        xScreen = x + screenWidth / 2
        yScreen = screenHeight - (y + screenHeight / 2)
        # print(xScreen)
        # print(yScreen)
        # print(rad)

        cv2.circle(img, (round(xScreen), round(yScreen)),
                   round(rad), green, -1)


def createGalaxyTravel(numFrames):
    frames = []
    galaxy = createGalaxyVector()
    frames.append(galaxy)
    time = 1
    for i in range(0, numFrames-1):
        galaxy = updateGalaxyVector(galaxy, time)
        frames.append(galaxy)
    return frames


def startGalaxy():
    fourcc = cv2.VideoWriter_fourcc('m', 'p', '4', 'v')
    screenWidth = 3840
    screenHeight = 2160
    video = cv2.VideoWriter('output3.avi', fourcc, 24.0,
                            (screenWidth, screenHeight))
    img = cv2.imread('./nebula.jpeg')  # 3840;2160
    small = cv2.resize(img, (0, 0), fx=1, fy=1)
    frames = 1000
    travel = createGalaxyTravel(frames)
    print('Done')
    cnt = 0
    for trip in travel:
        frame = small.copy()
        # drawCanvas(travel[cnt], frame, screenWidth, screenHeight)
        # drawCanvasVector(trip, frame, screenWidth, screenHeight)
        frame = drawCanvasKeyPoint(
            trip, frame, screenWidth, screenHeight)
        # pt1 = cv2.KeyPoint(100, 200, 10)
        # frame = cv2.drawKeypoints(frame, [pt1], np.array(
        #     []), (0, 200, 0), cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

        video.write(frame)
        # cv2.imshow('galaxy', frame)

        # if cnt >= frames-1:
        #     print('loop')
        #     cnt = 0
        # else:
        #     cnt += 1

        # if cv2.waitKey(1) & 0xFF == ord('q'):
        #     break

    video.release()
    # while (True):
    #     frame = small.copy()
    #     drawCanvas(galaxy, frame, screenWidth, screenHeight)
    #     galaxy = updateGalaxy(galaxy, speed, time)
    #     cv2.imshow('galaxy', frame)

    #     if cv2.waitKey(1) & 0xFF == ord('q'):
    #         break


startGalaxy()

# speed = 1
# time = 1
# galaxy = createGalaxy()
# print(galaxy[0].x2d)
# ugalaxy = updateGalaxy(galaxy, speed, time)
# print(ugalaxy[0].x2d)


# for (let i = starImages.length; i < stars.length; i++) {
#   const x = stars[i].x2d;
#   const y = stars[i].y2d;
#   const rad = stars[i].size2d;

#   if (rad > 0.01) {
#     ctx.fillStyle = stars[i].color;
#     ctx.beginPath();
#     const xScreen = x + window.innerWidth / 2;
#     const yScreen = window.innerHeight - (y + window.innerHeight / 2);
#     ctx.arc(xScreen, yScreen, rad, 0, 2 * Math.PI, false);
#     ctx.fill();
#   }
# }
