"""Real-time banknote recognition from a webcam.

Usage:
    python note_detector.py                    # learned ALIKED + LightGlue
    python note_detector.py --method akaze     # the original 2019 AKAZE pipeline
    python note_detector.py --record out.mp4   # also save the annotated video
Press q to quit.
"""
import argparse

import cv2

from matchers import METHODS, draw_detection, load_references


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--method', choices=METHODS, default='lightglue')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--record', metavar='FILE', help='save the annotated video')
    args = parser.parse_args()

    matcher = METHODS[args.method](load_references())
    cap = cv2.VideoCapture(args.camera)
    writer = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        out = draw_detection(frame, matcher.identify(frame))

        if args.record:
            if writer is None:
                h, w = out.shape[:2]
                writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*'mp4v'), 20.0, (w, h))
            writer.write(out)

        cv2.imshow(f'banknotes: {matcher.label}', out)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
