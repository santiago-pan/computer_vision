"""Three generations of style transfer on the same photos and paintings.

    gatys    the 2019 TensorFlow 2 code: optimisation (Gatys et al., 2015)
    adain    a feed-forward network for any style (Huang & Belongie, 2017)
    styleid  training-free style injection in Stable Diffusion (Chung et al., 2024)

Usage:
    python compare.py --method gatys      # write results/outputs/gatys/*.jpg (CPU, ~10 min per image)
    python compare.py --method adain
    python compare.py --method styleid
    python compare.py --evaluate          # metrics and the comparison grid
"""
import argparse
import json
import os
import time

CONTENTS = {'lake': 'tensorflow2/images/content_2.jpg',
            'boats': 'tensorflow2/images/content_3.jpg',
            'canal': 'tensorflow2/images/content_4.jpg'}
STYLES = {'starry_night': 'styles/starry_night.jpg',
          'great_wave': 'styles/great_wave.jpg',
          'the_scream': 'styles/the_scream.jpg'}
METHODS = ['gatys', 'adain', 'styleid']
OUT = 'results/outputs'
TIMES = 'results/times.json'


def pairs():
    return [(c, s) for c in CONTENTS for s in STYLES]


def save_time(method, key, seconds):
    times = json.load(open(TIMES)) if os.path.exists(TIMES) else {}
    times.setdefault(method, {})[key] = seconds
    json.dump(times, open(TIMES, 'w'), indent=1)


def generate(method):
    os.makedirs(f'{OUT}/{method}', exist_ok=True)
    if method == 'gatys':
        import sys
        sys.path.insert(0, 'tensorflow2')
        from neural_style_transfer import stylize
        run = lambda c, s: stylize(c, s, verbose=False)
    elif method == 'adain':
        from adain import AdaIN
        model = AdaIN()
        run = model.stylize_files
    else:
        from styleid import StyleID
        model = StyleID()
        run = model.stylize_files
    for c, s in pairs():
        path = f'{OUT}/{method}/{c}__{s}.jpg'
        start = time.perf_counter()
        img = run(CONTENTS[c], STYLES[s])
        seconds = time.perf_counter() - start
        img.save(path, quality=92)
        save_time(method, f'{c}__{s}', seconds)
        print(f'{method} {c} + {s}: {seconds:.1f} s')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--method', choices=METHODS)
    ap.add_argument('--evaluate', action='store_true')
    args = ap.parse_args()
    if args.method:
        generate(args.method)
    if args.evaluate:
        from evaluate import evaluate
        evaluate()


if __name__ == '__main__':
    main()
