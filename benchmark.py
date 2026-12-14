"""Reproducible local engineering benchmark; not a model accuracy evaluation."""
import argparse
import json
import time

import cv2
import numpy as np

from kolam_engine import generate, recognize_image, validate_generated


def quantile(values, fraction):
    values = sorted(values)
    return round(values[min(len(values) - 1, int((len(values) - 1) * fraction))] * 1000, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, default=50)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error('--samples must be positive')
    generation_times, valid, fingerprints = [], 0, set()
    for seed in range(args.samples):
        start = time.perf_counter()
        design = generate(7, 7, ("none", "vertical", "horizontal", "rotational")[seed % 4],
                          .45 + .1 * (seed % 3), seed)
        generation_times.append(time.perf_counter() - start)
        report = validate_generated(design)
        valid += report['valid']
        fingerprints.add(report['fingerprint'])
    image = np.full((720, 720, 3), 245, np.uint8)
    for row in range(7):
        for col in range(7):
            cv2.circle(image, (90 + col * 90, 90 + row * 90), 6, (35, 35, 35), -1)
    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise RuntimeError('Could not prepare benchmark image')
    recognition_times = []
    for _ in range(min(args.samples, 20)):
        start = time.perf_counter()
        recognize_image(encoded.tobytes())
        recognition_times.append(time.perf_counter() - start)
    print(json.dumps({
        'samples': args.samples,
        'hardware': 'record CPU, RAM and OS separately before comparing across machines',
        'generation_ms_p50': quantile(generation_times, .5),
        'generation_ms_p95': quantile(generation_times, .95),
        'synthetic_recognition_ms_p50': quantile(recognition_times, .5),
        'synthetic_recognition_ms_p95': quantile(recognition_times, .95),
        'supported_rule_validity': valid / args.samples,
        'fingerprint_duplicate_rate': 1 - len(fingerprints) / args.samples,
        'note': 'Synthetic timing and rule checks only; no real-world F1 or classification accuracy measured.'
    }, indent=2))


if __name__ == '__main__':
    main()
