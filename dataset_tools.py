"""Create a synthetic, annotated local dataset with design-level splits.

Real images require separately recorded permission and annotation; this script
never labels a photograph or implies rights to one.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from kolam_engine import generate, validate_generated


def split_for(fingerprint):
    bucket = int(hashlib.sha256(fingerprint.encode()).hexdigest()[:8], 16) % 10
    return 'train' if bucket < 8 else 'validation' if bucket == 8 else 'test'


def render(design):
    rows, cols = design['grid_size']
    image = np.full(((rows + 1) * 48, (cols + 1) * 48, 3), 238, np.uint8)
    for shape in design['shapes']:
        if shape['type'] == 'dot':
            cv2.circle(image, (shape['x'], shape['y']), 3, (25, 25, 25), -1)
        elif shape['type'] == 'path':
            points = np.array([(p['x'], p['y']) for p in shape['points']], np.int32)
            cv2.polylines(image, [points], True, (25, 25, 25), 2, cv2.LINE_AA)
    return image


def augment(image, seed):
    rng = np.random.default_rng(seed)
    h, w = image.shape[:2]
    noise = rng.normal(0, 5, image.shape).astype(np.float32)
    shadow = np.linspace(0, rng.uniform(-35, 5), w, dtype=np.float32)[None, :, None]
    result = np.clip(image.astype(np.float32) + noise + shadow, 0, 255).astype(np.uint8)
    angle = float(rng.uniform(-5, 5))
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    return cv2.warpAffine(result, matrix, (w, h), borderValue=(238, 238, 238)), matrix


def build_dataset(output, samples):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    seen, records = set(), []
    symmetries = ('none', 'vertical', 'horizontal', 'rotational')
    for index in range(samples):
        rows = 3 + (index // 4) % 4
        cols = 3 + (index // 16) % 4
        symmetry = symmetries[index % 4]
        for attempt in range(40):
            design = generate(rows, cols, symmetry, .3 + .15 * (index % 4), index * 100 + attempt)
            fingerprint = validate_generated(design)['fingerprint']
            if fingerprint not in seen:
                seen.add(fingerprint)
                break
        else:
            continue
        split = split_for(fingerprint)
        image = render(design)
        for variant in range(2):
            rendered, matrix = (image, None) if variant == 0 else augment(image, index)
            name = f'{fingerprint}_{variant}.png'
            path = output / split
            path.mkdir(exist_ok=True)
            if not cv2.imwrite(str(path / name), rendered):
                raise OSError(f'Could not write {name}')
            centers = [[s['x'], s['y']] for s in design['shapes'] if s['type'] == 'dot']
            if matrix is not None:
                centers = [[round(float(matrix[0, 0] * x + matrix[0, 1] * y + matrix[0, 2]), 2),
                            round(float(matrix[1, 0] * x + matrix[1, 1] * y + matrix[1, 2]), 2)] for x, y in centers]
            records.append({'file': f'{split}/{name}', 'split': split, 'group': fingerprint,
                            'source': 'local procedural generator', 'license': 'private-local-use',
                            'synthetic': True, 'augmentation': 'none' if variant == 0 else 'noise-shadow-rotation',
                            'grid_size': [rows, cols], 'symmetry': symmetry,
                            'dot_count': rows * cols, 'loops': validate_generated(design)['loops'],
                            'dot_centers': centers})
    (output / 'manifest.jsonl').write_text(''.join(json.dumps(record) + '\n' for record in records), encoding='utf-8')
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--samples', type=int, default=80)
    args = parser.parse_args()
    print(f'Wrote {len(build_dataset(args.output, args.samples))} image records')
