"""Day 10: contrast-detect autofocus driven by fuzzy rules."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from softcomp_lib.fuzzy import MamdaniFIS

fis = MamdaniFIS.from_config(Path(__file__).parent / "autofocus_rules.json")


def make_scene(n=64, seed=3):
    rng = np.random.default_rng(seed)
    img = np.zeros((n, n))
    for _ in range(12):
        r, c, h, w = rng.integers(0, n - 12, 2).tolist() + rng.integers(6, 20, 2).tolist()
        img[r:r + h, c:c + w] += rng.uniform(0.3, 1.0)
    return np.clip(img, 0, 1)


def blur(img, passes):
    out = img.copy()
    for _ in range(int(passes)):
        p = np.pad(out, 1, mode="edge")
        out = sum(p[i:i + out.shape[0], j:j + out.shape[1]] for i in range(3) for j in range(3)) / 9.0
    return out


def sharpness(img):
    gx, gy = np.diff(img, axis=1), np.diff(img, axis=0)
    return float((gx ** 2).mean() + (gy ** 2).mean())


def capture(scene, lens_pos, best_pos=37.0):
    """Defocus blur grows with distance from the best lens position."""
    return blur(scene, abs(lens_pos - best_pos) / 4.0)


def autofocus(scene, start=5.0, steps=40):
    """Hill climbing: fuzzy rules give the step MAGNITUDE; the sign flips when
    the sharpness trend turns negative (we stepped past the peak)."""
    pos, prev_s, direction = start, None, 1.0
    s_max = sharpness(scene)
    for k in range(steps):
        s = sharpness(capture(scene, pos))
        s_norm = float(np.clip(s / s_max, 0, 1))
        ds = 0.0 if prev_s is None else float(np.clip((s - prev_s) / s_max * 10, -1, 1))
        if ds < -0.02:
            direction = -direction
        mag = fis.evaluate({"sharpness": s_norm, "trend": ds})["lens_step"]
        print(f"iter {k:2d}  pos={pos:5.1f}  sharp={s_norm:5.3f}  trend={ds:+.2f}  step={direction * mag:+5.2f}")
        if s_norm > 0.97 and mag < 0.6:
            break
        prev_s = s
        pos += direction * mag
    return pos


if __name__ == "__main__":
    scene = make_scene()
    final = autofocus(scene)
    print(f"\nFinal lens position: {final:.1f} (true focus at 37.0)")
