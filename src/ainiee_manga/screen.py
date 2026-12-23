"""Recover small holes in periodic paper from phase-aligned, unmasked neighbours."""


def periodic_fill(tile, mask):
    import numpy as np

    if min(tile.size) < 32 or tile.width * tile.height > 250_000:
        return None
    pixels = np.asarray(tile.convert("RGB"))
    gray = np.asarray(tile.convert("L"))
    clear = np.asarray(mask) == 0
    if not 0.35 < clear.mean() < 0.97:
        return None
    sample = gray[clear]
    if (
        sample.std() < 10
        or np.percentile(sample, 2) < 90
        or np.percentile(sample, 90) - np.percentile(sample, 10) < 24
    ):
        return None

    # Evaluate translation errors on paired background pixels only. Two independent
    # periods distinguish a screen from parallel hatching or a single panel line.
    ys, xs = np.nonzero(clear)
    stride = max(1, len(ys) // 1024)
    ys, xs = ys[::stride], xs[::stride]
    legal = (ys >= 12) & (ys < tile.height - 12) & (xs >= 12) & (xs < tile.width - 12)
    ys, xs = ys[legal], xs[legal]
    if len(ys) < 128:
        return None
    reference = gray[ys, xs].astype(np.int16)
    if reference.std() < 9:
        return None
    periods = []
    for dy in range(13):
        for dx in range(-12, 13):
            if (not dy and dx <= 0) or dx * dx + dy * dy < 9:
                continue
            valid = clear[ys + dy, xs + dx]
            if valid.sum() < len(ys) * 0.65:
                continue
            difference = np.abs(reference - gray[ys + dy, xs + dx])[valid]
            if difference.mean() <= min(8, 0.24 * reference.std()) and np.percentile(difference, 95) < 22:
                periods.append((dx * dx + dy * dy, dx, dy))
    if not periods:
        return None
    periods.sort()
    _, a, b = periods[0]
    if not any(abs(a * y - b * x) >= 6 for _, x, y in periods):
        return None
    result = pixels.copy()
    need = ~clear
    for _, dx, dy in periods[:12]:
        for sign in (1, -1):
            ty, tx = sign * dy, sign * dx
            target = (
                slice(max(0, -ty), min(tile.height, tile.height - ty)),
                slice(max(0, -tx), min(tile.width, tile.width - tx)),
            )
            source = (
                slice(max(0, ty), min(tile.height, tile.height + ty)),
                slice(max(0, tx), min(tile.width, tile.width + tx)),
            )
            donors = need[target] & clear[source]
            result[target][donors] = pixels[source][donors]
            need[target][donors] = False
        if not need.any():
            return result
    return None
