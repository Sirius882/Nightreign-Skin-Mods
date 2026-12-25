"""Sequential offline OBS recording check. No desktop or capture device access.

python -B -X utf8 src/video_check.py recording.mkv temp/video [--roi .25 .08 .5 .86]

Every decoded frame contributes to timing, black, repeat and motion statistics.
Sparse horizontal optical flow selects candidate turns for visual review.
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


DEFAULT_ROI = (.25, .08, .50, .86)
COLS, ROWS, WIDTH, HEIGHT = 4, 5, 400, 225


def stamp(seconds):
    minutes, sec = divmod(int(round(seconds * 1000)), 60000)
    return f'{minutes:02d}:{sec / 1000:06.3f}'


def save_jpeg(path, image):
    ok, buf = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise OSError('JPEG encoding failed')
    path.write_bytes(buf.tobytes())


class Sheets:
    """Keep a single page and the best frame near each second's midpoint."""
    def __init__(self, directory):
        self.path = directory
        self.pages = []
        self.page = None
        self.position = 0

    def add(self, tile, label):
        if self.position == 0:
            self.page = np.full((ROWS*(HEIGHT+35), COLS*WIDTH, 3), (38, 28, 26), np.uint8)
        r, c = divmod(self.position, COLS)
        y, x = r*(HEIGHT+35), c*WIDTH
        self.page[y:y+HEIGHT, x:x+WIDTH] = tile
        cv2.putText(self.page, label, (x+10, y+24+HEIGHT), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (239, 231, 223), 1, cv2.LINE_AA)
        self.position += 1
        if self.position == ROWS*COLS:
            self.flush()

    def flush(self):
        if not self.position:
            return
        name = f'contact-{len(self.pages)+1:03d}.jpg'
        save_jpeg(self.path / name, self.page[:math.ceil(self.position / COLS)*(HEIGHT+35)])
        self.pages.append(name)
        self.position = 0


def thumbnail(frame):
    h, w = frame.shape[:2]
    scale = min(WIDTH / w, HEIGHT / h)
    tw, th = max(1, round(w*scale)), max(1, round(h*scale))
    x, y = (WIDTH-tw)//2, (HEIGHT-th)//2
    tile = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    tile[y:y+th, x:x+tw] = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
    return tile


class Runs:
    def __init__(self):
        self.intervals, self.total = [], 0

    def add(self, index, t, value, duration):
        if not value:
            return
        self.total += 1
        if not self.intervals or self.intervals[-1]['last_frame'] != index - 1:
            self.intervals.append(dict(first_frame=index, start_s=round(t, 5)))
        self.intervals[-1].update(last_frame=index, end_s=round(t + duration, 5))

    def report(self, minimum=1):
        keep = [v for v in self.intervals if v['last_frame'] - v['first_frame'] + 1 >= minimum]
        return dict(frames=self.total, runs=len(self.intervals), minimum_listed_frames=minimum, intervals=keep)


def horizontal_flow(old, new, elapsed):
    """Estimate horizontal movement in fractions of ROI width per second."""
    corners = cv2.goodFeaturesToTrack(old, 180, .008, 4, blockSize=5)
    if corners is None or len(corners) < 8:
        return 0., 0
    fresh, status, error = cv2.calcOpticalFlowPyrLK(old, new, corners, None,
        winSize=(17, 17), maxLevel=2, criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 12, .02))
    ok = (status.ravel() != 0) & (error.ravel() < 24)
    delta = (fresh - corners).reshape(-1, 2)[ok]
    if len(delta) < 8:
        return 0., 0
    dx, dy = delta.T
    # Favor tracked horizontal detail and suppress vertical bobs or isolated particles.
    move = (abs(dx) >= .55) & (abs(dx) > .95*abs(dy))
    if move.sum() < max(5, .10 * len(delta)):
        return 0., 0
    speed = np.median(abs(dx[move])) / (old.shape[1] * elapsed)
    score = speed * math.sqrt(float(move.mean()))
    return float(score), int(np.sign(np.median(dx[move])))


def turn_index(flow):
    groups = []
    for start, end, first, last, score, sign in flow:
        if score < .055:
            continue
        if not groups or start - groups[-1]['end_s'] > .32:
            groups.append(dict(start_s=start, first_frame=first, end_s=end, last_frame=last,
                               peak_s=end, peak_frame=last, peak_score=0., support_s=0., vote=0.))
        g = groups[-1]
        g.update(end_s=end, last_frame=last)
        g['support_s'] += end - start
        g['vote'] += sign * (end - start)
        if score > g['peak_score']:
            g.update(peak_score=score, peak_s=end, peak_frame=last)
    result = []
    for g in groups:
        if g['support_s'] < .18:
            continue
        ratio = g.pop('vote') / g['support_s']
        g['screen_motion'] = 'right' if ratio > .35 else 'left' if ratio < -.35 else 'mixed'
        result.append({k: round(v, 5) if isinstance(v, float) else v for k, v in g.items()})
    return result


def check(video, output, roi=DEFAULT_ROI):
    video, output = Path(video), Path(output)
    x, y, w, h = roi
    if not (x >= 0 and y >= 0 and w >= .05 and h >= .05 and x+w <= 1 and y+h <= 1):
        raise ValueError('Use normalized ROI x y width height inside [0, 1], at least 5% per side')
    if not video.is_file():
        raise FileNotFoundError(video)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError('Could not open the recording')
    try:
        output.mkdir(parents=True, exist_ok=True)
        sheets = Sheets(output)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError('No valid nominal recording frame rate')
        interval = 1. / fps
        expected = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        expected = round(expected) if math.isfinite(expected) and expected > 0 else None
        black, repeated, still = Runs(), Runs(), Runs()
        flow, gaps, seconds = [], [], []
        previous = previous_gray = reference = None
        origin = None
        index = 0
        timestamp_fallbacks = 0
        last_t = -interval
        entry = None

        def finish_second():
            entry['mean_roi_delta'] = round(entry['mean_roi_delta'] / entry['frames'], 5)
            entry['peak_roi_delta'] = round(entry['peak_roi_delta'], 5)
            entry['peak_flow'] = round(entry['peak_flow'], 5)
            seconds.append(entry)
            sheets.add(thumbnail(selected_frame), f"{stamp(entry['sample_s'])}   frame {entry['sample_frame']}")

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index == 0:
                height, width = frame.shape[:2]
                rw, rh = 384, max(48, round(384 * height / width))
                area = np.s_[round(y*rh):round((y+h)*rh), round(x*rw):round((x+w)*rw)]
            raw = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.
            if origin is None and math.isfinite(raw) and raw >= 0:
                origin = raw - index*interval
            t = raw - origin if origin is not None else math.nan
            if not math.isfinite(t) or t <= last_t + 1e-6:
                t = last_t + interval
                timestamp_fallbacks += 1
            gap = index > 0 and t - last_t > interval * 1.5
            if gap:
                gaps.append(dict(after_frame=index-1, from_s=round(last_t, 5), to_s=round(t, 5),
                                 estimated_missing_intervals=max(1, round((t-last_t) * fps)-1)))
                reference = None
            small = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            dark = gray.mean() <= 8 and (gray <= 16).mean() >= .995
            crop = gray[area]
            delta, equal, quiet = 0., False, False
            if previous_gray is not None:
                diff = cv2.absdiff(gray, previous_gray)
                delta = float(diff[area].mean())
                equal = not diff.any() and np.array_equal(frame, previous)
                quiet = not dark and diff.mean() <= .15 and (diff > 4).mean() <= .002
            black.add(index, t, dark, interval)
            repeated.add(index, t, equal, interval)
            still.add(index, t, quiet, interval)
            sec = math.floor(t + 1e-7)
            if entry is None or entry['second'] != sec:
                if entry is not None:
                    finish_second()
                entry = dict(second=sec, frames=0, black_frames=0, repeats=0, mean_roi_delta=0.,
                             peak_roi_delta=0., peak_flow=0.)
                distance = math.inf
            if abs(t - sec - .5) < distance:
                distance = abs(t - sec - .5)
                entry.update(sample_s=round(t, 5), sample_frame=index)
                # Keep the best full-resolution candidate. Downsample only
                # once at the end of this second, even on a 4K60 recording.
                selected_frame = frame
            entry['frames'] += 1
            entry['black_frames'] += int(dark)
            entry['repeats'] += int(equal)
            entry['mean_roi_delta'] += delta
            entry['peak_roi_delta'] = max(entry['peak_roi_delta'], delta)
            if dark or delta > 55:
                reference = None
            elif reference is None:
                reference = (crop, t, index)
            elif t - reference[1] >= .080 - 1e-6:
                old, old_t, old_i = reference
                score, sign = horizontal_flow(old, crop, t - old_t)
                flow.append((old_t, t, old_i, index, score, sign))
                entry['peak_flow'] = max(entry['peak_flow'], score)
                reference = (crop, t, index)
            previous, previous_gray, last_t = frame, gray, t
            index += 1
        if entry is None:
            raise ValueError('The recording contains no decodable frames')
        finish_second()
        sheets.flush()
    finally:
        cap.release()
    turns = turn_index(flow)
    report = dict(decoded_frames=index, nominal_fps=fps, advertised_frames=expected,
                  decoded_minus_advertised=index-expected if expected else None,
                  width=width, height=height, duration_s=round(last_t+interval, 5), roi=list(roi),
                  timestamp_fallbacks=timestamp_fallbacks, timestamp_gaps=gaps,
                  estimated_missing_intervals=sum(g['estimated_missing_intervals'] for g in gaps),
                  black=black.report(), identical_to_previous=repeated.report(),
                  near_static=still.report(math.ceil(.25 * fps)),
                  turn_candidates=turns, contact_sheets=sheets.pages, seconds=seconds,
                  method=['All decoded frames in sequence, zero-based frame IDs. Timestamps are relative to start.',
                          'OpenCV timestamps with nominal-FPS fallback. Gaps exceed 1.5 nominal frame intervals.',
                          'Frame counts may be estimates. Timing gaps and exact repeats do not prove OBS or game drops.',
                          'Black is reduced luma mean <=8 and 99.5% <=16. Near-static runs exclude black.',
                          'Mean and peak ROI changes are absolute 8-bit luma differences on a 384px-wide preview.',
                          'Horizontal optical flow at about 12 Hz selects possible turns, including camera pans.',
                          'Screen direction describes tracked texture motion. Check candidates in the original video.'])
    fields = ('start_s', 'end_s', 'peak_s', 'first_frame', 'last_frame', 'peak_frame',
              'peak_score', 'support_s', 'screen_motion')
    with (output/'turns.tsv').open('w', encoding='utf-8') as out:
        print(*fields, sep='\t', file=out)
        for g in turns:
            print(*(g[k] for k in fields), sep='\t', file=out)
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(index, 'frames,', len(gaps), 'timestamp gaps,', black.total, 'black frames,',
          repeated.total, 'exact repeats,', len(turns), 'turn candidates')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--roi', nargs=4, type=float, default=DEFAULT_ROI,
                        metavar=('X', 'Y', 'WIDTH', 'HEIGHT'))
    check(**vars(parser.parse_args()))
