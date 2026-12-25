"""Extract local Lily evidence for the current build from a PoseRetarget log.

python -B -X utf8 src/runtime_report.py 28052 temp/runtime.json
python -B -X utf8 src/runtime_report.py path/to/NR-PoseRetarget-example.log
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import sys

if __package__:
    from .lily_face import EXPRESSIONS
else:
    from lily_face import EXPRESSIONS


LOG_DIR = Path(r'E:\NRChimi\Launcher\App\Data\Runtime\Native\SponsorPose')
BUILD = Path(__file__).resolve().parents[1] / 'dist/dynamic/build.json'
PARTS = (2, 3, 4, 5)
CLIPS = tuple(EXPRESSIONS)
PREFIX = re.compile(r'^(?:\d+\s+)?([A-Z_]+)\s+(.*)')
FIELDS = re.compile(r'\b([a-zA-Z_]\w*)=([^\s]+)')
COUNTERS = {
    'FACIAL_TOTAL': ('blends', 'vertices_written', 'native_stream_bindings', 'rejects', 'ring_stalls'),
    'SKIN_TOTAL': ('matched', 'applied', 'rejects', 'no_snapshot', 'math_reject', 'native_axes_rejects'),
    'SECONDARY_INPUT': ('consumed', 'drops'),
    'SECONDARY_COST': ('matrices_written', 'rejected'),
    'TOTAL': ('faults', 'bad_skeleton', 'log_dropped'),
}


def lily_slot():
    build = json.loads(BUILD.read_text(encoding='utf-8-sig'))
    model, ids = build['model'], build['heroSkinIds']
    if (type(model) is not int or not 7900 <= model <= 7909 or build['skin'] != f'Lily-{model}'
            or ids != [1720001 + model - 7900 + 100*i for i in range(10)]
            or not all(type(s) is int for s in ids)):
        raise ValueError('Invalid Lily model or hero IDs in ' + str(BUILD))
    return model, ids


def integer(row, key):
    raw = row.get(key, '')
    return int(raw) if re.fullmatch(r'-?\d{1,12}', raw) else None


def numbers(row, *keys):
    return {k: integer(row, k) for k in keys}


def decimal(row, key):
    try:
        value = float(row.get(key, ''))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def events(lines):
    """Parse only records that participate in the report."""
    wanted = COUNTERS.keys() | {'BIND', 'UNBIND', 'START', 'SKIN_BIND', 'SKIN_BIND_SKIP',
        'SKIN_PART', 'SKIN_SNAPSHOT', 'POSE_SNAPSHOT', 'NATIVE_AXES', 'FACIAL_ASSET',
        'FACIAL_OWNER', 'FACIAL_CLIP', 'SECONDARY_ACTOR', 'ACTOR', 'SKIN_HOLD',
        'STARTUP_READY', 'FACIAL_BLINK', 'FACIAL_DISABLED'}
    for line in lines:
        match = PREFIX.match(line)
        if match and match[1] in wanted:
            yield match[1], dict(FIELDS.findall(match[2]))


def counter_change(first, last):
    # These are process totals. Only compare samples strictly inside one
    # wear interval to avoid counting the outfit that preceded Lily.
    return {key: last[key] - before if before is not None and last[key] is not None
            and last[key] >= before else None for key, before in first.items()}


class Wear:
    def __init__(self, row):
        self.owner = row.get('owner')
        self.skin = integer(row, 'skin')
        self.bones = integer(row, 'own_bones')
        self.bind_frame = integer(row, 'callback_frame')
        self.parts = {part: dict(verified=False, bones=None, skips=0, sample_windows=0,
                                 gx_readback=False) for part in PARTS}
        self.face = None
        self.face_active = False
        self.seen = Counter()
        self.manual = self.auto = self.unknown = 0
        self.snap_axes = None
        self.native_axes_event = False
        self.phys = []
        self.actor = {}
        self.first, self.last = {}, {}

    def accept(self, event, row):
        if event == 'FACIAL_OWNER':
            self.face_active = (row.get('actor') == self.owner and integer(row, 'skin') == self.skin
                                and row.get('asset') == 'lily')
            if self.face_active:
                self.face = numbers(row, 'keys', 'clips')
            return
        if event == 'FACIAL_CLIP' and self.face_active:
            index = integer(row, 'index')
            if index is None or not 0 <= index < len(CLIPS) or CLIPS[index] != row.get('name'):
                self.unknown += 1
                return
            self.seen[CLIPS[index]] += 1
            self.manual += row.get('manual') == '1'
            self.auto += row.get('manual') == '0'
            return
        if event in COUNTERS:
            if event == 'FACIAL_TOTAL' and not self.face_active:
                return
            sample = numbers(row, *COUNTERS[event])
            if all(v is not None for v in sample.values()):
                self.first.setdefault(event, sample)
                self.last[event] = sample
            return
        if integer(row, 'skin') != self.skin or row.get('owner', self.owner) != self.owner:
            return
        if event == 'ACTOR' and row.get('role') == 'local':
            self.actor = numbers(row, 'writes', 'restores', 'rejects', 'body_enabled')
        elif event == 'SECONDARY_ACTOR':
            sample = numbers(row, 'frame', 'frames', 'substeps', 'owned', 'resets', 'contacts',
                             'body_enabled', 'active_mask', 'input_actual')
            for key in ('motion', 'swing_degrees', 'segment_error', 'capsule_penetration'):
                sample[key] = decimal(row, key)
            if all(v is not None for v in sample.values()):
                self.phys.append(sample)
        elif event == 'POSE_SNAPSHOT':
            self.snap_axes = integer(row, 'native_axes')
        elif event == 'NATIVE_AXES' and row.get('game_pose') == 'native_axes':
            self.native_axes_event = True
        elif integer(row, 'part') in self.parts:
            part = self.parts[integer(row, 'part')]
            if event == 'SKIN_BIND':
                count = integer(row, 'bones')
                part.update(bones=count, verified=(count is not None and count > 0 and count == self.bones
                            and row.get('ordered_names_parents') == 'verified'
                            and row.get('explicit_part_order') == '1'))
            elif event == 'SKIN_BIND_SKIP':
                part['skips'] += 1
            elif event == 'SKIN_PART' and (integer(row, 'samples') or 0) > 0:
                part['sample_windows'] += 1
            elif event == 'SKIN_SNAPSHOT' and integer(row, 'bones') == self.bones:
                part['gx_readback'] |= row.get('actual_gx_cache_readback') == '1'

    def report(self):
        result = dict(skin=self.skin, bind_frame=self.bind_frame, bones=self.bones, parts=self.parts,
                      all_four_verified=all(p['verified'] for p in self.parts.values()),
                      pose_snapshot_native_axes=self.snap_axes, native_axes_event=self.native_axes_event,
                      last_actor=self.actor, process_counter_deltas={}, physics=None, warnings=[])
        result['facial'] = dict(owner_asset=self.face, clips_seen=dict(self.seen),
                                manual=self.manual, automatic=self.auto, unrecognized=self.unknown)
        for event, first in self.first.items():
            if first is not self.last[event]:
                result['process_counter_deltas'][event] = counter_change(first, self.last[event])
        warnings = result['warnings']
        if not result['all_four_verified']:
            warnings.append('incomplete_bone_order_verification')
        if not self.face or not self.seen:
            warnings.append('missing_lily_facial_owner_or_clip')
        if self.actor.get('rejects'):
            warnings.append('actor_writes_rejected')
        if self.phys:
            first, last = self.phys[0], self.phys[-1]
            keys = ('swing_degrees', 'motion', 'segment_error', 'capsule_penetration')
            result['physics'] = dict(samples=len(self.phys), first=first, last=last,
                peaks={k: max(s[k] for s in self.phys) for k in keys},
                live_input_samples=sum(s['input_actual'] == 1 for s in self.phys),
                active_samples=sum(s['body_enabled'] == 1 and s['active_mask'] != 0 for s in self.phys))
            # Recorded maxima can be cumulative. This flags the old failure's
            # signature for review, not a frame-by-frame measure of swing.
            if first['swing_degrees'] >= 85:
                warnings.append('initial_swing_at_least_85_degrees')
            if not last['input_actual'] or not last['active_mask'] or not last['substeps']:
                warnings.append('no_active_physics_at_last_sample')
        else:
            warnings.append('no_physics_samples')
        return result


def summarize(lines):
    model, skins = lily_slot()
    asset, current, sessions = None, None, []
    disabled = []
    startup, blink = None, None
    for event, row in events(lines):
        if event == 'FACIAL_DISABLED':
            disabled.append(row.get('reason', 'unknown'))
        if event == 'START':
            current = None
        elif event == 'STARTUP_READY':
            startup = numbers(row, 'state', 'animation_callback', 'skin_consumer', 'profiles')
        elif event == 'FACIAL_BLINK' and row.get('asset') == 'lily':
            scales = row.get('scales', '').split(',')
            if len(scales) == len(CLIPS) and all(re.fullmatch(r'\d[.]\d{1,6}', v) for v in scales):
                blink = dict(zip(CLIPS, map(float, scales)))
        elif event == 'FACIAL_ASSET' and row.get('name') == 'lily':
            asset = numbers(row, 'keys', 'clips', 'meshes', 'vertices', 'deltas', 'skins')
        elif event == 'BIND' and row.get('role') == 'local':
            current = None
            if integer(row, 'skin') in skins and row.get('owner'):
                current = Wear(row)
                sessions.append(current)
        elif current:
            if row.get('owner') == current.owner and (event == 'UNBIND'
                    or (event == 'SKIN_HOLD' and row.get('event') == 'end'
                        and row.get('reason') == 'parts_detached' and integer(row, 'skin') == current.skin)):
                current = None
            else:
                current.accept(event, row)
    reports = [s.report() for s in sessions]
    if disabled:
        for report in reports:
            report['warnings'].append('facial_disabled_in_process')
    return dict(model=model, startup=startup, asset=asset, blink_scales=blink,
                sessions=reports, facial_disabled=disabled,
                scope='Local Lily binds only. Clip names are verified against the authored list. '
                      'Process counter deltas can include other actors between periodic samples. '
                      'Reported peaks may be cumulative. No visual assessment is implied.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', help='PoseRetarget log path or local numeric log suffix')
    parser.add_argument('output', nargs='?', type=Path, help='JSON output path, defaults to stdout')
    args = parser.parse_args()
    path = LOG_DIR / f'NR-PoseRetarget-{args.log}.log' if args.log.isdecimal() else Path(args.log)
    with path.open(encoding='utf-8-sig', errors='replace') as source:
        result = summarize(source)
    data = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
    if args.output:
        if args.output.suffix.lower() != '.json' or args.output.resolve() == path.resolve():
            parser.error('Specify a separate JSON output file')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(data, encoding='utf8')
    else:
        sys.stdout.write(data)


if __name__ == '__main__':
    main()
