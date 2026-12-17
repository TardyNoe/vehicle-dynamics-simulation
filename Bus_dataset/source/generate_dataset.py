import csv, math
from driving_scenarios import SCENARIOS

def validate(path):
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1500:
        raise ValueError(f'Expected 1500 samples, found {len(rows)} (preview may have been closed early).')
    numeric = [{k: float(v) for k, v in row.items()} for row in rows]
    if not all(math.isfinite(v) for row in numeric for v in row.values()):
        raise ValueError('Non-finite recorded state.')
    if not all(abs(row['time_s'] - i * .02) < 1e-8 for i, row in enumerate(numeric)):
        raise ValueError('Incorrect sample timestamps.')
    for row in numeric:
        if not (0 <= row['throttle'] <= 1 and 0 <= row['brake'] <= 1 and abs(row['steering']) <= 1):
            raise ValueError('Commands out of range.')
        if abs(row['body_roll_rad']) > .5 or abs(row['body_pitch_rad']) > .5 or not .1 < row['z_m'] < 1:
            raise ValueError('Unstable or off-road vehicle state.')
    ranges = {}
    for field in ('throttle', 'brake', 'steering', 'body_pitch_rad', 'body_roll_rad',
                  'yaw_rate_body_rad_s', 'v_longitudinal_m_s', 'v_lateral_m_s'):
        values = [row[field] for row in numeric]
        ranges[field] = {'min': min(values), 'max': max(values)}
    return {'samples': len(rows), 'first_time_s': 0.0, 'last_time_s': numeric[-1]['time_s'],
            'ranges': ranges}


