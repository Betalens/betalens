"""Causal exit triggers from explicitly sourced listing-pause observations."""
import pandas as pd


def exit_triggers(events, codes, days, start, end, open_clock):
    codes = set(codes)
    result = {}
    for event in events:
        code = event.get('code')
        if code not in codes or event.get('event_type') != 'listing_paused':
            continue
        effective = pd.Timestamp(event['effective_from'])
        known = pd.Timestamp(event['research_available_from'])
        if known.tzinfo is None:
            raise ValueError('暂停上市研究可得时间必须带时区')
        known = known.tz_convert('Asia/Shanghai').tz_localize(None)
        # Never use the later restart announcement to anticipate an exit.
        not_before = max(effective.normalize() + open_clock, known, start)
        for day in days:
            at = max(day + open_clock, start)
            if at >= not_before and at <= end:
                if code not in result or at < result[code]:
                    result[code] = at
                break
    return result


def trigger(engine, at):
    for code, first in engine._listing_pause_times.items():
        if at != first:
            continue
        engine._listing_pause_blocked.add(code)
        previous = engine._pending.pop(code, None)
        if previous is not None:
            previous['status'] = 'listing_pause_cancelled'
        if abs(engine._values[code]) > 1e-7:
            engine._pending[code] = engine._new_order(code, at, 0., 'open', source='listing_pause')
        engine._listing_pause_rows.append({'datetime': at, 'code': code,
                                           'reason': 'known_listing_pause_exit',
                                           'execution_policy': 'next_tradable_open'})
