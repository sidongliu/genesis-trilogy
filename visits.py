"""Refresh aggregate visits only. Never log request headers or raw API responses."""
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import os
import re
import urllib.request

LONDON = ZoneInfo('Europe/London')
UTC = timezone.utc
START = date(2027, 1, 1)
DAY = timedelta(days=1)
NODE = 'rumPageloadEventsAdaptiveGroups'


def stamp(t):
    return t.astimezone(UTC).strftime('%Y-%m-%dT%H:%M:%SZ')


def query(fields):
    account = os.environ['CF_ACCOUNT_ID'].strip()
    if not re.fullmatch('[a-f0-9]{32}', account):
        raise ValueError('Invalid account ID format')
    body = {'query': '{viewer{accounts(filter:{accountTag:"' + account + '"}){' + fields + '}}}'}
    request = urllib.request.Request('https://api.cloudflare.com/client/v4/graphql',
        data=json.dumps(body).encode(), headers={'Content-Type':'application/json',
        'Authorization':'Bearer ' + os.environ['CF_API_TOKEN'].strip()})
    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.load(response)
    if data.get('errors'):
        # Only disclose known validation keywords, never data or credentials.
        reason = str(data['errors']).lower()
        flags = [k for k in ('permission','auth','denied','unknown','field','filter',
                'requestpath_like','visits','duration','older','limit') if k in reason]
        raise ValueError('Cloudflare rejected request: ' + ', '.join(flags))
    account_data, = data['data']['viewer']['accounts']
    return account_data


def read_day(start, end):
    fields = []
    while start < end:
        stop = min(end, start + timedelta(hours=24))
        fields.append('p%d:%s(limit:1,filter:{datetime_geq:"%s",datetime_lt:"%s",'
                      'requestHost:"sidongliu.github.io",requestPath_like:"/genesis-trilogy/%%"})'
                      '{sum{visits}}' % (len(fields), NODE, stamp(start), stamp(stop)))
        start = stop
    if not fields:
        return 0
    result = query(' '.join(fields))
    total = 0
    for i in range(len(fields)):
        rows = result['p%d' % i]
        if rows == []:  # Valid empty interval after dataset and initial data checks.
            continue
        row, = rows
        value = row['sum']['visits']
        if type(value) is not int or value < 0:
            raise ValueError('Invalid aggregate')
        total += value
    return total


def refresh(previous, now, retention):
    today = now.astimezone(LONDON).date()
    daily = dict(previous.get('daily', {}))
    if previous:
        last = date.fromisoformat(previous['date'])
        expected = {(START + DAY*i).isoformat() for i in range((last-START).days+1)}
        if (last > today or set(daily) != expected or not expected or
                any(type(x) is not int or x < 0 for x in daily.values()) or
                sum(daily.values()) != previous['total'] or daily[str(last)] != previous['today'] or
                previous['updated'] >= stamp(now)):
            raise ValueError('Invalid or newer prior snapshot')
        first = max(START, min(last, today - 2*DAY))
    else:
        first = START
    day = first
    while day <= today:
        start = datetime.combine(day, time.min, LONDON).astimezone(UTC)
        end = datetime.combine(day + DAY, time.min, LONDON).astimezone(UTC)
        if start < now - timedelta(seconds=retention):
            raise ValueError('Cannot reconstruct missing history within API retention')
        count = read_day(start, min(end, now))
        if count == 0 and daily.get(str(day), 0) > 0:
            raise ValueError('Unexpected empty result for known visits')
        daily[str(day)] = count  # Replace the entire local day, never add hourly totals.
        day += DAY
    if not previous and not sum(daily.values()):
        raise ValueError('No initial visits confirmed. Check hostname and data availability')
    return dict(date=str(today), updated=stamp(now), total=sum(daily.values()),
                today=daily[str(today)], daily=daily)


if __name__ == '__main__':
    limits = query('settings{'+NODE+'{enabled availableFields maxDuration notOlderThan}}')['settings'][NODE]
    print('RUM enabled:', limits['enabled'], 'duration:', limits['maxDuration'],
          'retention:', limits['notOlderThan'], 'visit fields:',
          [k for k in limits['availableFields'] if 'visits' in k.lower()])
    if not limits['enabled'] or limits['maxDuration'] < 86400:
        raise ValueError('Check account permission or day window')
    path = Path('previous.json')
    old = json.loads(path.read_text()) if path.exists() else {}
    snapshot = refresh(old, datetime.now(UTC).replace(microsecond=0), limits['notOlderThan'])
    print('Validated', len(snapshot['daily']), 'London dates with sum.visits')
    Path('visits.json').write_text(json.dumps(snapshot, separators=(',', ':'))+'\n')
