"""Run python3 build_web_analytics.py after generating docs/ and before publishing.
Use --check for a read-only coverage check. HTML verification files are not pages.
"""
import argparse
from pathlib import Path
import re

def build(root, check=False):
    js = (root / 'analytics.js').read_text(encoding='utf-8')
    if not re.search(r"const token = '[a-f0-9]{32}';", js):
        raise ValueError('Set the public Web Analytics site token in docs/analytics.js')
    changes = {}
    count = 0
    for page in sorted(root.rglob('*.html')):
        html = page.read_bytes().decode('utf-8')
        if not re.search(r'<body\b', html, re.I):
            if re.search(r'<html\b', html, re.I):
                raise ValueError(f'Missing body in {page}')
            continue
        count += 1
        src = '../' * (len(page.relative_to(root).parts)-1) + 'analytics.js'
        tag = f'<script defer src="{src}"></script>'
        if 'cloudflareinsights.com' in html or 'data-cf-beacon' in html:
            raise ValueError(f'Existing beacon in {page}')
        stripped = re.sub(r'<script defer src="(?:\.\./)*analytics\.js"></script>', '', html)
        if 'analytics.js' in stripped or stripped.lower().count('</body>') != 1:
            raise ValueError(f'Check script and body in {page}')
        pos = re.search('</body>', stripped, re.I).start()
        updated = stripped[:pos] + tag + stripped[pos:]
        if updated != html:
            changes[page] = updated
    if not count:
        raise ValueError('No pages found')
    if check and changes:
        raise SystemExit('Run python3 build_web_analytics.py for ' + ', '.join(map(str,changes)))
    for path, content in changes.items():
        path.write_bytes(content.encode('utf-8'))
    print(f'{count} pages, {len(changes)} updated')

if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check', action='store_true')
    build(Path(__file__).resolve().parent/'docs', cli.parse_args().check)
