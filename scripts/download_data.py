"""Download the repository's checked dataset and experiment release assets."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def github_token():
    value = os.environ.get('GH_TOKEN') or os.environ.get('GITHUB_TOKEN')
    if value:
        return value
    try:
        result = subprocess.run(['git', 'credential', 'fill'],
                                input='protocol=https\nhost=github.com\n\n', text=True,
                                capture_output=True, timeout=30,
                                env=dict(os.environ, GCM_INTERACTIVE='never', GIT_TERMINAL_PROMPT='0'))
        fields = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
        return fields.get('password')
    except (OSError, subprocess.TimeoutExpired):
        return None


def api_request(url, token, accept='application/vnd.github+json'):
    request = urllib.request.Request(url, headers={'Accept': accept, 'User-Agent': 'bio-cluster-data-downloader'})
    # Authorization is only attached to this API request, never to a redirected asset host.
    if token:
        request.add_unredirected_header('Authorization', 'Bearer ' + token)
    return urllib.request.urlopen(request, timeout=180)


def verified_local(destination, members):
    return all((destination / m['path']).is_file()
               and (destination / m['path']).stat().st_size == m['size']
               and digest(destination / m['path']) == m['sha256'] for m in members)


def unpack(archive_path, destination, members):
    expected = {m['path']: m for m in members}
    root = destination.resolve()
    for name in expected:
        parts = PurePosixPath(name)
        target = (root / name).resolve()
        if parts.is_absolute() or '..' in parts.parts or not target.is_relative_to(root):
            raise ValueError('Invalid manifest member path')
    with zipfile.ZipFile(archive_path) as archive:
        if set(archive.namelist()) != set(expected) or len(archive.infolist()) != len(expected):
            raise ValueError('ZIP contents do not match the checked manifest')
        for name, member in expected.items():
            target = root / name
            if target.is_file():
                if digest(target) == member['sha256']:
                    continue
                raise FileExistsError(f'Existing data differs from the release: {target}')
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + '.part')
            with archive.open(name) as source, temporary.open('wb') as output:
                shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
            if temporary.stat().st_size != member['size'] or digest(temporary) != member['sha256']:
                raise ValueError(f'Extracted file checksum mismatch: {name}')
            temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'datasets/dlpfc12-manifest.json')
    parser.add_argument('--slices', nargs='+', help='Optional dataset or slice IDs; defaults to all assets in the manifest')
    parser.add_argument('--destination', type=Path, help='Override the manifest extraction directory')
    parser.add_argument('--verify-local', action='store_true', help='Verify existing extracted data without network access')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    requested = set(args.slices or [a['slice'] for a in manifest['assets']])
    assets = [a for a in manifest['assets'] if a['slice'] in requested]
    if len(assets) != len(requested):
        parser.error('Unknown dataset or slice ID')
    destination = (args.destination or ROOT / manifest.get('layout_root', 'data')).resolve()
    if args.verify_local:
        for asset in assets:
            if not verified_local(destination, asset['members']):
                raise ValueError(f'Local data verification failed for {asset["slice"]}')
            print(f'VERIFIED {asset["slice"]}', flush=True)
        return
    pending = [asset for asset in assets if not verified_local(destination, asset['members'])]
    if not pending:
        print('All requested local data already pass SHA-256 verification.')
        return
    token = github_token()
    base = f'https://api.github.com/repos/{manifest["repository"]}'
    with api_request(f'{base}/releases/tags/{manifest["tag"]}', token) as response:
        release = json.load(response)
    available = {asset['name']: asset for asset in release['assets']}
    downloads = destination / 'downloads'
    downloads.mkdir(parents=True, exist_ok=True)
    for asset in pending:
        remote = available[asset['name']]
        archive_path = downloads / asset['name']
        if not archive_path.is_file() or digest(archive_path) != asset['sha256']:
            temporary = archive_path.with_suffix('.part')
            print(f'DOWNLOADING {asset["slice"]} ({asset["size"] / 1e6:.1f} MB)', flush=True)
            with api_request(remote['url'], token, 'application/octet-stream') as source, temporary.open('wb') as output:
                shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
            if temporary.stat().st_size != asset['size'] or digest(temporary) != asset['sha256']:
                raise ValueError(f'Download checksum mismatch for {asset["name"]}')
            temporary.replace(archive_path)
        unpack(archive_path, destination, asset['members'])
        if not verified_local(destination, asset['members']):
            raise ValueError(f'Final data verification failed for {asset["slice"]}')
        print(f'READY {asset["slice"]}', flush=True)


if __name__ == '__main__':
    main()
