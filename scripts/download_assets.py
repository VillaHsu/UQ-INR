#!/usr/bin/env python3
"""Install pinned Figshare data and checkpoints without replacing source files."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BACKBONE = 'src/swin_transformer_v2/cifar10_swin_t_deformable_best_model_backbone.pt'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def matches(path, record):
    return (path.is_file() and path.stat().st_size == record['bytes']
            and digest(path) == record['sha256'])


def asset_paths(kind, manifest):
    if kind == 'weights':
        return {p: r for p, r in manifest.items()
                if p.startswith('weights/') or p == BACKBONE}
    if kind == 'datasets':
        return {p: r for p, r in manifest.items()
                if (p.startswith('data/') and p != 'data/README.md')
                or p.startswith('simulated data/real_backgrounds/')}
    raise ValueError('Unknown asset kind: ' + kind)


def checked_target(root, rel):
    p = PurePosixPath(rel)
    if p.is_absolute() or '..' in p.parts or '\\' in rel:
        raise ValueError('Unsafe asset path: ' + rel)
    target = root.joinpath(*p.parts)
    try:
        target.resolve().relative_to(root.resolve())
    except ValueError:
        raise ValueError('Asset path leaves the repository: ' + rel)
    return target


def obtain_archive(spec, archive_dir, offline):
    path = archive_dir / spec['filename']
    if path.exists():
        if not matches(path, spec):
            raise ValueError('Archive checksum mismatch; existing file preserved: ' + str(path))
        print('Verified archive:', path, flush=True)
        return path
    if offline:
        raise FileNotFoundError('Offline archive missing: ' + str(path))
    archive_dir.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + '.part')
    print('Downloading:', spec['url'], flush=True)
    request = urllib.request.Request(spec['url'], headers={'User-Agent': 'UQ-INR-asset-installer/1'})
    count, next_report = 0, 256 * 1024 * 1024
    with urllib.request.urlopen(request, timeout=120) as response, partial.open('wb') as stream:
        while True:
            chunk = response.read(4 * 1024 * 1024)
            if not chunk:
                break
            stream.write(chunk)
            count += len(chunk)
            if count > spec['bytes']:
                raise ValueError('Download exceeds the pinned archive size: ' + str(partial))
            if count >= next_report:
                print('  {:.0f}%'.format(100 * count / spec['bytes']), flush=True)
                next_report += 256 * 1024 * 1024
    if not matches(partial, spec):
        raise ValueError('Downloaded archive failed SHA-256 validation: ' + str(partial))
    partial.replace(path)
    return path


def extract_assets(archive, root, entries):
    """Extract only allowlisted, hash-checked files; never overwrite differing assets."""
    installed, retained = 0, 0
    with zipfile.ZipFile(archive) as zf:
        members = {}
        for info in zf.infolist():
            if info.filename in members:
                raise ValueError('Duplicate ZIP member: ' + info.filename)
            members[info.filename] = info
        # Preflight the complete selection before making any changes.
        targets = []
        for rel, record in sorted(entries.items()):
            target = checked_target(root, rel)
            member = 'UQ_INR/' + rel
            if member not in members:
                raise ValueError('Required asset missing from archive: ' + member)
            if members[member].file_size != record['bytes']:
                raise ValueError('Unexpected asset size: ' + member)
            if target.exists():
                if not matches(target, record):
                    raise ValueError('Existing asset differs; file preserved: ' + str(target))
                retained += 1
            else:
                targets.append((target, member, record))
        for target, member, record in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, temp_name = tempfile.mkstemp(prefix='.' + target.name + '.', suffix='.part', dir=str(target.parent))
            temp = Path(temp_name)
            try:
                with os.fdopen(fd, 'wb') as dst, zf.open(member) as src:
                    shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
                if not matches(temp, record):
                    raise ValueError('Extracted asset failed SHA-256 validation: ' + member)
                # Publish the fully validated file atomically without replacing
                # an existing path. The temporary file is on the same filesystem.
                os.link(str(temp), str(target))
                installed += 1
            finally:
                temp.unlink()
    return {'installed': installed, 'already_present': retained}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--only', choices=['all', 'weights', 'datasets'], default='all')
    p.add_argument('--archive-dir', type=Path, default=ROOT / '.downloads', help='Use an existing ZIP directory or choose a download cache')
    p.add_argument('--offline', action='store_true', help='Require local ZIPs; do not use the network')
    p.add_argument('--dry-run', action='store_true', help='Show plan without downloading or writing files')
    args = p.parse_args()
    config = json.loads((ROOT / 'reproduction/figshare_assets.json').read_text())
    manifest = json.loads((ROOT / 'reproduction/files.json').read_text())
    selected = [s for s in config['archives'] if args.only in ('all', s['kind'])]
    for spec in selected:
        entries = asset_paths(spec['kind'], manifest)
        if not entries:
            raise ValueError('No pinned assets for: ' + spec['kind'])
        print('{}: {:.2f} GiB archive; {} assets -> {}'.format(
            spec['filename'], spec['bytes'] / 1024 ** 3, len(entries), ROOT), flush=True)
        if args.dry_run:
            print('  URL:', spec['url'])
            print('  ZIP:', args.archive_dir / spec['filename'])
            continue
        archive = obtain_archive(spec, args.archive_dir, args.offline)
        result = extract_assets(archive, ROOT, entries)
        print(json.dumps(result), flush=True)
    if not args.dry_run:
        print('Assets ready. Run: python scripts/verify.py --hashes')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        print('Asset installation stopped: ' + str(exc), file=sys.stderr)
        raise SystemExit(1)
