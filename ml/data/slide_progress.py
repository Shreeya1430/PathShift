"""Read-only progress for the fixed CAMELYON17 cohort. Does not start a second writer."""
import csv
import shutil

from ml.data.acquire import ROOT, GIB


def main():
    with (ROOT / 'cohort.csv').open() as f:
        cohort = list(csv.DictReader(f))
    completed = remaining = 0
    for row in cohort:
        path = ROOT / 'images' / row['patient']
        size = int(row['bytes'])
        if path.exists():
            if path.stat().st_size != size:
                raise ValueError(f"Unexpected file size for {path}")
            completed += 1
            continue
        part = path.with_suffix('.tif.part')
        written = part.stat().st_size if part.exists() else 0
        if written:
            print(path.name, f'{written/size:.1%}')
        remaining += size - written
    free = shutil.disk_usage(ROOT).free
    print(f'{completed}/{len(cohort)} full-size slides. Remaining {remaining/GIB:.2f} GiB.')
    print(f'Free {free/GIB:.2f} GiB. Projected free {(free-remaining)/GIB:.2f} GiB.')
    if free - remaining < 51 * GIB + 64 * 1024**2:
        print('The downloader may stop early to preserve the free-space reserve.')


if __name__ == '__main__':
    main()
