"""Download calibrated color Curiosity Mastcam images (DRCL) from the NASA Planetary Data System.

    python scripts/download_mastcam.py --out mars_raw                 # the 23 sols used for the release
    python scripts/download_mastcam.py --out mars_raw --sols 1312     # a single sol
    python scripts/download_mastcam.py --list-sols                    # sols available in the volume

Files come from
https://planetarydata.jpl.nasa.gov/img/data/msl/<volume>/EXTRAS/RDR/SURFACE/FULL/<sol>/
and only the *_DRCL.JPG products (radiometrically calibrated color JPEGs from
the left `ML` and right `MR` Mastcam cameras) are kept. Re-running skips files
that already exist. Mastcam images are courtesy NASA/JPL-Caltech/MSSS.
"""

import argparse
import os
import re
import time

import requests

BASE = "https://planetarydata.jpl.nasa.gov/img/data/msl/{volume}/EXTRAS/RDR/SURFACE/FULL/"
RELEASE_SOLS = [1087, 1095, 1098, 1099, 1100, 1101, 1104, 1105, 1108, 1112, 1144, 1146, 1148, 1154,
                1160, 1173, 1187, 1206, 1264, 1300, 1310, 1311, 1312]


def listing(session, url, pattern):
    r = session.get(url, timeout=60)
    r.raise_for_status()
    return sorted(set(re.findall(pattern, r.text, flags=re.I)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="mars_raw")
    p.add_argument("--volume", default="MSLMST_0013", help="PDS volume (MSLMST_0013 covers sols 1082-1417)")
    p.add_argument("--sols", type=int, nargs="*", default=RELEASE_SOLS)
    p.add_argument("--list-sols", action="store_true")
    p.add_argument("--delay", type=float, default=0.1, help="seconds between downloads")
    args = p.parse_args()

    s = requests.Session()
    s.headers["User-Agent"] = "mars-surface-gan-dataset/1.0"
    base = BASE.format(volume=args.volume)
    if args.list_sols:
        print(" ".join(listing(s, base, r'href="(\d+)/"')))
        return

    os.makedirs(args.out, exist_ok=True)
    total = 0
    for sol in args.sols:
        url = f"{base}{sol}/"
        files = [f for f in listing(s, url, r'href="([^"/]+\.JPG)"') if "DRCL" in f.upper()]
        new = 0
        for name in files:
            dest = os.path.join(args.out, name)
            if os.path.exists(dest):
                continue
            r = s.get(url + name, timeout=120)
            # Error pages occasionally come back with status 200; keep only real JPEGs.
            if r.status_code == 200 and r.content[:3] == b"\xff\xd8\xff":
                with open(dest, "wb") as f:
                    f.write(r.content)
                new += 1
            time.sleep(args.delay)
        total += new
        print(f"sol {sol}: {len(files)} DRCL images, {new} new")
    print(f"Downloaded {total} new images into {args.out}")


if __name__ == "__main__":
    main()
