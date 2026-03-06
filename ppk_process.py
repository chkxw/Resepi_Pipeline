#!/usr/bin/env python3
"""
PPK (Post-Processed Kinematic) processing for RESEPI GNSS data.

Steps:
  1. Decompress RANGECMP4 observations using NovAtel EDIE
  2. Convert decompressed NovAtel binary → RINEX with RTKLIB convbin
  3. Download CORS base station RINEX from NOAA (AWS S3 bucket)
  4. Run RTKLIB rnx2rtkp to difference observations → cm-level positions

Requirements:
  pip install novatel_edie
  sudo apt install rtklib   (or build RTKLIB demo5 from source)
"""

import argparse
import csv
import gzip
import math
import os
import struct
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import HTTPError

GPS_EPOCH = datetime(1980, 1, 6)


def gps_seconds_to_datetime(gps_secs):
    """Convert seconds since GPS epoch to datetime."""
    return GPS_EPOCH + timedelta(seconds=gps_secs)


def gps_week_and_sow(dt):
    """Convert datetime to GPS week number and second-of-week."""
    delta = dt - GPS_EPOCH
    week = delta.days // 7
    dow = delta.days % 7
    sow = dow * 86400 + dt.hour * 3600 + dt.minute * 60 + dt.second
    return week, sow


def get_survey_timespan(parsed_dir):
    """Get survey start/end time and mean position from GNSS bestpos.csv."""
    bestpos = Path(parsed_dir) / "gnss" / "bestpos.csv"
    times, lats, lons = [], [], []
    with open(bestpos) as f:
        reader = csv.DictReader(f)
        for row in reader:
            times.append(float(row["timestamp_s"]))
            lats.append(float(row["lat"]))
            lons.append(float(row["lon"]))

    t_start = gps_seconds_to_datetime(min(times))
    t_end = gps_seconds_to_datetime(max(times))
    return t_start, t_end, sum(lats) / len(lats), sum(lons) / len(lons)


# ---------------------------------------------------------------------------
# Step 1: Decompress RANGECMP4 using NovAtel EDIE
# ---------------------------------------------------------------------------

def decompress_rangecmp4(raw_gps_path, output_path):
    """
    Decompress NovAtel RANGECMP4 (msg ID 2050) → RANGE (msg ID 43)
    using the novatel_edie library.

    RANGECMP4 is a bit-packed compressed format for raw GNSS observations.
    RTKLIB cannot read it directly, so we decompress to standard RANGE
    messages first.
    """
    try:
        import novatel_edie as ne
    except ImportError:
        print("ERROR: novatel_edie not installed.")
        print("  pip install novatel_edie")
        sys.exit(1)

    print(f"Decompressing RANGECMP4 observations...")
    print(f"  Input:  {raw_gps_path}")

    fp = ne.FileParser(str(raw_gps_path))
    fp.decompress_range_cmp = True
    ne.disable_internal_logging()

    count = 0
    range_count = 0
    errors = 0

    with open(output_path, 'wb') as fout:
        while True:
            try:
                result = fp.convert(ne.ENCODE_FORMAT.BINARY)
            except ne.DecompressionFailureException:
                errors += 1
                continue
            except ne.StreamEmptyException:
                break
            except Exception:
                errors += 1
                continue

            if isinstance(result, ne.MessageData):
                fout.write(result.message)
                if len(result.header) >= 6:
                    msg_id = struct.unpack_from('<H', result.header, 4)[0]
                    if msg_id == 43:
                        range_count += 1
                count += 1

    print(f"  Decompressed: {count} messages, {range_count} RANGE obs, "
          f"{errors} errors")
    print(f"  Output: {output_path} ({os.path.getsize(output_path):,} bytes)")
    return range_count > 0


# ---------------------------------------------------------------------------
# Step 2: Convert to RINEX
# ---------------------------------------------------------------------------

def find_convbin():
    """Find convbin binary — prefer demo5 build, fall back to system."""
    demo5 = Path("/tmp/rtklib-demo5/app/consapp/convbin/gcc/convbin")
    if demo5.exists():
        return str(demo5)
    for d in os.environ.get("PATH", "").split(":"):
        p = Path(d) / "convbin"
        if p.exists():
            return str(p)
    return None


def find_rnx2rtkp():
    """Find rnx2rtkp binary — prefer demo5 build, fall back to system."""
    demo5 = Path("/tmp/rtklib-demo5/app/consapp/rnx2rtkp/gcc/rnx2rtkp")
    if demo5.exists():
        return str(demo5)
    for d in os.environ.get("PATH", "").split(":"):
        p = Path(d) / "rnx2rtkp"
        if p.exists():
            return str(p)
    return None


def convert_to_rinex(decompressed_path, output_dir):
    """Convert decompressed NovAtel binary to RINEX using convbin."""
    convbin = find_convbin()
    if not convbin:
        print("ERROR: convbin not found. Install RTKLIB:")
        print("  sudo apt install rtklib")
        sys.exit(1)

    obs_file = Path(output_dir) / "rover.obs"
    nav_file = Path(output_dir) / "rover.nav"

    print(f"\nConverting to RINEX...")
    cmd = [
        convbin, str(decompressed_path),
        "-r", "nov", "-v", "3.04",
        "-o", str(obs_file), "-n", str(nav_file),
        "-od", "-os",
    ]
    ret = subprocess.run(cmd, capture_output=True, text=True)

    if obs_file.exists() and obs_file.stat().st_size > 0:
        print(f"  Obs: {obs_file} ({obs_file.stat().st_size:,} bytes)")
        if nav_file.exists():
            print(f"  Nav: {nav_file} ({nav_file.stat().st_size:,} bytes)")
        return obs_file, nav_file if nav_file.exists() else None
    else:
        print(f"  ERROR: convbin failed to produce observation file")
        if ret.stderr:
            print(f"  {ret.stderr[:500]}")
        return None, None


# ---------------------------------------------------------------------------
# Step 3: Download CORS base station data
# ---------------------------------------------------------------------------

CORS_BUCKET = "https://noaa-cors-pds.s3.amazonaws.com"

# Known CORS stations in the northeastern US with approximate coordinates
CORS_STATIONS_NE = [
    ("mabn", 42.466, -72.750, "Blandford, MA"),
    ("mawm", 42.420, -71.996, "Westborough, MA"),
    ("matu", 42.105, -70.940, "Marshfield, MA"),
    ("mamv", 41.350, -70.600, "Martha's Vineyard, MA"),
    ("nhun", 43.291, -72.112, "Unity, NH"),
    ("ctbk", 41.296, -73.198, "Brookfield, CT"),
    ("ctne", 41.068, -72.099, "New London, CT"),
    ("nlib", 41.772, -72.184, "New London, CT (NLIB)"),
]


def find_nearest_cors(lat, lon, date):
    """Find nearest CORS station that has data for the given date."""
    doy = date.timetuple().tm_yday
    year = date.year

    # Calculate distances and check availability
    candidates = []
    for sid, slat, slon, desc in CORS_STATIONS_NE:
        dlat = math.radians(lat - slat) * 6371
        dlon = math.radians(lon - slon) * 6371 * math.cos(math.radians(lat))
        dist = math.sqrt(dlat * dlat + dlon * dlon)
        candidates.append((sid, desc, dist))

    candidates.sort(key=lambda x: x[2])

    # Also scan the CORS bucket for any nearby station we might have missed
    try:
        url = (f"{CORS_BUCKET}/?prefix=rinex/{year}/{doy:03d}/ma&"
               f"delimiter=/&max-keys=100")
        resp = urlopen(url, timeout=10).read().decode()
        import re
        for m in re.finditer(r'<Prefix>rinex/\d+/\d+/([^/]+)/', resp):
            sid = m.group(1)
            if not any(s[0] == sid for s in candidates):
                candidates.append((sid, f"CORS {sid.upper()}", 999))
    except Exception:
        pass

    return candidates


def download_cors(station_id, date, output_dir):
    """Download CORS RINEX observation file from NOAA AWS S3 bucket."""
    doy = date.timetuple().tm_yday
    year = date.year
    yy = year % 100
    station = station_id.lower()
    output_dir = Path(output_dir)

    # Try full-day file first, then hourly files
    files_to_try = [
        f"rinex/{year}/{doy:03d}/{station}/{station}{doy:03d}0.{yy:02d}o.gz",
    ]
    # Add hourly files (a-x for hours 0-23)
    for h in range(24):
        letter = chr(ord('a') + h)
        files_to_try.append(
            f"rinex/{year}/{doy:03d}/{station}/"
            f"{station}{doy:03d}{letter}.{yy:02d}o.gz"
        )

    print(f"\nDownloading CORS data for {station.upper()}...")

    for key in files_to_try:
        url = f"{CORS_BUCKET}/{key}"
        try:
            resp = urlopen(url, timeout=30)
            data = resp.read()
            filename = key.split('/')[-1]
            gz_path = output_dir / filename
            gz_path.write_bytes(data)

            # Decompress
            obs_path = output_dir / filename.replace('.gz', '')
            obs_path.write_bytes(gzip.decompress(data))
            gz_path.unlink()
            print(f"  Downloaded: {obs_path} ({obs_path.stat().st_size:,} bytes)")
            return obs_path
        except HTTPError as e:
            if e.code == 404:
                continue
            print(f"  HTTP {e.code}: {url}")
        except Exception as e:
            print(f"  Error: {e}")
            continue

    print(f"  No CORS data found for {station.upper()} on DOY {doy}")
    return None


# ---------------------------------------------------------------------------
# Step 4: PPK processing
# ---------------------------------------------------------------------------

def write_ppk_config(config_path):
    """Write RTKLIB configuration for kinematic PPK."""
    config = """# RTKLIB PPK Configuration (tuned)
pos1-posmode       =kinematic
pos1-frequency     =l1+l2
pos1-soltype       =combined
pos1-elmask        =15
pos1-dynamics      =on
pos1-ionoopt       =dual-freq
pos1-tropopt       =saas
pos1-sateph        =brdc
pos1-navsys        =7
pos1-rejionno      =30
pos1-rejgdop       =30

pos2-armode        =continuous
pos2-gloarmode     =on
pos2-arthres       =5.0
pos2-arlockcnt     =5
pos2-arminfix      =20
pos2-arelmask      =15
pos2-armaxiter     =1
pos2-maxage        =30
pos2-slipthres     =0.05

out-solformat      =llh
out-outhead        =on
out-outopt         =on
out-timesys        =gpst
out-timeform       =tow
out-timendec       =3
out-degform        =deg
out-height         =ellipsoidal
out-solstatic      =all
out-outstat        =residual

ant2-postype       =rinexhead

stats-eratio1      =100
stats-eratio2      =100
stats-errphase     =0.003
stats-errphaseel   =0.003
stats-errphasebl   =0
stats-errdoppler   =1
"""
    Path(config_path).write_text(config)


def run_ppk(rover_obs, base_obs, nav_file, output_dir):
    """Run RTKLIB rnx2rtkp for PPK processing."""
    rnx2rtkp = find_rnx2rtkp()
    if not rnx2rtkp:
        print("ERROR: rnx2rtkp not found. Install RTKLIB:")
        print("  sudo apt install rtklib")
        sys.exit(1)

    config_path = Path(output_dir) / "ppk.conf"
    write_ppk_config(config_path)

    output_file = Path(output_dir) / "ppk_solution.pos"
    cmd = [
        rnx2rtkp,
        "-k", str(config_path),
        "-o", str(output_file),
        str(rover_obs),
        str(base_obs),
    ]
    if nav_file and Path(nav_file).exists():
        cmd.append(str(nav_file))

    print(f"\nRunning PPK...")
    print(f"  Rover: {rover_obs}")
    print(f"  Base:  {base_obs}")
    print(f"  Nav:   {nav_file}")

    ret = subprocess.run(cmd, capture_output=True, text=True)

    if not output_file.exists():
        print("  PPK failed — no output")
        if ret.stderr:
            print(f"  {ret.stderr[:500]}")
        return None

    # Analyze solution
    q_counts = {1: 0, 2: 0, 5: 0}
    total = 0
    with open(output_file) as f:
        for line in f:
            if line.startswith("%"):
                continue
            parts = line.split()
            if len(parts) >= 6:
                total += 1
                q = int(parts[5])
                q_counts[q] = q_counts.get(q, 0) + 1

    fix_pct = 100 * q_counts.get(1, 0) / max(total, 1)
    print(f"\n  PPK Solution: {total} epochs")
    print(f"  Fixed (Q=1, ~2cm):  {q_counts.get(1,0):5d} ({fix_pct:.1f}%)")
    print(f"  Float (Q=2, ~20cm): {q_counts.get(2,0):5d}")
    print(f"  Single (Q=5, ~2m):  {q_counts.get(5,0):5d}")
    print(f"  Output: {output_file}")

    return output_file


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def ppk_to_csv(pos_file, csv_file):
    """Convert RTKLIB .pos to a clean CSV trajectory."""
    rows = []
    with open(pos_file) as f:
        for line in f:
            if line.startswith("%"):
                continue
            parts = line.split()
            if len(parts) < 7:
                continue
            week = int(parts[0])
            tow = float(parts[1])
            rows.append({
                "gps_time": week * 604800 + tow,
                "week": week,
                "tow": tow,
                "lat": float(parts[2]),
                "lon": float(parts[3]),
                "height": float(parts[4]),
                "quality": int(parts[5]),
                "num_sats": int(parts[6]),
            })

    with open(csv_file, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print(f"  Trajectory CSV: {csv_file} ({len(rows)} epochs)")
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="PPK processing for RESEPI GNSS data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
  python ppk_process.py /tmp/resepi_parsed -o /tmp/ppk_output
  python ppk_process.py /tmp/resepi_parsed --base-rinex /path/to/base.obs
  python ppk_process.py /tmp/resepi_parsed --rinex-only
        """,
    )
    parser.add_argument("parsed_dir", help="Path to parsed RESEPI data")
    parser.add_argument("-o", "--output", default="/tmp/ppk_output",
                        help="Output directory (default: /tmp/ppk_output)")
    parser.add_argument("--base-rinex",
                        help="Path to base station RINEX obs file")
    parser.add_argument("--base-station",
                        help="CORS station ID (e.g., MABN)")
    parser.add_argument("--rinex-only", action="store_true",
                        help="Only convert to RINEX, skip PPK")

    args = parser.parse_args()
    parsed_dir = Path(args.parsed_dir)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_gps = parsed_dir / "gnss" / "raw.gps"
    if not raw_gps.exists():
        print(f"ERROR: {raw_gps} not found")
        sys.exit(1)

    # Survey info
    t_start, t_end, mean_lat, mean_lon = get_survey_timespan(parsed_dir)
    duration = (t_end - t_start).total_seconds()

    print("=" * 60)
    print("PPK Processing for RESEPI Data")
    print("=" * 60)
    print(f"Survey:   {t_start:%Y-%m-%d %H:%M:%S} to {t_end:%H:%M:%S} UTC "
          f"({duration:.0f}s)")
    print(f"Location: {mean_lat:.6f}N, {mean_lon:.6f}E")
    print(f"Raw GNSS: {raw_gps} ({raw_gps.stat().st_size:,} bytes)")
    print()

    # Step 1: Decompress RANGECMP4
    decompressed = output_dir / "decompressed.gps"
    if not decompress_rangecmp4(raw_gps, decompressed):
        print("ERROR: No RANGE observations after decompression.")
        print("The raw GNSS file may not contain RANGECMP4 messages.")
        sys.exit(1)

    # Step 2: Convert to RINEX
    rover_obs, rover_nav = convert_to_rinex(decompressed, output_dir)
    if rover_obs is None:
        sys.exit(1)

    if args.rinex_only:
        print("\n--rinex-only: done.")
        sys.exit(0)

    # Step 3: Get base station RINEX
    base_obs = None
    if args.base_rinex:
        base_obs = Path(args.base_rinex)
        if not base_obs.exists():
            print(f"ERROR: Base RINEX not found: {base_obs}")
            sys.exit(1)
    else:
        stations = find_nearest_cors(mean_lat, mean_lon, t_start)
        print("\nNearest CORS stations:")
        for sid, desc, dist in stations[:5]:
            if dist < 900:
                print(f"  {sid.upper():6s}  {desc:30s}  {dist:.0f} km")

        target = args.base_station or stations[0][0]
        base_obs = download_cors(target, t_start, output_dir)

        if base_obs is None:
            # Try next closest
            for sid, desc, dist in stations[1:5]:
                base_obs = download_cors(sid, t_start, output_dir)
                if base_obs:
                    break

    if base_obs is None:
        print("\nERROR: Could not obtain base station RINEX data.")
        print(f"Download manually from: {CORS_BUCKET}/index.html")
        print(f"Then re-run with: --base-rinex /path/to/base.obs")
        sys.exit(1)

    # Step 4: Run PPK
    ppk_result = run_ppk(rover_obs, base_obs, rover_nav, output_dir)

    if ppk_result:
        csv_file = output_dir / "ppk_trajectory.csv"
        ppk_to_csv(ppk_result, csv_file)
        print(f"\nPPK processing complete!")

    # Clean up decompressed intermediate file
    if decompressed.exists():
        decompressed.unlink()


if __name__ == "__main__":
    main()
