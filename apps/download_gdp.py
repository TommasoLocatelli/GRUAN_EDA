"""Interactive CLI script to explore and download GRUAN GDP files from NOAA FTP.

Note: Anonymous NOAA FTP access to ``pub/data/gruan/processing`` was found
unavailable on ``ftp.ncdc.noaa.gov``; this script is retained as a legacy /
best-effort utility[cite: 4, 12].
"""

from __future__ import annotations

import argparse
import sys

from gruanpy.gdp.download import DEFAULT_FTP_DIR, DEFAULT_FTP_URL, download_gdp, search_gdp

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Browse and download GRUAN GDP files via FTP.")
    parser.add_argument(
        "--ftp-url",
        default=DEFAULT_FTP_URL,
        help=f"FTP host (default: {DEFAULT_FTP_URL}).",
    )
    parser.add_argument(
        "--start-dir",
        default=DEFAULT_FTP_DIR,
        help=f"Initial FTP directory (default: {DEFAULT_FTP_DIR}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dir_path = args.start_dir

    while True:
        try:
            items = search_gdp(dir_path, ftp_url=args.ftp_url)
        except FileNotFoundError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        except (OSError, EOFError, KeyboardInterrupt) as exc:
            print(f"\nStopped ({exc.__class__.__name__}: {exc}).", file=sys.stderr)
            return 1

        print("-" * 50)
        print(f'Items in "{args.ftp_url}:{dir_path}":')
        for idx, item in enumerate(items):
            print(f"  {idx}: {item}")

        try:
            raw = input("Enter index, -1 to go back, or anything else to quit: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye bye.")
            return 0

        try:
            choice = int(raw)
        except ValueError:
            print("Bye bye.")
            return 0

        if choice == -1:
            parent = "/".join(dir_path.rstrip("/").split("/")[:-1])
            dir_path = parent or "/"
        elif 0 <= choice < len(items):
            item = items[choice]
            print("You chose:", item)
            if item.endswith(".nc"):
                try:
                    local_path = download_gdp(dir_path, item, ftp_url=args.ftp_url)
                except (FileNotFoundError, OSError) as exc:
                    print(f"Download failed: {exc}", file=sys.stderr)
                else:
                    print("Saved to:", local_path)
            else:
                base = dir_path.rstrip("/")
                child = item.lstrip("/")
                dir_path = f"{base}/{child}" if base else f"/{child}"
        else:
            print("Bye bye.")
            return 0


if __name__ == "__main__":
    raise SystemExit(main())