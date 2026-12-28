"""Utilities for exploring and downloading GRUAN Data Products (GDP) from NOAA FTP.

Note: Anonymous NOAA FTP checks confirmed that ``pub/data/gruan/processing`` is
no longer present on ``ftp.ncdc.noaa.gov``. Treat these FTP helpers as
legacy/best-effort unless you pass a valid current directory path, and prefer
local files or your current GRUAN retrieval workflow.

Example usage in: apps/download_gdp.py
"""

from __future__ import annotations

from ftplib import FTP, error_perm
import os

DEFAULT_FTP_URL = "ftp.ncdc.noaa.gov"
DEFAULT_FTP_DIR = "pub/data/gruan/processing"
DEFAULT_DOWNLOAD_FOLDER = "data"


def _open_ftp_dir(ftp_url: str, ftp_dir_path: str, timeout: int = 30) -> FTP:
    """Connect anonymously to an FTP server and change into ``ftp_dir_path``."""
    ftp = FTP(ftp_url, timeout=timeout)
    try:
        ftp.login()
        ftp.cwd(ftp_dir_path)
    except error_perm as exc:
        ftp.quit()
        raise FileNotFoundError(
            f"FTP directory '{ftp_dir_path}' not found on '{ftp_url}' "
            f"(server response: {exc}). The GRUAN NOAA FTP path appears retired; "
            "use local GDP files or provide an updated directory."
        ) from exc
    except Exception:
        ftp.close()
        raise
    return ftp


def search_gdp(
    ftp_dir_path: str = DEFAULT_FTP_DIR,
    ftp_url: str = DEFAULT_FTP_URL,
    timeout: int = 30,
) -> list[str]:
    """Return a list of files and directories inside an FTP directory."""
    ftp = _open_ftp_dir(ftp_url, ftp_dir_path, timeout=timeout)
    try:
        return ftp.nlst()
    finally:
        ftp.quit()


def download_gdp(
    ftp_dir_path: str,
    file_name: str,
    ftp_url: str = DEFAULT_FTP_URL,
    download_folder: str = DEFAULT_DOWNLOAD_FOLDER,
    timeout: int = 30,
) -> str:
    """Download a file from the FTP server into a local folder and return its path."""
    os.makedirs(download_folder, exist_ok=True)
    local_path = os.path.join(download_folder, file_name)

    ftp = _open_ftp_dir(ftp_url, ftp_dir_path, timeout=timeout)
    try:
        with open(local_path, "wb") as f:
            ftp.retrbinary(f"RETR {file_name}", f.write)
    finally:
        ftp.quit()

    return local_path


def exec_cds_request(api_request: str, *, allow_exec: bool = False) -> None:
    """Execute a Copernicus CDS API request string.

    Because this executes arbitrary Python code via ``exec``, callers must pass
    ``allow_exec=True`` explicitly. Prefer calling ``cdsapi.Client().retrieve(...)``
    directly whenever possible.
    """
    if not isinstance(api_request, str):
        raise TypeError("api_request must be a string.")

    stripped = api_request.lstrip()
    if not stripped.startswith("import cdsapi"):
        raise ValueError("api_request must start with 'import cdsapi'.")

    if not allow_exec:
        raise RuntimeError(
            "Executing arbitrary CDS request strings is disabled by default. "
            "Pass allow_exec=True only for trusted input, or call cdsapi.Client directly."
        )

    exec(stripped, {})  # noqa: S102