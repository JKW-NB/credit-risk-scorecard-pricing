import time
from pathlib import Path
import requests

URL = "https://hf-mirror.com/datasets/ghty123/lending_club_loan_dataset/resolve/main/lending_club_loan_two.csv"
OUT_PATH = Path(r"D:\Projects\金融风控\01_credit_risk_lending_club\data\raw\lending_club_loan_two.csv")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def download_with_resume(url: str, out_path: Path, max_retries: int = 30):
    session = requests.Session()
    total_size = None

    for attempt in range(1, max_retries + 1):
        downloaded = out_path.stat().st_size if out_path.exists() else 0
        if total_size is not None and downloaded >= total_size:
            print(f"Download complete: {out_path} ({downloaded / 1024 / 1024:.2f} MB)")
            return

        headers = {"Range": f"bytes={downloaded}-"} if downloaded > 0 else {}
        try:
            with session.get(url, headers=headers, stream=True, timeout=(15, 60)) as r:
                if r.status_code == 416:
                    print(f"Already complete: {out_path} ({downloaded / 1024 / 1024:.2f} MB)")
                    return
                r.raise_for_status()
                if total_size is None:
                    content_range = r.headers.get("Content-Range")
                    if content_range and "/" in content_range:
                        total_size = int(content_range.split("/")[-1])
                    else:
                        total_size = int(r.headers.get("Content-Length", 0)) + downloaded
                    print(f"Target size: {total_size / 1024 / 1024:.2f} MB (resuming from {downloaded / 1024 / 1024:.2f} MB)")

                mode = "ab" if downloaded > 0 and r.status_code == 206 else "wb"
                if mode == "wb":
                    downloaded = 0

                t0 = time.time()
                last_print = t0
                with open(out_path, mode) as f:
                    for chunk in r.iter_content(chunk_size=262144):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            now = time.time()
                            if now - last_print >= 15:
                                pct = downloaded * 100.0 / total_size if total_size else 0
                                speed = downloaded / 1024 / max(now - t0, 1)
                                print(f"  {downloaded / 1024 / 1024:.1f} / {total_size / 1024 / 1024:.1f} MB ({pct:.1f}%)", flush=True)
                                last_print = now

            if total_size and downloaded >= total_size:
                print(f"Download complete! {out_path} ({downloaded / 1024 / 1024:.2f} MB)")
                return
        except Exception as e:
            print(f"[Attempt {attempt}/{max_retries}] Interrupted at {downloaded / 1024 / 1024:.1f} MB: {e}. Retrying in 3s...", flush=True)
            time.sleep(3)

    raise RuntimeError("Failed to finish download after max retries.")


if __name__ == "__main__":
    download_with_resume(URL, OUT_PATH)
