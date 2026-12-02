"""FLEURS from the Hub: parquet files are on branch refs/convert/parquet (not main). Whole files, downloaded to disk, read in small batches, then deleted."""
import argparse
import os
import shutil
import time

REPO, CONFIG, REV = "google/fleurs", "bn_in", "refs/convert/parquet"
COLS = ["id", "path", "audio", "transcription", "raw_transcription", "num_samples"]


class HubSource:
    """Same interface as fleurs.ParquetSource: .sizes (only its length is used) and .rows(g)."""

    def __init__(self, split, token=None, work="work"):
        from huggingface_hub import HfApi
        names = HfApi(token=token).list_repo_files(REPO, repo_type="dataset", revision=REV)
        pre = f"{CONFIG}/{split}/"
        self.files = sorted(f for f in names if f.startswith(pre) and f.endswith(".parquet"))
        self.revision = REV
        if not self.files:
            raise SystemExit(f"no parquet files for {CONFIG}/{split} on branch {REV}")
        self.sizes = [None] * len(self.files)
        self.token, self.tmp = token, os.path.join(work, "_dl")
        print(f"{len(self.files)} parquet file(s) for {split}: {', '.join(self.files)}")

    def rows(self, g, tries=3):
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download
        done = 0
        for attempt in range(tries):
            try:
                path = hf_hub_download(REPO, self.files[g], repo_type="dataset", revision=REV, token=self.token, local_dir=self.tmp)
                pf = pq.ParquetFile(path)
                cols = [c for c in COLS if c in pf.schema_arrow.names]
                seen = 0
                for batch in pf.iter_batches(batch_size=8, columns=cols):
                    for r in batch.to_pylist():
                        seen += 1
                        if seen > done:
                            done += 1; yield r
                return
            except Exception as e:
                if attempt == tries - 1:
                    raise
                print(f"read error on {self.files[g]} ({type(e).__name__}: {e}); retry {attempt + 1}/{tries - 1}")
                time.sleep(5 * (attempt + 1))
            finally:
                shutil.rmtree(self.tmp, ignore_errors=True)


def main(argv=None):
    from . import fleurs
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch"); f.add_argument("--split", default="train", choices=["train", "validation", "test"])
    f.add_argument("--n", type=int, default=1000); f.add_argument("--out", default="data/_stream")
    f.add_argument("--work", default="work"); f.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    fleurs.fetch(HubSource(a.split, os.environ.get("HF_TOKEN") or None, a.work), a.split, a.n, a.out, a.work, a.seed)


if __name__ == "__main__":
    main()
