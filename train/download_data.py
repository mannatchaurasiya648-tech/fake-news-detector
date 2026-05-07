"""
download_data.py
================
Helper script to download and prepare public fake news datasets.

DATASETS AVAILABLE:
─────────────────────────────────────────────────────────────────────
1. LIAR Dataset (Wang, 2017)
   - 12,836 labeled short statements from PolitiFact
   - 6 labels: true, mostly-true, half-true, barely-true, false, pants-fire
   - Source: https://www.cs.ucsb.edu/~william/data/liar_dataset.zip
   - Best for: Political misinformation

2. FakeNewsNet (Shu et al., 2018)
   - Real + Fake news from PolitiFact and GossipCop
   - Binary labels: FAKE / REAL
   - Source: https://github.com/KaiDMML/FakeNewsNet
   - Best for: General news classification

3. Kaggle Fake News Dataset
   - 20,000+ articles, binary labels (0=REAL, 1=FAKE)
   - Source: https://www.kaggle.com/c/fake-news/data
   - Best for: Full-article classification (download requires Kaggle account)

RECOMMENDED: Use the LIAR dataset for quick setup (no account needed)
─────────────────────────────────────────────────────────────────────

USAGE:
  python train/download_data.py --dataset liar
  python train/download_data.py --dataset fakenewsnet
"""

import os
import sys
import argparse
import zipfile
import logging
import urllib.request

import pandas as pd

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)


def show_progress(block_num, block_size, total_size):
    """Show download progress."""
    downloaded = block_num * block_size
    percent = min(100, downloaded * 100 / total_size) if total_size > 0 else 0
    print(f"\r  Downloading... {percent:.1f}%", end="", flush=True)


def download_liar_dataset():
    """
    Download and prepare the LIAR dataset.
    Source: https://www.cs.ucsb.edu/~william/data/liar_dataset.zip
    """
    url = "https://www.cs.ucsb.edu/~william/data/liar_dataset.zip"
    zip_path = os.path.join(DATA_DIR, "liar_dataset.zip")
    extract_dir = os.path.join(DATA_DIR, "liar")

    log.info(f"Downloading LIAR dataset from {url}")
    try:
        urllib.request.urlretrieve(url, zip_path, show_progress)
        print()  # newline after progress
    except Exception as e:
        log.error(f"Download failed: {e}")
        log.info("Manual download: curl -O https://www.cs.ucsb.edu/~william/data/liar_dataset.zip")
        return None

    # Extract
    log.info("Extracting...")
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_dir)

    # Process TSV files
    # LIAR columns: id, label, statement, subject, speaker, job_title,
    #               state_info, party, barely_true_count, false_count,
    #               half_true_count, mostly_true_count, pants_fire_count, context
    LIAR_COLS = [
        "id", "label", "statement", "subject", "speaker", "job_title",
        "state_info", "party", "barely_true_count", "false_count",
        "half_true_count", "mostly_true_count", "pants_fire_count", "context"
    ]

    dfs = []
    for split in ["train.tsv", "valid.tsv", "test.tsv"]:
        path = os.path.join(extract_dir, split)
        if os.path.exists(path):
            df = pd.read_csv(path, sep="\t", header=None, names=LIAR_COLS)
            dfs.append(df)
            log.info(f"  {split}: {len(df)} samples")

    combined = pd.concat(dfs, ignore_index=True)

    # Map 6-class labels to FAKE / REAL / MISLEADING
    label_map = {
        "true": "REAL",
        "mostly-true": "REAL",
        "half-true": "MISLEADING",
        "barely-true": "MISLEADING",
        "false": "FAKE",
        "pants-fire": "FAKE",
    }
    combined["label"] = combined["label"].map(label_map)
    combined = combined.dropna(subset=["label", "statement"])

    # Save as unified CSV
    out_path = os.path.join(DATA_DIR, "news.csv")
    combined[["statement", "label"]].rename(
        columns={"statement": "text"}
    ).to_csv(out_path, index=False)

    log.info(f"\n✅ LIAR dataset saved to: {out_path}")
    log.info(f"   Total samples: {len(combined)}")
    log.info(f"   Label distribution:\n{combined['label'].value_counts().to_string()}")
    log.info(f"\nNext step: python train/train.py --data_path data/news.csv")
    return out_path


def download_fakenewsnet():
    """
    Instructions for FakeNewsNet (requires cloning the repo).
    Direct download is too large — provide instructions instead.
    """
    log.info("""
FakeNewsNet Dataset Instructions:
──────────────────────────────────────────────────────────────
1. Clone the dataset repository:
   git clone https://github.com/KaiDMML/FakeNewsNet.git

2. Navigate to the data folder and follow their README.

3. The CSV files will have columns: news_url, title, tweet_ids

4. Run training with:
   python train/train.py --data_path path/to/fakenewsnet.csv \\
                         --text_col title \\
                         --label_col label

Alternative: Use the LIAR dataset which is simpler:
   python train/download_data.py --dataset liar
──────────────────────────────────────────────────────────────
    """)


def kaggle_instructions():
    """Instructions for the Kaggle Fake News dataset."""
    log.info("""
Kaggle Fake News Dataset Instructions:
──────────────────────────────────────────────────────────────
1. Create a Kaggle account at https://www.kaggle.com
2. Accept the competition rules at:
   https://www.kaggle.com/c/fake-news

3. Install Kaggle CLI:
   pip install kaggle

4. Download your kaggle.json API token from:
   https://www.kaggle.com/settings → API → Create New Token

5. Place kaggle.json in ~/.kaggle/kaggle.json

6. Download the dataset:
   kaggle competitions download -c fake-news -p data/

7. Unzip and train:
   cd data && unzip fake-news.zip
   cd ..
   python train/train.py --data_path data/train.csv \\
                         --text_col text \\
                         --label_col label

Kaggle CSV format:
  id | title | author | text | label
  label: 0 = REAL, 1 = FAKE
──────────────────────────────────────────────────────────────
    """)


def main():
    parser = argparse.ArgumentParser(description="Download fake news datasets")
    parser.add_argument(
        "--dataset",
        choices=["liar", "fakenewsnet", "kaggle"],
        default="liar",
        help="Which dataset to download/show instructions for",
    )
    args = parser.parse_args()

    if args.dataset == "liar":
        download_liar_dataset()
    elif args.dataset == "fakenewsnet":
        download_fakenewsnet()
    elif args.dataset == "kaggle":
        kaggle_instructions()


if __name__ == "__main__":
    main()
