import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1] / "RecSys" / "02"
EXAMPLES = HERE / "examples"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("script", ["train_als.py", "train_user_based.py"])
def test_generate_unseen_recommendations_on_small_catalog(tmp_path, script):
    out = tmp_path / "output" / "recs.json"
    subprocess.run([sys.executable, str(HERE / script),
                    "--data", str(EXAMPLES / "training"),
                    "--catalog", str(EXAMPLES / "tracks.json"),
                    "--output", str(out)], check=True)
    catalog = {obj["track"] for obj in read_jsonl(EXAMPLES / "tracks.json")}
    seen = defaultdict(set)
    for path in (EXAMPLES / "training").glob("recommender_*.json"):
        for obj in read_jsonl(path):
            seen[obj["user"]].add(obj["track"])
    recs = read_jsonl(out)
    assert {r["user"] for r in recs} == set(seen)
    assert len(recs) == len(seen)
    for rec in recs:
        available = catalog - seen[rec["user"]]
        assert set(rec["tracks"]) == available
        assert len(rec["tracks"]) == len(available)


@pytest.mark.parametrize("script", ["train_als.py", "train_user_based.py"])
def test_training_requires_logs(tmp_path, script):
    result = subprocess.run([sys.executable, str(HERE / script),
                             "--data", str(tmp_path),
                             "--catalog", str(EXAMPLES / "tracks.json"),
                             "--output", str(tmp_path / "x.json")],
                            capture_output=True, text=True)
    assert result.returncode != 0
    assert "No valid interactions" in result.stderr
    assert not (tmp_path / "x.json").exists()


@pytest.mark.parametrize("script", ["train_als.py", "train_user_based.py"])
def test_top_100_and_cold_signal(tmp_path, script):
    catalog = tmp_path / "tracks.json"
    catalog.write_text("".join(json.dumps({"track": t}) + "\n" for t in range(150)))
    data = tmp_path / "recommender_1.json"
    interactions = [
        {"user": 1, "track": 0, "time": .99},
        {"user": 1, "track": 1, "time": .7},
        {"user": 2, "track": 2, "time": .1},
        {"user": 3, "track": 0, "time": .9},
        {"user": 3, "track": 3, "time": .8},
    ]
    data.write_text("".join(json.dumps(row) + "\n" for row in interactions))
    out = tmp_path / "output.json"
    subprocess.run([sys.executable, str(HERE / script),
                    "--data", str(tmp_path), "--catalog", str(catalog),
                    "--output", str(out)], check=True)
    seen = defaultdict(set)
    for row in interactions:
        seen[row["user"]].add(row["track"])
    for row in read_jsonl(out):
        assert len(row["tracks"]) == len(set(row["tracks"])) == 100
        assert set(row["tracks"]).isdisjoint(seen[row["user"]])
        assert all(0 <= track < 150 for track in row["tracks"])
