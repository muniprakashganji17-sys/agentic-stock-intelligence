import json
from pathlib import Path
import pandas as pd

SUPPORTED = {".jsonl", ".json", ".csv"}

def load_documents(folder: str | Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in sorted(Path(folder).glob("*")):
        if path.suffix.lower() not in SUPPORTED:
            continue
        if path.suffix.lower() == ".jsonl":
            frames.append(pd.read_json(path, lines=True))
        elif path.suffix.lower() == ".csv":
            frames.append(pd.read_csv(path))
        else:
            data = json.loads(path.read_text(encoding="utf-8"))
            records = data if isinstance(data, list) else data.get("records", [data])
            frames.append(pd.DataFrame(records))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
