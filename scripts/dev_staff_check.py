"""Quick stage-1 check on DEVELOPMENT writers only (one page per distortion)."""
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_staff_cvc import evaluate_one, summarize  # noqa: E402
from sheet2sound import config as C, datasets as D  # noqa: E402

writers = {int(w) for w in sys.argv[1].split(",")}
page = sys.argv[2] if len(sys.argv) > 2 else "p004"
assert not writers & set(C.test_writers()), "dev check must not use test writers"
items = [it for it in D.cvc_items(writers=writers) if it[2] == page]
df = pd.DataFrame(Parallel(n_jobs=4)(delayed(evaluate_one)(*it) for it in items))
pd.set_option("display.width", 220)
print(summarize(df)[["images", "pixel_precision", "pixel_recall", "pixel_f1", "line_recall", "staff_recall", "staff_precision", "mean_time_s"]].round(3).to_string())
