import numpy as np, polars as pl, torch
from avito.data import WORK_DIR
from avito.nn_data import eval_batches
from avito.nn_model import Ranker
from avito.train_nn import predict
dev = torch.device("cuda")
ck = torch.load(WORK_DIR.parent / "runs" / "nn_s44_d128_id_s42" / "best.pt", map_location=dev)
print("best step", ck["step"], ck["metrics"])
m = Ranker(ck["cfg"]).to(dev); m.load_state_dict(ck["ema"])
p = predict(m, eval_batches("val", 256), dev)
p.select("feed_id", "item_id", "target", "score").write_parquet(WORK_DIR / "id_best_val.parquet")
