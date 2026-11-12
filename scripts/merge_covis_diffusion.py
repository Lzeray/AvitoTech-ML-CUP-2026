"""covis features + the mass-diffusion score for the blend: WORK/covis/<split>_all_w5_df.parquet with df_u_ps as
log1p(x / median of the non-zero values of its split), the form used by the blends since 2026-11-12."""
import os

import polars as pl

W = os.path.join(os.environ["AVITO_WORK"], "covis")
for s in ("val", "test"):
    c = pl.read_parquet(f"{W}/{s}_all_w5.parquet")
    d = pl.read_parquet(f"{W}/{s}_diffusion.parquet").select("feed_id", "item_id", "df_u_ps")
    d = d.with_columns((pl.col("df_u_ps") / pl.col("df_u_ps").filter(pl.col("df_u_ps") > 0).median()).log1p())
    m = c.join(d, on=["feed_id", "item_id"], how="left", validate="1:1")
    assert m["df_u_ps"].null_count() == 0, s
    m.write_parquet(f"{W}/{s}_all_w5_df.parquet")
    print(s, m.height)
