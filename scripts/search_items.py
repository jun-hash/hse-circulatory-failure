import sys, pandas as pd, re
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70); pd.set_option("display.max_rows", 500)
cov = pd.read_parquet("output/cache/item_coverage.parquet")
for arg in sys.argv[1:]:
    table = None
    if ":" in arg and arg.split(":")[0] in {"observation","input","output","procedure"}:
        table, arg = arg.split(":", 1)
    m = cov.label.fillna("").str.contains(arg, case=False, regex=True) | cov.description.fillna("").str.contains(arg, case=False, regex=True)
    if table: m &= cov.table.eq(table)
    r = cov[m & (cov.stays >= 30)].sort_values("stays", ascending=False).head(25)
    print(f"\n### {table or '*'}:{arg}"); print(r[["table","itemid","label","description","rows","stays"]].to_string(index=False))
