from types import SimpleNamespace
import pandas as pd
from src.preprocessing.timeline import _weight_columns, TrainStats

def test_weight_uses_only_available_source_at_bin_end():
    times = pd.date_range("2150-01-01", periods=4, freq="h")
    grid = pd.DataFrame({"stay_id": [1]*4, "timestamp": times})
    static = pd.DataFrame({"stay_id": [1], "gender": ["female"]})
    ev = pd.DataFrame({"stay_id":[1,1], "concept":["weight"]*2, "itemid":[2,1],
                       "event_time":times[[1,3]], "value":[60.,65.]})
    cmap = SimpleNamespace(concepts={"weight":{"priority":[1,2]}})
    result = _weight_columns(ev, static, grid, cmap, TrainStats({"female":70.,"__all__":75.},frozenset()))
    assert result["weight_kg"].tolist()==[70.,60.,60.,65.]
    assert result["weight_imputed"].tolist()==[True,False,False,False]
