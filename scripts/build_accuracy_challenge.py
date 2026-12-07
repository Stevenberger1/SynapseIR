"""Author a separate versioned pandas challenge and verify its intended operations."""

import inspect
from collections import Counter

from src.pilot import write


def main():
    import pandas as pd
    if pd.__version__ != "3.0.3":
        raise RuntimeError("Use the pinned pandas 3.0.3 behavior for this challenge")
    left = pd.DataFrame({"key":[1,3],"x":[11,31]}).set_index("key",drop=False)
    right = pd.DataFrame({"key":[2,3],"y":[22,33]}).set_index("key",drop=False)
    plain_l, plain_r = left.reset_index(drop=True), right.reset_index(drop=True)
    lookup = pd.merge_asof(plain_l,plain_r,on="key",direction="forward",tolerance=1,allow_exact_matches=False)
    assert lookup.y.iloc[0] == 22 and pd.isna(lookup.y.iloc[1])
    old = pd.merge_asof(plain_l,plain_r,on="key",direction="backward",tolerance=1)
    assert pd.isna(old.y.iloc[0]) and old.y.iloc[1] == 33
    assert pd.merge_ordered(plain_l,plain_r,on="key",fill_method="ffill").x.tolist()==[11,11,31]
    assert pd.merge(plain_l,plain_r,on="key",how="left_anti").key.tolist()==[1]
    assert left[["x"]].join(right[["y"]],how="left_anti").index.tolist()==[1]
    assert len(pd.merge(plain_l,plain_r,on="key",how="left",validate="one_to_one"))==2
    assert len(left[["x"]].join(right[["y"]],how="left",validate="one_to_one"))==2
    try:
        pd.concat([left,left],verify_integrity=True)
    except ValueError:
        pass
    else:
        raise ValueError("Integrity probe did not reject duplicate indexes")
    destination = pd.DataFrame({"cost":[None,5.0]})
    assert destination.update(pd.DataFrame({"cost":[4.0,8.0]}),overwrite=False) is None
    assert destination.cost.tolist()==[4.0,5.0]

    ops = {"merge":pd.merge,"merge_asof":pd.merge_asof,"merge_ordered":pd.merge_ordered,"concat":pd.concat,
           "DataFrame.join":pd.DataFrame.join,"DataFrame.update":pd.DataFrame.update,
           "DataFrame.combine_first":pd.DataFrame.combine_first}
    docs = [{"id":name,"title":name,"family":"pandas-3.0-relational-operations","version":pd.__version__,
             "url":f"https://pandas.pydata.org/docs/reference/api/pandas.{name}.html",
             "text":str(inspect.signature(fun))+"\n\n"+inspect.getdoc(fun)} for name,fun in ops.items()]
    definitions = [
        ("asof-earlier", "Dana: We have a sorted log and a sorted table of measurements. Attach a measurement to each log row.\n"
         "Jo: Use the last reading at or before that time, and give up when it's outside the tolerance.", ["merge_asof"]),
        ("asof-revision", "Dana: Our first idea was to carry the old reading forward.\n"
         "Jo: We changed that. Use the next reading, reject readings at the exact timestamp, and keep a maximum tolerance.", ["merge_asof"]),
        ("union-forward-fill", "Noa: I want the union of the time keys in these ordered datasets.\n"
         "Lee: Fill an intermediate row from the last available value as part of the merge. Keep one call.", ["merge_ordered"]),
        ("left-exclusive", "Lee: These tables are from pandas 3.0.\n"
         "Ari: Keep records in the first table whose key is absent from the second. Use the join mode's built-in exclusion, without a post-filter.", ["merge","DataFrame.join"]),
        ("keep-left", "Dana: A matching table supplies metadata.\n"
         "Amir: Keep every original row, and fail if either side repeats a key. We can join by key columns or their indexes.", ["merge","DataFrame.join"]),
        ("index-integrity", "Noa: Append the two blocks of rows without renumbering their indexes.\n"
         "Lee: The same call should raise an error when the two indexes overlap.", ["concat"]),
        ("mutate-existing", "Jo: Another component holds a reference to the left data frame.\n"
         "Dana: Fill its missing cells from the right. Update the object in place and leave already-populated cells alone.", ["DataFrame.update"]),
        ("no-single-api", "Jo: A caller holds a reference to the left data frame, so update that object in place.\n"
         "Dana: Also enforce a one-to-one relational merge through a built-in validate option on that same method. We cannot use two calls.", []),
    ]
    rows = [{"id":sid,"queries":[query],"candidate_ids":list(ops),"positive_ids":positive} for sid,query,positive in definitions]
    write("data/accuracy/authored_challenge.json", {"cases":rows,"pandas":pd.__version__,
          "verified_contracts":["as-of direction, tolerance and exact-match exclusion","ordered forward fill","left anti-join",
                               "one-to-one validation","overlapping-index rejection","in-place fill"],
          "status":"Author-constructed challenge with executable checks; blind source adjudication pending."})
    write("data/raw/accuracy_authored_documents.json",docs)
    write("data/accuracy/blind_authored_review.json", {"cases":[{"id":r["id"],"conversation":r["queries"][0],
          "candidate_urls":[d["url"] for d in docs]} for r in rows]})


if __name__=="__main__":
    main()
