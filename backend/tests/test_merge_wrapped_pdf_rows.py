"""scripts/merge_wrapped_pdf_rows.py: a PDF register's wrapped lines fold back into one licence."""

from __future__ import annotations

import importlib.util
import pathlib

import pandas as pd

_spec = importlib.util.spec_from_file_location(
    "merge_wrapped_pdf_rows", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "merge_wrapped_pdf_rows.py")
merge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(merge)


def test_wrapped_lines_fold_into_the_licence_above():
    rows = [
        ("Newham-0", "Mandatory", "93 West Road, Stratford", "", "Mrs A"),
        ("Newham-1", "HMO", "London, E15 3PX", "E15 3PX", ""),
        ("21/1/HOSELE", "Selective", "Flat 121, Kingfisher Heights, 2", "", "VASTINT UK"),
        ("Newham-3", "HMO", "Bramwell Way, Silvertown, London, E16", "E16", "RESIDENTIAL LTD"),
        ("Newham-4", "HMO", "2GS", "", ""),
        ("21/2/HOSELE", "Selective", "Flat 2, 338A Green Street, Upton", "", "B"),
        ("Newham-6", "HMO", "Park, London, E13 9AP", "E13 9AP", ""),
        ("21/3/HOSELE", "Selective", "17 Whales Yard, West Ham", "", "C"),
        ("Newham-8", "HMO", "Lane, Stratford, London, E15 2ZQ", "E15 2ZQ", ""),
        ("21/4/HOSELE", "Selective", "136B Barking Road, East Ham", "", "D"),
        ("Newham-10", "HMO", "London, E6 3BD", "E6 3BD", ""),
    ]
    df = pd.DataFrame(rows, columns=["Licence number", "Licence type", "Property address", "Postcode", "Licence holder"])
    out = merge.merge_wrapped_rows(df)
    assert out["Property address"].tolist() == [
        "93 West Road, Stratford, London, E15 3PX",
        "Flat 121, Kingfisher Heights, 2 Bramwell Way, Silvertown, London, E16 2GS",
        "Flat 2, 338A Green Street, Upton Park, London, E13 9AP",
        "17 Whales Yard, West Ham Lane, Stratford, London, E15 2ZQ",
        "136B Barking Road, East Ham, London, E6 3BD",
    ]
    assert out["Postcode"].tolist() == ["E15 3PX", "E16 2GS", "E13 9AP", "E15 2ZQ", "E6 3BD"]
    assert out["Licence holder"].tolist()[1] == "VASTINT UK RESIDENTIAL LTD"
    assert out["Licence type"].tolist() == ["Mandatory", "Selective", "Selective", "Selective", "Selective"]
