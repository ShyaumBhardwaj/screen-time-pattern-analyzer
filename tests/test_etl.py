import shutil

from screentime.etl import Warehouse
from screentime.ingest.synthetic import generate, to_android_usage_csv


def test_ingest_is_idempotent_and_deduplicates(tmp_path):
    wh = Warehouse(tmp_path / "wh")
    ev = generate(n_users=1, days=3, seed=1)
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    f1 = to_android_usage_csv(ev, inbox / "export1.csv")

    r1 = wh.ingest_dir(inbox)
    assert r1.files_loaded == 1 and r1.rows_new > 0
    n = len(wh.load_events())

    # same file again: skipped by fingerprint
    r2 = wh.ingest_dir(inbox)
    assert r2.files_skipped == 1 and r2.rows_new == 0

    # an overlapping re-export with a different name/bytes: rows deduplicated
    ev2 = generate(n_users=1, days=4, seed=1)
    to_android_usage_csv(ev2, inbox / "export2.csv")
    r3 = wh.ingest_dir(inbox)
    assert r3.files_loaded == 1
    total = len(wh.load_events())
    assert n < total < n + len(ev2)
    assert not wh.load_events().duplicated(["user_id", "app", "start"]).any()
    assert f1.exists()


def test_bad_file_does_not_stop_the_job(tmp_path):
    wh = Warehouse(tmp_path / "wh")
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "garbage.csv").write_text("a,b\n1,2\n")
    to_android_usage_csv(generate(n_users=1, days=1, seed=2), inbox / "good.csv")
    r = wh.ingest_dir(inbox)
    assert r.files_loaded == 1 and len(r.files_failed) == 1


def test_files_in_synthetic_dir_are_tagged(tmp_path):
    wh = Warehouse(tmp_path / "wh")
    d = tmp_path / "inbox" / "synthetic"
    d.mkdir(parents=True)
    to_android_usage_csv(generate(n_users=1, days=1, seed=2), d / "x.csv")
    real = tmp_path / "inbox" / "real.csv"
    shutil.copy(d / "x.csv", real)
    wh.ingest_files([d / "x.csv"])
    assert set(wh.sources()) == {"synthetic"}
