import http.client
import json
import shutil
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import importlib.util

from landlord_radar.register_desk import Desk

ROOT = Path(__file__).resolve().parents[1]


def _desk(tmp_path: Path) -> Desk:
    backend = tmp_path / "backend"
    (backend / "data").mkdir(parents=True)
    (backend / "docs").mkdir()
    (backend / "docs" / "data.json").write_text(json.dumps({"properties": [
        {"council": "Lewisham"}, {"council": "Lewisham"}, {"council": "Southwark"},
    ]}))
    return Desk(backend, run_jobs=False)


def _cap(host, districts, council="X"):
    return {"format": "register-collector/1", "host": host, "council": council, "exported_at": "2026-11-28T10:00:00Z",
            "districts": districts, "records": [{"title": "1 A Rd, London SE1 1AA", "text": "1 A Rd, London SE1 1AA",
                                                  "pairs": {"Licence number": "L1"}, "captured_at": "2026-11-28T10:00:00Z"}]}


def test_complete_capture_is_filed_and_loaded(tmp_path):
    desk = _desk(tmp_path)
    r = desk.save_capture(_cap("southwark.metastreet.co.uk", {"SE1": {"status": "done"}}))
    assert r["ok"] and r["complete"] and r["council"] == "Southwark"
    assert (desk.inbox / "southwark" / "register-collector-southwark.metastreet.co.uk.json").exists()
    assert desk.jobs and desk.jobs[-1].name == "Load Southwark"
    assert "--only" in desk.jobs[-1].cmd and "southwark" in desk.jobs[-1].cmd


def test_partial_capture_is_kept_but_not_loaded(tmp_path):
    desk = _desk(tmp_path)
    r = desk.save_capture(_cap("lewisham.metastreet.co.uk", {"SE4": {"status": "done"}, "SE6": {"status": "todo"}}))
    assert r["ok"] and not r["complete"] and r["gaps"] == 1
    assert not desk.jobs
    assert desk.capture_summary("lewisham.metastreet.co.uk")["searches"] == 2


def test_croydon_waits_for_both_sites(tmp_path):
    desk = _desk(tmp_path)
    r = desk.save_capture(_cap("croydon.metastreet.co.uk", {"CR0": {"status": "done"}}))
    assert r["complete"] and "propertylicensing.croydon.gov.uk" in r["ingest"] and not desk.jobs
    r2 = desk.save_capture(_cap("propertylicensing.croydon.gov.uk", {"CR0": {"status": "done"}}))
    assert r2["complete"] and desk.jobs[-1].name == "Load Croydon"
    assert len(list((desk.inbox / "croydon").glob("register-collector-*.json"))) == 2


def test_rejects_unknown_sites_and_bad_files(tmp_path):
    desk = _desk(tmp_path)
    assert not desk.save_capture(_cap("evil.example.com", {"A1": {"status": "done"}}))["ok"]
    assert not desk.save_capture({"format": "other"})["ok"]
    assert not desk.save_upload("Southwark", "x.exe", b"1", None)["ok"]
    assert not desk.save_upload("Nowhere", "x.csv", b"1", None)["ok"]
    assert not desk.save_upload("Southwark", "x.csv", b"1", "2999-01-01")["ok"]
    r = desk.save_upload("Southwark", "../../etc/reg.csv", b"a,b\n1,2\n", "2026-11-20")
    assert r["ok"] and r["saved"] == "data/inbox/southwark/reg.csv"
    assert (desk.inbox / "southwark" / "snapshot.txt").read_text().strip() == "2026-11-20"


def test_next_prefers_unloaded_councils_with_most_flagged_listings(tmp_path):
    desk = _desk(tmp_path)
    assert desk.next_register()["council"] == "Lewisham"
    desk.save_capture(_cap("lewisham.metastreet.co.uk", {"SE4": {"status": "done"}}))
    assert desk.next_register()["council"] == "Southwark"
    assert desk.next_register("landlordlicensing.croydon.gov.uk")["host"] == "propertylicensing.croydon.gov.uk"
    assert all(n["council"] != "Oldham" for n in [desk.next_register()])


def _server(desk):
    spec = importlib.util.spec_from_file_location("register_desk_script", ROOT / "scripts" / "register_desk.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), None)
    port = srv.server_address[1]
    srv.RequestHandlerClass = mod.make_handler(desk, port)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, port


def _post(port, path, body=b"{}", headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("POST", path, body=body, headers={"Host": f"127.0.0.1:{port}", **(headers or {})})
    r = c.getresponse()
    return r.status, json.loads(r.read() or b"{}")


def test_server_refuses_other_web_pages(tmp_path):
    desk = _desk(tmp_path)
    srv, port = _server(desk)
    try:
        cap = json.dumps(_cap("southwark.metastreet.co.uk", {"SE1": {"status": "done"}})).encode()
        assert _post(port, "/api/capture", cap, {"Origin": "https://evil.example"})[0] == 403
        assert _post(port, "/api/capture", cap, {"Origin": "chrome-extension://abcdef"})[1]["ok"]
        assert _post(port, "/api/publish", b"", {"Origin": "chrome-extension://abcdef"})[0] == 403
        assert _post(port, "/api/rebuild", b"", {"Origin": f"http://127.0.0.1:{port}"})[1]["ok"]
        assert _post(port, "/api/capture", cap, {"Host": "attacker.example:80", "Origin": f"http://127.0.0.1:{port}"})[0] == 403
    finally:
        srv.shutdown()
