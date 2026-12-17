import base64
import hashlib
import json
from datetime import datetime
from unittest import mock

import pytest
from pandas import DataFrame
from pytest_httpserver import HTTPServer
from requests.exceptions import ConnectionError as RequestsConnectionError

from atomscale import Client
from atomscale.client import _RETRYABLE_STATUSES, _retry_client_call
from atomscale.core import ClientError
from atomscale.results import UnknownResult

from .conftest import ResultIDs


def test_no_api_key():
    with pytest.raises(ValueError, match="No valid Atomscale API key supplied"):
        with mock.patch("os.environ.get", return_value=None):
            Client(api_key=None)


def test_generic_search(client: Client):
    orig_data = client.search()
    assert isinstance(orig_data, DataFrame)
    column_names = set(
        [
            "Data ID",
            "Upload Datetime",
            "Last Updated",
            "File Metadata",
            "Type",
            "File Name",
            "Status",
            "File Type",
            "Instrument Source",
            "Growth Length",
            "Tags",
            "Owner",
            "Physical Sample ID",
            "Physical Sample Name",
            "Physical Sample Source",
            "Sample Match",
            "Sample Name",
            "Sample Notes",
            "Sample Notes Last Updated",
            "Project ID",
            "Project Name",
            "sha256",
            "Collected Datetime",
            "Has Instrument Logs",
            "Workspaces",
        ]
    )
    unexpected = set(orig_data.columns) - column_names
    assert not unexpected, f"Unexpected search columns: {unexpected}"


def test_keyword_search(client: Client):
    data = client.search(keywords=".vms")
    assert len(data["Data ID"].values)


@pytest.mark.parametrize(
    ("name_key", "id_key"),
    [("source_name", "synth_source_id"), ("tool_name", "tool_id")],
)
def test_search_preserves_instrument_source(httpserver: HTTPServer, name_key, id_key):
    httpserver.expect_request("/data_entries/", method="GET").respond_with_json(
        [{"data_id": "upload", name_key: "Main MBE", id_key: "tool-uuid"}]
    )
    client = Client(api_key="key_test", endpoint=httpserver.url_for("/"))

    assert client.search().to_dict("records") == [
        {"Data ID": "upload", "Instrument Source": "Main MBE"}
    ]


def test_search_preserves_sample_assignment(httpserver: HTTPServer):
    match = {"status": "matched", "rule": "created"}
    row = {
        "sample_match": match,
        "physical_sample_source": "growth_run",
        "physical_sample_name": "Wafer-A1",
        "growth_length": 120,
    }
    httpserver.expect_request("/data_entries/", method="GET").respond_with_json([row])
    client = Client(api_key="key_test", endpoint=httpserver.url_for("/"))

    data = client.search()

    assert data.columns.tolist() == [
        "Physical Sample Name",
        "Physical Sample Source",
        "Sample Match",
        "Growth Length",
    ]
    assert data.iloc[0].tolist() == ["Wafer-A1", "growth_run", match, 120]


def test_empty_search_preserves_columns(httpserver: HTTPServer):
    httpserver.expect_request("/data_entries/", method="GET").respond_with_json([])
    client = Client(api_key="key_test", endpoint=httpserver.url_for("/"))

    data = client.search()

    assert data.empty
    assert data["Data ID"].tolist() == []
    assert "Instrument Source" in data.columns
    assert "Physical Sample Source" in data.columns
    assert "Sample Match" in data.columns


def test_include_org_search(httpserver: HTTPServer):
    own_row = {"data_id": "personal-upload"}
    teammate_row = {"data_id": "teammate-upload"}
    httpserver.expect_request(
        "/data_entries/",
        method="GET",
        query_string={"status": "all", "include_organization_data": "True"},
    ).respond_with_json([own_row, teammate_row])
    httpserver.expect_request(
        "/data_entries/",
        method="GET",
        query_string={"status": "all", "include_organization_data": "False"},
    ).respond_with_json([own_row])
    client = Client(api_key="key_test", endpoint=httpserver.url_for("/"))

    assert client.search()["Data ID"].tolist() == ["personal-upload", "teammate-upload"]
    assert client.search(include_organization_data=False)["Data ID"].tolist() == [
        "personal-upload"
    ]


def test_data_ids_search(client: Client):
    data_ids = client.search()["Data ID"].drop_duplicates().head(2).tolist()
    assert len(data_ids) == 2, "ID search needs two visible catalogue items"

    data = client.search(data_ids=data_ids)
    assert sorted(data["Data ID"].tolist()) == sorted(data_ids)

    data = client.search(data_ids=data_ids[0])
    assert data["Data ID"].tolist() == [data_ids[0]]


def test_data_type_search(client: Client):
    data_types = ["rheed_image", "rheed_stationary", "rheed_rotating", "xps", "all"]
    for data_type in data_types:
        data = client.search(data_type=data_type)  # type: ignore
        assert len(data["Type"].values)


def test_status_search(client: Client):
    status_values = ["success", "all"]
    for status in status_values:
        data = client.search(status=status)  # type: ignore
        assert len(data["Status"].values)


def test_growth_length_search(client: Client):
    data = client.search(growth_length=(1, None))
    assert len(data["Growth Length"].values)

    data = client.search(growth_length=(None, 1000))
    assert len(data["Growth Length"].values)


def test_upload_datetime_search(client: Client):
    data = client.search(upload_datetime=(None, datetime.utcnow()))
    assert len(data["Upload Datetime"].values)


def test_last_updated_search(client: Client):
    data = client.search(last_updated=(None, datetime.utcnow()))
    assert len(data["Last Updated"].values)


def test_last_accessed_datetime_alias_forwards_to_last_updated(monkeypatch):
    """Deprecated kwarg must warn and forward to last_updated_min/max params."""
    client = Client(api_key="key_test", endpoint="http://example.com/")

    captured: dict = {}

    def fake_get(sub_url, params=None):
        captured["sub_url"] = sub_url
        captured["params"] = params
        return []

    monkeypatch.setattr(client, "_get", fake_get)

    upper = datetime(2026, 1, 2, 3, 4, 5)
    with pytest.warns(DeprecationWarning, match="last_accessed_datetime"):
        client.search(last_accessed_datetime=(None, upper))

    assert captured["params"]["last_updated_min"] is None
    assert captured["params"]["last_updated_max"] == upper
    assert "last_accessed_datetime_min" not in captured["params"]
    assert "last_accessed_datetime_max" not in captured["params"]


def test_metrology_search_alias_uses_tool_state_enum(monkeypatch):
    client = Client(api_key="key_test", endpoint="http://example.com/")
    captured: dict = {}

    def fake_get(sub_url, params=None):
        captured["sub_url"] = sub_url
        captured["params"] = params
        return []

    monkeypatch.setattr(client, "_get", fake_get)

    client.search(data_type="metrology")

    assert captured["sub_url"] == "data_entries/"
    assert captured["params"]["data_type"] == "tool_state"


@pytest.mark.order(1)
def test_get(client: Client):
    data_type_aliases = {
        "rheed_image": ["rheed_image"],
        "rheed_stationary": ["rheed_stationary"],
        "rheed_rotating": ["rheed_rotating"],
        "xps": ["xps"],
        "optical": ["optical"],
        "tool_state": ["tool_state", "metrology"],
        "photoluminescence": ["photoluminescence", "pl"],
        "raman": ["raman"],
    }
    required_types = {
        "rheed_image",
        "rheed_stationary",
        "rheed_rotating",
        "xps",
        # "photoluminescence",
        # "raman",
    }
    data_ids = []

    for result_attr, aliases in data_type_aliases.items():
        data_id = None
        for alias in aliases:
            for include_org in (False, True):
                try:
                    data = client.search(  # type: ignore[arg-type]
                        data_type=alias,
                        include_organization_data=include_org,
                        status="success",
                    )

                except ClientError as exc:
                    # An auth failure means the key is expired/invalid or scoped to
                    # the wrong org. Fail loudly instead of swallowing it as a
                    # misleading "No data_id found" below. Other errors (e.g. an
                    # alias unsupported for this org) stay benign — try the next.
                    if exc.status_code in (401, 403):
                        pytest.fail(
                            f"Authentication failed (HTTP {exc.status_code}) on "
                            f"search(data_type={alias!r}). AS_API_KEY is expired, "
                            "invalid, or scoped to the wrong organization — refresh "
                            "the AS_API_KEY repository secret."
                        )
                    continue

                data_id_values = data["Data ID"].dropna().values if len(data) else []

                if len(data_id_values):
                    data_id = data_id_values[0]
                    break

            if data_id:
                break

        setattr(ResultIDs, result_attr, data_id or "")
        if data_id:
            data_ids.append(data_id)
        elif result_attr in required_types:
            pytest.fail(f"No data_id found for required data type '{result_attr}'")

    # A unified backend resolves both legacy RHEED aliases to the same entry, so
    # the same id can be collected twice; client.get returns it once.
    data_ids = list(dict.fromkeys(data_ids))
    results = client.get(data_ids=data_ids)
    data_types = {type(result) for result in results}
    assert len(results) == len(data_ids)
    assert len(data_types) >= 3


def test_get_unknown_type(monkeypatch):
    client = Client(api_key="key_test", endpoint="http://example.com/")
    catalogue_entry = {
        "data_id": "abc",
        "char_source_type": "unknown_type",
        "raw_name": "mystery.dat",
        "pipeline_status": "success",
    }

    def fake_get(sub_url, params=None):
        assert sub_url == "data_entries/"
        return [catalogue_entry]

    def fake_multi(func, kwargs_list, *args, **kwargs):
        return [func(**kw) for kw in kwargs_list]

    monkeypatch.setattr(client, "_get", fake_get)
    monkeypatch.setattr(client, "_multi_thread", fake_multi)

    results = client.get(data_ids=["abc"])

    assert len(results) == 1
    result = results[0]
    assert isinstance(result, UnknownResult)
    assert result.data_type == "unknown_type"
    assert result.catalogue_entry.get("raw_name") == "mystery.dat"


def test_list_physical_samples(client: Client):
    samples = client.list_physical_samples()

    assert isinstance(samples, DataFrame)
    if len(samples):
        assert samples["Physical Sample ID"].notna().any()


def test_list_projects(client: Client):
    projects = client.list_projects()

    assert isinstance(projects, DataFrame)
    if len(projects):
        assert projects["Project ID"].notna().any()


def test_get_physical_sample(client: Client):
    samples = client.list_physical_samples()
    if not len(samples):
        pytest.skip("No physical samples available")

    sample_id = samples["Physical Sample ID"].dropna().iloc[0]
    result = client.get_physical_sample(
        sample_id, include_organization_data=False, align=False
    )

    assert result.physical_sample_id == sample_id
    assert isinstance(result.data_results, list)


def test_get_project(client: Client):
    projects = client.list_projects()
    if not len(projects):
        pytest.skip("No projects available")

    project_id = projects["Project ID"].dropna().iloc[0]
    project = client.get_project(
        project_id, include_organization_data=False, align=False
    )

    assert project.project_id == project_id
    assert hasattr(project, "samples")


def test_upload_rejects_missing_file(tmp_path):
    client = Client(api_key="key_test", endpoint="http://example.com/")
    missing_file = tmp_path / "nope.dat"

    with pytest.raises(ClientError, match="does not exist"):
        client.upload(files=[str(missing_file)])


def _capture_presign_requests(client: Client, monkeypatch) -> list[dict]:
    """Stub the upload transport and record each presign request's params and body."""
    presigns: list[dict] = []

    def fake_post_or_put(sub_url, params=None, body=None, **_kwargs):
        if sub_url == "data_entries/raw_data/staged/upload_urls/":
            presigns.append({"params": params, "body": body})
            return [
                {
                    "part": 1,
                    "url": "http://s3.example.com/chunk1",
                    "data_id": f"data-{len(presigns)}",
                    "new_filename": "renamed.bin",
                }
            ]
        return {"ETag": "etag-123"}

    monkeypatch.setattr(client, "_post_or_put", fake_post_or_put)
    monkeypatch.setattr(
        client,
        "_multi_thread",
        lambda func, kwargs_list, *a, **k: [func(**kw) for kw in kwargs_list],
    )
    return presigns


def test_upload_without_data_type_leaves_classification_to_atomcloud(
    tmp_path, monkeypatch
):
    test_file = tmp_path / "frame.png"
    test_file.write_bytes(b"png bytes")
    client = Client(api_key="key_test", endpoint="http://example.com/")
    presigns = _capture_presign_requests(client, monkeypatch)

    assert client.upload(files=[str(test_file)]) == ["data-1"]

    assert presigns == [
        {
            "params": {
                "original_filename": "frame.png",
                "num_parts": 1,
                "staging_type": "core",
            },
            "body": None,
        }
    ]


@pytest.mark.parametrize(
    ("data_type", "data_stream"),
    [
        ("optical", "optical"),
        ("rheed", "rheed"),
        ("tool_state", "tool_state"),
        ("metrology", "tool_state"),
        ("pl", "photoluminescence"),
        ("unknown", "unknown"),
    ],
)
def test_upload_declares_data_type_as_data_stream(
    tmp_path, monkeypatch, data_type, data_stream
):
    files = [tmp_path / "a.png", tmp_path / "b.png"]
    for f in files:
        f.write_bytes(b"png bytes")
    client = Client(api_key="key_test", endpoint="http://example.com/")
    presigns = _capture_presign_requests(client, monkeypatch)

    client.upload(files=[str(f) for f in files], data_type=data_type)

    assert [p["body"] for p in presigns] == [{"data_stream": data_stream}] * 2


def test_upload_sends_data_type_alongside_physical_sample(tmp_path, monkeypatch):
    test_file = tmp_path / "frame.png"
    test_file.write_bytes(b"png bytes")
    client = Client(api_key="key_test", endpoint="http://example.com/")
    presigns = _capture_presign_requests(client, monkeypatch)
    monkeypatch.setattr(
        client, "_resolve_physical_sample", lambda _: ("ps-1", "Sample A")
    )

    client.upload(files=[str(test_file)], physical_sample="Sample A", data_type="xps")

    assert presigns[0]["body"] == {
        "physical_sample_id": "ps-1",
        "physical_sample_name": "Sample A",
        "data_stream": "xps",
    }


def test_multipart_upload_sends_each_part_sha256(tmp_path, monkeypatch):
    """AtomCloud starts every multipart upload with SHA-256 checksums, and S3 refuses a part
    without one: the grant, each part PUT and the completion all carry each part's SHA-256."""
    monkeypatch.setattr("atomscale.client._UPLOAD_PART_SIZE", 4)
    content = b"0123456789"
    test_file = tmp_path / "recording.avi"
    test_file.write_bytes(content)
    expected = [
        base64.b64encode(hashlib.sha256(part).digest()).decode()
        for part in (b"0123", b"4567", b"89")
    ]
    client = Client(api_key="key_test", endpoint="http://example.com/")
    calls: list[dict] = []

    def fake_post_or_put(sub_url, params=None, body=None, **kwargs):
        calls.append({"sub_url": sub_url, "params": params, "body": body, **kwargs})
        if sub_url == "data_entries/raw_data/staged/upload_urls/":
            return [
                {
                    "part": part,
                    "url": f"http://s3.example.com/part{part}",
                    "data_id": "data-1",
                    "new_filename": "data-1.avi",
                    "upload_id": "upload-abc",
                }
                for part in (1, 2, 3)
            ]
        if sub_url == "data_entries/raw_data/staged/upload_urls/complete/":
            return {}
        return {"ETag": f'"etag-{kwargs["base_override"][-1]}"'}

    monkeypatch.setattr(client, "_post_or_put", fake_post_or_put)
    monkeypatch.setattr(
        client,
        "_multi_thread",
        lambda func, kwargs_list, *a, **k: [func(**kw) for kw in kwargs_list],
    )

    assert client.upload(files=[str(test_file)]) == ["data-1"]

    grant, *puts, complete = calls
    assert grant["params"]["num_parts"] == 3
    assert grant["body"] == {"checksums": expected}
    assert [put["headers"]["x-amz-checksum-sha256"] for put in puts] == expected
    assert [put["headers"]["Content-Length"] for put in puts] == ["4", "4", "2"]
    assert [put["body"].read() for put in puts] == [b"0123", b"4567", b"89"]
    assert complete["body"]["etag_data"] == [
        {"ETag": f'"etag-{part}"', "PartNumber": part, "ChecksumSHA256": checksum}
        for part, checksum in enumerate(expected, start=1)
    ]


def test_single_part_upload_sends_no_checksums(tmp_path, monkeypatch):
    test_file = tmp_path / "frame.png"
    test_file.write_bytes(b"png bytes")
    client = Client(api_key="key_test", endpoint="http://example.com/")
    presigns = _capture_presign_requests(client, monkeypatch)

    client.upload(files=[str(test_file)], data_type="optical")

    assert presigns[0]["body"] == {"data_stream": "optical"}


@pytest.mark.parametrize("data_type", ["Optical", "rheed_image", "rheed_rotating", ""])
def test_upload_rejects_unknown_data_type_before_uploading(
    tmp_path, monkeypatch, data_type
):
    test_file = tmp_path / "frame.png"
    test_file.write_bytes(b"png bytes")
    client = Client(api_key="key_test", endpoint="http://example.com/")
    presigns = _capture_presign_requests(client, monkeypatch)

    with pytest.raises(ClientError, match="Unknown upload data_type"):
        client.upload(files=[str(test_file)], data_type=data_type)  # type: ignore[arg-type]

    assert presigns == []


def test_retry_client_call_retries_then_succeeds(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr("atomscale.client.time.sleep", lambda d: sleeps.append(d))

    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ClientError("boom", status_code=502, response_text="bad gateway")
        return "ok"

    result = _retry_client_call(flaky, attempts=4, base_delay=0.5, max_delay=10.0)

    assert result == "ok"
    assert calls["n"] == 3
    # Two retries fired -> two sleeps with exponential backoff.
    assert sleeps == [0.5, 1.0]


def test_retry_client_call_does_not_retry_non_retryable_status(monkeypatch):
    monkeypatch.setattr("atomscale.client.time.sleep", lambda *_: None)
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        raise ClientError("nope", status_code=400, response_text="bad request")

    with pytest.raises(ClientError) as exc_info:
        _retry_client_call(fn, attempts=4)

    assert exc_info.value.status_code == 400
    assert calls["n"] == 1


def test_retry_client_call_gives_up_after_attempts(monkeypatch):
    monkeypatch.setattr("atomscale.client.time.sleep", lambda *_: None)
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        raise ClientError("still bad", status_code=502)

    with pytest.raises(ClientError) as exc_info:
        _retry_client_call(fn, attempts=3)

    assert exc_info.value.status_code == 502
    assert calls["n"] == 3


def test_retry_client_call_retries_request_exceptions(monkeypatch):
    from requests.exceptions import ConnectionError as RequestsConnectionError

    monkeypatch.setattr("atomscale.client.time.sleep", lambda *_: None)
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if calls["n"] < 2:
            raise RequestsConnectionError("dropped")
        return "recovered"

    assert _retry_client_call(fn, attempts=3) == "recovered"
    assert calls["n"] == 2


def test_retryable_statuses_include_known_transients():
    assert {429, 500, 502, 503, 504}.issubset(_RETRYABLE_STATUSES)


def test_upload_retries_url_fetch_502(tmp_path, monkeypatch):
    """upload() should retry the upload_urls/ POST on a transient 502."""
    monkeypatch.setattr("atomscale.client.time.sleep", lambda *_: None)

    test_file = tmp_path / "small.bin"
    test_file.write_bytes(b"hello world")

    client = Client(api_key="key_test", endpoint="http://example.com/")

    call_log: list[str] = []
    post_calls = {"n": 0}

    def fake_post_or_put(method, sub_url, **kwargs):
        call_log.append(f"{method} {sub_url}")
        if sub_url == "data_entries/raw_data/staged/upload_urls/":
            post_calls["n"] += 1
            if post_calls["n"] == 1:
                raise ClientError(
                    "Problem sending data to data_entries/raw_data/staged/upload_urls/. HTTP Error 502: bad gateway",
                    status_code=502,
                    response_text="bad gateway",
                )
            return [
                {
                    "part": 1,
                    "url": "http://s3.example.com/chunk1",
                    "data_id": "data-123",
                    "new_filename": "renamed.bin",
                    "upload_id": "upload-abc",
                }
            ]
        if sub_url == "data_entries/raw_data/staged/upload_urls/complete/":
            return {}
        # Chunk PUTs land here with sub_url="" and base_override=<s3 url>.
        return {"ETag": "etag-123"}

    def fake_multi_thread(func, kwargs_list, *args, **kwargs):
        return [func(**kw) for kw in kwargs_list]

    monkeypatch.setattr(client, "_post_or_put", fake_post_or_put)
    monkeypatch.setattr(client, "_multi_thread", fake_multi_thread)

    data_ids = client.upload(files=[str(test_file)])

    assert data_ids == ["data-123"]
    assert post_calls["n"] == 2  # one 502, one success
    # Confirm the complete step ran after the chunk PUTs.
    assert call_log[-1] == "POST data_entries/raw_data/staged/upload_urls/complete/"


def test_upload_surfaces_url_fetch_failure_after_retry_exhaustion(
    tmp_path, monkeypatch
):
    """upload() should give up after retries are exhausted on the upload_urls/ POST."""
    monkeypatch.setattr("atomscale.client.time.sleep", lambda *_: None)

    test_file = tmp_path / "small.bin"
    test_file.write_bytes(b"hello world")

    client = Client(api_key="key_test", endpoint="http://example.com/")
    call_count = {"n": 0}

    def always_502(method, sub_url, **kwargs):
        call_count["n"] += 1
        raise ClientError(
            "Problem sending data to data_entries/raw_data/staged/upload_urls/. HTTP Error 502: bad gateway",
            status_code=502,
            response_text="bad gateway",
        )

    monkeypatch.setattr(client, "_post_or_put", always_502)

    with pytest.raises(ClientError) as exc_info:
        client.upload(files=[str(test_file)])

    assert exc_info.value.status_code == 502
    # Default attempts=4 in _retry_client_call.
    assert call_count["n"] == 4


WINNER_SAMPLE_ID = "55555555-5555-5555-5555-555555555555"


def _sample_resolver(monkeypatch, listings, create):
    """A client whose sample list returns each of ``listings`` in turn and whose sample
    create calls ``create``; returns it with the log of the calls it made."""
    client = Client(api_key="key_test", endpoint="http://example.com/")
    listings = list(listings)
    calls: list[str] = []

    def fake_get(sub_url, params=None):
        assert sub_url == "physical_samples/"
        calls.append("GET")
        return listings.pop(0)

    def fake_post_or_put(method, sub_url, body=None, **kwargs):
        assert (method, sub_url) == ("POST", "physical_samples/")
        calls.append("POST")
        return create(body)

    monkeypatch.setattr(client, "_get", fake_get)
    monkeypatch.setattr(client, "_post_or_put", fake_post_or_put)
    return client, calls


def _create_fails(error):
    def create(body):
        raise error

    return create


def test_resolve_physical_sample_reuses_sample_named_in_409(monkeypatch):
    """Losing the create race to a parallel upload/stream reuses the winner the 409 names."""
    taken = ClientError(
        "HTTP Error 409",
        status_code=409,
        response_text=json.dumps(
            {"detail": {"message": "taken", "physical_sample_id": WINNER_SAMPLE_ID}}
        ),
    )
    client, calls = _sample_resolver(monkeypatch, [[]], _create_fails(taken))

    assert client._resolve_physical_sample("Shared-Run") == (WINNER_SAMPLE_ID, "Shared-Run")
    assert calls == ["GET", "POST"]


@pytest.mark.parametrize(
    "error",
    [
        ClientError("HTTP Error 500", status_code=500, response_text="boom"),
        ClientError(
            "HTTP Error 409",
            status_code=409,
            response_text='{"detail": "Physical sample name already exists"}',
        ),
        RequestsConnectionError("connection dropped"),
    ],
)
def test_resolve_physical_sample_failed_create_reuses_sample_found_on_relist(
    monkeypatch, error
):
    """Any other failed create re-lists and matches the winner case-insensitively, ignoring
    its surrounding whitespace, the way the server keys uniqueness."""
    winner = [{"id": WINNER_SAMPLE_ID, "name": "shared-run "}]
    client, calls = _sample_resolver(monkeypatch, [[], winner], _create_fails(error))

    assert client._resolve_physical_sample("Shared-Run") == (WINNER_SAMPLE_ID, "shared-run ")
    assert calls == ["GET", "POST", "GET"]


def test_resolve_physical_sample_still_missing_after_failed_create_raises(monkeypatch):
    error = ClientError("HTTP Error 500", status_code=500, response_text="boom")
    client, calls = _sample_resolver(monkeypatch, [[], []], _create_fails(error))

    with pytest.raises(ClientError) as exc_info:
        client._resolve_physical_sample("new-sample")

    assert exc_info.value is error
    assert calls == ["GET", "POST", "GET"]


def test_resolve_physical_sample_creates_first_sample_in_empty_org(monkeypatch):
    """An org with no samples yet lists as a DataFrame without columns."""
    client, calls = _sample_resolver(
        monkeypatch, [[]], lambda body: {"id": "new-id", "name": body["name"]}
    )

    assert client._resolve_physical_sample(" first ") == ("new-id", "first")
    assert calls == ["GET", "POST"]


def test_download_videos_missing_metadata(client: Client, tmp_path):
    with pytest.raises(ClientError, match="No processed data found"):
        client.download_videos(
            data_ids="ffffffff-ffff-ffff-ffff-ffffffffffff", dest_dir=tmp_path
        )


# @pytest.mark.order(2)
# @pytest.mark.dependency(name="upload", dependds=["get"])
# def test_upload(client: Client):
#     test_video = str(Path(__file__).parent.absolute()) + "/data/test_rheed.mp4"
#     client.upload(files=[test_video])
#
#
# @pytest.mark.order(3)
# @pytest.mark.dependency(depends=["upload"])
# def test_download(client: Client):
#     # Get data IDs from uploaded test files
#     data = client.search(keywords=["test_rheed"], include_organization_data=False)
#     assert len(data["Data ID"].values)
#
#     data_ids = list(data["Data ID"].values)
#     client.download_videos(data_ids=data_ids, dest_dir="./")
#
#     # Cleanup downloaded files
#     for data_id in data_ids:
#         file_path = Path("./") / f"{data_id}.mp4"
#         if file_path.exists():
#             file_path.unlink()
#
#     response = client.session.delete(
#         url=urljoin(client.endpoint, "/data_entries"),
#         verify=True,
#         params={"data_ids": data_ids},
#     )
#     assert (
#         response.ok
#     ), f"Failed to delete data entries: {response.status_code} - {response.text}"


def test_search_falls_back_to_legacy_rheed_types_on_an_older_backend():
    """A pre-unification backend rejects "rheed"; the SDK asks for what it knows.

    The catalogue enum used to carry ``rheed_stationary`` and ``rheed_rotating``
    separately. Requests go out under the canonical ``rheed``, and a backend
    still on the old enum answers 422 — so both legacy names are queried and
    their rows concatenated, giving callers the same result from either backend.
    """
    client = Client(api_key="key_test", endpoint="http://example.com/")
    requested: list[str | None] = []

    def fake_get(**kwargs):
        data_type = (kwargs.get("params") or {}).get("data_type")
        requested.append(data_type)
        if data_type == "rheed":
            raise ClientError("enum", status_code=422, response_text="enum")
        return [{"data_id": f"id-{data_type}", "char_source_type": data_type}]

    client._get = fake_get  # type: ignore[method-assign]
    frame = client.search(data_type="rheed_stationary")

    assert requested == ["rheed", "rheed_stationary", "rheed_rotating"]
    assert frame["Type"].tolist() == ["rheed_stationary", "rheed_rotating"]


def test_search_does_not_retry_when_the_backend_understands_rheed():
    client = Client(api_key="key_test", endpoint="http://example.com/")
    requested: list[str | None] = []

    def fake_get(**kwargs):
        requested.append((kwargs.get("params") or {}).get("data_type"))
        return [{"data_id": "id-1", "char_source_type": "rheed"}]

    client._get = fake_get  # type: ignore[method-assign]
    frame = client.search(data_type="rheed_rotating")

    assert requested == ["rheed"]
    assert frame["Type"].tolist() == ["rheed"]


def test_search_propagates_a_422_that_is_not_about_the_rheed_enum():
    client = Client(api_key="key_test", endpoint="http://example.com/")

    def fake_get(**_kwargs):
        raise ClientError("bad param", status_code=422, response_text="bad param")

    client._get = fake_get  # type: ignore[method-assign]
    with pytest.raises(ClientError):
        client.search(data_type="xps")


TARGET_MATERIAL_ID = "66666666-6666-6666-6666-666666666666"


def test_search_hides_target_material_id(monkeypatch):
    """Catalogue rows carry the target material as a UUID ``target_material_id``;
    it is an internal link and must not surface as a raw column."""
    client = Client(api_key="key_test", endpoint="http://example.com/")
    row = {
        "data_id": "11111111-1111-1111-1111-111111111111",
        "raw_name": "run.mp4",
        "target_material_id": TARGET_MATERIAL_ID,
        "physical_sample_id": WINNER_SAMPLE_ID,
    }
    monkeypatch.setattr(client, "_get", lambda sub_url, params=None: [row])

    data = client.search()

    assert "target_material_id" not in data.columns
    assert "sample_id" not in data.columns
    assert data["Physical Sample ID"].iloc[0] == WINNER_SAMPLE_ID


def test_list_physical_samples_hides_target_material_id(monkeypatch):
    """Physical samples reference their target material by UUID
    ``target_material_id``; only the nested ``target_material`` summary is shown."""
    client = Client(api_key="key_test", endpoint="http://example.com/")
    row = {
        "id": WINNER_SAMPLE_ID,
        "name": "Run-1",
        "target_material_id": TARGET_MATERIAL_ID,
        "target_material": {
            "id": TARGET_MATERIAL_ID,
            "substrate": "Al2O3",
            "sample_name": "BaTiO3 on sapphire",
        },
    }
    monkeypatch.setattr(client, "_get", lambda sub_url, params=None: [row])

    samples = client.list_physical_samples()

    assert "target_material_id" not in samples.columns
    assert samples["Physical Sample ID"].iloc[0] == WINNER_SAMPLE_ID
    assert samples["Target Material"].iloc[0] == {
        "substrate": "Al2O3",
        "sample_name": "BaTiO3 on sapphire",
    }
