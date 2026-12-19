import importlib.util
import io
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "containers" / "opencode" / "fetch_catalog.py"
_spec = importlib.util.spec_from_file_location("fetch_catalog", SCRIPT)
fetch_catalog = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch_catalog)

URL = "https://models.dev/api.json"


def opener_returning(data: bytes) -> MagicMock:
    opener = MagicMock()
    opener.return_value.__enter__.return_value.read.return_value = data
    return opener


def test_fetch_sends_own_user_agent():
    opener = opener_returning(b'{"openai": {}}')
    assert fetch_catalog.fetch(URL, opener) == b'{"openai": {}}'
    request = opener.call_args.args[0]
    assert request.full_url == URL
    assert request.get_header("User-agent") == fetch_catalog.USER_AGENT
    assert opener.call_args.kwargs == {"timeout": 60}


def test_main_writes_catalog(tmp_path):
    target = tmp_path / "models.json"
    assert fetch_catalog.main([URL, str(target)], opener_returning(b'{"a": 1}')) == 0
    assert target.read_bytes() == b'{"a": 1}'


@pytest.mark.parametrize("opener", [
    MagicMock(side_effect=urllib.error.HTTPError(URL, 403, "Forbidden", {}, io.BytesIO())),
    MagicMock(side_effect=urllib.error.URLError("no route")),
    opener_returning(b"<html>blocked</html>"),
])
def test_main_falls_back_to_empty_catalog(tmp_path, capsys, opener):
    target = tmp_path / "models.json"
    assert fetch_catalog.main([URL, str(target)], opener) == 0
    assert target.read_bytes() == fetch_catalog.EMPTY_CATALOG
    err = capsys.readouterr().err
    assert err.startswith("WARN: model catalog not downloaded") and "Traceback" not in err


def test_main_usage(capsys):
    assert fetch_catalog.main([]) == 2
    assert "usage" in capsys.readouterr().err
