"""Test actual Flask routes with substitutes for the unavailable course package and Redis."""

import atexit
import importlib.util
import json
import shutil
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import pytest

from experiment import Experiments, Treatment

HERE = Path(__file__).resolve().parents[1] / "RecSys" / "02"


def load_server(tmp_path, monkeypatch, bootstrap, control):
    # The original course service is not included. Replace only its interfaces.
    def module(name, **attrs):
        obj = types.ModuleType(name)
        obj.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, obj)

    uploads = []
    connections = []
    events = []

    @dataclass
    class Track:
        track: int

    class RedisClient:
        def __init__(self, prefix):
            self.prefix = prefix
            connections.append(prefix)

        @classmethod
        def from_url(cls, url, **kwargs):
            return cls(url.removeprefix("redis://"))

        def get(self, track):
            return track if track == 1 else None

    class Catalog:
        def __init__(self, app):
            pass

        def load(self, path):
            return self

        def upload_tracks(self, connection):
            pass

        def upload_artists(self, connection):
            pass

        def upload_recommendations(self, connection, key, **kwargs):
            uploads.append((connection.prefix, key))

        def from_bytes(self, data):
            return Track(data)

    class DataLogger:
        def __init__(self, app):
            pass

        def log(self, message, datum):
            events.append((message, datum))

        def close(self):
            pass

    class Random:
        def __init__(self, *args):
            pass

    class Indexed:
        def __init__(self, connection, *args):
            self.track = {"REDIS_RECOMMENDATIONS_UB": 21,
                          "REDIS_RECOMMENDATIONS_ALS": 22}[connection.prefix]

        def recommend_next(self, *args):
            return self.track

    class StickyArtist:
        def __init__(self, *args):
            pass

        def recommend_next(self, *args):
            return 23

    class I2IRecommender(StickyArtist):
        def recommend_next(self, *args):
            return 24

    monkeypatch.setattr("redis.StrictRedis", RedisClient)
    module("botify")
    module("botify.data", DataLogger=DataLogger, Datum=lambda *args: args)
    module("botify.experiment", Experiments=Experiments, Treatment=Treatment)
    module("botify.recommenders")
    module("botify.recommenders.indexed", Indexed=Indexed)
    module("botify.recommenders.i2i", I2IRecommender=I2IRecommender)
    module("botify.recommenders.random", Random=Random)
    module("botify.recommenders.sticky_artist", StickyArtist=StickyArtist)
    module("botify.track", Catalog=Catalog)
    monkeypatch.setenv("BOTIFY_BOOTSTRAP", str(int(bootstrap)))
    monkeypatch.setenv("BOTIFY_CONTROL", control)

    path = tmp_path / "server.py"
    shutil.copyfile(HERE / "server.py", path)
    prefixes = ["REDIS_TRACKS", "REDIS_ARTIST", "REDIS_RECOMMENDATIONS_UB",
                "REDIS_RECOMMENDATIONS_ALS", "REDIS_LISTEN_HISTORY",
                "REDIS_RECOMMENDATIONS_SASREC"]
    config = {"TRACKS_CATALOG": "demo"}
    config.update({prefix + "_URL": "redis://" + prefix for prefix in prefixes})
    (tmp_path / "config.json").write_text(json.dumps(config))
    spec = importlib.util.spec_from_file_location("test_botify_server", path)
    server = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, server)
    spec.loader.exec_module(server)
    atexit.unregister(server.data_logger.close)
    return server.app.test_client(), uploads, connections, events


@pytest.mark.parametrize("bootstrap,control,expected", [
    (True, "user_based", (23, 23)),
    (False, "user_based", (21, 22)),
    (False, "sasrec", (24, 22)),
])
def test_routes_and_experiment_routing(tmp_path, monkeypatch, bootstrap, control, expected):
    client, uploads, connections, events = load_server(tmp_path, monkeypatch, bootstrap, control)
    assert client.get("/").json["status"] == "alive"
    assert client.get("/track/1").json == {"track": 1}
    assert client.get("/track/99").status_code == 404
    for i, treatment in enumerate([Treatment.C, Treatment.T1]):
        user = next(u for u in range(100) if Experiments.HOMEWORK.assign(u) == treatment)
        response = client.post(f"/next/{user}", json={"track": 1, "time": .5})
        assert response.status_code == 200
        assert response.json == {"user": user, "track": expected[i]}
        assert client.post(f"/last/{user}", json={"track": 1, "time": .6}).json == {"user": user}
    assert [message for message, _ in events] == ["next", "last", "next", "last"]
    assert client.post("/next/1", json={"track": 1}).status_code == 400
    assert client.post("/next/1", json={"track": 1, "time": -1}).status_code == 400
    assert client.post("/last/1", json={"track": 1, "time": "NaN"}).status_code == 400
    assert client.post("/next/1", json={"track": 1, "time": None}).status_code == 400
    if bootstrap:
        assert not uploads
        assert set(connections) == {"REDIS_TRACKS", "REDIS_ARTIST"}
    else:
        control_prefix = ("REDIS_RECOMMENDATIONS_UB" if control == "user_based"
                          else "REDIS_RECOMMENDATIONS_SASREC")
        assert [prefix for prefix, _ in uploads] == [control_prefix, "REDIS_RECOMMENDATIONS_ALS"]
