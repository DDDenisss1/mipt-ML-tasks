import atexit
import json
import logging
import math
import os
import time
from dataclasses import asdict
from datetime import datetime

from flask import Flask
from flask_restful import Resource, Api, abort, reqparse
from gevent.pywsgi import WSGIServer

from botify.data import DataLogger, Datum
from botify.experiment import Experiments, Treatment
from botify.recommenders.indexed import Indexed
from botify.recommenders.i2i import I2IRecommender
from botify.recommenders.random import Random
from botify.recommenders.sticky_artist import StickyArtist
from botify.track import Catalog

# Preserve the course service's .connection interface on newer Flask-Redis.
try:
    from flask_redis import Redis
except ImportError:
    from flask_redis import FlaskRedis

    class Redis(FlaskRedis):
        @property
        def connection(self):
            return self._redis_client


root = logging.getLogger()
root.setLevel("INFO")

app = Flask(__name__)
app.config.from_file("config.json", load=json.load)
api = Api(app)

# Сбор обучающих логов через StickyArtist до обучения моделей
BOOTSTRAP = os.environ.get("BOTIFY_BOOTSTRAP", "0") == "1"
CONTROL = os.environ.get("BOTIFY_CONTROL", "user_based")
if CONTROL not in {"user_based", "sasrec"}:
    raise ValueError("BOTIFY_CONTROL must be user_based or sasrec")

tracks_redis = Redis(app, config_prefix="REDIS_TRACKS")
artists_redis = Redis(app, config_prefix="REDIS_ARTIST")

data_logger = DataLogger(app)
atexit.register(data_logger.close)

catalog = Catalog(app).load(app.config["TRACKS_CATALOG"])
catalog.upload_tracks(tracks_redis.connection)
catalog.upload_artists(artists_redis.connection)

random_recommender = Random(tracks_redis.connection)
sticky_artist_recommender = StickyArtist(tracks_redis, artists_redis, catalog)

control_recommender = None
als_recommender = None

if not BOOTSTRAP:
    if CONTROL == "user_based":
        recommendations_ub_redis = Redis(app, config_prefix="REDIS_RECOMMENDATIONS_UB")
        catalog.upload_recommendations(
            recommendations_ub_redis.connection,
            "RECOMMENDATIONS_UB_FILE_PATH",
        )
        control_recommender = Indexed(
            recommendations_ub_redis.connection, catalog, random_recommender
        )
    else:
        # Optional, separate experiment; never mix with User-Based logs.
        listen_history_redis = Redis(app, config_prefix="REDIS_LISTEN_HISTORY")
        recommendations_contextual_redis = Redis(app, config_prefix="REDIS_RECOMMENDATIONS_SASREC")
        catalog.upload_recommendations(
            recommendations_contextual_redis.connection,
            "RECOMMENDATIONS_SASREC_FILE_PATH",
            key_object="item_id",
            key_recommendations="recommendations",
        )
        control_recommender = I2IRecommender(
            listen_history_redis.connection,
            recommendations_contextual_redis.connection,
            random_recommender,
        )

    recommendations_als_redis = Redis(app, config_prefix="REDIS_RECOMMENDATIONS_ALS")
    catalog.upload_recommendations(
        recommendations_als_redis.connection,
        "RECOMMENDATIONS_ALS_FILE_PATH",
    )
    als_recommender = Indexed(
        recommendations_als_redis.connection, catalog, random_recommender
    )

parser = reqparse.RequestParser()
parser.add_argument("track", type=int, location="json", required=True, nullable=False)
parser.add_argument("time", type=float, location="json", required=True, nullable=False)


def parse_interaction():
    args = parser.parse_args()
    if args.track < 0 or not math.isfinite(args.time) or args.time < 0:
        abort(400, description="Invalid track or listening time")
    return args


class Hello(Resource):
    def get(self):
        return {
            "status": "alive",
            "message": "welcome to botify, the best toy music recommender",
        }


class Track(Resource):
    def get(self, track: int):
        data = tracks_redis.connection.get(track)
        if data is not None:
            return asdict(catalog.from_bytes(data))
        else:
            abort(404, description="Track not found")


class NextTrack(Resource):
    def post(self, user: int):
        start = time.time()

        args = parse_interaction()

        # C — выбранный контроль (по умолчанию User-Based), T1 — ALS.
        treatment = Experiments.HOMEWORK.assign(user)
        if BOOTSTRAP:
            recommender = sticky_artist_recommender
        elif treatment == Treatment.C:
            recommender = control_recommender
        else:
            recommender = als_recommender

        recommendation = recommender.recommend_next(user, args.track, args.time)

        data_logger.log(
            "next",
            Datum(
                int(datetime.now().timestamp() * 1000),
                user,
                args.track,
                args.time,
                time.time() - start,
                recommendation,
            ),
        )
        return {"user": user, "track": recommendation}


class LastTrack(Resource):
    def post(self, user: int):
        start = time.time()
        args = parse_interaction()
        data_logger.log(
            "last",
            Datum(
                int(datetime.now().timestamp() * 1000),
                user,
                args.track,
                args.time,
                time.time() - start,
            )
        )
        return {"user": user}


api.add_resource(Hello, "/")
api.add_resource(Track, "/track/<int:track>")
api.add_resource(NextTrack, "/next/<int:user>")
api.add_resource(LastTrack, "/last/<int:user>")

app.logger.info("Botify service started")

if __name__ == "__main__":
    http_server = WSGIServer(("", 5001), app)
    http_server.serve_forever()
