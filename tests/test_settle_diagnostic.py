"""Diagnostic du 20/12/2026 : règlement football 4/24 et 403 livetennisapi.

Football : le règlement unitaire heurtait le quota 10/min dès le 5e
match, silencieusement. Correctif : masse FINISHED (1 appel/10 j),
espacement, réessai 429 unique, journalisation de tout statut ≠ 200.

livetennisapi : le 403 d'historique du premier appel n'avait pas de
corps journalisé — impossible de distinguer taste épuisé et palier.
Correctif : raison lue dans le corps, /usage lu avant dépense,
pages de 200 (≤3 appels par occasion).
"""
from datetime import date

import settle


class _Resp:
    def __init__(self, status_code=200, payload=None, headers=None):
        self.status_code = status_code
        self._payload = payload or {}
        self.headers = headers or {}

    def json(self):
        return self._payload


class _Client:
    """Client factice : réponses programmées par URL, appels comptés."""

    def __init__(self, responses):
        self.responses = responses  # url -> liste de réponses
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        queue = self.responses.get(url) or [_Resp(200, {})]
        return queue.pop(0) if len(queue) > 1 else queue[0]


def _match(mid, home=2, away=0, status="FINISHED"):
    return {
        "id": mid,
        "status": status,
        "score": {"fullTime": {"home": home, "away": away}},
    }


# --- football : fenêtres et parsing de masse -------------------------------

def test_bulk_windows_decoupe_10_jours():
    wins = settle.football_bulk_windows(date(2026, 12, 1), date(2026, 12, 25))
    assert wins == [
        (date(2026, 12, 1), date(2026, 12, 10)),
        (date(2026, 12, 11), date(2026, 12, 20)),
        (date(2026, 12, 21), date(2026, 12, 25)),
    ]
    assert settle.football_bulk_windows(date(2026, 12, 20), date(2026, 12, 16)) == []


def test_parse_football_bulk_indexe_par_id():
    payload = {"matches": [_match(11), _match(12, 1, 1), _match(13, status="IN_PLAY")]}
    out = settle.parse_football_bulk(payload)
    assert set(out) == {"11", "12"}
    assert out["11"]["winner"] == "home"
    assert out["12"]["winner"] == "draw"


def test_reset_seconds_lit_les_en_tetes():
    assert settle._football_reset_seconds({"X-RequestCounter-Reset": "12"}) == 13.0
    assert settle._football_reset_seconds({"Retry-After": "30"}) == 31.0
    assert settle._football_reset_seconds({}) == 61.0
    assert settle._football_reset_seconds({"X-RequestCounter-Reset": "9999"}) == 75.0


# --- football : limiteur ----------------------------------------------------

def test_limiter_reessaie_apres_429(capsys):
    sleeps = []
    limiter = settle.FootballRateLimiter(sleep=sleeps.append, clock=lambda: 1000.0)
    client = _Client({
        settle.FOOTBALL_MATCHES_URL: [
            _Resp(429, {}, {"X-RequestCounter-Reset": "5"}),
            _Resp(200, {"matches": [_match(7)]}),
        ]
    })
    out = settle.fetch_football_finished_bulk(
        limiter, client, "key", date(2026, 12, 19), date(2026, 12, 20)
    )
    assert set(out) == {"7"}
    assert limiter.rate_limited == 1
    assert 6.0 in sleeps  # attente du reset + 1 s
    assert "429" in capsys.readouterr().out


def test_limiter_journalise_les_statuts_non_200(capsys):
    limiter = settle.FootballRateLimiter(sleep=lambda s: None, clock=lambda: 0.0)
    client = _Client({settle.FOOTBALL_MATCHES_URL: [_Resp(403, {})]})
    out = settle.fetch_football_finished_bulk(
        limiter, client, "key", date(2026, 12, 19), date(2026, 12, 20)
    )
    assert out == {}
    assert limiter.errors == {403: 1}
    assert "403" in capsys.readouterr().out


def test_limiter_espace_les_appels():
    sleeps = []
    times = iter([0.0, 0.0, 1.0, 1.0, 1.0])
    limiter = settle.FootballRateLimiter(sleep=sleeps.append, clock=lambda: next(times))
    client = _Client({settle.FOOTBALL_MATCHES_URL: [_Resp(200, {"matches": []})]})
    settle.fetch_football_finished_bulk(
        limiter, client, "key", date(2026, 12, 19), date(2026, 12, 20)
    )
    settle.fetch_football_result(limiter, client, "key", 42)
    assert any(s >= 5.0 for s in sleeps)  # espacement ~6,2 s respecté


# --- livetennisapi : raison du 403 et usage ---------------------------------

def test_403_reason_taste_epuise():
    reason = settle.livetennisapi_403_reason(
        {"error": "upgrade_required", "free_history_taste": "used"}
    )
    assert "taste" in reason and "épuisé" in reason


def test_403_reason_sans_champ_taste():
    reason = settle.livetennisapi_403_reason({"error": "upgrade_required"})
    assert "aucun champ" in reason


def test_completed_journalise_usage_et_corps_403(capsys):
    client = _Client({
        f"{settle.LIVETENNISAPI_BASE}/usage": [
            _Resp(200, {"tier": "free", "today": {"calls": 3, "errors": 1, "remaining_day": 97}})
        ],
        f"{settle.LIVETENNISAPI_BASE}/history/matches": [
            _Resp(403, {"error": "upgrade_required", "free_history_taste": "used"})
        ],
    })
    out = settle.fetch_livetennisapi_completed(
        client, "key", date(2026, 12, 16), date(2026, 12, 20)
    )
    assert out == {}
    log = capsys.readouterr().out
    assert "palier free" in log
    assert "taste historique gratuit du mois épuisé" in log
    # pages de 200 demandées (≤3 appels par occasion)
    match_calls = [kw for url, kw in client.calls if url.endswith("/history/matches")]
    assert match_calls and match_calls[0]["params"]["limit"] == 200


def test_history_endpoint_et_statut_implicite():
    # /history/matches : lignes sans champ status traitées comme terminées.
    payload = {"data": [{
        "players": {"p1": {"name": "A. Un"}, "p2": {"name": "B. Deux"}},
        "winner": 2,
        "score": {"sets": [0, 2]},
    }], "meta": {"has_more": False}}
    client = _Client({f"{settle.LIVETENNISAPI_BASE}/history/matches": [_Resp(200, payload)]})
    out = settle.fetch_livetennisapi_completed(client, "k", date(2026, 12, 16), date(2026, 12, 20))
    assert out and list(out.values())[0]["winner_name"] == "B. Deux"


def test_surname_set_formes_doubles():
    # Formes réelles : journal « D. Vega / K. Wehnelt », API « Vega, D. »…
    assert settle._surname_set("D. Vega / K. Wehnelt") == {"vega", "wehnelt"}
    assert settle._surname_set("Vega, D. / Wehnelt, K.") == {"vega", "wehnelt"}
    assert settle._surname_set("Daniel Vega / Kai Wehnelt") == {"vega", "wehnelt"}
    assert settle._surname_set("S Ozdemir") == {"ozdemir"}
    assert settle._surname_set("de la Fuente") == {"fuente"}
    assert settle.surname_pair_key(
        "D. Vega / K. Wehnelt", "G. Debru / K. Miyoshi"
    ) == settle.surname_pair_key("Vega, D. / Wehnelt, K.", "Debru, G. / Miyoshi, K.")

def test_history_window_ne_perd_pas_backlog():
    from datetime import date
    start, end = settle.livetennisapi_history_window(date(2026,12,26), date(2026,12,16))
    assert start == date(2026,12,16)
    assert end == date(2026,12,22)
