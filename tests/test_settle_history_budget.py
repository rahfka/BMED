"""Budget historique livetennisapi : une dépense par jour, plafond mensuel.

Régression du 20/12/2026 : le rationnement ne regardait que le jour
du mois, donc chaque run d'un jour d'occasion redépensait 3 appels
d'historique (9 appels en 3 runs le même jour, sur 20/mois).
"""

from datetime import date

import settle


def _state(month="2026-12", calls_spent=0, last_spend_date=None):
    return {
        "month": month,
        "calls_spent": calls_spent,
        "last_spend_date": last_spend_date,
    }


def test_occasion_bloquee_apres_depense_du_meme_jour():
    # 20/12 est un jour d'occasion (20 % 4 == 0), mais déjà dépensé.
    state = _state(calls_spent=9, last_spend_date="2026-12-20")
    assert settle.livetennisapi_history_occasion(
        date(2026, 12, 20), date(2026, 12, 16), state
    ) is False


def test_occasion_autorisee_au_rattrapage_du_22():
    # 22/12 : plus vieux en attente du 16/12 (6 jours), jour pair.
    state = _state(calls_spent=9, last_spend_date="2026-12-20")
    assert settle.livetennisapi_history_occasion(
        date(2026, 12, 22), date(2026, 12, 16), state
    ) is True


def test_occasion_bloquee_budget_mensuel_epuise():
    state = _state(calls_spent=20, last_spend_date="2026-12-20")
    assert settle.livetennisapi_history_occasion(
        date(2026, 12, 24), date(2026, 12, 16), state
    ) is False
    assert settle.livetennisapi_history_budget_remaining(state, date(2026, 12, 24)) == 0


def test_budget_restant_et_plafond_partiel():
    state = _state(calls_spent=19, last_spend_date="2026-12-20")
    assert settle.livetennisapi_history_budget_remaining(state, date(2026, 12, 22)) == 1
    assert settle.livetennisapi_history_occasion(
        date(2026, 12, 22), date(2026, 12, 16), state
    ) is True


def test_changement_de_mois_reinitialise_le_budget():
    state = _state(month="2026-12", calls_spent=20, last_spend_date="2026-12-28")
    assert settle.livetennisapi_history_budget_remaining(state, date(2027, 1, 4)) == 20
    assert settle.livetennisapi_history_occasion(
        date(2027, 1, 4), date(2026, 12, 16), state
    ) is True
    new_state = settle.record_livetennisapi_history_spend(state, date(2027, 1, 4), 3)
    assert new_state == {
        "month": "2027-01",
        "calls_spent": 3,
        "last_spend_date": "2027-01-04",
    }


def test_record_spend_accumule_dans_le_mois():
    state = _state(calls_spent=9, last_spend_date="2026-12-20")
    new_state = settle.record_livetennisapi_history_spend(state, date(2026, 12, 22), 3)
    assert new_state["calls_spent"] == 12
    assert new_state["last_spend_date"] == "2026-12-22"
    assert new_state["month"] == "2026-12"


def test_etat_absent_ou_corrompu_ne_bloque_pas(tmp_path):
    missing = tmp_path / "absent.json"
    state = settle.load_livetennisapi_history_state(missing)
    assert state == {"month": None, "calls_spent": 0, "last_spend_date": None}
    corrupt = tmp_path / "corrompu.json"
    corrupt.write_text("{pas du json", encoding="utf-8")
    assert settle.load_livetennisapi_history_state(corrupt) == state


def test_etat_aller_retour(tmp_path):
    path = tmp_path / "history" / "livetennisapi_state.json"
    state = _state(calls_spent=9, last_spend_date="2026-12-20")
    settle.save_livetennisapi_history_state(state, path)
    assert settle.load_livetennisapi_history_state(path) == state


class _Resp:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


class _Client:
    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append(url)
        queue = self.routes[url]
        return queue.pop(0) if len(queue) > 1 else queue[0]


def _page(has_more):
    return {
        "data": [{
            "players": {"p1": {"name": "A. Un"}, "p2": {"name": "B. Deux"}},
            "winner": 2,
            "score": {"sets": [0, 2]},
        }],
        "meta": {"has_more": has_more},
    }


def test_fetch_compte_les_pages_depensees():
    client = _Client({
        f"{settle.LIVETENNISAPI_BASE}/history/matches": [
            _Resp(200, _page(True)),
            _Resp(200, _page(False)),
        ]
    })
    merged, calls = settle.fetch_livetennisapi_completed_counted(
        client, "k", date(2026, 12, 16), date(2026, 12, 20)
    )
    assert calls == 2
    assert merged


def test_fetch_compte_un_403_comme_un_appel_depense():
    client = _Client({
        f"{settle.LIVETENNISAPI_BASE}/history/matches": [
            _Resp(403, {"error": "upgrade_required", "free_history_taste": "used"})
        ]
    })
    merged, calls = settle.fetch_livetennisapi_completed_counted(
        client, "k", date(2026, 12, 16), date(2026, 12, 20)
    )
    assert merged == {}
    assert calls == 1


def test_fetch_sans_cle_ne_depense_rien():
    merged, calls = settle.fetch_livetennisapi_completed_counted(
        _Client({}), "", date(2026, 12, 16), date(2026, 12, 20)
    )
    assert merged == {}
    assert calls == 0
