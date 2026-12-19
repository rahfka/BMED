import importlib.util, os, sys
os.environ["BRAINBOT_BOT_TOKEN"] = "tok-test"
spec = importlib.util.spec_from_file_location("bmed_bot_token", os.path.join(os.path.dirname(__file__), "..", "bot.py"))
bot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bot)


def test_token_bot_dans_les_en_tetes():
    assert bot._build_auth_headers().get("X-Bot-Token") == "tok-test"
