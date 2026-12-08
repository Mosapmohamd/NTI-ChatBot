import json

from app.chat.demo import detect_lang, main
from app.contract import ChatResponse


class FakePipeline:
    def __init__(self):
        self.args = None

    def answer(self, question, lang):
        self.args = (question, lang)
        return ChatResponse(message_id="m", answer="ok [1]", refused=False)


def test_detect_lang():
    assert detect_lang("ايه شروط التقديم؟") == "ar"
    assert detect_lang("What are the conditions?") == "en"


def test_main_prints_response_json_and_uses_detected_lang(capsys):
    p = FakePipeline()
    main(["ايه شروط التقديم؟"], pipeline=p)
    assert p.args == ("ايه شروط التقديم؟", "ar")
    assert json.loads(capsys.readouterr().out)["answer"] == "ok [1]"


def test_lang_flag_overrides_detection(capsys):
    p = FakePipeline()
    main(["--lang", "en", "ايه الشروط"], pipeline=p)
    assert p.args[1] == "en"
