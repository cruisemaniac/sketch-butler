from types import SimpleNamespace

from sketch_butler.agent import Agent, is_stop
from sketch_butler.butler import Butler
from sketch_butler.vision import parse_points


class FakeMessages:
    """Replays canned responses and records what was sent."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.sent = []

    def create(self, **kw):
        self.sent.append({**kw, "messages": list(kw["messages"])})
        return self.responses.pop(0)


def _resp(stop, *blocks):
    return SimpleNamespace(stop_reason=stop, content=list(blocks))


def text(t):
    return SimpleNamespace(type="text", text=t)


def tool(name, args, id_="t1"):
    return SimpleNamespace(type="tool_use", name=name, input=args, id=id_)


def test_agent_runs_tool_and_reports_back(cfg):
    msgs = FakeMessages([
        _resp("tool_use", text("Let me draw a circle."), tool("draw_pattern", {"pattern": "circle"})),
        _resp("end_turn", text("Done!")),
    ])
    client = SimpleNamespace(beta=SimpleNamespace(messages=msgs))
    cfg.draw.paper_mode = "fixed"
    cfg.draw.paper_angle_deg = 180
    said = []
    agent = Agent(Butler(cfg), said.append, client=client)
    agent.respond("butler, draw a circle")
    result = msgs.sent[1]["messages"][-1]["content"][0]
    assert result["type"] == "tool_result" and not result["is_error"]
    assert said == ["Let me draw a circle.", "Done!"]


def test_tool_problem_is_returned_as_error(cfg):
    msgs = FakeMessages([
        _resp("tool_use", tool("fetch", {"item": "scissors"})),
        _resp("end_turn", text("I need my camera set up first.")),
    ])
    client = SimpleNamespace(beta=SimpleNamespace(messages=msgs))
    agent = Agent(Butler(cfg), lambda s: None, client=client)
    agent.respond("hand me the scissors")
    result = msgs.sent[1]["messages"][-1]["content"][0]
    assert result["is_error"]


def test_stop_never_reaches_the_model(cfg):
    client = SimpleNamespace(beta=SimpleNamespace(messages=FakeMessages([])))
    b = Butler(cfg)
    Agent(b, lambda s: None, client=client).respond("STOP!")
    assert b.arm.stop_event.is_set()


def test_is_stop():
    assert is_stop("Butler, stop.") and not is_stop("draw me a stoplight")


def test_parse_points():
    pts = parse_points('```json\n[{"point": [500, 250], "label": "scissors"}]\n```', 1280, 720)
    assert pts[0].label == "scissors"
    assert pts[0].uv == (320.0, 360.0)
