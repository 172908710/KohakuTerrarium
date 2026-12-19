"""Unit tests for the ktui remote agent's interrupt request."""

from kohakuterrarium.builtins.ktui.remote_proxies import RemoteAgent


class _Session:
    session_id = "sess"

    def __init__(self):
        self.posted = []

    def post(self, path, body=None):
        self.posted.append(path)
        return object()

    def spawn(self, task):
        return task


def _agent():
    session = _Session()
    return RemoteAgent(session, {"creature_id": "cid", "name": "alice"}), session


def test_send_now_posts_the_flag_in_the_query():
    agent, session = _agent()
    agent.interrupt(send_now=True)
    assert session.posted == [
        "/api/sessions/sess/creatures/cid/interrupt?send_now=true"
    ]


def test_a_plain_interrupt_posts_the_same_path_as_before():
    agent, session = _agent()
    agent.interrupt()
    assert session.posted == ["/api/sessions/sess/creatures/cid/interrupt"]
